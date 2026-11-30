# Part B — report text (theory Q4–5, sections 9–12)

To be pasted into `ex2-answers.docx` before exporting the PDF.

## Section 1 — General Questions

### Question 4
No. Lucas–Kanade assumes that every pixel in the window around a pixel moves
with the same (u, v). Near an object boundary the window covers two surfaces
(object and background, or two objects) that move differently, so this
assumption breaks:

- **Mixed equations.** Half of the N² equations describe one motion and half
  describe another. The least-squares solution is a blend of the two motions
  that fits neither, so the flow is "smeared" across the boundary.
- **Occlusion and disocclusion.** At the boundary, background pixels get
  covered or uncovered between frames. Those pixels have no correct
  correspondence in the other frame, so even brightness constancy fails there.
- **The pyramid makes it worse.** At coarse levels a window covers a much
  larger area of the original image, so boundary errors spread further and are
  then propagated to the fine levels.

This matters for our faster implementation too: object boundaries produce
strong gradients in two directions, so Harris often marks them as corners.
Corners are well conditioned (det M is large), but that does not make them
correct. A corner on a motion boundary gives a confident but wrong answer.

### Question 5
**Assumed inputs:** the two frames plus a **label map** for each frame (which
object each pixel belongs to). Optionally also a **depth map**, to know which
object is in front.

**Idea: label-aware Lucas–Kanade.**
1. For each pixel p, build the LK system only from window pixels that have the
   **same label as p**. All equations then come from one object, so the
   "same motion in the window" assumption holds again. (Equivalently, use
   weighted least squares with weight 1 for same-label pixels and 0 otherwise.)
2. If too few same-label pixels remain, or M becomes ill-conditioned, grow the
   window, but still only over pixels of the same label. As a fallback, fit
   one parametric motion (translation or affine) to the whole object and use it
   at p.
3. Build the pyramid per object: downsample each object's pixels separately,
   with nearest-neighbour downsampling for the labels, so coarse levels do not
   mix objects either.
4. **Occlusions (with depth).** Using the depth ordering, mark pixels of the
   farther object that are covered by the nearer one in the next frame as
   occluded. Exclude them from the equations and fill their flow from the
   same-object motion model.

The result is flow that stays sharp at object boundaries. Each object is
solved with only its own pixels, and pixels with no valid correspondence are
handled explicitly instead of corrupting the estimate.

## Section 3.2 — Faster LK implementation

### Section 9 — `faster_lucas_kanade_step`
- **Small images** (≤ 10,000 pixels, i.e. 88×72 and smaller with 5 levels)
  use the regular `lucas_kanade_step`. These levels are cheap and recover most
  of the motion.
- **Larger images:** corners are found in I2 with `cv2.cornerHarris`
  (blockSize = window size, k = 0.04). A pixel is a corner when its response
  is above 1% of the maximum response. Corners closer than half a window to
  the border are dropped.
- At corners only, the 2×2 LK system is solved with the same derivatives as
  the regular step. All windows are gathered at once with
  `sliding_window_view`, so there is no Python loop. Windows with det(M) ≈ 0
  are left at 0. All other pixels are 0.
- Check: at the corners, the result equals the regular step to within
  4·10⁻¹⁶.

Why corners are enough: in Harris, a corner is where M has two large
eigenvalues, which is exactly where the LK system is well conditioned. For
video stabilization the whole frame moves by one global (u, v), so a few
hundred reliable corners are enough to estimate it.

### Section 10 — `faster_lucas_kanade_optical_flow`
- Same coarse-to-fine scheme as the regular version. At each iteration the
  **original** I2 of the level is warped by the **total** flow (one
  interpolation, no accumulated blur). Between levels the flow is resized and
  doubled.
- **Early stopping.** `max_iter` is the *maximal* number of LK steps per
  level. A level stops early when one more step changes the mean flow by less
  than 0.02 full-resolution pixels. Profiling showed that about 95% of the
  runtime is `griddata` inside `warp_image` (~6.5 s at 352×288), while the
  corner levels change the mean flow by only ~0.03 px in total. Early stopping
  skips those nearly useless warps.
- Warping by an all-zero flow is the identity, so it is skipped.

### Section 11 — `lucas_kanade_faster_video_stabilization`
Same as the standard stabilization, but with
`faster_lucas_kanade_optical_flow`. The mean flow over the valid region is
accumulated back to frame 1, and each frame is warped by the accumulated
global shift.

Note: at the fine levels, corner-only updates are averaged together with the
zeros of all non-corner pixels, which dilutes them. Most of the motion comes
from the dense coarse levels, so this costs only a little accuracy (see
results).

### Section 12 — `lucas_kanade_faster_video_stabilization_fix_effects`
Same as section 11. Every output frame, including the first, is cropped by
`start_rows` (top), `end_rows` (bottom), `start_cols` (left) and `end_cols`
(right). The cropped margin is where the warp has no valid data and
`warp_image` fills holes with unwarped pixels. The output video is written at
the cropped size.

### Results
Parameters: window_size = 5, max_iter = 5, num_levels = 5. Faster-step
settings: dense when ≤ 10,000 px, Harris threshold 1% of max, early stop at
0.02 px.

| Video | Mean MSE between frames | vs. original | Runtime |
|---|---|---|---|
| Original | 60.23 | — | — |
| LK stabilized (standard) | 19.61 | −67% | — |
| LK stabilized, **faster** | 24.80 | −59% | 22.2 min |
| LK stabilized, faster + **borders cut** | 20.05 | −67% | 21.6 min |

Optical flow per frame pair (frames 0–3, same machine): standard 63.6 s,
faster 11.5 s, which is **82% faster**.

**Discussion.**
- The faster version is slightly less accurate than the standard one
  (24.80 vs 19.61). This is expected: at the two finest levels only corners
  are solved, their updates are diluted by the zeros when averaged, and early
  stopping skips steps there. Measured on real frame pairs, the finest levels
  change the mean flow by less than 0.1 px but used ~70% of the runtime.
- The accuracy of both versions is limited mainly by the coarse levels: with
  the unnormalized Sobel filters each LK step recovers only ~1/8 of the
  remaining motion, so 5 iterations reach only ~50% convergence per level.
- Cutting the borders lowers the MSE further (24.80 → 20.05). The removed
  margin contains the hole-filled pixels that change from frame to frame
  because of the stabilizing warp.
