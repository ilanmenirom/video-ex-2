"""Tests for faster_lucas_kanade_step (section 9).

Uses the real functions in lucas_kanade.py. Pass --standin to swap in the
vectorized stand-ins from dev/shared_standin.py instead.

Usage (from the ex2 folder, in the vp env):
    python dev/test_faster_step.py
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(1, HERE)
import lucas_kanade as lk  # noqa: E402

if '--standin' in sys.argv:
    import shared_standin
    lk.lucas_kanade_step = shared_standin.lucas_kanade_step

# Two real consecutive frames, resized as the stabilizer will (5 levels).
cap = cv2.VideoCapture(os.path.join(ROOT, 'input.avi'))
frames = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY) for _ in range(2)]
cap.release()
I1, I2 = [cv2.resize(f, (288, 352)).astype(np.float64) for f in frames]
W = 5

# 1. A small image must take the dense branch (identical to the old step).
s1, s2 = I1[::4, ::4], I2[::4, ::4]  # 88 x 72 = 6336 px
du_f, dv_f = lk.faster_lucas_kanade_step(s1, s2, W)
du_d, dv_d = lk.lucas_kanade_step(s1, s2, W)
print(f'1. small {s1.shape}: identical to dense step:',
      np.array_equal(du_f, du_d) and np.array_equal(dv_f, dv_d))
assert np.array_equal(du_f, du_d) and np.array_equal(dv_f, dv_d)

# 2. A big image: sparse output, matching the dense step at corners.
t = time.time()
du_f, dv_f = lk.faster_lucas_kanade_step(I1, I2, W)
t_fast = time.time() - t
du_d, dv_d = lk.lucas_kanade_step(I1, I2, W)
nonzero = (du_f != 0) | (dv_f != 0)
print(f'2. big {I1.shape}: {nonzero.sum()} non-zero pixels '
      f'({100 * nonzero.mean():.1f}% of the image), {t_fast:.3f}s')
err = max(np.abs(du_f - du_d)[nonzero].max(), np.abs(dv_f - dv_d)[nonzero].max())
print(f'   max difference from dense step at those pixels: {err:.2e}')
assert 0 < nonzero.mean() < 0.3 and err < 1e-6

# 3. The dilution effect from Question 3, on real data.
r = W // 2
print(f'3. mean du over valid region: dense {du_d[r:-r, r:-r].mean():+.4f}, '
      f'fast {du_f[r:-r, r:-r].mean():+.4f}, '
      f'fast at corners only {du_f[nonzero].mean():+.4f}')

# 4. A flat image has no corners: all zeros, no crash.
flat = np.full((200, 200), 128.0)
du_z, dv_z = lk.faster_lucas_kanade_step(flat, flat, W)
print('4. flat image -> all zeros:', not du_z.any() and not dv_z.any())
assert not du_z.any() and not dv_z.any()

print('ALL TESTS PASSED')
