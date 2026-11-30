"""Tests for faster_lucas_kanade_optical_flow (section 10).

Shifts a real video frame by a KNOWN amount and checks the recovered flow,
comparing the faster (corner) version with an all-dense run of the same code.

Usage (from the ex2 folder, in the vp env):
    python dev/test_faster_flow.py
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
    lk.build_pyramid = shared_standin.build_pyramid
    lk.lucas_kanade_step = shared_standin.lucas_kanade_step
    lk.warp_image = shared_standin.warp_image

cap = cv2.VideoCapture(os.path.join(ROOT, 'input.avi'))
frame = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2GRAY).astype(np.float64)
cap.release()

DX, DY = 2.0, -1.5  # content moves 2 px right, 1.5 px up
M = np.float32([[1, 0, DX], [0, 1, DY]])
I1 = frame
I2 = cv2.warpAffine(frame, M, frame.shape[::-1], flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT)
W, ITERS, LEVELS = 5, 3, 5
r = W // 2


def run(label):
    t = time.time()
    u, v = lk.faster_lucas_kanade_optical_flow(I1, I2, W, ITERS, LEVELS)
    took = time.time() - t
    mu, mv = u[r:-r, r:-r].mean(), v[r:-r, r:-r].mean()
    print(f'{label}: shape {u.shape}, mean u={mu:+.3f} v={mv:+.3f} '
          f'(true {DX:+}, {DY:+}), {took:.1f}s')
    return mu, mv


print(f'window={W}, max_iter={ITERS}, num_levels={LEVELS}')
fast = run('faster (corners at big levels)')
default = lk.FASTER_LK_MAX_DENSE_PIXELS
lk.FASTER_LK_MAX_DENSE_PIXELS = 10 ** 9  # force every level dense
dense = run('all-dense reference          ')
lk.FASTER_LK_MAX_DENSE_PIXELS = default

assert fast[0] > 0 and fast[1] < 0, 'flow points the wrong way'
print('ALL TESTS PASSED')
