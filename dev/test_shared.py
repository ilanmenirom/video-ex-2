"""Sanity tests for the three shared functions.

Usage (from the ex2 folder, in the vp env):
    python dev/test_shared.py            # tests lucas_kanade.py
    python dev/test_shared.py --standin  # tests dev/shared_standin.py
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE if '--standin' in sys.argv else ROOT)
if '--standin' not in sys.argv:
    from lucas_kanade import build_pyramid, lucas_kanade_step, warp_image
else:
    from shared_standin import build_pyramid, lucas_kanade_step, warp_image


def shift(img, dx, dy):
    """Content moves by (+dx, +dy): out(x, y) = img(x - dx, y - dy)."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, img.shape[::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def inner(a, m=20):
    return a[m:-m, m:-m]


I1 = cv2.cvtColor(cv2.imread(os.path.join(ROOT, 'river1.png')),
                  cv2.COLOR_BGR2GRAY).astype(np.float64)
I1 = cv2.GaussianBlur(I1, (0, 0), 2)  # smooth => LK's linearization holds
DX, DY = 0.5, 0.3
I2 = shift(I1, DX, DY)

# 1. Pyramid shapes
pyr = build_pyramid(I1, 3)
print('1. pyramid shapes:', [p.shape for p in pyr])
assert len(pyr) == 4 and pyr[1].shape == (126, 158)

# 2. Warp with the TRUE flow must undo the shift: I1(x) = I2(x + d)
t = time.time()
back = warp_image(I2, np.full(I2.shape, DX), np.full(I2.shape, DY))
print(f'2. warp with true flow: MSE {np.mean(inner(I2 - I1) ** 2):.3f} -> '
      f'{np.mean(inner(back - I1) ** 2):.4f}  ({time.time() - t:.2f}s)')
assert np.mean(inner(back - I1) ** 2) < 0.10 * np.mean(inner(I2 - I1) ** 2)

# 3. Warp with half-size flow (resize + rescale path)
h, w = I2.shape
back_small = warp_image(I2, np.full((h // 2, w // 2), DX / 2),
                        np.full((h // 2, w // 2), DY / 2))
print(f'3. warp with half-res flow: MSE {np.mean(inner(back_small - I1) ** 2):.4f}')
assert np.allclose(inner(back_small), inner(back), atol=1e-6)

# 4. One LK step: sign must match; magnitude is (true / 8) if the
#    derivative filters are left unnormalized.
du, dv = lucas_kanade_step(I1, I2, 5)
mu, mv = np.median(inner(du)), np.median(inner(dv))
print(f'4. one LK step: median du={mu:.4f} dv={mv:.4f}  '
      f'(true {DX}, {DY}; ratio {DX / mu:.2f}, {DY / mv:.2f})')
assert mu > 0 and mv > 0, 'sign is wrong'

# 5. Iterating LK steps should converge to the true shift
U = np.zeros(I1.shape)
V = np.zeros(I1.shape)
for k in range(1, 21):
    du, dv = lucas_kanade_step(I1, warp_image(I2, U, V), 5)
    U += du
    V += dv
    if k in (1, 5, 10, 20):
        print(f'5. after {k:2d} iterations: median u={np.median(inner(U)):.3f} '
              f'v={np.median(inner(V)):.3f}')

print('ALL TESTS PASSED')
