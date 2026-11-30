"""TEMPORARY stand-ins for Partner A's three shared functions.

Written to the HW2 spec so Partner B can develop sections 9-12 before the
merge. Delete this file once Partner A's real versions are in
lucas_kanade.py, then run test_shared.py against those instead.

Note: lucas_kanade_step here is vectorized (window sums via convolution),
which gives the same least-squares answer as the per-pixel loop in the spec
but much faster. Do NOT use it for the final runtime comparison.
"""
import cv2
import numpy as np
from scipy import signal
from scipy.interpolate import griddata

PYRAMID_FILTER = 1.0 / 256 * np.array([[1, 4, 6, 4, 1],
                                       [4, 16, 24, 16, 4],
                                       [6, 24, 36, 24, 6],
                                       [4, 16, 24, 16, 4],
                                       [1, 4, 6, 4, 1]])
X_DERIVATIVE_FILTER = np.array([[1, 0, -1],
                                [2, 0, -2],
                                [1, 0, -1]])
Y_DERIVATIVE_FILTER = X_DERIVATIVE_FILTER.copy().transpose()


def build_pyramid(image, num_levels):
    pyramid = [image.copy()]
    for _ in range(num_levels):
        blurred = signal.convolve2d(pyramid[-1], PYRAMID_FILTER,
                                    boundary='symm', mode='same')
        pyramid.append(blurred[::2, ::2])
    return pyramid


def lucas_kanade_step(I1, I2, window_size):
    I1 = I1.astype(np.float64)
    I2 = I2.astype(np.float64)
    Ix = signal.convolve2d(I2, X_DERIVATIVE_FILTER, mode='same')
    Iy = signal.convolve2d(I2, Y_DERIVATIVE_FILTER, mode='same')
    It = I2 - I1

    box = np.ones((window_size, window_size))
    wsum = lambda a: signal.convolve2d(a, box, mode='same')
    Sxx, Syy, Sxy = wsum(Ix * Ix), wsum(Iy * Iy), wsum(Ix * Iy)
    Sxt, Syt = wsum(Ix * It), wsum(Iy * It)

    # Solve [Sxx Sxy; Sxy Syy][du dv]^T = -[Sxt Syt]^T per pixel (Cramer).
    det = Sxx * Syy - Sxy ** 2
    ok = np.abs(det) > 1e-6
    du = np.zeros(I1.shape)
    dv = np.zeros(I1.shape)
    du[ok] = (-Syy[ok] * Sxt[ok] + Sxy[ok] * Syt[ok]) / det[ok]
    dv[ok] = (Sxy[ok] * Sxt[ok] - Sxx[ok] * Syt[ok]) / det[ok]

    # Spec: ignore half-window borders.
    r = window_size // 2
    border = np.ones(I1.shape, bool)
    border[r:-r, r:-r] = False
    du[border] = 0
    dv[border] = 0
    return du, dv


def warp_image(image, u, v):
    h, w = image.shape
    if u.shape != image.shape:
        u = cv2.resize(u, (w, h)) * (w / u.shape[1])
    if v.shape != image.shape:
        v = cv2.resize(v, (w, h)) * (h / v.shape[0])
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    targets = np.stack([(xx + u).ravel(), (yy + v).ravel()], axis=1)
    image_warp = griddata(points, image.ravel().astype(np.float64), targets,
                          method='linear', fill_value=np.nan).reshape(h, w)
    holes = np.isnan(image_warp)
    image_warp[holes] = image[holes]
    return image_warp
