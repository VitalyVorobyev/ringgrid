"""One isolated marker, integrated analytically. One basis image per code bit."""

from functools import lru_cache

import numpy as np
from boards import ANGLES, HOLE, R
from scipy.special import ndtr

STEP = np.pi / 8
# Centre radius (mm), width (mm; radius for dots), sign of the change to the ink
# of a plain ring. Adjacent light sectors merge in `arc`; dots stay separate.
SHAPES = {
    "plain": (0, 0, 0),
    "arc": (4, 0.448, -1),
    "dot_equal": (4, np.sqrt(4 * 0.448 / 8), -1),
}
SEEDS = [(0.0, 0.0, 0.0), (0.17, -0.37, 0.13), (-0.32, 0.11, 0.44), (0.42, 0.31, 0.72)]


@lru_cache(None)
def gauss(n):
    return np.polynomial.legendre.leggauss(n)


def polar(lo, hi, half_angle, nr, nt):
    r, w = gauss(nr)
    r = (lo + hi) / 2 + (hi - lo) * r / 2
    theta, t = gauss(nt)
    z = r[:, None] * np.exp(1j * theta[None, :] * half_angle)
    weights = (r * w * (hi - lo) / 2)[:, None] * (half_angle * t[None, :])
    return z.ravel(), weights.ravel()


def pixels(sources, weights, grid, sigma):
    def kernel(x):
        a = grid[:, None] - x[None, :]
        return ndtr((a + 0.5) / sigma) - ndtr((a - 0.5) / sigma)

    return (kernel(sources.imag) * weights) @ kernel(sources.real).T


def basis(d, sigma, phase, kind, q=1):
    x, y, roll = phase
    center = complex(x, y)
    scale = d / (2 * R)
    grid = np.arange(-d, d + 1)
    r, w, _sign = SHAPES[kind]
    if kind == "plain":
        # Sum 16 wedges to integrate the complete plain annulus.
        z, area = polar(HOLE, R, STEP / 2, 24 * q, 16 * q)
    elif kind.startswith("dot"):
        z, area = polar(0, w, np.pi, 10 * q, 32 * q)
        z = z + r
    else:
        z, area = polar(r - w / 2, r + w / 2, STEP / 2, 12 * q, 20 * q)
    return np.stack(
        [
            pixels(
                center + scale * z * np.exp(1j * (a + roll)),
                area * scale**2,
                grid,
                sigma,
            )
            for a in ANGLES
        ]
    )


def sample(images, xy):
    # Bilinear sampling in the input image. Pixel at integer (0,0) is patch centre.
    d = images.shape[-1] // 2
    x, y = xy.real + d, xy.imag + d
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    assert min(i.min(), j.min()) >= 0 and max(i.max(), j.max()) < 2 * d
    dx, dy = x - i, y - j
    return (1 - dy) * ((1 - dx) * images[:, j, i] + dx * images[:, j, i + 1]) + dy * (
        (1 - dx) * images[:, j + 1, i] + dx * images[:, j + 1, i + 1]
    )
