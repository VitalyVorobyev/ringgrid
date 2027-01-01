"""Frontal display. Exact separable emitter -> Gaussian -> square detector integral."""

from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from boards import COLS, PITCH, ROWS, XY, N, R, pattern


def primitive(x, s):
    return x * ndtr(x / s) + s / np.sqrt(2 * np.pi) * np.exp(-0.5 * (x / s) ** 2)


def transfer(sensor, emitters, width, sigma):
    # Unit-width sensor pixels, unit radiance inside each emitter.
    x = sensor[:, None] - emitters[None, :]

    def edge(t):
        return primitive(t + width / 2, sigma) - primitive(t - width / 2, sigma)

    weights = edge(x + 0.5) - edge(x - 0.5)
    weights[np.abs(x) > 0.5 + width / 2 + 8 * sigma] = 0
    return csr_matrix(np.maximum(weights, 0))


@lru_cache(maxsize=3)
def raster(p, rep, kind, ss=8, ids=tuple(range(N))):
    # Board translates and rotates relative to panel. Camera phase is independent.
    n = 2 * int(np.ceil(7 * p))
    phase = np.random.default_rng(591 + rep).uniform(-0.5, 0.5, 2)
    a = np.deg2rad([0, 1, 7, -4][rep % 4])
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    truth = XY @ rot.T * p / (2 * R) + phase
    cov = np.zeros((n, n))
    axis = (np.arange(n * ss) + 0.5) / ss - n / 2
    for start in range(0, n, 24):
        x = axis[None, :] - phase[0]
        y = axis[start * ss : (start + 24) * ss, None] - phase[1]
        xx = (rot[0, 0] * x + rot[1, 0] * y) * 2 * R / p + PITCH * (COLS - 1) / 2
        yy = (rot[0, 1] * x + rot[1, 1] * y) * 2 * R / p + PITCH * (ROWS - 1) / 2
        ink = pattern(xx, yy, np.asarray(ids), kind)
        cov[start : start + 24] = ink.reshape(-1, ss, n, ss).mean((1, 3))
    return cov, truth


def display(p, rep, kind, d, sigma, mode, ss=8, ids=tuple(range(N))):
    binary = mode == "binary"
    cov, truth = raster(p, rep, kind, 1 if binary else ss, ids)
    pitch = d / p
    side = 12 * d
    rng = np.random.default_rng(701 + rep)
    origin = (side - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    levels = 15
    # Match the mean black/white endpoints in the linear camera domain.
    gamma = 2.2 if mode in ("gamma", "corrected") else 1.0
    drive = (1 - cov) ** (1 / gamma if mode == "corrected" else 1)
    light = 80 + 100 * (np.rint(drive * levels) / levels) ** gamma
    axis = (np.arange(len(cov)) - (len(cov) - 1) / 2) * pitch
    rgb = mode == "rgb"
    fill = 0.9 if rgb else 1.0

    def mat(i, w, shift=0):
        return transfer(
            np.arange(side) - origin[i], axis + shift * pitch, w * pitch, sigma
        )

    v = mat(1, fill)
    h = (
        sum(
            w * mat(0, fill / 3, k / 3)
            for k, w in zip([-1, 0, 1], [0.21, 0.72, 0.07], strict=True)
        )
        * 3
        if rgb
        else mat(0, 1)
    )
    gray = (h @ (v @ light).T).T / fill**2
    return np.rint(gray + rng.normal(0, 1.5, gray.shape)).clip(0, 255).astype(
        "uint8"
    ), truth * pitch + origin
