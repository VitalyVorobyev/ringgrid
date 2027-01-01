"""The default hexagonal board, 203 coded cells, rendered directly in the pinhole image."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import BITS, HOLE, R

HEX = np.array(
    [
        [(col - (13 - j % 2) / 2) * 8 * np.sqrt(3), 12 * (j - 7)]
        for j in range(15)
        for col in range(14 - j % 2)
    ]
)


def render(tilt, blur, rep, ids, ss=6, shape="arc"):
    d = 20
    f = 650
    side = 480
    rng = np.random.default_rng(43300 + rep)
    ox, oy = (side - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    a, b = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    roll = np.deg2rad([1, 6, -9, 12][rep % 4])
    s, c = np.sin(roll), np.cos(roll)
    scale = d / (2 * R)
    x, y = HEX.T * scale
    den = 1 + b * x / f
    centers = np.c_[ox + (c * a * x - s * y) / den, oy + (s * a * x + c * y) / den]
    ink = np.zeros((side * ss, side * ss), np.float32)
    axis = (np.arange(side * ss) + 0.5) / ss - 0.5
    for (mx, my), (cx, cy), idx in zip(HEX, centers, ids):
        assert min(cx, cy, side - 1 - cx, side - 1 - cy) > 1.1 * d
        cols = slice(int(cx - d) * ss, int(cx + d + 1) * ss)
        rows = slice(int(cy - d) * ss, int(cy + d + 1) * ss)
        dx = axis[None, cols] - ox
        dy = axis[rows, None] - oy
        u = c * dx + s * dy
        v = c * dy - s * dx
        z = (a - u * b / f) * scale
        assert z.min() > 0
        xx, yy = u / z - mx, v * a / z - my
        rr = xx * xx + yy * yy
        patch = (rr >= HOLE**2) & (rr <= R**2)
        band = (rr >= 3.776**2) & (rr <= 4.224**2)
        if shape == "equal":
            band = (rr > 3.5**2) & (rr < 4.5**2)
        bit = (
            np.floor((np.arctan2(yy[band], xx[band]) / np.pi + 1) * 8).astype(int) % 16
        )
        light = BITS[idx, bit] == 1
        if shape == "equal":
            phi = (bit + 0.5) * np.pi / 8 - np.pi
            light &= (xx[band] - 4 * np.cos(phi)) ** 2 + (
                yy[band] - 4 * np.sin(phi)
            ) ** 2 <= 0.224
        patch[band] = ~light
        assert not patch[[0, -1]].any() and not patch[:, [0, -1]].any()
        ink[rows, cols] += patch
    assert ink.max() == 1
    intensity = 180 - 100 * gaussian_filter(ink, blur * ss).reshape(
        side, ss, side, ss
    ).mean((1, 3))
    return np.rint(intensity + rng.normal(0, 1.5, intensity.shape)).clip(0, 255).astype(
        "uint8"
    ), centers
