"""Synthetic 7 x 6 board seen by a pinhole camera: the renderer every experiment shares."""

import csv
import json
from pathlib import Path

import numpy as np
import ringgrid as rg  # noqa: F401  (re-exported to the experiments)
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[3]
PROFILES = json.loads((ROOT / "tools/codebook.json").read_text())["profiles"]
WORDS = np.array([int(w, 16) for w in PROFILES["base"]["codewords"]])
BITS = (WORDS[:, None] >> np.arange(16)) & 1
ANGLES = (np.arange(16) + 0.5) * np.pi / 8 - np.pi
# First harmonic of each word.
H1 = BITS @ np.exp(1j * ANGLES) / 16
# Outer and inner ring radius and lattice pitch, mm.
R = 5.376
HOLE = 2.624
PITCH = 14.0
ROWS, COLS = 6, 7
N = ROWS * COLS
Y, X = np.indices((ROWS, COLS))
XY = (np.c_[X.ravel(), Y.ravel()] - [(COLS - 1) / 2, (ROWS - 1) / 2]) * PITCH


def pattern(xx, yy, ids, kind):
    """Ink at board points (mm). `arc`: the shipped code; `equal`: round windows of equal area."""
    i = np.rint(xx / PITCH).astype(int).clip(0, COLS - 1)
    j = np.rint(yy / PITCH).astype(int).clip(0, ROWS - 1)
    dx, dy = xx - i * PITCH, yy - j * PITCH
    rr = dx**2 + dy**2
    ink = (rr <= R**2) & (rr >= HOLE**2)
    if kind == "equal":
        sector = np.floor((np.arctan2(dy, dx) / np.pi + 1) * 8).astype(int) % 16
        window = (dx - 4 * np.cos(ANGLES[sector])) ** 2 + (
            dy - 4 * np.sin(ANGLES[sector])
        ) ** 2 <= 0.224
        ink &= ~(window & (BITS[ids[j * COLS + i], sector] == 1))
    else:
        mask = (rr >= 3.776**2) & (rr <= 4.224**2)
        theta = np.arctan2(dy[mask], dx[mask])
        sector = np.floor((theta / np.pi + 1) * 8).astype(int) % 16
        light = BITS[ids[j[mask] * COLS + i[mask]], sector].astype(bool)
        ink[mask] = ~light
    return ink


def image(d, tilt, rep, ss, ids, kind, sigma, seed=None):
    """Gray image and true centres (px). See README.md for the units and the model."""
    rng = np.random.default_rng(9100 + rep if seed is None else seed)
    roll = np.deg2rad([0, 7, -12, 16, 3, -6][rep])
    t = np.deg2rad(tilt)
    a, b = np.cos(roll), np.sin(roll)
    scale = d / (2 * R)
    f = 600.0
    side = int(np.ceil(14 * d))
    origin = (side - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    x, y = XY.T * scale
    z = 1 + np.sin(t) * x / f
    u, v = x * np.cos(t) / z, y / z
    centers = origin + np.c_[a * u - b * v, b * u + a * v]
    assert np.min(np.minimum(centers, side - 1 - centers)) > d * 0.6
    ax = (np.arange(side * ss, dtype=np.float32) + 0.5) / ss - 0.5
    rx, ry = ax[None, :] - origin[0], ax[:, None] - origin[1]
    u = a * rx + b * ry
    den = np.cos(t) - u * np.sin(t) / f
    assert den.min() > 0
    xx = u / (den * scale) + PITCH * (COLS - 1) / 2
    yy = (-b * rx + a * ry) * np.cos(t) / (den * scale) + PITCH * (ROWS - 1) / 2
    ink = pattern(xx, yy, ids, kind)
    blur = gaussian_filter(ink.astype(np.float32), sigma * ss, mode="constant")
    gray = (
        180
        - 100 * blur.reshape(side, ss, side, ss).mean((1, 3))
        + rng.normal(0, 1.5, (side, side))
    )
    return np.rint(gray).clip(0, 255).astype(np.uint8), centers


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if len(x) else ""


def output(script, smoke=False):
    """Recorded results live next to the script; smoke runs must not overwrite them."""
    here = Path(script).resolve().parent
    path = ROOT / "tools/out" / here.name if smoke else here / "results"
    path.mkdir(exist_ok=True, parents=True)
    return path


def save(path, rows):
    rows = list(rows)
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
