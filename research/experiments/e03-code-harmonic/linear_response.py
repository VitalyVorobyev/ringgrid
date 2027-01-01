"""Shift of one linear least-squares step on an isolated marker, over all 893 words.

No noise, no quantization, true centre known. Writes results/linear_response.csv.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import BITS, H1, HOLE, R, output, save
from optics import SEEDS, SHAPES, basis, sample


def shift(d, sigma, phase, q=1):
    """Displacement (px, complex) from the true centre, slopes of the plain ring frozen."""
    sign = SHAPES["arc"][2]
    plain = basis(d, sigma, phase, "plain", q).sum(0, keepdims=True)
    atoms = basis(d, sigma, phase, "arc", q)
    x, y, roll = phase
    center = complex(x, y)
    u = np.exp(1j * np.arange(48) * np.pi / 48)
    scale = d / (2 * R)
    delta = []
    slopes = []
    for rad in [HOLE, R]:
        p = center + u * rad * scale
        m = center - u * rad * scale
        slopes.append(
            0.5
            * (
                sample(plain, p + 0.5 * u)
                - sample(plain, p - 0.5 * u)
                + sample(plain, m - 0.5 * u)
                - sample(plain, m + 0.5 * u)
            )[0]
        )
        delta.append(0.5 * (BITS @ (sign * (sample(atoms, m) - sample(atoms, p)))))
    normals = np.c_[u.real, u.imag]
    design = (np.array(slopes)[:, :, None] * normals).reshape(-1, 2)
    xy = np.concatenate(delta, axis=1) @ design @ np.linalg.inv(design.T @ design)
    return (xy[:, 0] + 1j * xy[:, 1]) * np.exp(-1j * roll)


def evaluate(d, sigma, q=1, phases=SEEDS):
    s = np.stack([shift(d, sigma, phase, q) for phase in phases])
    denom = np.mean(abs(H1) ** 2)
    gain = (s * H1.conj()).real.mean() / denom
    power = np.mean(abs(s) ** 2)
    return {
        "d": d,
        "sigma": sigma,
        "rms": np.sqrt(power),
        "p95": np.percentile(abs(s), 95),
        "gain": gain,
        "explained": gain**2 * denom / power,
    }


if __name__ == "__main__":
    save(
        output(__file__) / "linear_response.csv",
        [evaluate(d, sigma) for d in (20, 32) for sigma in (0.8, 1.6, 2.4)],
    )
