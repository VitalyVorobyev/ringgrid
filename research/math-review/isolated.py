"""Common local probe, independent of production fitting. One basis image per bit."""

import csv
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from boards import ANGLES, BITS, H1, HOLE, OUT, PROFILES, WORDS, R

STEP = np.pi / 8
# Signed changes to ink on an otherwise identical plain ring.
# Adjacent light sectors merge in arc. Dots remain separated.
SHAPES = {
    "plain": (0, 0, 0),
    "arc": (4, 0.448, -1),
    "wide": (4, 1.15, -1),
    "dot_narrow": (4, 0.224, -1),
    "dot_equal": (4, np.sqrt(4 * 0.448 / 8), -1),
    "inside": (1.7, 0.448, 1),
    "outside": (6.25, 0.448, 1),
}
SEEDS = [(0.0, 0.0, 0.0), (0.17, -0.37, 0.13), (-0.32, 0.11, 0.44), (0.42, 0.31, 0.72)]


def lookup(words):
    table = np.full(65536, -1, dtype=int)
    for k in range(16):
        ix = ((words << k) | (words >> (16 - k))) & 65535
        assert np.all(table[ix] == -1) and len(np.unique(ix)) == len(ix)
        table[ix] = np.arange(len(words))
    return table


LUT = lookup(WORDS)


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


def classify(s):
    # One sample per sector, true radius, pose and phase. No error correction.
    lo, hi = s.min(1), s.max(1)
    ok = hi - lo >= 0.03 * 255 / 100
    threshold = (lo + hi) / 2
    for _ in range(10):
        b = s > threshold[:, None]
        threshold = 0.5 * (
            (s * b).sum(1) / b.sum(1).clip(1) + (s * ~b).sum(1) / (~b).sum(1).clip(1)
        )
    dec = LUT[(s > threshold[:, None]) @ (1 << np.arange(16))]
    correct = ok & (dec == np.arange(len(WORDS)))
    wrong = ok & (dec >= 0) & ~correct
    return correct, wrong


def measure(plain, atoms, d, phase, kind):
    r, _, sign = SHAPES[kind]
    x, y, roll = phase
    center = complex(x, y)
    u = np.exp(1j * np.arange(48) * np.pi / 48)
    scale = d / (2 * R)
    # LS one-step displacement from true centre, with frozen plain-ring slopes.
    # Measure change from adding code on the same pixel grid.
    delta = []
    slopes = []
    for rad in [HOLE, R]:
        p = center + u * rad * scale
        m = center - u * rad * scale
        slope = (
            0.5
            * (
                sample(plain, p + 0.5 * u)
                - sample(plain, p - 0.5 * u)
                + sample(plain, m - 0.5 * u)
                - sample(plain, m + 0.5 * u)
            )[0]
        )
        slopes.append(slope)
        change = sign * (sample(atoms, m) - sample(atoms, p))
        delta.append(0.5 * (BITS @ change))
    g = np.array(slopes)
    normals = np.c_[u.real, u.imag]
    design = (g[:, :, None] * normals).reshape(-1, 2)
    delta_xy = np.concatenate(delta, axis=1) @ design @ np.linalg.inv(design.T @ design)
    shift = delta_xy[:, 0] + 1j * delta_xy[:, 1]
    assert np.isfinite(shift).all()
    if not sign:
        return shift, None, None
    xy = center + r * scale * np.exp(1j * (ANGLES + roll))
    values = sign * sample(plain, xy) + BITS @ sample(atoms, xy)
    return shift, *classify(values)


def evaluate(d, sigma, q=1, phases=SEEDS, kinds=None):
    results = {k: [] for k in (kinds or SHAPES)}
    for phase in phases:
        plain = basis(d, sigma, phase, "plain", q).sum(0, keepdims=True)
        for k, bucket in results.items():
            atoms = (
                np.zeros((16, *plain.shape[1:]))
                if k == "plain"
                else basis(d, sigma, phase, k, q)
            )
            shift, good, bad = measure(plain, atoms, d, phase, k)
            bucket.append((shift * np.exp(-1j * phase[2]), good, bad))
    for k, records in results.items():
        shift = np.stack([r[0] for r in records])
        denom = np.mean(abs(H1) ** 2)
        gain = (shift * H1.conj()).real.mean() / denom
        power = np.mean(abs(shift) ** 2)
        yield {
            "d": d,
            "sigma": sigma,
            "kind": k,
            "rms": np.sqrt(power),
            "p95": np.percentile(abs(shift), 95),
            "gain": gain,
            "r2": gain**2 * denom / power if power else "",
            "correct": sum(int(g.sum()) for _, g, _ in records) if k != "plain" else "",
            "wrong": sum(int(b.sum()) for _, _, b in records) if k != "plain" else "",
            "total": len(WORDS) * len(phases),
        }


def flips():
    for name in ["42", "203", "base", "extended"]:
        code = np.array(
            [
                int(h, 16)
                for h in PROFILES["extended" if name == "extended" else "base"][
                    "codewords"
                ]
            ]
        )
        if name.isnumeric():
            code = code[: int(name)]
        lut = lookup(code)
        for k in (1, 2):
            from itertools import combinations

            masks = np.array(
                [sum(1 << j for j in c) for c in combinations(range(16), k)]
            )
            decoded = lut[code[:, None] ^ masks]
            bad = (decoded >= 0) & (decoded != np.arange(len(code))[:, None])
            yield {
                "profile": name,
                "flips": k,
                "words": len(code),
                "covered": (lut >= 0).sum(),
                "wrong": bad.sum(),
                "total": bad.size,
            }


def write(name, rows):
    rows = list(rows)
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    write("flips.csv", flips())
    write(
        "isolated.csv",
        (
            row
            for d in [20, 32]
            for sigma in [0.8, 1.6, 2.4]
            for row in evaluate(d, sigma)
        ),
    )
