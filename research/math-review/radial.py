"""Dimensionless radial design sweep for a single 16-sector marker."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from scipy.special import ive

from boards import BITS, H1, WORDS, R
from isolated import LUT
from tables import OUT, save

BASE = np.array([2.624, 3.776, 4.224]) / R
TRAIN = [(20, 0.8), (20, 1.6), (24, 2.1), (32, 1.2), (32, 2.4), (40, 1.6)]
HPOWER = np.mean(abs(H1) ** 2)
P = BITS.mean()


def lattice(n):
    if n == 384:
        with np.load(OUT / "radial96.npz") as f:
            x, m = f["x"], f["m"]
        starts = x[list(shortlist(96, x, m).values())[1:]]
        offsets = np.indices((11, 11, 11)).reshape(3, -1).T - 5
        points = (
            np.unique(
                (np.rint(starts[:, None, :] * n) + offsets).reshape(-1, 3), axis=0
            )
            / n
        )
        assert np.all(np.diff(points, axis=1) > 0) and points.max() < 1
        return points
    return np.array(list(combinations(range(1, n), 3)), float) / n


def read(s):
    lo, hi = s.min(-1), s.max(-1)
    ok = hi - lo >= 0.0765
    t = (hi + lo) / 2
    for _ in range(7):
        b = s > t[..., None]
        count = b.sum(-1)
        high = (s * b).sum(-1)
        t = 0.5 * (high / count.clip(1) + (s.sum(-1) - high) / (16 - count).clip(1))
    dec = LUT[(s > t[..., None]) @ (1 << np.arange(16))]
    good = ok & (dec == np.arange(len(WORDS)))
    bad = ok & (dec >= 0) & ~good
    return good.mean(-1), bad.mean(-1)


def optical(bands, d, sigma, nm=80, nr=32):
    # Gaussian optical PSF plus variance of the pixel box. Center of each bit.
    r1, r2 = bands.T * d / 2
    mid = (r1 + r2) / 2
    x, w = np.polynomial.legendre.leggauss(nr)
    rho = mid[:, None] + (r2 - r1)[:, None] * x / 2
    z = rho * mid[:, None] / sigma**2
    kernel = (
        rho
        / sigma**2
        * np.exp(-0.5 * ((rho - mid[:, None]) / sigma) ** 2)
        * w
        * (r2 - r1)[:, None]
        / 2
    )
    n = np.arange(nm + 1)
    coeff = (ive(n[None, None, :], z[:, :, None]) * kernel[:, :, None]).sum(1)
    coeff[:, 1:] *= 2
    phi = np.arange(16) * np.pi / 8
    response = (coeff * np.sinc(n / 16)) @ np.cos(n[:, None] * phi) / 16
    return response[:, (np.arange(16)[:, None] - np.arange(16)) % 16]


def decode(bands, d, s, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 0.015, BITS.shape)
    out = []
    for i in range(0, len(bands), 48):
        h = optical(bands[i : i + 48], d, s)
        out.append(np.stack(read(BITS @ h + noise), axis=1))
    return np.vstack(out)


def terms(x, d, s):
    # Positive L is the response to a positive radius increment of a disk,
    # first angular mode. Its negative is the radial slope of that disk.
    a, b, c = x.T * d / 2
    r = d / 2

    def L(t, u):
        return u / s**2 * np.exp(-0.5 * ((t - u) / s) ** 2) * ive(1, t * u / s**2)

    def edge(t):
        # Integral of the first harmonic over the band (Gauss-Legendre).
        nodes, weights = np.polynomial.legendre.leggauss(24)
        response = (
            sum(
                w * L(t, (b + c) / 2 + z * (c - b) / 2)
                for z, w in zip(nodes, weights, strict=True)
            )
            * (c - b)
            / 2
        )
        slope = L(t, a) - L(t, r) + P * (L(t, c) - L(t, b))
        return slope, response

    gi, hi = edge(a)
    go, ho = edge(r)
    return a, r, gi, hi, go, ho


def center(x, d, s, ratio=None):
    a, r, gi, hi, go, ho = terms(x, d, s)
    # Equal angular density per unit arc length, local 1-px rim approximation.
    w = a / r if ratio is None else ratio
    info = w * gi**2 + go**2
    gain = 2 * np.sinc(1 / 16) * (w * gi * hi + go * ho) / info
    bias = gain**2 * HPOWER
    noise = 2 * 0.015**2 * (w**2 * gi**2 / a + go**2 / r) / (np.pi * info**2)
    return bias, noise, (gi > 0) & (go < 0)


def evaluate(args):
    n, d, blur, seed = args
    x = np.vstack([BASE, lattice(n)])
    bands, idx = np.unique(x[:, 1:], axis=0, return_inverse=True)
    s = np.sqrt(blur**2 + 1 / 12)
    good, bad = decode(bands, d, s, seed)[idx.ravel()].T
    bias, noise, valid = center(x, d, s)
    return np.stack((good, bad, bias, noise, valid), axis=1)


def sweep(n):
    x = np.vstack([BASE, lattice(n)])
    with ProcessPoolExecutor(max_workers=4) as pool:
        a = np.array(
            list(
                pool.map(
                    evaluate, [(n, d, s, 49123 + i) for i, (d, s) in enumerate(TRAIN)]
                )
            )
        )
    good, bad, bias, noise, valid = a.mean(0).T
    return (
        x,
        np.c_[good, bad, np.sqrt(bias), np.sqrt(noise), np.sqrt(bias + noise), valid],
        a,
    )


def shortlist(n, x, m):
    good, bad, _, _, rms, valid = m.T
    eq = np.isclose(x[:, 1] - x[:, 0], 1 - x[:, 2], rtol=0, atol=1e-10)
    legal = (valid == 1) & (bad <= m[0, 1]) & (np.arange(len(x)) > 0)
    cases = {"base": 0}
    for label, mask in [("free", legal), ("sym", legal & eq)]:
        for tag, k in [("precision", 1), ("balanced", 1.20), ("read", 1.60)]:
            use = mask & (rms <= k * rms[0])
            if use.any():
                cases[label + "_" + tag] = int(
                    np.lexsort((rms, -np.where(use, good, -1)))[0]
                )
        use = mask & (good >= good[0])
        if use.any():
            cases[label + "_min"] = int(np.argmin(np.where(use, rms, np.inf)))
    return cases


def row(name, x, m):
    a, b, c = x * R
    return {
        "name": name,
        "r0": a,
        "r1": b,
        "r2": c,
        "inner": b - a,
        "band": c - b,
        "outer": R - c,
        "good": m[0],
        "bad": m[1],
        "bias": m[2],
        "noise": m[3],
        "rms": m[4],
        "valid": m[5],
    }


def main():
    picks = []
    grids = []
    for n in (48, 96, 384):
        x, m, a = sweep(n)
        eq = np.isclose(x[:, 1] - x[:, 0], 1 - x[:, 2])
        cases = shortlist(n, x, m)
        grids.append(
            {
                "n": n,
                "total": len(x) - 1,
                "sym": eq[1:].sum(),
                "valid": sum(m[1:, 5] == 1),
                "wrong_gate": sum((m[1:, 5] == 1) & (m[1:, 1] <= m[0, 1])),
            }
        )
        np.savez_compressed(OUT / f"radial{n}.npz", x=x, m=m, train=a)
        for tag, j in cases.items():
            picks.append(row(f"{n}_{tag}", x[j], m[j]))
            print(picks[-1], flush=True)
    save("radial_grid.csv", grids)
    save("radial_picks.csv", picks)


if __name__ == "__main__":
    main()
