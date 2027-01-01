"""Reoptimize the entire 96 grid allowing a static inner/outer weight per geometry."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from radial import HPOWER, TRAIN, row, shortlist, terms
from radial_final import NEW, check
from radial_report import front
from radial_shift import geometry
from tables import OUT, save


def compute(x):
    coeff = []
    for d, b in TRAIN:
        a, r, i, h, o, k = terms(x, d, np.sqrt(b * b + 1 / 12))
        coeff.append(np.stack([i * i, o * o, i * h, o * k, i * i / a, o * o / r]))
    u, v, l, m, f, g = np.stack(coeff, axis=1)
    best = np.full(len(x), np.inf)
    ratio = np.zeros(len(x))
    for w in np.arange(20, 201) * 0.01:
        val = (
            (
                4 * np.sinc(1 / 16) ** 2 * HPOWER * (w * l + m) ** 2
                + 2 * 0.015**2 / np.pi * (w * w * f + g)
            )
            / (w * u + v) ** 2
        ).mean(0)
        ratio[val < best] = w
        best = np.minimum(best, val)
    info = ratio * u + v
    bias = (4 * np.sinc(1 / 16) ** 2 * HPOWER * ((ratio * l + m) / info) ** 2).mean(0)
    return np.sqrt(np.c_[bias, np.maximum(0, best - bias), best]), ratio


def main():
    with np.load(OUT / "radial96.npz") as f:
        x, m = f["x"], f["m"]
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = list(pool.map(compute, np.array_split(x, 12)))
        m[:, 2:5] = np.vstack([v for v, _ in out])
        w = np.concatenate([q for _, q in out])
        save("radial_joint_front.csv", list(front(x, m)))
        cases = shortlist(96, x, m)
        picks = [{**row(k, x[j], m[j]), "weight": w[j]} for k, j in cases.items()]
        save("radial_joint.csv", picks)
        for r in picks:
            print(r["name"], r["inner"], r["band"], r["outer"], r["weight"], flush=True)
        test = {k: x[j] for k, j in cases.items()}
        for name, offset in [("middle", -0.112), ("symmetric", 0.0), ("mirror", 0.112)]:
            test[name] = geometry(2.91, 0.56, offset)
        tasks = [
            (k, design, scene, rep, 9)
            for k, design in test.items()
            for scene in range(len(NEW))
            for rep in [20, 21, 22, 23]
        ]
        data = [
            r
            for group in pool.map(check, tasks)
            for r in group
            if r["weight"] == "model"
        ]
        save("radial_joint_frames.csv", data)


if __name__ == "__main__":
    main()
