"""Follow-up. New poses, two estimators and a supersampling check."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from radial import TRAIN, center
from radial_check import NW, TEST, designs, refine, render, seeds
from radial_shift import geometry
from tables import save

NEW = [
    (19, 0, 1.5, 0, 1.5),
    (25, 0, 1.9, 0, 1.5),
    (24, 38, 1.5, 0, 1.5),
    (24, 0, 1.7, 36, 1.5),
    (30, 28, 2.1, 0, 3.0),
]
START = len(TEST)


def weight(x):
    ratios = np.arange(20, 201) * 0.01
    loss = np.zeros(len(ratios))
    for d, s in TRAIN:
        bias, noise, _ = center(x[None], d, np.sqrt(s * s + 1 / 12), ratios)
        loss += bias + noise
    return ratios[loss.argmin()]


def check(args):
    name, x, j, rep, ss = args
    im, t = render(x, START + j, rep, ss, NEW[j])
    d, tilt, *_ = NEW[j]
    z, ok, extra = seeds(im, d)
    rows = []
    for key, w in [("length", x[0]), ("equal", 1.0), ("model", weight(x))]:
        p, dec = refine(im, z, x, d, tilt, ratio=w)
        e = np.linalg.norm((p - t)[ok], axis=1)
        good = ok & (dec == np.arange(NW))
        rows.append(
            {
                "name": name,
                "scene": j,
                "rep": rep,
                "ss": ss,
                "weight": key,
                "ratio": w,
                "total": NW,
                "proposal": ok.sum(),
                "extra": extra,
                "right": good.sum(),
                "wrong": (ok & ~good & (dec >= 0)).sum(),
                "sse": e @ e,
                "tail": (e > 0.1).sum(),
            }
        )
    return rows


if __name__ == "__main__":
    v = designs()
    cases = {
        "base": v["base"],
        "free_precision": v["free_precision"],
        "middle": geometry(2.91, 0.56, -0.112),
        "mirror": geometry(2.91, 0.56, 0.112),
        "symmetric": geometry(2.91, 0.56, 0),
    }
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = [
            (k, x, j, rep, ss)
            for k, x in cases.items()
            for j in range(len(NEW))
            for rep in range(4)
            for ss in ([9, 15] if rep == 0 else [9])
        ]
        save("radial_final.csv", [r for group in pool.map(check, tasks) for r in group])
