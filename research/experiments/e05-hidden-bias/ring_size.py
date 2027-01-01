"""When does the distortion pull become visible? Larger discs, natural size of the bias, strong lens."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hidden_bias as hb
import numpy as np
from pose_range import poses

SIZES, DEPTHS, REPS = (1, 2, 3), ((0.75, 1.25), (0.5, 2.0)), 6


def one(job):
    size, depth, rep = job
    rng = np.random.default_rng([7, rep])
    cam = np.array([hb.F, hb.F, hb.W / 2 + 7, hb.H / 2 - 5, *hb.LENSES["strong"], 4e-4, -3e-4])
    pin = cam * [1, 1, 1, 1, 0, 0, 0, 0]
    gx, gy = np.meshgrid(np.arange(25) - 12.0, np.arange(19) - 9.0)
    grid = np.stack((gx.ravel() * 12, gy.ravel() * 12, 0 * gx.ravel()), -1)
    views = poses(rng, 45, depth)
    pts, obs, err = [], [], []
    for R, t in views:
        p = hb.project(cam, R, t, grid)
        X = grid[((p > 25) & (p < [hb.W - 25, hb.H - 25])).all(1)]
        p = hb.project(cam, R, t, X)
        perspective = hb.centroid(pin, R, t, X, size * hb.RHO) - hb.project(pin, R, t, X)
        b = hb.centroid(cam, R, t, X, size * hb.RHO) - p - perspective
        pts.append(X), obs.append(p + b), err.append(b.ravel())
    est, reproj = hb.calibrate(cam, views, pts, obs)
    bias = np.sqrt(2 * np.mean(np.concatenate(err) ** 2))
    return dict(size=size, depth=f"{depth[0]}-{depth[1]}", rep=rep, bias_rms=bias, reproj_rms=reproj,
                hidden=1 - (reproj / bias) ** 2, ray_rms=hb.ray_error(est, cam)[0])


if __name__ == "__main__":
    jobs = [(s, d, r) for s in SIZES for d in DEPTHS for r in range(REPS)]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(one, jobs))
    with (Path(__file__).parent / "ring_size.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for s in SIZES:
        for d in DEPTHS:
            g = [r for r in rows if (r["size"], r["depth"]) == (s, f"{d[0]}-{d[1]}")]
            m = [np.median([r[k] for r in g]) for k in ("bias_rms", "reproj_rms", "hidden", "ray_rms")]
            print(f"| {20 * s} px | {d[0]}-{d[1]} | {m[0]:.2f} | {m[1]:.3f} | {100 * m[2]:.1f} % | {m[3]:.2f} |")
