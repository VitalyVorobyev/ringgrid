"""What do steeper views, more views and markers near the image edge buy a calibration? Exact points plus noise, no images."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "e05-hidden-bias"))
import hidden_bias as hb  # noqa: E402
from pose_range import poses  # noqa: E402

REPS, NOISE, DEPTH = 60, 0.01, (0.75, 1.25)
BASE = dict(tilt=45, views=12, margin=20, fragments=0, lost=0)
ARMS = [("base", {})]
ARMS += [(f"tilt up to {t}", dict(tilt=t)) for t in (15, 30, 55, 65)]
ARMS += [(f"{n} views", dict(views=n)) for n in (6, 9, 18, 24)]
ARMS += [(f"no markers within {m} px of the edge", dict(margin=m)) for m in (50, 100, 200)]
ARMS += [(f"{n} of 12 views are fragments", dict(fragments=n)) for n in (4, 8)]
ARMS += [("the same 4 views lost", dict(lost=4)), ("the same 8 views lost", dict(lost=8))]


def one(job):
    name, rep = job
    a = BASE | dict(ARMS)[name]
    cam = np.array([hb.F, hb.F, hb.W / 2 + 7, hb.H / 2 - 5, *hb.LENSES["strong"], 4e-4, -3e-4])
    rng = np.random.default_rng([11, rep])  # the same poses, scaled in tilt, in every arm
    gx, gy = np.meshgrid(np.arange(41) - 20.0, np.arange(31) - 15.0)
    board = np.stack((gx.ravel() * 12, gy.ravel() * 12, 0 * gx.ravel()), -1)
    views = poses(rng, a["tilt"], DEPTH, 24)[: a["views"]]
    pts, obs = [], []
    for i, (R, t) in enumerate(views):
        if i < a["lost"]:
            continue
        # Beyond about 75 degrees off axis the polynomial lens folds points back into the image.
        ideal = hb.project(cam * [1, 1, 1, 1, 0, 0, 0, 0], R, t, board)
        p = hb.project(cam, R, t, board)
        m = a["margin"]
        keep = ((p > m) & (p < [hb.W - m, hb.H - m])).all(1) & (np.abs(ideal - cam[2:4]) < [1.5 * hb.W / 2, 1.5 * hb.H / 2]).all(1)
        if i < a["fragments"]:  # a window of a quarter of the width and height
            c = np.random.default_rng([12, rep, i]).uniform([0, 0], [0.75 * hb.W, 0.75 * hb.H])
            keep &= ((p > c) & (p < c + [hb.W / 4, hb.H / 4])).all(1)
        if keep.sum() < 8:
            continue
        pts.append(board[keep])
        obs.append((p + np.random.default_rng([13, rep, i]).normal(0, NOISE / np.sqrt(2), p.shape))[keep])
        views[i] = (R, t, True)
    used = [v[:2] for v in views if len(v) == 3]
    est, _ = hb.calibrate(cam, used, pts, obs)
    ray, p95 = hb.ray_error(est, cam)
    return dict(arm=name, rep=rep, used_views=len(used), points=sum(map(len, pts)), ray_rms=ray, ray_p95=p95)


if __name__ == "__main__":
    jobs = [(n, r) for n, _ in ARMS for r in range(REPS)]
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(one, jobs, chunksize=4))
    with (HERE / "coverage.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    base = np.array([r["ray_rms"] for r in rows if r["arm"] == "base"])
    rng = np.random.default_rng(0)
    pick = rng.integers(0, REPS, (4000, REPS))
    for n, _ in ARMS:
        g = [r for r in rows if r["arm"] == n]
        v = np.array([r["ray_rms"] for r in g])
        ratio = np.exp(np.log(v / base)[pick].mean(1))
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        print(f"| {n} | {np.median([r['points'] for r in g]):.0f} | {np.median(v):.4f} | {np.median([r['ray_p95'] for r in g]):.4f} | "
              f"{np.exp(np.log(v / base).mean()):.2f} [{lo:.2f}, {hi:.2f}] |")
