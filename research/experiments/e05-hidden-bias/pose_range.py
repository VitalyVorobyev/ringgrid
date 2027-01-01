"""Does the bias stay hidden for other tilts and depth ranges? Strong lens, every field scaled to 0.05 px RMS."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import hidden_bias as hb
import numpy as np

SETS = {  # largest tilt in degrees, distance relative to the mean
    "tilt 0-45, depth 0.75-1.25": (45, (0.75, 1.25)),
    "tilt 0-15, depth 0.75-1.25": (15, (0.75, 1.25)),
    "tilt 0-60, depth 0.75-1.25": (60, (0.75, 1.25)),
    "tilt 0-45, one depth": (45, (1, 1)),
    "tilt 0-45, depth 0.5-2": (45, (0.5, 2.0)),
}
FIELDS = ("perspective", "distortion", "defocus", "white")


def poses(rng, tilt_max, depth, views=hb.VIEWS):
    out = []
    for _ in range(views):
        tilt, az = np.deg2rad(rng.uniform(0, tilt_max)), rng.uniform(0, 2 * np.pi)
        R = hb.rot(tilt * np.array([np.cos(az), np.sin(az), 0])) @ hb.rot(np.array([0, 0, rng.uniform(-np.pi, np.pi)]))
        z = rng.uniform(*depth) * hb.F * hb.RHO / 20
        out.append((R, np.array([*(rng.uniform(-0.12, 0.12, 2) * z), z])))
    return out


def one(job):
    name, rep = job
    rng = np.random.default_rng([7, rep])
    cam = np.array([hb.F, hb.F, hb.W / 2 + 7, hb.H / 2 - 5, *hb.LENSES["strong"], 4e-4, -3e-4])
    gx, gy = np.meshgrid(np.arange(25) - 12.0, np.arange(19) - 9.0)
    X = np.stack((gx.ravel() * 12, gy.ravel() * 12, 0 * gx.ravel()), -1)
    views = poses(rng, *SETS[name])
    bias = hb.fields(cam, views, X, rng)
    uv = [hb.project(cam, R, t, X) for R, t in views]
    keep = [((p > 25) & (p < [hb.W - 25, hb.H - 25])).all(1) for p in uv]
    rows = []
    for field in FIELDS:
        b = [v[k] for v, k in zip(bias[field], keep)]
        s = 0.05 / np.sqrt(2 * np.mean(np.concatenate([v.ravel() for v in b]) ** 2))
        est, reproj = hb.calibrate(cam, views, [X[k] for k in keep], [p[k] + s * v for p, k, v in zip(uv, keep, b)])
        rows.append(dict(poses=name, rep=rep, field=field, hidden=1 - (reproj / 0.05) ** 2, ray_rms=hb.ray_error(est, cam)[0]))
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [r for rs in pool.map(one, [(s, i) for s in SETS for i in range(10)]) for r in rs]
    with (Path(__file__).parent / "pose_range.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for s in SETS:
        print(f"| {s} |", " | ".join(
            f"{100 * np.median([r['hidden'] for r in rows if (r['poses'], r['field']) == (s, f)]):.1f} % / "
            f"{np.median([r['ray_rms'] for r in rows if (r['poses'], r['field']) == (s, f)]):.3f}" for f in FIELDS), "|")
