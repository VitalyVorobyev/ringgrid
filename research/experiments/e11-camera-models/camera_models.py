#!/usr/bin/env python3
"""Does a calibration hide the bias of its points under other camera models? No images, exact correspondences.

Camera, lenses, poses, bias fields and solver are those of e05. Run from the repository root:
.venv/bin/python research/experiments/e11-camera-models/camera_models.py run
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e05-hidden-bias"))
import hidden_bias as hb  # noqa: E402

PARAMS = "fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6 tx ty".split()
BASE = PARAMS[:8]
BIASES = ("perspective", "distortion", "defocus")
SIZE = 0.05  # px RMS per point, every field
# Ranking: reprojection RMS of photometric centres and of the joint fit, and the pull of the former: the part of its
# centre RMS beyond the noise (e06, sharp images, arms f and d).
NOISE_BIASED, NOISE_UNBIASED = 0.0041, 0.0058
PULL = {"mild": np.sqrt(0.0057**2 - 0.0039**2), "strong": np.sqrt(0.0162**2 - 0.0041**2)}


def free(names, tied=False):
    """A unit column per free parameter; with `tied`, one column moves fx and fy together."""
    B = np.eye(len(PARAMS))[:, [PARAMS.index(n) for n in names]]
    if tied:
        B[1, 0] = 1
        B = np.delete(B, 1, 1)
    return B


def cases():
    """Name -> (true tilt in degrees about x and y, free directions, parameters set to zero in the fit)."""
    out = {"A baseline": ((0, 0), free(BASE), [])}
    for deg in (2, 5, 10):
        for axes, tilt in (("one axis", (deg, 0)), ("two axes", (deg, deg))):
            out[f"B {deg} deg, {axes}, tilt free"] = (tilt, free([*BASE, "tx", "ty"]), [])
            out[f"B {deg} deg, {axes}, tilt known"] = (tilt, free(BASE), [])
    out["C k3 added"] = ((0, 0), free([*BASE, "k3"]), [])
    # k3 stays out: with a polynomial lens k1 to k6 together are exactly degenerate (see the test).
    out["C k4 to k6 added"] = ((0, 0), free([*BASE, "k4", "k5", "k6"]), [])
    out["D principal point known"] = ((0, 0), free([p for p in BASE if p not in ("cx", "cy")]), [])
    out["D one focal length"] = ((0, 0), free(BASE, tied=True), [])
    out["D k2 left out"] = ((0, 0), free([p for p in BASE if p != "k2"]), ["k2"])
    return out


CASES = cases()


def true_camera(lens, tilt):
    return np.array([hb.F, hb.F, hb.W / 2 + 7, hb.H / 2 - 5, *hb.LENSES[lens], 4e-4, -3e-4, 0, 0, 0, 0, *np.deg2rad(tilt)])


def board():
    gx, gy = np.meshgrid(np.arange(hb.COLS) - (hb.COLS - 1) / 2, np.arange(hb.ROWS) - (hb.ROWS - 1) / 2)
    return np.stack((gx.ravel() * hb.PITCH * 1.5, gy.ravel() * hb.PITCH * 1.5, 0 * gx.ravel()), -1)


def rms(v):
    """RMS length of 2D vectors given per view."""
    return np.sqrt(2 * np.mean(np.concatenate([x.ravel() for x in v]) ** 2))


def scene(lens, tilt, rep):
    """The pose sequence and the fields of e05, drawn with its seeds."""
    rng = np.random.default_rng([20270101, rep])
    cam, X = true_camera(lens, tilt), board()
    views = hb.poses(rng)
    fields = hb.fields(cam, views, X, rng)
    uv = [hb.project(cam, R, t, X) for R, t in views]
    keep = [((p > 25) & (p < [hb.W - 25, hb.H - 25])).all(1) for p in uv]
    unit = {}
    for name in (*BIASES, "white"):
        b = [v[k] for v, k in zip(fields[name], keep)]
        unit[name] = [v / rms(b) for v in b]
    return cam, views, [X[k] for k in keep], [p[k] for p, k in zip(uv, keep)], unit, rng


def conditioning(cam, views, pts, B):
    """Condition of the column-scaled camera Jacobian after the poses are eliminated, and parameter errors for noise of SIZE."""
    A = hb.normal(cam, views, pts, [0 * X[:, :2] for X in pts], B)[0]
    d = 1 / np.sqrt(np.diag(A))
    cov = np.linalg.inv(A * d[:, None] * d) * d[:, None] * d * SIZE**2 / 2
    sd = np.sqrt(np.diag(B @ cov @ B.T))
    return np.sqrt(np.linalg.cond(A * d[:, None] * d)), sd


def calibrate(start, views, pts, obs, B):
    """The calibration, and how far one more step would still move the rays (px)."""
    cam, V, res = hb.fit(start, views, pts, obs, iters=60, free=B)
    step, _ = hb.solve(cam, V, pts, res, B)
    return cam, V, res, hb.ray_error(cam + step, cam)[0]


def one(job):
    lens, name, rep = job
    tilt, B, zero = CASES[name]
    cam, views, pts, uv, unit, rng = scene(lens, tilt, rep)
    start = cam.copy()
    start[[PARAMS.index(z) for z in zero]] = 0
    # Calibration without any bias. It is the true camera unless the model lacks a parameter.
    ref, V, left, _ = calibrate(start, views, pts, uv, B)
    cond, sd = conditioning(ref, V, pts, B)
    common = dict(lens=lens, case=name, rep=rep, points=sum(map(len, pts)), fewest=min(map(len, pts)), condition=cond,
                  sd_fx=sd[0], sd_cx=sd[2], sd_cy=sd[3], sd_tx=np.rad2deg(sd[12]), sd_ty=np.rad2deg(sd[13]),
                  model_reproj=rms(left), model_ray=hb.ray_error(ref, cam)[0])
    rows = []
    for field, b in unit.items():
        b = [SIZE * v for v in b]
        est, _, res, step = calibrate(ref, V, pts, [p + v for p, v in zip(uv, b)], B)
        first, _ = hb.solve(ref, V, pts, b, B)
        e = est - ref
        rows.append(common | dict(field=field, reproj=rms([r - l for r, l in zip(res, left)]), ray=hb.ray_error(est, ref)[0],
                                  # Linear in the rays as well: a weakly determined parameter moves far.
                                  ray_first_order=1e3 * hb.ray_error(ref + 1e-3 * first, ref)[0], last_step=step,
                                  dfx=e[0], dcx=e[2], dcy=e[3], dtx=np.rad2deg(e[12]), dty=np.rad2deg(e[13])))
    rank = common | dict(field="ranking")
    for key, noise, pull in (("biased", NOISE_BIASED, PULL[lens]), ("unbiased", NOISE_UNBIASED, 0)):
        obs = [p + pull * v + noise / np.sqrt(2) * rng.normal(size=p.shape) for p, v in zip(uv, unit["distortion"])]
        est, _, res, step = calibrate(ref, V, pts, obs, B)
        rank |= {f"{key}_reproj": rms(res), f"{key}_ray": hb.ray_error(est, ref)[0], f"{key}_step": step}
    return rows, rank


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def read(path):
    with path.open() as f:
        return [{k: v if k in ("lens", "case", "field") else float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def interval(stat, n, draws=2000):
    """95 % bootstrap interval of a statistic of sequence indices."""
    rng = np.random.default_rng(0)
    return np.percentile([stat(rng.integers(0, n, n)) for _ in range(draws)], [2.5, 97.5])


def verdict(hidden, ratio):
    """`hidden` and `ratio` are (median, low, high); limits 90 % and 5 times."""
    if hidden[1] >= 0.9 and ratio[1] >= 5:
        return "holds"
    return "fails" if hidden[2] < 0.9 or ratio[2] < 5 else "undecided"


def report(out):
    rows, ranks = read(out / "rows.csv"), read(out / "ranking_rows.csv")
    col = lambda lens, case, field, key: np.array([r[key] for r in rows if (r["lens"], r["case"], r["field"]) == (lens, case, field)])
    table = []
    for lens in hb.LENSES:
        for case in CASES:
            white = col(lens, case, "white", "ray")
            for field in (*BIASES, "white"):
                get = lambda key: col(lens, case, field, key)
                ray, hid = get("ray"), 1 - (get("reproj") / SIZE) ** 2
                n = len(ray)
                h = [np.median(hid), *interval(lambda i: np.median(hid[i]), n)]
                q = [np.median(ray) / np.median(white), *interval(lambda i: np.median(ray[i]) / np.median(white[i]), n)]
                table.append(dict(
                    lens=lens, case=case, field=field, sequences=n, hidden=h[0], hidden_low=h[1], hidden_high=h[2], ray=np.median(ray),
                    ratio=q[0], ratio_low=q[1], ratio_high=q[2], verdict="" if field == "white" else verdict(h, q),
                    first_order_off=np.max(np.abs(get("ray_first_order") / ray - 1)), last_step=get("last_step").max(),
                    **{k: np.median(get(k)) for k in ("points", "fewest", "condition", "sd_fx", "sd_cx", "sd_cy", "sd_tx", "sd_ty",
                                                      "model_reproj", "model_ray", "dfx", "dcx", "dcy", "dtx", "dty")}))
    write(HERE / "cases.csv", table)
    ranking = []
    for lens in hb.LENSES:
        for case in CASES:
            g = [r for r in ranks if (r["lens"], r["case"]) == (lens, case)]
            lower = [r["biased_reproj"] < r["unbiased_reproj"] for r in g]
            worse = [r["biased_ray"] > r["unbiased_ray"] for r in g]
            ranking.append(dict(lens=lens, case=case, sequences=len(g), lower_reprojection=sum(lower), worse_rays=sum(worse),
                                both=sum(a and b for a, b in zip(lower, worse)), last_step=max(max(r["biased_step"], r["unbiased_step"]) for r in g),
                                **{k: np.median([r[k] for r in g]) for k in ("biased_reproj", "unbiased_reproj", "biased_ray", "unbiased_ray")}))
    write(HERE / "ranking.csv", ranking)
    for lens in hb.LENSES:
        print(f"\n{lens}: hidden share / ray error px / ratio to white noise [95 %]")
        for case in CASES:
            g = [t for t in table if (t["lens"], t["case"]) == (lens, case)]
            print(f"| {case} | " + " | ".join(f"{100 * t['hidden']:.1f} % / {t['ray']:.3f} / {t['ratio']:.1f} [{t['ratio_low']:.1f}, {t['ratio_high']:.1f}]"
                                             f"{'' if t['verdict'] in ('', 'holds') else ' ' + t['verdict']}" for t in g[:-1])
                  + f" | {g[-1]['ray']:.4f} | {g[0]['condition']:.0f} |")
    print("\nranking: lower reprojection, worse rays, both / medians biased, unbiased")
    for r in ranking:
        print(f"{r['lens']:7}{r['case']:36}{r['lower_reprojection']:3}{r['worse_rays']:4}{r['both']:4} of {r['sequences']}  "
              f"{r['biased_reproj']:.4f} {r['unbiased_reproj']:.4f}  {r['biased_ray']:.4f} {r['unbiased_ray']:.4f}  {r['last_step']:.1e}")


def compare_e05(rows):
    """Largest relative difference of case A from the table of e05, which has the same sequences."""
    old = {(r["lens"], float(r["rep"]), r["field"]): r for r in csv.DictReader((HERE.parent / "e05-hidden-bias/hidden_bias.csv").open()) if r["scale"] == "0.05 px"}
    pairs = [(r, old[r["lens"], float(r["rep"]), r["field"]]) for r in rows if r["case"] == "A baseline"]
    return max(abs(r[a] / float(o[b]) - 1) for r, o in pairs for a, b in (("reproj", "reproj_rms"), ("ray", "ray_rms")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("do", choices=("run", "report"))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=HERE.parents[2] / "tools/out/e11")
    args = ap.parse_args()
    if args.do == "run":
        args.out.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(one, [(l, c, i) for c in CASES for l in hb.LENSES for i in range(args.reps)]))
        rows = [r for rs, _ in done for r in rs]
        off = compare_e05(rows)
        print(f"case A against e05: largest relative difference {off:.1e}")
        if off > 1e-3:
            sys.exit("case A does not reproduce e05")
        write(args.out / "rows.csv", rows)
        write(args.out / "ranking_rows.csv", [r for _, r in done])
    report(args.out)


if __name__ == "__main__":
    main()
