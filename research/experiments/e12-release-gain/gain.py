"""What do the detection fixes of ringgrid 0.21.1 gain for a calibration, compared with 0.21.0?

From the repository root, with the environments of README.md:
    new=tools/out/venv-0211/bin/python; gain=research/experiments/e12-release-gain/gain.py
    $new $gain detect --reps 0:6            # 0.21.1 on the images of e06, which are rendered again and deleted
    .venv/bin/python $gain check --reps 0:1 # 0.21.0 still gives the stored detections of e06 on these images
    $new $gain evaluate --reps 0:6
    $new $gain report
Every step skips what exists. Detections go to tools/out/e12, tables into this folder.
"""

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e09-baselines"))
import baselines as e09  # first: it limits the threads of numpy and ringgrid

import numpy as np
from PIL import Image

e06, hb = e09.e06, e09.hb
OLD, NEW = e06.ROOT / "tools/out/e06", e06.ROOT / "tools/out/e12"  # detections of 0.21.0 and 0.21.1
RUNS = {"joint fit": "pc_lens", "photometric": "ph_lens"}  # second pass, with the lens of the first
ARMS = ("0.21.0", "0.21.1", "0.21.1, rings of 0.21.0")
BINS = {"cut": (-np.inf, 0), "0-20": (0, 20), "20-50": (20, 50), "50-100": (50, 100), "over 100": (100, np.inf)}
EDGE = ("cut", "0-20", "20-50")  # the border zone of the acceptance
OUTER = ((hb.GRID < [0.15 * hb.W, 0.15 * hb.H]) | (hb.GRID > [0.85 * hb.W, 0.85 * hb.H])).any(1)
FAR = 0.05  # px, about eight times the centre RMS of the joint fit in sharp images; chosen after the runs
RAYS = ("ray", "outer", "ray_trim", "outer_trim")
PAIRS = {"gain": (1, 0), "better points": (2, 0), "more points": (1, 2)}


def need(version):
    assert e06.ringgrid.__version__ == version, f"this step needs ringgrid {version}, not {e06.ringgrid.__version__}"


def name(lens, cond, rep):
    return f"{lens}-{cond}-{rep:02d}"


def detect(job):
    """Both passes of both estimators with 0.21.1, by the code that made the detections of 0.21.0."""
    need("0.21.1")
    e06.OUT = NEW
    if (NEW / f"{name(*job)}.npz").exists():
        return
    for i in range(hb.VIEWS):
        e06.render_view((*job, i))
    first = np.array(Image.open(e06.folder(*job) / "00.png"))
    (NEW / f"{name(*job)}.sha256").write_text(hashlib.sha256(first.tobytes()).hexdigest())
    e06.detect_sequence(job)
    shutil.rmtree(e06.folder(*job))


def check(job):
    """The first view of a sequence: same image for both versions, and 0.21.0 gives what e06 stored."""
    need("0.21.0")
    image = e09.view_image(*job, 0, e06.rings(e06.words(e06.COLS * e06.ROWS)))
    assert hashlib.sha256(image.tobytes()).hexdigest() == (NEW / f"{name(*job)}.sha256").read_text()
    stored, M = np.load(OLD / f"{name(*job)}.npz"), e06.ringgrid.CircleRefinementMethod
    for run, method, source in (("pc", M.PROJECTIVE_CENTER, "projective_center"), ("ph", M.PHOTOMETRIC, "photometric")):
        d = e06.detector(method)
        for key, found in ((run, d.detect(image)), (run + "_lens", d.detect_with_mapper(image, e06.lens_model(stored[run + "_cam"])))):
            now = np.array(list(e06.rows_of(0, found, source)), float)
            assert np.array_equal(now, stored[key][stored[key][:, 0] == 0], equal_nan=True), (job, key)


def outlines(cam, V, X):
    """Distance of the outer edge of every ring to the image border and its short and long diameter, px, per view.

    A negative distance means that the border cuts the ring.
    """
    a = np.arange(48) * np.pi / 24
    rim = X[:, None] + e06.RO * np.stack((np.cos(a), np.sin(a), 0 * a), -1)
    p = np.stack([hb.project(cam, R, t, rim) for R, t in V])
    border = np.minimum(p.min(2), [hb.W - 1, hb.H - 1] - p.max(2)).min(-1)
    d = np.linalg.norm(p[:, :, :24] - p[:, :, 24:], axis=-1)
    return border, d.min(-1), d.max(-1)


def score(v, k, xy, true, border, short):
    """Count right and wrong outputs. `true`, `border` and `short`: centre, border distance and diameter per view and ring.

    Visible, as in e09: the centre is in the image. Found: reported with the right ID, within WRONG px.
    In range: complete, and not smaller than the smallest diameter that the detector is told to look for.
    """
    err = np.linalg.norm(xy - true[v, k], axis=1)
    right = np.array([np.linalg.norm(true[a] - p, axis=1).argmin() for a, p in zip(v, xy)]) == k
    visible = ((true > 0) & (true < [hb.W - 1, hb.H - 1])).all(2)
    found = np.zeros(visible.shape, bool)
    good = right & (err <= e06.WRONG)
    found[v[good], k[good]] = True
    out = dict(reported=len(v), wrong_id=int((~right).sum()), wrong_position=int((right & (err > e06.WRONG)).sum()),
               duplicate=len(v) - len(np.unique(v * true.shape[1] + k)), max_error=float(err.max()))
    zones = {b: visible & (border >= lo) & (border < hi) for b, (lo, hi) in BINS.items()}
    in_range = (border >= 0) & (short >= e06.DIAMETER[0])
    zones |= {"in range": in_range, "in range 0-20": in_range & (border < 20)}
    for b, zone in zones.items():
        out |= {f"visible {b}": int(zone.sum()), f"found {b}": int((zone & found).sum())}
    return out


def evaluate(job):
    path = NEW / f"eval-{name(*job)}.json"
    if path.exists():
        return
    lens, cond, rep = job
    cam, V, X = e06.camera(lens), e06.views(rep), e06.board()
    true = np.stack([hb.project(cam, R, t, X) for R, t in V])
    (border, short, _), rows = outlines(cam, V, X), []
    old, new = (np.load(d / f"{name(*job)}.npz") for d in (OLD, NEW))
    for estimator, run in RUNS.items():
        a, b = (e06.located(d[run])[0] for d in (old, new))
        key = [d[:, 0] * len(X) + d[:, 1] for d in (a, b)]
        for arm, det in zip(ARMS, (a, b, b[np.isin(key[1], key[0])])):
            v, k, xy = det[:, 0].astype(int), det[:, 1].astype(int), det[:, 2:4]
            used = [(i, v == i) for i in range(len(V)) if (v == i).sum() >= 4]
            args = [V[i] for i, _ in used], [X[k[s]] for _, s in used], [xy[s] for _, s in used]
            est, res = e09.fit(cam, *args)
            cut, cut_reproj, dropped = e09.trimmed(cam, *args, res, False)
            e = np.linalg.norm(xy - true[v, k], axis=1)
            near = border[v, k] < 50
            row = dict(lens=lens, cond=cond, rep=rep, estimator=estimator, arm=arm, lost=int((~np.isin(key[0], key[1])).sum()),
                       centre=e09.rms_of(xy - true[v, k]), centre_edge=np.sqrt((e[near] ** 2).mean()),
                       reproj=e09.rms_of(res), reproj_trim=cut_reproj, dropped=int(dropped), views=len(used), df=est[0] - cam[0])
            for c, end in ((est, ""), (cut, "_trim")):
                angle = hb.ray_angles(c, cam)
                row |= {"ray" + end: np.sqrt((angle**2).mean()), "outer" + end: np.sqrt((angle[OUTER] ** 2).mean())}
            rows.append(row | score(v, k, xy, true, border, short))
    path.write_text(json.dumps(rows, default=float))


def first_pass(job):
    """Outputs without a lens model: where 0.21.0 still has centres 2 to 3 px off."""
    lens, cond, rep = job
    cam, V, X, rows = e06.camera(lens), e06.views(rep), e06.board(), []
    true, (border, short, _) = np.stack([hb.project(cam, R, t, X) for R, t in V]), outlines(cam, V, X)
    for (estimator, run), (version, folder) in product(RUNS.items(), (("0.21.0", OLD), ("0.21.1", NEW))):
        det, xy = e06.located(np.load(folder / f"{name(*job)}.npz")[run.removesuffix("_lens")])
        rows.append(dict(lens=lens, cond=cond, rep=rep, estimator=estimator, arm=version) |
                    score(det[:, 0].astype(int), det[:, 1].astype(int), xy, true, border, short))
    return rows


def far(job):
    """Centres with the right ID that are more than FAR off, in the second pass of both versions."""
    lens, cond, rep = job
    cam, V, X, rows = e06.camera(lens), e06.views(rep), e06.board(), []
    true, (border, _, long) = np.stack([hb.project(cam, R, t, X) for R, t in V]), outlines(cam, V, X)
    for estimator, run in RUNS.items():
        found = []
        for folder in (OLD, NEW):
            det, xy = e06.located(np.load(folder / f"{name(*job)}.npz")[run])
            found.append(np.full(border.shape, np.nan))
            at = tuple(det[:, :2].astype(int).T)
            found[-1][at] = np.linalg.norm(xy - true[at], axis=1)
        for v, k in np.argwhere(np.fmax(*found) > FAR):
            rows.append(dict(lens=lens, cond=cond, rep=rep, estimator=estimator, view=int(v), id=int(k), error_0210=float(found[0][v, k]),
                             error_0211=float(found[1][v, k]), border=float(border[v, k]), long_diameter=float(long[v, k])))
    return rows


def recall(rows, bins=tuple(BINS)):
    """Share of the visible rings that is found, per row."""
    return np.array([sum(r[f"found {b}"] for b in bins) / sum(r[f"visible {b}"] for b in bins) for r in rows])


def report():
    rows = [r for p in sorted(NEW.glob("eval-*.json")) for r in json.loads(p.read_text())]
    diff, shares = [], []
    for estimator, lens, cond in product(RUNS, hb.LENSES, e06.CONDITIONS):
        cell = [[r for r in rows if (r["estimator"], r["lens"], r["cond"], r["arm"]) == (estimator, lens, cond, arm)] for arm in ARMS]
        if not cell[0]:
            continue
        n = len(cell[0])
        col = lambda i, key: np.array([r[key] for r in cell[i]])
        print(f"\n{estimator}, {lens} {cond}, {n} sequences")
        for i, arm in enumerate(ARMS):
            total = lambda key: sum(col(i, key))
            print(f"  {arm:24} points {np.median(col(i, 'reported')):5.0f}  " + "  ".join(
                f"{k} {np.median(col(i, k)):.4f}" for k in ("centre", "centre_edge", "reproj", *RAYS)) +
                f"  wrong id {total('wrong_id')}, position {total('wrong_position')}, duplicates {total('duplicate')}, max {max(col(i, 'max_error')):.2f} px, trimmed {total('dropped')}")
            if i < 2:
                shares.append(dict(estimator=estimator, lens=lens, cond=cond, arm=arm, sequences=n, all=float(total("reported")) / sum(
                    total(f"visible {b}") for b in BINS)) | {b: float(total(f"found {b}") / total(f"visible {b}")) for b in BINS} | dict(
                    complete_within_50=float(sum(total(f"found {b}") for b in EDGE[1:]) / sum(total(f"visible {b}") for b in EDGE[1:])),
                    within_50=float(sum(total(f"found {b}") for b in EDGE) / sum(total(f"visible {b}") for b in EDGE)),
                    **{b: float(total(f"found {b}") / total(f"visible {b}")) for b in ("in range", "in range 0-20")}))
                print(" " * 27 + "found " + "  ".join(f"{k} {v:.3f}" for k, v in list(shares[-1].items())[5:]))
        print(f"  lost: {sum(col(1, 'lost'))} rings that only 0.21.0 reports")
        for (what, (i, j)), key in product(PAIRS.items(), RAYS):
            x, y = col(i, key), col(j, key)
            d, lo, hi = e06.interval(x - y, np.random.default_rng(1212))
            a, b = np.median(x), np.median(y)
            diff.append(dict(estimator=estimator, lens=lens, cond=cond, what=what, quantity=key, sequences=n, first=float(a), second=float(b),
                             difference=d, low=lo, high=hi, first_lower=int((x < y).sum()), open=bool(lo <= 0 <= hi and max(a, b) > 1.3 * min(a, b))))
            print(f"  {what:14}{key:11}{a:.4f} - {b:.4f}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}], lower in {diff[-1]['first_lower']} of {n}{'  OPEN' * diff[-1]['open']}")
        wrong = [sum(sum(col(i, k)) for k in ("wrong_id", "wrong_position", "duplicate")) for i in (0, 1)]
        d, lo, hi = e06.interval(recall(cell[1], EDGE) - recall(cell[0], EDGE), np.random.default_rng(1212))
        harm = next(r["difference"] for r in diff[-len(PAIRS) * len(RAYS):] if (r["what"], r["quantity"]) == ("gain", "ray"))
        print(f"  ACCEPTANCE wrong outputs {wrong[1]} against {wrong[0]}: {wrong[1] <= wrong[0]}; recall within 50 px {d:+.3f} [{lo:+.3f}, {hi:+.3f}]: "
              f"{d >= 0.15 if lens == 'strong' else 'no limit'}; ray error {harm:+.4f}: {harm <= 0.0005}")
    jobs = sorted({(r["lens"], r["cond"], r["rep"]) for r in rows})
    first, off = ([r for job in jobs for r in step(job)] for step in (first_pass, far))
    print(f"\ncentres more than {FAR} px off, second pass")
    for estimator, lens, cond in product(RUNS, hb.LENSES, e06.CONDITIONS):
        g = [r for r in off if (r["estimator"], r["lens"], r["cond"]) == (estimator, lens, cond)]
        print(f"  {estimator:12}{lens:7}{cond:8}" + "  ".join(f"0.21.{v[-1]}: {sum(r[v] > FAR for r in g)}" for v in ("error_0210", "error_0211")) +
              f"  of which 0.21.0 does not report: {sum(r['error_0211'] > FAR and np.isnan(r['error_0210']) for r in g)}")
    print("\nfirst pass, without a lens model")
    for estimator, lens, cond, arm in product(RUNS, hb.LENSES, e06.CONDITIONS, ARMS[:2]):
        g = [r for r in first if (r["estimator"], r["lens"], r["cond"], r["arm"]) == (estimator, lens, cond, arm)]
        print(f"  {estimator:12}{lens:7}{cond:8}{arm}  " + "  ".join(f"{k} {sum(r[k] for r in g)}" for k in ("reported", "wrong_id", "wrong_position", "duplicate")) +
              f"  max error {max(r['max_error'] for r in g):.2f}  recall {recall(g).mean():.3f}, within 50 px {recall(g, EDGE).mean():.3f}, over 100 px {recall(g, ['over 100']).mean():.3f}")
    for table, content in (("far", off), ("first_pass", first), ("sequences", rows), ("differences", diff), ("recall", shares)):
        e06.write(HERE / f"{table}.csv", content)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("detect", "check", "evaluate", "report"))
    ap.add_argument("--reps", default="0:6", help="first:end")
    ap.add_argument("--lens", nargs="+", default=list(hb.LENSES))
    ap.add_argument("--cond", nargs="+", default=list(e06.CONDITIONS))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    if args.step == "report":
        return report()
    NEW.mkdir(parents=True, exist_ok=True)
    jobs = [(lens, cond, rep) for rep, lens, cond in product(range(*map(int, args.reps.split(":"))), args.lens, args.cond)]
    with ProcessPoolExecutor(args.workers) as pool:
        for job, _ in zip(jobs, pool.map({"detect": detect, "check": check, "evaluate": evaluate}[args.step], jobs)):
            print(*job, flush=True)


if __name__ == "__main__":
    main()
