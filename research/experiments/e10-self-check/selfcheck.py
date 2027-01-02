"""Can a calibration find the bias of its own detector, without the truth?

Calibrate, render the target with the estimated camera and poses, detect the rendering in the same way and
compare with the projected points. From the repository root:
    .venv/bin/python research/experiments/e10-self-check/selfcheck.py run --arms R0 R1 R2 D1 C1 C2 P1 P2
    tools/out/venv-fixed/bin/python research/experiments/e10-self-check/selfcheck.py run --arms R3
    .venv/bin/python research/experiments/e10-self-check/selfcheck.py report
`run` takes --variant, --reps first:end, --lens, --cond, --workers and skips what exists. It needs the
detections of e06 and e09 and writes to tools/out/e10; the tables go into this folder.

The truth (e06.camera, e06.views) is used in two places only: `photo`, which stands for the real camera,
and `evaluate`, which scores.
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "e09-baselines"), str(HERE.parent / "e08-replication")]
import baselines as e09  # first: it limits the threads of numpy and ringgrid

import lib as e08
import numpy as np
from scipy.optimize import minimize_scalar

e06, hb = e09.e06, e09.hb
W, H, OUT = e06.W, e06.H, e06.ROOT / "tools/out/e10"
ARMS = ("R0", "R1", "R2", "R3", "D1", "C1", "C2", "P1", "P2")
PAIRS = (("R1", "R2"), ("C1", "C2"), ("P1", "P2"), ("R0", "R1"), ("R3", "R2"))
MARGIN = 0.002  # px, a pair counts for the ranking if its true ray errors differ by more
VARIANTS = ("base", "blur-20", "blur+20", "ink", "light", "k1", "again")
ALL, NO_K2 = (0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 3, 4, 6, 7)
WINDOW, WINDOW_VIEWS = 240, 4  # blur and grey levels come from this many px around the centre of the first views


# --- calibration, started without the truth ---


def guess(pts, obs):
    """Focal length and poses from the homographies of the views: centred pinhole without distortion."""
    homographies, a, b = [], [], []
    for X, p in zip(pts, obs):
        q, s = p - [W / 2, H / 2], np.abs(X).max()
        g = np.c_[X[:, :2] / s, np.ones(len(X))]
        A = np.r_[np.c_[g, 0 * g, -q[:, :1] / W * g], np.c_[0 * g, g, -q[:, 1:] / W * g]]
        h = np.diag([W, W, 1]) @ np.linalg.svd(A, full_matrices=False)[2][-1].reshape(3, 3) @ np.diag([1 / s, 1 / s, 1])
        h *= np.sign(h[2, 2]) / np.linalg.norm(h[:2, :2])
        homographies.append(h)
        a += [h[2, 0] * h[2, 1], h[2, 0] ** 2 - h[2, 1] ** 2]
        b += [-h[:2, 0] @ h[:2, 1], h[:2, 1] @ h[:2, 1] - h[:2, 0] @ h[:2, 0]]
    f = np.sqrt(np.dot(a, b) / np.dot(a, a))
    views = []
    for h in homographies:
        m = np.diag([1 / f, 1 / f, 1]) @ h
        m *= 2 / (np.linalg.norm(m[:, 0]) + np.linalg.norm(m[:, 1]))
        u, _, vt = np.linalg.svd(np.c_[m[:, :2], np.cross(m[:, 0], m[:, 1])])
        views.append((u @ vt, m[:, 2]))
    return np.array([f, f, W / 2, H / 2, 0, 0, 0, 0]), views


def calibrate(pts, obs, start=None, free=ALL):
    """Camera (the parameters in `free`), poses and residuals. Unweighted, no rejection."""
    cam, views = start or guess(pts, obs)
    views, nc = list(views), len(free)
    residuals = lambda: [o - hb.project(cam, R, t, X) for (R, t), X, o in zip(views, pts, obs)]
    for _ in range(40):
        J, at = np.zeros((2 * sum(map(len, pts)), nc + 6 * len(views))), 0
        for i, ((R, t), X) in enumerate(zip(views, pts)):
            j = hb.jacobian(cam, R, t, X)
            J[at : at + len(j), :nc], J[at : at + len(j), nc + 6 * i : nc + 6 * i + 6] = j[:, list(free)], j[:, 8:]
            at += len(j)
        s = np.linalg.norm(J, axis=0)
        d = np.linalg.lstsq(J / s, np.concatenate(residuals()).ravel(), rcond=None)[0] / s
        cam = cam.copy()
        cam[list(free)] += d[:nc]
        views = [(hb.rot(p[:3]) @ R, t + p[3:]) for (R, t), p in zip(views, d[nc:].reshape(-1, 6))]
        if np.abs(d * s).max() < 1e-5 * np.sqrt(len(J)):  # px, mean movement of the points
            return cam, views, np.concatenate(residuals())
    raise RuntimeError("calibration did not converge")


def by_view(v, k, xy, X, order=None):
    """The views with at least four points, their board points and observations, and the rows in that order."""
    order = [i for i in np.unique(v) if (v == i).sum() >= 4] if order is None else order
    rows = [np.flatnonzero(v == i) for i in order]
    return [int(i) for i in order], [X[k[r]] for r in rows], [xy[r] for r in rows], np.concatenate(rows)


# --- detectors: images -> view, point, position ---


def find(arm, images, name, start=None, free=ALL):
    """One arm on a list of (view, image). Arms with a lens detect, calibrate and detect again."""
    if arm[0] in "CP":
        path = OUT / f"e10-{name}.npz"
        e09.find(arm[0], path, [g for _, g in images])  # its temporary images go to tools/out/e09
        d = np.load(path)["rows"]
        path.unlink()
        v, k = np.array([i for i, _ in images])[d[:, 0].astype(int)], (d[:, 2] - 1) * (e09.COLS - 1) + d[:, 1] - 1
        xy = d[:, 5:7] if arm == "C2" or arm == "P2" else d[:, 3:5]
    elif arm == "D1":
        cam, views = start
        xy = [e09.centroids(g, hb.project(cam, R, t, e09.points("D"))) for (_, g), (R, t) in zip(images, views)]
        v, k = (a.ravel() for a in np.meshgrid([i for i, _ in images], np.arange(len(xy[0])), indexing="ij"))
        xy = np.concatenate(xy)
    else:
        assert (arm == "R3") == ("venv-fixed" in e06.ringgrid.__file__), "R3 needs tools/out/venv-fixed, the others .venv"
        M = e06.ringgrid.CircleRefinementMethod
        detector = e06.detector(M.PROJECTIVE_CENTER if arm in ("R0", "R1") else M.PHOTOMETRIC)
        rows = lambda detect: np.array([r for i, g in images for r in e06.rows_of(i, detect(g), "")], float)
        d = rows(detector.detect)
        if arm != "R0":
            d = d[d[:, 1] >= 0]
            order, pts, obs, _ = by_view(d[:, 0], d[:, 1].astype(int), d[:, 2:4], e06.board())
            poses = start and (start[0], [start[1][[i for i, _ in images].index(i)] for i in order])
            lens = e06.lens_model(calibrate(pts, obs, poses, free)[0])
            d = rows(lambda g: detector.detect_with_mapper(g, lens))
        d = d[d[:, 1] >= 0]
        v, k, xy = d[:, 0], d[:, 1], d[:, 2:4]
    ok = np.isfinite(xy).all(1)
    return v[ok].astype(int), np.rint(k[ok]).astype(int), xy[ok]


# --- the real images ---


@contextmanager
def wider_rings(by):
    """e06's ring pattern with every edge moved by `by` mm into the paper."""
    old = e06.RI, e06.RO, e06.WIDTH
    e06.RI, e06.RO, e06.WIDTH = old[0] - by, old[1] + by, old[2] + 2 * by
    try:
        yield
    finally:
        e06.RI, e06.RO, e06.WIDTH = old


def wider_squares(ink_at, by):
    """Every black area grows by `by` mm to all sides: no white area or black one is thinner than 2 * by."""
    return lambda x, y, width: np.max([ink_at(x + a, y + b, width) for a, b in product((-by, by), repeat=2)], axis=0)


def pattern(target):
    return e06.rings(e06.words(e06.COLS * e06.ROWS)) if target == "R" else e09.pattern(target)


def photo(target, variant, lens, cond, rep, i):
    """View i as the camera sees it, from e09. Kept on disk while a sequence is worked on."""
    variant = variant if variant in ("ink", "light") else "base"
    path = OUT / "photos" / f"{target}-{variant}-{lens}-{cond}-{rep:02d}-{i:02d}.npy"
    if path.exists():
        return np.load(path)
    if variant == "ink" and target in "CP":
        g = e09.view_image(lens, cond, rep, i, wider_squares(e09.pattern(target), 0.01 * e06.PITCH))
    else:
        with wider_rings(0.01 * e06.WIDTH if variant == "ink" else 0):
            g = e09.view_image(lens, cond, rep, i, pattern(target))
    if variant == "light":
        g = np.rint(g * np.linspace(0.8, 1.2, W)).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, g)
    tmp.rename(path)
    return g


@lru_cache(2)
def stored(lens, cond, rep):
    """Detections of e06 and e09, and the points of the region that all ring and corner arms have measured."""
    obs = {a[:2]: o for a, o in e09.observations(lens, cond, rep).items() if a[0] != "D" or a[:2] == "D1"}
    names = {a[:2]: a for a in e09.ARMS}
    masks = e09.common_region({names[a]: o for a, o in obs.items() if a != "D1"})
    key = lambda a: (obs[a][0] * 1000 + obs[a][1])[masks[names[a]]]
    region = dict(R=key("R1"), D=key("R1"), C=key("C1"), P=key("C1"))  # R1 and C1 have measured all of it
    return obs, region


# --- the check ---


def appearance(target, variant, lens, cond, rep, cam, order, views):
    """Blur, paper and ink of the real images: least squares against the pattern seen by the estimated
    camera, in a window at the image centre, one value of each for the sequence."""
    s, n = 8, WINDOW
    at = np.arange(n * s) / s + 0.5 / s - 0.5
    u, v = np.meshgrid(at + (W - n) // 2, at + (H - n) // 2)
    ray = hb.rays(cam, np.stack((u.ravel(), v.ravel()), -1))
    inks, seen = [], []
    for i, (R, t) in list(zip(order, views))[:WINDOW_VIEWS]:
        m = ray @ R
        z = (R[:, 2] @ t) / m[:, 2]
        x = ray * z[:, None] @ R - t @ R
        inks.append(pattern(target)(x[:, 0], x[:, 1], z * ray[:, 2] / (cam[0] * s)).reshape(n * s, n * s))
        g = photo(target, variant, lens, cond, rep, i)
        seen.append(g[(H - n) // 2 :, (W - n) // 2 :][:n, :n][6:-6, 6:-6].ravel().astype(float))
    seen = np.concatenate(seen)

    def fit(sigma):
        K = e06.kernel(n, s, sigma)
        cover = np.concatenate([(K @ (K @ ink).T).T[6:-6, 6:-6].ravel() for ink in inks])
        A = np.c_[1 - cover, cover]
        level, error = np.linalg.lstsq(A, seen, rcond=None)[:2]
        return error[0], level

    sigma = minimize_scalar(lambda a: fit(a)[0], bounds=(0.3, 4), method="bounded", options=dict(xatol=1e-3)).x
    return float(sigma), *map(float, fit(sigma)[1])


def rendering(target, cam, R, t, sigma, paper, ink):
    """One view without noise. Rings by the renderer of e08, which shares nothing with that of the real
    images; e08 draws rings only, so the other targets come from e06's, with other samples."""
    if target == "R":
        cover = e08.ink_image(cam, R, t / e06.SCALE, W, H, 1.0, sigma)
    else:
        e06.FLOOR, floor = sigma, e06.FLOOR
        g = e06.render(cam, R, t, pattern(target), 0, np.random.default_rng(0), s=5)
        e06.FLOOR = floor
        cover = (e06.PAPER - g) / (e06.PAPER - e06.INK)
    return np.clip(np.rint(paper - (paper - ink) * cover), 0, 255).astype(np.uint8)


def lookup(v, k, found):
    """Positions found for the points (v, k), NaN where there is none."""
    table = {(a, b): p for a, b, p in zip(*found)}
    return np.array([table.get(q, (np.nan, np.nan)) for q in zip(v, k)])


def path_of(variant, lens, cond, rep, arm):
    return OUT / f"{variant}-{lens}-{cond}-{rep:02d}-{arm}.npz"


def run(job):
    variant, lens, cond, rep, arm = job
    path, target, free = path_of(*job), arm[0], NO_K2 if job[0] == "k1" else ALL
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    obs, region = stored(lens, cond, rep)
    if variant in ("ink", "light") or variant == "k1" and arm in ("R1", "R2", "R3"):  # the detector sees something else
        images = [(i, photo(target, variant, lens, cond, rep, i)) for i in range(hb.VIEWS)]
        start = None
        if arm == "D1":  # the windows follow the discs from any start
            s = np.load(path_of("base", lens, cond, rep, arm))
            start = s["cam"], list(zip(s["R"], s["t"]))
        v, k, xy = find(arm, images, path.stem, start, free)
    else:
        v, k, xy = obs[arm]
    m = np.isin(v * 1000 + k, region[target])
    X = e09.points(target)
    order, pts, seen, rows = by_view(v[m], k[m], xy[m], X)
    v, k, xy = v[m][rows], k[m][rows], xy[m][rows]
    if variant == "again":
        b = np.load(path_of("base", lens, cond, rep, arm))
        first = evaluate_arm(b, X)
        cam, views, order = first["cam"], first["views"], first["order"]
    else:
        cam, views, _ = calibrate(pts, seen, None, free)
    sigma, paper, ink = appearance(target, variant, lens, cond, rep, cam, order, views)
    sigma *= {"blur-20": 0.8, "blur+20": 1.2}.get(variant, 1)
    images = [(i, rendering(target, cam, R, t, sigma, paper, ink)) for i, (R, t) in zip(order, views)]
    again = lookup(v, k, find(arm, images, path.stem, (cam, views), free))
    np.savez(path, v=v, k=k, xy=xy, again=again, cam=cam, order=order, R=[R for R, _ in views], t=[t for _, t in views],
             look=(sigma, paper, ink))


# --- scores ---


def evaluate_arm(d, X, free=ALL):
    """The check and the repair of one arm, without the truth. `bias` is the detector's own error."""
    cam, order, views = d["cam"], list(d["order"]), list(zip(d["R"], d["t"]))
    at = np.stack([hb.project(cam, R, t, X) for R, t in views])[np.searchsorted(order, d["v"]), d["k"]]
    ok = np.isfinite(d["again"]).all(1)
    v, k, xy, bias = d["v"][ok], d["k"][ok], d["xy"][ok], (d["again"] - at)[ok]
    fit = lambda p: calibrate(*by_view(v, k, p, X, order)[1:3], (cam, views), free)
    itself, _, _ = fit(d["again"][ok])
    repaired, poses, res = fit(xy - bias)
    return dict(self=hb.ray_error(itself, cam)[0], cam=repaired, views=poses, order=order, bias=bias, at=at[ok],
                lost=int((~ok).sum()), reproj=e09.rms_of(res), residuals=d["xy"] - at, all_at=at)


def smooth_part(at, residuals, rng, degree=5, draws=20):
    """Share of the residuals' variance that a polynomial field over the image explains, beyond what it
    explains of the same residuals in random order; and the size of that part in px."""
    x, y = ((at - [W / 2, H / 2]) / (W / 2)).T
    A = np.stack([x**i * y**j for i in range(degree + 1) for j in range(degree + 1 - i)], -1)
    q = np.linalg.qr(A)[0]
    total = (residuals**2).sum()
    explained = lambda r: ((q.T @ r) ** 2).sum() / total
    share = explained(residuals) - np.mean([explained(rng.permutation(residuals)) for _ in range(draws)])
    return share, np.sqrt(max(share, 0) * total / len(at))


def held_out(cam, lens, cond, rep, arm):
    """Squared residuals per view, and number of points, of the points of `arm` in another sequence, seen by
    a fixed camera with free poses."""
    d = np.load(path_of("base", lens, cond, rep, arm))
    order, pts, obs, _ = by_view(d["v"], d["k"], d["xy"], e09.points(arm[0]))
    views = zip(d["R"], d["t"])
    res = [calibrate([p], [o], (cam, [view]), ())[2] for p, o, view in zip(pts, obs, views)]
    return np.array([((r**2).sum(), len(r)) for r in res])


def evaluate(job):
    """Every arm of a sequence, scored with the truth; and how clearly the held-out points separate a pair."""
    variant, lens, cond, rep, others = job
    true_cam, true_views = e06.camera(lens), e06.views(rep)
    rng = np.random.default_rng([10, rep, VARIANTS.index(variant)])
    rows, held = [], {}
    for arm in ARMS:
        path = path_of(variant, lens, cond, rep, arm)
        if not path.exists():
            continue
        d, X, free = np.load(path), e09.points(arm[0]), NO_K2 if variant == "k1" else ALL
        r = evaluate_arm(d, X, free)
        ok = np.isfinite(d["again"]).all(1)
        v, k = d["v"][ok], d["k"][ok]
        T = np.stack([hb.project(true_cam, R, t, X) for R, t in true_views])[v, k]
        out = (T - true_cam[2:4]) / np.linalg.norm(T - true_cam[2:4], axis=1, keepdims=True)
        noisy = T + rng.normal(0, r["reproj"] / np.sqrt(2), T.shape)
        order, pts, obs, _ = by_view(v, k, noisy, X)
        floor = calibrate(pts, obs, (true_cam, [true_views[i] for i in order]))[0]
        share, smooth = smooth_part(r["all_at"], r["residuals"], rng)
        row = dict(variant=variant, lens=lens, cond=cond, rep=rep, arm=arm, points=len(d["v"]), lost=r["lost"],
                   ray=hb.ray_error(d["cam"], true_cam)[0], self_error=r["self"], reproj=e09.rms_of(r["residuals"]),
                   smooth_share=share, smooth=smooth, repaired=hb.ray_error(r["cam"], true_cam)[0], repaired_reproj=r["reproj"],
                   floor=hb.ray_error(floor, true_cam)[0], radial=((d["xy"][ok] - T) * out).sum(1).mean(),
                   bias_radial=(r["bias"] * out).sum(1).mean(), bias_rms=e09.rms_of(r["bias"]), bias_max=np.abs(r["bias"]).max(),
                   blur=d["look"][0], paper=d["look"][1], ink=d["look"][2])
        if variant != "again" and others:
            for target in ("R1", "C1"):
                held[arm, target] = h = held_out(d["cam"], lens, cond, others[0], target)
                row["held_" + target] = np.sqrt(h[:, 0].sum() / h[:, 1].sum())
        rows.append(row)
    margins = []
    for (a, b), target in product(PAIRS, ("R1", "C1")):
        if (a, target) in held and (b, target) in held:
            x, y = held[a, target], held[b, target]
            i = rng.integers(len(x), size=(2000, len(x)))
            rms = lambda h: np.sqrt(h[i, 0].sum(1) / h[i, 1].sum(1))
            d = rms(x) - rms(y)
            margins.append(dict(variant=variant, lens=lens, cond=cond, rep=rep, pair=f"{a} {b}", target=target,
                                difference=float(np.median(d)), low=float(np.percentile(d, 2.5)), high=float(np.percentile(d, 97.5))))
    return rows, margins


SCORES = ("self_error", "reproj", "smooth", "held_R1", "held_C1")


def ranking(rows):
    """Per pair: sequences whose true ray errors differ by more than MARGIN, and how often each score is right."""
    table = {(r["variant"], r["cond"], r["lens"], r["rep"], r["arm"]): r for r in rows}
    out = []
    for variant, cond, (a, b) in product(VARIANTS[:-1], e06.CONDITIONS, PAIRS):
        both = [(x, table[key[:4] + (b,)]) for key, x in table.items()
                if key[:2] == (variant, cond) and key[4] == a and key[:4] + (b,) in table]
        if both:
            far = [(x, y) for x, y in both if abs(x["ray"] - y["ray"]) > MARGIN]
            right = lambda s: sum((x[s] - y[s]) * (x["ray"] - y["ray"]) > 0 for x, y in far if s in x)
            out.append(dict(variant=variant, cond=cond, pair=f"{a} {b}", sequences=len(both), counted=len(far)) | {s: right(s) for s in SCORES})
    return out


def repairs(rows, rng):
    """Medians over sequences of the true ray error before and after the repair, and the paired change."""
    out = []
    for variant, cond, lens, arm in product(VARIANTS, e06.CONDITIONS, hb.LENSES, ARMS):
        g = [r for r in rows if (r["variant"], r["cond"], r["lens"], r["arm"]) == (variant, cond, lens, arm)]
        if g:
            col = lambda key: np.array([r[key] for r in g])
            m = {key: float(np.median(col(key))) for key in ("ray", "self_error", "repaired", "floor", "reproj", "repaired_reproj",
                                                             "radial", "bias_radial", "bias_rms")}
            change, low, high = e06.interval(col("repaired") - col("ray"), rng)
            out.append(dict(variant=variant, cond=cond, lens=lens, arm=arm, sequences=len(g)) | m
                       | dict(removed=1 - m["repaired"] / m["ray"], change=change, low=low, high=high))
    return out


def report(workers):
    found = {}
    for p in sorted(OUT.glob("*-R1.npz")):
        variant, lens, cond, rep = p.stem[:-3].rsplit("-", 3)
        found.setdefault((variant, lens, cond), []).append(int(rep))
    jobs = []
    for (variant, lens, cond), reps in found.items():
        base = sorted(found["base", lens, cond])
        for rep in sorted(reps):  # the held-out points come from the next sequence
            jobs.append((variant, lens, cond, rep, [r for r in base[base.index(rep) + 1 :] + base if r != rep]))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(evaluate, jobs))
    rows, margins = ([r for p in parts for r in p[i]] for i in (0, 1))
    ranks, repair = ranking(rows), repairs(rows, np.random.default_rng(1010))
    last = None
    for r in repair:
        if last != (last := (r["variant"], r["cond"], r["lens"])):
            print(f"\n{r['variant']} {r['cond']} {r['lens']}, {r['sequences']} sequences\n    " + "".join(f"{key:>16}" for key in list(r)[5:]))
        print(f"{r['arm']:4}" + "".join(f"{v:16.4f}" for v in list(r.values())[5:]))
    print("\nright choices of the better detector\n" + "".join(f"{key:>12}" for key in ranks[0]))
    for variant, cond in dict.fromkeys((r["variant"], r["cond"]) for r in ranks):
        g = [r for r in ranks if (r["variant"], r["cond"]) == (variant, cond)]
        for r in g + [dict(g[0], pair="all") | {key: sum(r[key] for r in g) for key in ("sequences", "counted", *SCORES)}]:
            print("".join(f"{v!s:>12}" for v in r.values()))
    print("\nheld-out points: intervals of the difference that exclude zero")
    for cond, target, (a, b) in product(e06.CONDITIONS, ("R1", "C1"), PAIRS):
        g = [m for m in margins if (m["variant"], m["cond"], m["target"], m["pair"]) == ("base", cond, target, f"{a} {b}")]
        if g:
            print(f"{cond:8} {target} {a} {b} {sum(m['low'] * m['high'] > 0 for m in g):3} of {len(g)}"
                  f"   median difference {np.median([m['difference'] for m in g]):+.5f} px")
    for name, table in (("sequences", rows), ("ranking", ranks), ("repair", repair), ("held_out", margins)):
        e06.write(HERE / f"{name}.csv", table)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("run", "report"))
    ap.add_argument("--variant", nargs="+", default=["base"], choices=VARIANTS)
    ap.add_argument("--arms", nargs="+", default=[a for a in ARMS if a != "R3"], choices=ARMS)
    ap.add_argument("--reps", default="0:6", help="first:end")
    ap.add_argument("--lens", nargs="+", default=list(hb.LENSES))
    ap.add_argument("--cond", nargs="+", default=["sharp"])
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if args.step == "report":
        return report(args.workers)
    e09.boards()
    jobs = list(product(args.variant, args.lens, args.cond, range(*map(int, args.reps.split(":"))), args.arms))
    with ProcessPoolExecutor(args.workers) as pool:
        for job, _ in zip(jobs, pool.map(run, jobs)):
            print(*job, flush=True)


if __name__ == "__main__":
    main()
