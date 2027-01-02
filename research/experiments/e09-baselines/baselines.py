"""Calibrated rays from rings, discs, ChArUco and PuzzleBoard on the same poses.

From the repository root, with the environment of README.md for the corner boards:
    .venv/bin/python research/experiments/e09-baselines/baselines.py detect --reps 0:12
    tools/out/venv-fixed/bin/python research/experiments/e09-baselines/baselines.py repaired --reps 0:12
    .venv/bin/python research/experiments/e09-baselines/baselines.py evaluate --reps 0:12
    .venv/bin/python research/experiments/e09-baselines/baselines.py report
    .venv/bin/python research/experiments/e09-baselines/baselines.py pull
`detect` renders a sequence, detects it, deletes its images and skips what exists. The ring detections are
those of e06 (tools/out/e06), except arm R3: `repaired` needs the binding of ringgrid e57df4b8 and
renders the ring images of e06 again. Everything else goes to tools/out/e09, tables into this folder.
"""

import argparse
import json
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e06-image-calibration"))
import run as e06  # first: it limits the threads of numpy and ringgrid

import numpy as np
from PIL import Image
from scipy.linalg import solve_triangular

hb = e06.hb
OUT = e06.ROOT / "tools/out/e09"
CT_PYTHON = e06.ROOT / "tools/out/venv-e09/bin/python"
COLS, ROWS, PITCH, RO = e06.COLS, e06.ROWS, e06.PITCH, e06.RO
START = 1.0  # px, largest error of the start position of a disc
WRONG = e06.WRONG
TRIM = 6  # robust sigmas, in the second calibration without gross errors
ARMS = {  # target, column of the positions in its detections
    "R0 rings, projective": "R",
    "R1 rings, projective + lens": "R",
    "R2 rings, photometric + lens": "R",
    "R3 rings, photometric + lens, repaired": "R",
    "D1 discs, centroid": "D",
    "D2 discs, exact model": "D",
    "C1 ChArUco": "C",
    "C2 ChArUco, joint refiner": "C",
    "P1 PuzzleBoard": "P",
    "P2 PuzzleBoard, joint refiner": "P",
}
RING_RUN = {"R0": "pc", "R1": "pc_lens", "R2": "ph_lens"}


# --- printed patterns: ink from 0 to 1 of samples of a given width at board points in mm ---


def discs(cols=COLS, rows=ROWS, pitch=PITCH):
    def ink_at(x, y, width):
        x, y = x / pitch + (cols - 1) / 2, y / pitch + (rows - 1) / 2
        u, v = np.rint(x), np.rint(y)
        r = np.hypot(x - u, y - v) * pitch
        return (1 - e06.past(r, RO, width)) * ((u >= 0) & (u < cols) & (v >= 0) & (v < rows))

    return ink_at


def lattice(cells, size):
    """Ink of square cells of `size` mm around the origin; a sample is a square of its width."""
    rows, cols = cells.shape
    padded = np.pad(cells, 1).astype(np.float32)

    def ink_at(x, y, width):
        x, y = x / size + cols / 2, y / size + rows / 2
        gu, gv = np.rint(x), np.rint(y)  # the nearest grid lines
        right, below = (np.clip((a - g) * size / width + 0.5, 0, 1) for a, g in ((x, gu), (y, gv)))
        u, v = np.clip(gu, 0, cols).astype(int), np.clip(gv, 0, rows).astype(int)
        inside = (gu >= 0) & (gu <= cols) & (gv >= 0) & (gv <= rows)
        top = padded[v, u] * (1 - right) + padded[v, u + 1] * right
        bottom = padded[v + 1, u] * (1 - right) + padded[v + 1, u + 1] * right
        return (top * (1 - below) + bottom * below) * inside

    return ink_at


def puzzle(cells, size, between_cols, between_rows, pitch=PITCH):
    """Squares with a dot of 1/3 pitch on the middle of every inner edge."""
    squares = lattice(cells, size)
    rows, cols = between_rows.shape[0] - 1, between_cols.shape[1] - 1

    def ink_at(x, y, width):
        ink = squares(x, y, width)
        x, y = x / pitch + cols / 2, y / pitch + rows / 2
        for dots, u, v, du, dv in (
            (between_cols, np.rint(x), np.floor(y), 0, 0.5),
            (between_rows, np.floor(x), np.rint(y), 0.5, 0),
        ):
            r = np.hypot(x - u - du, y - v - dv) * pitch
            i, j = np.clip(v, 0, dots.shape[0] - 1).astype(int), np.clip(u, 0, dots.shape[1] - 1).astype(int)
            dot = dots[i, j]
            cover = (1 - e06.past(r, pitch / 6, width)) * (dot >= 0) * (i == v) * (j == u)
            ink = ink * (1 - cover) + dot * cover
        return ink

    return ink_at


@lru_cache(1)
def boards():
    path = OUT / "boards.npz"
    if not path.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        subprocess.run([CT_PYTHON, HERE / "corners.py", "boards", path], check=True)
    return dict(np.load(path))


def pattern(target):
    if target == "D":
        return discs()
    b = boards()
    if target == "C":
        return lattice(b["C"], PITCH / 8)
    return puzzle(b["P"], PITCH / 8, b["P_between_cols"], b["P_between_rows"])


def points(target):
    """Board points of a target, row-major: marker centres, or the inner corners of the squares."""
    return e06.board() if target in "RD" else e06.board(COLS - 1, ROWS - 1)


# --- discs: detector and exact model ---


def paper(image):
    """Grey level of the background."""
    return np.median(image[image > (int(image.min()) + int(image.max())) / 2])


def centroids(image, start, shape=(ROWS, COLS)):
    """Grey centroid of every disc in a window that follows it: the circle inscribed in its cell.

    `start` are rough positions of all discs; their differences give the shape of the window in the
    image. NaN where the window leaves the image.
    """
    p = start.reshape(*shape, 2)
    J = np.stack((np.gradient(p, axis=1), np.gradient(p, axis=0)), -1).reshape(-1, 2, 2) / 2  # half a pitch to px
    ink = paper(image) - image.astype(float)
    H, W = image.shape
    out = np.full(start.shape, np.nan)
    for k, (c, A) in enumerate(zip(start, J)):
        half = np.linalg.norm(A, axis=1) + 1
        inv, soft = np.linalg.inv(A), np.sqrt(abs(np.linalg.det(A)))
        for _ in range(50):
            lo, hi = np.floor(c - half).astype(int), np.ceil(c + half).astype(int) + 1
            if (lo < 0).any() or (hi > [W, H]).any():
                break
            u, v = np.arange(lo[0], hi[0]) - c[0], np.arange(lo[1], hi[1])[:, None] - c[1]
            r = np.hypot(inv[0, 0] * u + inv[0, 1] * v, inv[1, 0] * u + inv[1, 1] * v)
            w = np.clip((1 - r) * soft + 0.5, 0, 1) * ink[lo[1] : hi[1], lo[0] : hi[0]]
            step = np.array([(w * u).sum(), (w * v).sum()]) / w.sum()
            c = c + step
            if np.abs(step).max() < 1e-4:
                out[k] = c
                break
    return out


def disc_jacobian(cam, R, t, X):
    """Derivatives of the disc centroids, columns as in `hb.jacobian`."""
    f = lambda c, r, s: hb.centroid(c, r, s, X, RO)
    cols = []
    for d in np.diag([1e-2] * 4 + [1e-5] * 4):
        cols.append((f(cam + d, R, t) - f(cam - d, R, t)) / (2 * d.max()))
    for d in np.eye(3) * 1e-5:
        cols.append((f(cam, hb.rot(d) @ R, t) - f(cam, hb.rot(-d) @ R, t)) / 2e-5)
    for d in np.eye(3) * 1e-2:
        cols.append((f(cam, R, t + d) - f(cam, R, t - d)) / 2e-2)
    return np.stack([c.ravel() for c in cols], -1)


def disc_model(cam, R, t, X):
    return hb.centroid(cam, R, t, X, RO)


def fit(cam, views, pts, obs, disc=False, iters=30):
    """`hb.calibrate` that also returns the residuals, and with `disc` the one for disc centroids:
    the prediction of an observation is then the centroid of the projected disc.

    The derivatives are those at the start, which is the true camera: the steps depend on them, and
    the stationary point to second order only.
    """
    predict, jacobian = (disc_model, disc_jacobian) if disc else (hb.project, hb.jacobian)
    cam, views, n = cam.copy(), list(views), len(views)
    J = np.zeros((2 * sum(map(len, pts)), 8 + 6 * n))
    at = 0
    for i, ((R, t), X) in enumerate(zip(views, pts)):
        j = jacobian(cam, R, t, X)
        J[at : at + len(j), :8], J[at : at + len(j), 8 + 6 * i : 14 + 6 * i] = j[:, :8], j[:, 8:]
        at += len(j)
    scale = np.linalg.norm(J, axis=0)
    q, r = np.linalg.qr(J / scale)
    residual = lambda: np.concatenate([o - predict(cam, R, t, X) for (R, t), X, o in zip(views, pts, obs)])
    for _ in range(iters):
        d = solve_triangular(r, q.T @ residual().ravel()) / scale
        cam = cam + d[:8]
        views = [(hb.rot(p[:3]) @ R, t + p[3:]) for (R, t), p in zip(views, d[8:].reshape(n, 6))]
        if np.abs(d[:4]).max() < 1e-6:
            break
    return cam, residual()


def rms_of(residuals):
    return np.sqrt((residuals**2).sum(1).mean())


def trimmed(cam, views, pts, obs, residuals, disc):
    """Once more without gross errors: residuals above TRIM robust sigmas, as a user would do."""
    size = np.linalg.norm(residuals, axis=1)
    good = np.split(size < TRIM * np.median(size) / 1.1774, np.cumsum([len(p) for p in pts])[:-1])  # median of a 2D normal error
    good = [g if g.sum() >= 4 else np.ones_like(g) for g in good]
    est, res = fit(cam, views, [p[g] for p, g in zip(pts, good)], [o[g] for o, g in zip(obs, good)], disc)
    return est, rms_of(res), sum((~g).sum() for g in good)


# --- render and detect ---


def view_image(lens, cond, rep, i, ink, cam=None):
    """One view as e06 makes it, with its seeds: the same noise and aperture samples for all targets."""
    rng = np.random.default_rng([6, rep, i, list(hb.LENSES).index(lens), e06.CONDITIONS.index(cond)])
    blur = e06.aperture(lens, rep) if cond == "defocus" else 0
    g = e06.render(e06.camera(lens) if cam is None else cam, *e06.views(rep)[i], ink, blur, rng, s=e06.SAMPLES[cond])
    return np.clip(np.rint(g + rng.normal(0, e06.NOISE, g.shape)), 0, 255).astype(np.uint8)


def detections(target, lens, cond, rep):
    return OUT / f"{target}-{lens}-{cond}-{rep:02d}.npz"


def start_positions(lens, rep, i):
    """True disc centres, each moved by a random offset of up to START px."""
    rng = np.random.default_rng([9, rep, i, list(hb.LENSES).index(lens)])
    at = hb.project(e06.camera(lens), *e06.views(rep)[i], points("D"))
    r, a = START * np.sqrt(rng.random(len(at))), 2 * np.pi * rng.random(len(at))
    return at + r[:, None] * np.stack((np.cos(a), np.sin(a)), -1)


def detect_sequence(job):
    target, lens, cond, rep = job
    path = detections(*job)
    if path.exists():
        return
    ink = pattern(target)
    if target == "D":
        rows = []
        for i in range(hb.VIEWS):
            c = centroids(view_image(lens, cond, rep, i, ink), start_positions(lens, rep, i))
            k = np.flatnonzero(np.isfinite(c).all(1))
            rows.append(np.c_[np.full(len(k), i), k % COLS, k // COLS, c[k], c[k]])
        np.savez(path, rows=np.concatenate(rows))
        return
    find(target, path, (view_image(lens, cond, rep, i, ink) for i in range(hb.VIEWS)))


def find(target, path, images):
    """Corners of the images by calib-targets. The images are written for it and deleted."""
    tmp = OUT / path.stem
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    names = []
    for i, g in enumerate(images):
        names.append(tmp / f"{i:02d}.png")
        Image.fromarray(g).save(names[-1])
    subprocess.run([CT_PYTHON, HERE / "corners.py", "detect", target, path, *names], check=True)
    shutil.rmtree(tmp)


# --- calibrate and compare ---


def observations(lens, cond, rep):
    """arm -> view, point and position of everything it reports with an ID."""
    rings = np.load(e06.OUT / f"{lens}-{cond}-{rep:02d}.npz")
    out = {}
    for arm, target in ARMS.items():
        if target == "R":
            d = np.load(detections("R3", lens, cond, rep))["rows"] if arm[:2] == "R3" else rings[RING_RUN[arm[:2]]]
            d = d[d[:, 1] >= 0]
            v, k, xy = d[:, 0], d[:, 1], d[:, 2:4]
        else:
            d = np.load(detections(target, lens, cond, rep))["rows"]
            first, cols = (0, COLS) if target == "D" else (1, COLS - 1)
            v, k = d[:, 0], np.rint((d[:, 2] - first) * cols + d[:, 1] - first)
            xy = d[:, 5:7] if arm[1] == "2" else d[:, 3:5]
        ok = np.isfinite(xy).all(1)
        out[arm] = v[ok].astype(int), k[ok].astype(int), xy[ok]
    return out


def common_region(obs):
    """arm -> mask of its points in the part of each view that every arm has measured.

    The region consists of board cells: the ring and the disc are measured by all their arms, and so
    are all corners of the cell by all corner arms. A corner belongs to it if at least two of its four
    cells do, so corners reach up to half a pitch further out than the ring centres.
    """
    region = np.ones((hb.VIEWS, ROWS, COLS), bool)
    for arm, (v, k, _) in obs.items():
        if ARMS[arm] in "RD":
            seen = np.zeros(region.shape, bool)
            seen[v, k // COLS, k % COLS] = True
        else:
            corner = np.ones((hb.VIEWS, ROWS + 1, COLS + 1), bool)  # the outline of the board has no corners to miss
            corner[:, 1:-1, 1:-1] = False
            corner[v, k // (COLS - 1) + 1, k % (COLS - 1) + 1] = True
            seen = corner[:, :-1, :-1] & corner[:, 1:, :-1] & corner[:, :-1, 1:] & corner[:, 1:, 1:]
        region &= seen
    n = region.astype(int)
    around = (n[:, :-1, :-1] + n[:, 1:, :-1] + n[:, :-1, 1:] + n[:, 1:, 1:]) >= 2
    return {arm: region[v, k // COLS, k % COLS] if ARMS[arm] in "RD" else around[v, k // (COLS - 1), k % (COLS - 1)]
            for arm, (v, k, _) in obs.items()}


def evaluate(job):
    """Every arm of a sequence, on its own points and in the common region."""
    lens, cond, rep = job
    path = OUT / f"eval-{lens}-{cond}-{rep:02d}.json"
    if path.exists():
        return
    cam, V = e06.camera(lens), e06.views(rep)
    obs, rows, wrong = observations(*job), [], []
    masks = common_region(obs)
    true = {t: np.stack([hb.project(cam, R, s, points(t)) for R, s in V]) for t in "RDCP"}
    in_image = {t: ((true[t] > 0) & (true[t] < [e06.W - 1, e06.H - 1])).all(2).sum() for t in "RDCP"}
    disc_image = np.stack([hb.centroid(cam, R, s, points("D"), RO) for R, s in V])
    for arm, (v, k, xy) in obs.items():
        t = ARMS[arm]
        err = np.linalg.norm(xy - true[t][v, k], axis=1)
        nearest = np.array([np.linalg.norm(true[t][a] - p, axis=1).argmin() for a, p in zip(v, xy)])
        wrong.append(dict(lens=lens, cond=cond, rep=rep, arm=arm, in_image=int(in_image[t]), used=len(v), views=len(np.unique(v)),
                          wrong_id=int((nearest != k).sum()), wrong_position=int(((nearest == k) & (err > WRONG)).sum()),
                          duplicate=len(v) - len(np.unique(v * 1000 + k)), max_error=float(err.max())))
        for which in ("common", "own"):
            m = masks[arm] if which == "common" else np.ones(len(v), bool)
            used = [(i, m & (v == i)) for i in range(len(V)) if (m & (v == i)).sum() >= 4]
            keep = np.concatenate([np.flatnonzero(s) for _, s in used])
            views, pts = [V[i] for i, _ in used], [points(t)[k[s]] for _, s in used]
            at = [xy[s] for _, s in used]
            T = (disc_image if arm.startswith("D2") else true[t])[v[keep], k[keep]]
            e = xy[keep] - T
            disc = arm.startswith("D2")
            est, res = fit(cam, views, pts, at, disc)
            ray, p95 = hb.ray_error(est, cam)
            cut, cut_reproj, dropped = trimmed(cam, views, pts, at, res, disc)
            rms = rms_of(e)
            # What random errors of this size would do: true points plus white noise.
            rng = np.random.default_rng([99, rep, list(ARMS).index(arm), which == "own"])
            noisy = [true[t][i][k[s]] + rng.normal(0, rms / np.sqrt(2), (s.sum(), 2)) for i, s in used]
            white = hb.ray_error(hb.calibrate(cam, views, pts, noisy, iters=30)[0], cam)[0]
            out = T - cam[2:4]
            rows.append(dict(lens=lens, cond=cond, rep=rep, points_of=which, arm=arm, points=len(keep), centre=rms,
                             median=np.median(np.linalg.norm(e, axis=1)),
                             radial=((e * out).sum(1) / np.linalg.norm(out, axis=1)).mean(), reproj=rms_of(res),
                             ray=ray, ray_p95=p95, df=est[0] - cam[0], ray_white=white,
                             dropped=int(dropped), reproj_trim=cut_reproj, ray_trim=hb.ray_error(cut, cam)[0]))
    path.write_text(json.dumps((rows, wrong), default=float))


# --- report ---

METRICS = ("points", "centre", "median", "radial", "reproj", "ray", "ray_p95", "df", "ray_white", "dropped", "reproj_trim", "ray_trim")
REFERENCE = "R1 rings, projective + lens"
RANKED = {  # choices whose order by reprojection error is compared with the order by ray error
    "rings, released": "R0 R1 R2",
    "rings, with the repair": "R0 R1 R2 R3",
    "discs": "D1 D2",
    "ChArUco": "C1 C2",
    "PuzzleBoard": "P1 P2",
    "targets, default estimators": "R1 D2 C1 P1",
    "targets, with the repair": "R3 D2 C1 P1",
    "all arms, pairs of different targets": "R0 R1 R2 R3 D1 D2 C1 C2 P1 P2",
}
MAIN = [("R3", "R1"), ("R3", "D2"), ("R3", "C1"), ("R3", "P1"), ("C1", "C2"), ("P1", "P2")]  # main comparisons
BINS = (0, 150, 300, 450, 600, 850)  # px from the principal point


def ranking(rows):
    """Does the lowest reprojection error belong to the lowest ray error, within and between targets?"""
    out = []
    for which, (name, arms) in product(("common", "own"), RANKED.items()):
        for lens, cond in product(hb.LENSES, e06.CONDITIONS):
            hits, pairs, by_reproj, by_ray = 0, [], [], []
            cell = {}
            for r in rows:
                if (r["points_of"], r["lens"], r["cond"]) == (which, lens, cond) and r["arm"][:2] in arms.split():
                    cell.setdefault(r["rep"], {})[r["arm"][:2]] = r["reproj"], r["ray"]
            for g in cell.values():
                a, b = (min(g, key=lambda arm: g[arm][i]) for i in (0, 1))
                hits += a == b
                by_reproj.append(a)
                by_ray.append(b)
                pairs += [(g[p][0] - g[q][0]) * (g[p][1] - g[q][1]) > 0 for p, q in combinations(g, 2)
                          if p[0] != q[0] or not name.startswith("all")]
            count = lambda names: " ".join(f"{n}:{c}" for n, c in Counter(names).most_common())
            if cell:
                out.append(dict(points_of=which, choice=name, lens=lens, cond=cond, sequences=len(cell), agree=hits,
                                lowest_reproj=count(by_reproj), lowest_ray=count(by_ray), pairs=len(pairs), pairs_in_order=sum(pairs)))
    return out


def comparisons(rows, rng):
    """Paired differences of the ray error for the main comparisons. `open`: the interval includes zero and
    the medians differ by more than 30 %."""
    out = []
    for which, lens, cond, (a, b) in product(("common", "own"), hb.LENSES, e06.CONDITIONS, MAIN):
        ray = {(r["arm"][:2], r["rep"]): r["ray"] for r in rows if (r["points_of"], r["lens"], r["cond"]) == (which, lens, cond)}
        reps = sorted({rep for _, rep in ray})
        x, y = (np.array([ray[arm, rep] for rep in reps]) for arm in (a, b))
        if len(reps):
            d, lo, hi = e06.interval(x - y, rng)
            ma, mb = float(np.median(x)), float(np.median(y))
            undecided = lo <= 0 <= hi and max(ma, mb) > 1.3 * min(ma, mb)
            out.append(dict(points_of=which, lens=lens, cond=cond, first=a, second=b, sequences=len(reps), ray_first=ma, ray_second=mb,
                            difference=d, low=lo, high=hi, first_lower=int((x < y).sum()), open=undecided))
    return out


def corner_pull(target):
    """Mean radial error of the corners by distance from the principal point: with the strong lens, and the
    same views of sequence 0 through a lens with k1 = k2 = 0."""
    path = OUT / f"straight-{target}.npz"
    strong = e06.camera("strong")
    straight = strong * [1, 1, 1, 1, 0, 0, 1, 1]
    if not path.exists():
        find(target, path, [view_image("strong", "sharp", 0, i, pattern(target), straight) for i in range(hb.VIEWS)])
    rows = []
    for name, cam, source in (("strong", strong, detections(target, "strong", "sharp", 0)), ("k1 = k2 = 0", straight, path)):
        d = np.load(source)["rows"]
        T = np.stack([hb.project(cam, R, t, points(target)) for R, t in e06.views(0)])
        T = T[d[:, 0].astype(int), np.rint((d[:, 2] - 1) * (COLS - 1) + d[:, 1] - 1).astype(int)]
        r = T - cam[2:4]
        size = np.linalg.norm(r, axis=1)
        for arm, c in ((target + "1", 3), (target + "2", 5)):
            e = d[:, c : c + 2] - T
            radial, good = (e * r).sum(1) / size, np.linalg.norm(e, axis=1) < WRONG
            for lo, hi in [*zip(BINS, BINS[1:]), (0, BINS[-1])]:
                s = good & (size >= lo) & (size < hi)
                x = radial[s]
                rows.append(dict(lens=name, arm=arm, distance_from=lo, distance_to=hi, corners=int(s.sum()), radial=float(x.mean()),
                                 standard_error=float(x.std() / np.sqrt(len(x)))))
    return rows


def report():
    parts = [json.loads(p.read_text()) for p in sorted(OUT.glob("eval-*.json"))]
    rows, wrong = ([r for p in parts for r in p[i]] for i in (0, 1))
    rng, diff = np.random.default_rng(909), []
    for which, lens, cond in product(("common", "own"), hb.LENSES, e06.CONDITIONS):
        cell = sorted((r for r in rows if (r["lens"], r["cond"], r["points_of"]) == (lens, cond, which)), key=lambda r: r["rep"])
        if not cell:
            continue
        col = lambda arm, key: np.array([r[key] for r in cell if r["arm"] == arm])
        print(f"\n{lens} {cond}, {which}, {len(col(REFERENCE, 'ray'))} sequences")
        print(f"{'':39}" + "".join(f"{m:>10}" for m in METRICS) + "   ray minus R1 [95 %]")
        for arm in ARMS:
            text = ""
            if arm != REFERENCE:
                for key in ("centre", "radial", "reproj", "ray", "ray_p95", "df", "ray_trim"):
                    d, lo, hi = e06.interval(col(arm, key) - col(REFERENCE, key), rng)
                    diff.append(dict(lens=lens, cond=cond, points_of=which, arm=arm, quantity=key, difference=d, low=lo, high=hi))
                    if key == "ray":
                        text = f"   {d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            print(f"{arm:39}" + "".join(f"{np.median(col(arm, m)):10.{0 if m in ('points', 'dropped') else 4}f}" for m in METRICS) + text)
    print(f"\n{'wrong outputs':56}{'in image':>9}{'used':>8}{'share':>7}{'wrong id':>9}{'wrong pos':>10}{'dupl.':>6}{'max err':>9}")
    for lens, cond, arm in product(hb.LENSES, e06.CONDITIONS, ARMS):
        g = [r for r in wrong if (r["lens"], r["cond"], r["arm"]) == (lens, cond, arm)]
        if g:
            n = [sum(r[k] for r in g) for k in ("in_image", "used", "wrong_id", "wrong_position", "duplicate")]
            print(f"{lens:7}{cond:9}{arm:40}{n[0]:9}{n[1]:8}{n[1] / n[0]:7.1%}{n[2]:9}{n[3]:10}{n[4]:6}{max(r['max_error'] for r in g):9.3f}")
    ranks, main = ranking(rows), comparisons(rows, np.random.default_rng(910))
    print(f"\nmain comparisons of the ray error\n{'':38}{'seq.':>5}{'first':>9}{'second':>9}   difference [95 %]{'first lower':>27}")
    for r in main:
        print(f"{r['points_of']:8}{r['lens']:8}{r['cond']:9}{r['first']} - {r['second']:6}{r['sequences']:5}{r['ray_first']:9.4f}{r['ray_second']:9.4f}"
              f"   {r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]{r['first_lower']:10}{'   OPEN' if r['open'] else ''}")
    print("\ndoes the lowest reprojection error belong to the lowest ray error?")
    for r in ranks:
        print(f"{r['points_of']:8}{r['choice']:38}{r['lens']:8}{r['cond']:9}{r['agree']:3} of {r['sequences']:<4}"
              f"pairs in order {r['pairs_in_order']:3} of {r['pairs']:<5}reprojection {r['lowest_reproj']:24} rays {r['lowest_ray']}")
    for name, table in (("sequences", rows), ("differences", diff), ("wrong", wrong), ("comparisons", main), ("ranking", ranks)):
        e06.write(HERE / f"{name}.csv", table)


def detect_repaired(job):
    """Arm R3: the second pass of R2 with the running ringgrid, on the same images and with the same lens."""
    lens, cond, rep = job
    path = detections("R3", *job)
    if path.exists():
        return
    first = np.load(e06.OUT / f"{lens}-{cond}-{rep:02d}.npz")
    ink = e06.rings(e06.words(COLS * ROWS))
    detector = e06.detector(e06.ringgrid.CircleRefinementMethod.PHOTOMETRIC)
    lens_model = e06.lens_model(first["ph_cam"])
    rows = []
    for i in range(hb.VIEWS):
        g = view_image(lens, cond, rep, i, ink)
        if i == 0:  # the same image, and a first pass that the repair did not touch
            again = np.array(list(e06.rows_of(i, detector.detect(g), "photometric")), float)
            assert np.array_equal(again, first["ph"][first["ph"][:, 0] == i], equal_nan=True)
        rows += e06.rows_of(i, detector.detect_with_mapper(g, lens_model), "photometric")
    np.savez(path, rows=np.array(rows, float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("detect", "repaired", "evaluate", "report", "pull"))
    ap.add_argument("--reps", default="0:12", help="first:end")
    ap.add_argument("--lens", nargs="+", default=list(hb.LENSES))
    ap.add_argument("--cond", nargs="+", default=list(e06.CONDITIONS))
    ap.add_argument("--targets", default="DCP")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    reps = range(*map(int, args.reps.split(":")))
    if args.step == "report":
        return report()
    if args.step == "pull":
        with ProcessPoolExecutor(args.workers) as pool:
            rows = [r for part in pool.map(corner_pull, "CP") for r in part]
        for r in rows:
            print("{lens:13}{arm} {distance_from:4}-{distance_to:<4} px {corners:6} {radial:+.4f} +- {standard_error:.4f}".format(**r))
        return e06.write(HERE / "corner_pull.csv", rows)
    cells = list(product(reps, args.lens, args.cond))
    if args.step == "detect":
        step, jobs = detect_sequence, [(t, l, c, r) for r, l, c in cells for t in args.targets]
    elif args.step == "repaired":
        if "venv-fixed" not in e06.ringgrid.__file__:
            sys.exit("run this step with the environment that has the repaired ringgrid, see README.md")
        step, jobs = detect_repaired, [(l, c, r) for r, l, c in cells]
    else:
        step, jobs = evaluate, [(l, c, r) for r, l, c in cells if all(detections(t, l, c, r).exists() for t in ("D", "C", "P", "R3"))]
    with ProcessPoolExecutor(args.workers) as pool:
        for job, _ in zip(jobs, pool.map(step, jobs)):
            print(*job, flush=True)


if __name__ == "__main__":
    main()
