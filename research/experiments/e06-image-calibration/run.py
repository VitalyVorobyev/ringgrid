"""Do ringgrid's centre estimators carry the hidden biases of e05 into a calibration?

Steps that can be rerun separately, from the repository root:
    .venv/bin/python research/experiments/e06-image-calibration/run.py render --reps 0:12
    .venv/bin/python research/experiments/e06-image-calibration/run.py detect --reps 0:12
    .venv/bin/python research/experiments/e06-image-calibration/run.py report
    .venv/bin/python research/experiments/e06-image-calibration/run.py control --reps 0:12
    .venv/bin/python research/experiments/e06-image-calibration/run.py model
Images and detections go to tools/out/e06, tables into this folder.
"""

import os

for _v in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.special import ndtr

import ringgrid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "e05-hidden-bias"))
import hidden_bias as hb

OUT = ROOT / "tools/out/e06"
W, H, F = hb.W, hb.H, hb.F
ZF = F * hb.RHO / 20  # mm, focus distance: the nominal board distance of e05
COLS, ROWS = 31, 28
# ringgrid's standard marker (14 mm pitch, edges at 2.624 and 5.376 mm), scaled so that the outer
# edge is e05's disc of 4.8 mm and its pose distribution applies as it is.
SCALE = hb.RHO / 5.376
PITCH, R_LINE, R_SMALL, WIDTH = (SCALE * v for v in (14.0, 4.8, 3.2, 1.152))
RO, RI = R_LINE + WIDTH / 2, R_SMALL - WIDTH / 2  # mm, outer and inner edge
PAPER, INK, NOISE = 180.0, 80.0, 1.5  # grey levels
FLOOR = 0.8  # px, blur of every image
WORST = 3.0  # px, defocus sigma at the worst visible marker of a sequence
SAMPLES = {"sharp": 6, "defocus": 8}  # rays per pixel along each axis
DIAMETER = (22.0, 64.0)  # px, the one range given to the detector for every image
CONDITIONS = ("sharp", "defocus")
WRONG = 1.0  # px, a centre with the right ID but a larger error counts as a wrong position


def words(n):
    table = json.loads((ROOT / "tools/codebook.json").read_text())["profiles"]["base"]["codewords"]
    return np.array([[int(w, 16) >> s & 1 for s in range(16)] for w in table[:n]], bool)


def board(cols=COLS, rows=ROWS, pitch=PITCH):
    """Centred marker positions, row-major like the codebook IDs."""
    u, v = np.meshgrid(np.arange(cols), np.arange(rows))
    xy = np.stack((u.ravel() - (cols - 1) / 2, v.ravel() - (rows - 1) / 2), -1) * pitch
    return np.concatenate((xy, np.zeros((len(xy), 1))), 1)


def camera(lens):
    return np.array([F, F, W / 2 + 7, H / 2 - 5, *hb.LENSES[lens], 4e-4, -3e-4])


def views(rep):
    """The same poses as repetition `rep` of e05."""
    return hb.poses(np.random.default_rng([20270101, rep]))


def inside(cam, R, t, X):
    """Markers whose outer edge is completely in the image."""
    a = np.arange(24) * np.pi / 12
    rim = X[:, None] + RO * np.stack((np.cos(a), np.sin(a), 0 * a), -1)
    p = hb.project(cam, R, t, rim)
    return ((p > 0) & (p < [W - 1, H - 1])).all((1, 2))


def defocus(R, t, X):
    """Signed defocus of a board point, relative to the focus distance."""
    return ZF / (X @ R.T + t)[..., 2] - 1


def aperture(lens, rep):
    """Blur in pixels per unit of relative defocus: WORST at the worst visible marker."""
    cam, X = camera(lens), board()
    return WORST / max(np.abs(defocus(R, t, X[inside(cam, R, t, X)])).max() for R, t in views(rep))


@lru_cache(1)
def corner_rays(cam):
    """Ideal image coordinates of all pixel corners. Bilinear in between: error below 2e-4 px."""
    u, v = np.meshgrid(np.arange(W + 1) - 0.5, np.arange(H + 1) - 0.5)
    r = hb.rays(np.array(cam), np.stack((u.ravel(), v.ravel()), -1))
    return (r[:, :2] / r[:, 2:]).reshape(H + 1, W + 1, 2)


@lru_cache(8)
def kernel(n, s, sigma):
    """Average over the pixel after a Gaussian blur, from s samples per pixel."""
    d = (np.arange(n * s) + 0.5) / s - 0.5
    i, k = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(-5 * s, 6 * s), indexing="ij"))
    j = i * s + k
    i, j = i[(j >= 0) & (j < n * s)], j[(j >= 0) & (j < n * s)]
    w = ndtr((d[j] - i + 0.5) / sigma) - ndtr((d[j] - i - 0.5) / sigma)
    return csr_matrix((w / np.bincount(i, w)[i], (i, j)), (n, n * s), dtype=np.float32)


def past(r, edge, width):
    """Covered part of a sample of the given width around r, beyond the edge."""
    return np.clip((r - edge) / width + 0.5, 0, 1)


def rings(bits, cols=COLS, pitch=PITCH):
    """Printed pattern of coded rings: ink from 0 to 1 at board points x, y in mm."""
    rows = len(bits) // cols

    def ink_at(x, y, width):
        x = (x / pitch + (cols - 1) / 2).astype(np.float32)
        y = (y / pitch + (rows - 1) / 2).astype(np.float32)
        iu, iv = np.rint(x).astype(np.int32), np.rint(y).astype(np.int32)
        x, y = (x - iu) * pitch, (y - iv) * pitch
        r = np.sqrt(x * x + y * y)
        ink = past(r, RI, width) * (1 - past(r, RO, width)) * ((iu >= 0) & (iu < cols) & (iv >= 0) & (iv < rows))
        band = past(r, R_SMALL + WIDTH / 2, width) * (1 - past(r, R_LINE - WIDTH / 2, width))
        k = np.flatnonzero(band * ink)
        word, rk = bits[iv.ravel()[k] * cols + iu.ravel()[k]], r.ravel()[k]
        phase = (np.arctan2(y.ravel()[k], x.ravel()[k]) / (2 * np.pi) + 0.5) * 16
        edge = np.rint(phase).astype(int)  # the nearest border between two sectors
        right = np.clip((phase - edge) * (np.pi / 8) * rk / width.ravel()[k] + 0.5, 0, 1)
        row = np.arange(len(k))
        white = word[row, (edge - 1) % 16] * (1 - right) + word[row, edge % 16] * right
        ink.ravel()[k] *= 1 - band.ravel()[k] * white
        return ink

    return ink_at


def render(cam, R, t, pattern, blur, rng, s=8):
    """Noise-free image. `blur` is the defocus in pixels per unit of relative defocus.

    Every sample is one ray: through the lens distortion, through one point of a Gaussian-weighted
    aperture, bent so that all rays of an image point meet at the focus distance. `pattern(x, y, width)`
    gives the ink of samples of that width at board points, all in mm.
    """
    corner = corner_rays(tuple(cam))
    f = (np.arange(s) + 0.5) / s
    shift = rng.random(2)
    jx = np.arange(W * s)
    out = np.zeros((H, W), np.float32)
    ky, kx = kernel(H, s, FLOOR).tocsc(), kernel(W, s, FLOOR)
    for y0 in range(0, H, 60):
        c = corner[y0 : y0 + 61]
        c = (c[:-1, None] * (1 - f[:, None, None]) + c[1:, None] * f[:, None, None]).reshape(-1, W + 1, 2)
        q = (c[:, :-1, None] * (1 - f[:, None]) + c[:, 1:, None] * f[:, None]).reshape(-1, W * s, 2)
        ox = oy = 0.0
        dx, dy = q[..., 0], q[..., 1]
        if blur:
            # Pairing of pixel and aperture samples: the lattice whose low aperture frequencies alias
            # to the highest pixel frequencies, where the pixel and the floor blur remove them.
            jy = np.arange(y0 * s, y0 * s + len(q))[:, None]
            u = (jx * 0.86202221 + jy * 0.50000956 + shift[0]) % 1
            v = (jx * 0.49999462 + jy * 0.13762004 + shift[1]) % 1
            r = np.sqrt(-2 * np.log(1 - u)) * blur * ZF / F  # mm in the lens plane
            ox, oy = r * np.cos(2 * np.pi * v), r * np.sin(2 * np.pi * v)
            dx, dy = dx - ox / ZF, dy - oy / ZF
        a, b, m = R.T
        z = (m @ t - m[0] * ox - m[1] * oy) / (m[0] * dx + m[1] * dy + m[2])
        px, py, pz = ox + dx * z - t[0], oy + dy * z - t[1], z - t[2]
        x = a[0] * px + a[1] * py + a[2] * pz
        y = b[0] * px + b[1] * py + b[2] * pz
        # A sample on an edge counts by the covered part of its own width, which is about z / F / s.
        ink = pattern(x, y, (z / (F * s)).astype(np.float32))
        out += ky[:, y0 * s : y0 * s + len(q)] @ (kx @ ink.T).T
    return PAPER - (PAPER - INK) * out.astype(float)


def folder(lens, cond, rep):
    return OUT / f"{lens}-{cond}-{rep:02d}"


def render_view(job):
    lens, cond, rep, i = job
    path = folder(lens, cond, rep) / f"{i:02d}.png"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([6, rep, i, list(hb.LENSES).index(lens), CONDITIONS.index(cond)])
    blur = aperture(lens, rep) if cond == "defocus" else 0
    g = render(camera(lens), *views(rep)[i], rings(words(COLS * ROWS)), blur, rng, s=SAMPLES[cond])
    g = np.clip(np.rint(g + rng.normal(0, NOISE, g.shape)), 0, 255).astype(np.uint8)
    Image.fromarray(g).save(path.with_suffix(".tmp"), "PNG")
    path.with_suffix(".tmp").rename(path)


def detector(method):
    target = ringgrid.TargetLayout.coded_rect(PITCH, ROWS, COLS, R_LINE, R_SMALL, WIDTH)
    cfg = ringgrid.DetectConfig(target)
    cfg.scale = ringgrid.FixedScale(ringgrid.MarkerScalePrior(*DIAMETER))
    cfg.circle_refinement = method
    return ringgrid.Detector(cfg)


def lens_model(cam):
    fx, fy, cx, cy, k1, k2, p1, p2 = map(float, cam)
    return ringgrid.CameraModel(
        ringgrid.CameraIntrinsics(fx, fy, cx, cy), ringgrid.RadialTangentialDistortion(k1, k2, p1, p2, 0.0)
    )


FIELDS = ("view", "id", "x", "y", "outer_x", "outer_y", "inner_x", "inner_y", "fallback")


def rows_of(i, result, own_source):
    nan = (np.nan, np.nan)
    for m in result.detected_markers:
        o, n = ((e.cx, e.cy) if e else nan for e in (m.ellipse_outer, m.ellipse_inner))
        yield (i, -1 if m.id is None else m.id, *m.center, *o, *n, m.center_source.kind != own_source)


def calibrate(lens, rep, det, xy):
    """Calibrate from detections (columns view, id) at the centres xy. Starts at the truth."""
    V, X = views(rep), board()
    sel = [det[:, 0] == i for i in range(len(V))]
    sel = [(i, s) for i, s in enumerate(sel) if s.sum() >= 4]
    return hb.calibrate(camera(lens), [V[i] for i, _ in sel], [X[det[s, 1].astype(int)] for _, s in sel],
                        [xy[s] for _, s in sel], iters=30)


def detect_sequence(job):
    lens, cond, rep = job
    path = OUT / f"{lens}-{cond}-{rep:02d}.npz"
    if path.exists():
        return
    images = [np.array(Image.open(folder(*job) / f"{i:02d}.png")) for i in range(hb.VIEWS)]
    M = ringgrid.CircleRefinementMethod
    out = {}
    for name, method, source in (("pc", M.PROJECTIVE_CENTER, "projective_center"), ("ph", M.PHOTOMETRIC, "photometric")):
        d = detector(method)
        out[name] = np.array([r for i, g in enumerate(images) for r in rows_of(i, d.detect(g), source)])
        est, _ = calibrate(lens, rep, *located(out[name]))
        out[name + "_cam"] = est
        out[name + "_lens"] = np.array(
            [r for i, g in enumerate(images) for r in rows_of(i, d.detect_with_mapper(g, lens_model(est)), source)])
    np.savez(path, **out)


def located(det):
    det = det[det[:, 1] >= 0]
    return det, det[:, 2:4]


ARMS = {
    "a outer ellipse": "pc",
    "b two ellipses": "pc",
    "c projective": "pc",
    "d projective + lens": "pc_lens",
    "e photometric": "ph",
    "f photometric + lens": "ph_lens",
    "g noise, size of (c)": "pc",
    "h noise, size of (d)": "pc_lens",
}


def centres(arm, det):
    outer, inner = det[:, 4:6], det[:, 6:8]
    if arm[0] == "a":
        return outer
    if arm[0] == "b":
        return inner + RI**2 / (RO**2 - RI**2) * (inner - outer)
    return det[:, 2:4]


def evaluate(job):
    """All arms of one sequence, on the common and on the own markers; and the count of wrong outputs."""
    lens, cond, rep = job
    cam, V, X = camera(lens), views(rep), board()
    true = np.stack([hb.project(cam, R, t, X) for R, t in V])
    visible = sum(inside(cam, R, t, X).sum() for R, t in V)
    data = np.load(OUT / f"{lens}-{cond}-{rep:02d}.npz")
    sets, rows, wrong = {}, [], []
    for arm, run in ARMS.items():
        raw = data[run]
        det = raw[raw[:, 1] >= 0]
        xy = centres(arm, det)
        ok = np.isfinite(xy).all(1)
        det, xy = det[ok], xy[ok]
        v, i = det[:, 0].astype(int), det[:, 1].astype(int)
        err = np.linalg.norm(xy - true[v, i], axis=1)
        nearest = np.array([np.linalg.norm(true[a] - p, axis=1).argmin() for a, p in zip(v, xy)])
        wrong.append(dict(lens=lens, cond=cond, rep=rep, arm=arm, visible=visible, reported=len(raw), no_id=(raw[:, 1] < 0).sum(),
                          used=len(det), wrong_id=(nearest != i).sum(), wrong_position=((nearest == i) & (err > WRONG)).sum(),
                          fallback=int(det[:, 8].sum()), duplicate=len(det) - len(np.unique(v * len(X) + i)), max_error=err.max()))
        sets[arm] = det, xy, v * len(X) + i
    common = set.intersection(*(set(k) for _, _, k in sets.values()))
    for which in ("common", "own"):
        for arm, (det, xy, key) in sets.items():
            s = np.isin(key, list(common)) if which == "common" else np.ones(len(key), bool)
            d, p, T = det[s], xy[s], true.reshape(-1, 2)[key[s]]
            if arm[0] in "gh":
                rng = np.random.default_rng([66, rep, list(hb.LENSES).index(lens), CONDITIONS.index(cond), which == "own", *([8] if arm[0] == "h" else [])])
                rms = next(r["centre"] for r in rows if r["arm"][0] == {"g": "c", "h": "d"}[arm[0]] and r["markers_of"] == which)
                p = T + rng.normal(0, rms / np.sqrt(2), T.shape)
            e = p - T
            radial = T - cam[2:4]
            est, reproj = calibrate(lens, rep, d, p)
            ray, p95 = hb.ray_error(est, cam)
            rms = np.sqrt((e**2).sum(1).mean())
            rows.append(dict(lens=lens, cond=cond, rep=rep, markers_of=which, arm=arm, points=len(d), centre=rms,
                             median=np.median(np.linalg.norm(e, axis=1)),
                             radial=((e * radial).sum(1) / np.linalg.norm(radial, axis=1)).mean(), reproj=reproj,
                             ray=ray, ray_p95=p95, df=est[0] - cam[0], hidden=1 - (reproj / rms) ** 2))
    return rows, wrong


def control(job):
    """Detect with the true lens: what is left is the estimator's own error, not the calibration's."""
    lens, cond, rep = job
    cam, V, X = camera(lens), views(rep), board()
    M, rows = ringgrid.CircleRefinementMethod, []
    for arm, method, run in (("d", M.PROJECTIVE_CENTER, "pc_lens"), ("f", M.PHOTOMETRIC, "ph_lens")):
        d = detector(method)
        images = (np.array(Image.open(folder(*job) / f"{i:02d}.png")) for i in range(hb.VIEWS))
        true_lens = np.array([r for i, g in enumerate(images) for r in rows_of(i, d.detect_with_mapper(g, lens_model(cam)), "")])
        for source, raw in (("calibrated lens", np.load(OUT / f"{lens}-{cond}-{rep:02d}.npz")[run]), ("true lens", true_lens)):
            det, xy = located(raw)
            T = np.stack([hb.project(cam, R, t, X) for R, t in V])[det[:, 0].astype(int), det[:, 1].astype(int)]
            radial = T - cam[2:4]
            est, reproj = calibrate(lens, rep, det, xy)
            rows.append(dict(lens=lens, cond=cond, rep=rep, arm=arm, source=source, points=len(det),
                             centre=np.sqrt(((xy - T) ** 2).sum(1).mean()),
                             radial=(((xy - T) * radial).sum(1) / np.linalg.norm(radial, axis=1)).mean(),
                             reproj=reproj, ray=hb.ray_error(est, cam)[0], df=est[0] - cam[0]))
    return rows


def lens_pull(lens, modelled):
    """Centre bias of a photometric fit from geometry alone, no image: mean radial and RMS, px.

    ringgrid fits the ring through a local homography: the best one for a 5 x 5 grid seen through the
    lens when there is a lens model. Here only the centre is free, and the four ring edges are matched
    along their normals. The quadratic part of the distortion fits no homography and moves the centre.
    """
    cam, X = camera(lens), board()
    a = np.arange(48) * np.pi / 24
    unit = np.stack((np.cos(a), np.sin(a)), -1)
    edges = (RI, R_SMALL + WIDTH / 2, R_LINE - WIDTH / 2, RO)
    u = np.concatenate([r * unit for r in edges])
    length = np.repeat([RI, edges[1] / 2, edges[2] / 2, RO], len(a)) ** 0.5  # half of the code band is light
    grid = 0.65 * R_LINE * np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)), -1).reshape(-1, 2)
    out = []
    for R, t in views(0)[::3]:
        for m in X[inside(cam, R, t, X)][::7]:
            at = lambda q, k=cam: hb.project(k, R, t, np.c_[m[:2] + q, np.zeros(len(q))])
            seen = at(grid) if modelled else at(grid, np.r_[cam[:4], 0, 0, 0, 0])
            mean, size = seen.mean(0), seen.std()
            g, y = np.c_[grid / RO, np.ones(len(grid))], (seen - mean) / size
            A = np.r_[np.c_[g, 0 * g, -y[:, :1] * g], np.c_[0 * g, g, -y[:, 1:] * g]]
            h = np.linalg.svd(A)[2][-1].reshape(3, 3)
            p = np.c_[np.r_[u, [[0, 0]]] / RO, np.ones(len(u) + 1)] @ h.T
            p = p[:, :2] / p[:, 2:] * size + mean
            turn = at(u + 1e-4 * np.tile(unit[:, ::-1] * [-1, 1], (4, 1))) - at(u)
            n = turn[:, ::-1] * [1, -1] * (length / np.linalg.norm(turn, axis=1))[:, None]
            c = np.linalg.lstsq(n, (n * (at(u) - p[:-1] + p[-1])).sum(1), rcond=None)[0]
            true = at(np.zeros((1, 2)))[0]
            out.append(((c - true) @ (true - cam[2:4]) / np.linalg.norm(true - cam[2:4]), ((c - true) ** 2).sum()))
    radial, square = np.mean(out, 0)
    return radial, square**0.5


def blur_gradient(job):
    """Coefficient k of the pull k * sigma * grad(sigma) that defocus adds to a centre, per arm.

    Regression of the centre change from the sharp to the defocused image of one pose on
    sigma * grad(sigma). e05 assumed KAPPA for it. Also the calibration that e05 predicts from KAPPA.
    """
    lens, rep = job
    cam, V, X = camera(lens), views(rep), board()
    unit = (aperture(lens, rep) / 15) ** 2  # the field of e05 is for 15 px per unit of relative defocus
    field = np.stack(hb.fields(cam, V, X, np.random.default_rng(0))["defocus"]) * unit / hb.KAPPA
    sharp, soft = (np.load(OUT / f"{lens}-{c}-{rep:02d}.npz") for c in CONDITIONS)
    row = dict(lens=lens, rep=rep, aperture=aperture(lens, rep))
    for arm, run in list(ARMS.items())[:-1]:
        at = []
        for data in (sharp, soft):
            p = np.full((len(V), len(X), 2), np.nan)
            p[data[run][:, 0].astype(int), data[run][:, 1].astype(int)] = centres(arm, data[run])
            at.append(p)
        d = at[1] - at[0]
        ok = np.linalg.norm(d, axis=2) < WRONG / 2  # leaves out wrong positions and lost markers
        row["k_" + arm[0]] = (d[ok] * field[ok]).sum() / (field[ok] ** 2).sum()
    seen = [inside(cam, R, t, X) for R, t in V]
    dc, _ = hb.solve(cam, V, [X[k] for k in seen], [hb.KAPPA * f[k] for f, k in zip(field, seen)])
    bias = hb.KAPPA * np.concatenate([f[k] for f, k in zip(field, seen)])
    return row | dict(e05_centre=np.sqrt((bias**2).sum(1).mean()), e05_ray=hb.ray_error(cam + dc, cam)[0], e05_df=dc[0])


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def interval(d, rng):
    """Median of paired differences over sequences with a percentile bootstrap interval."""
    b = np.median(d[rng.integers(len(d), size=(10000, len(d)))], axis=1)
    return (float(np.median(d)), *map(float, np.percentile(b, (2.5, 97.5))))


def report(rows, wrong):
    write(HERE / "sequences.csv", rows)
    write(HERE / "wrong.csv", wrong)
    rng = np.random.default_rng(606)
    diff = []
    for which, lens, cond in product(("common", "own"), hb.LENSES, CONDITIONS):
        cell = [r for r in rows if (r["lens"], r["cond"], r["markers_of"]) == (lens, cond, which)]
        if not cell:
            continue
        reps = len({r["rep"] for r in cell})
        print(f"\n{lens} {cond}, {which} markers, {reps} sequences")
        print(f"{'arm':22}{'points':>7}{'centre':>8}{'median':>8}{'radial':>9}{'reproj':>8}{'hidden':>8}{'ray':>8}{'p95':>8}{'|df|':>7}{'df':>8}   ray minus (c) [95 %]")
        col = lambda arm, k: np.array([r[k] for r in sorted(cell, key=lambda r: r["rep"]) if r["arm"] == arm])
        for arm in ARMS:
            m = {k: float(np.median(col(arm, k))) for k in ("points", "centre", "median", "radial", "reproj", "hidden", "ray", "ray_p95", "df")}
            text = ""
            for k in ("centre", "radial", "reproj", "ray", "ray_p95", "df", "hidden"):
                if arm[0] != "c":
                    d, lo, hi = interval(col(arm, k) - col("c projective", k), rng)
                    diff.append(dict(lens=lens, cond=cond, markers_of=which, arm=arm, quantity=k, difference=d, low=lo, high=hi))
                    if k == "ray":
                        text = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
            print(f"{arm:22}{m['points']:7.0f}{m['centre']:8.4f}{m['median']:8.4f}{m['radial']:+9.4f}{m['reproj']:8.4f}{m['hidden']:8.3f}"
                  f"{m['ray']:8.4f}{m['ray_p95']:8.4f}{np.median(np.abs(col(arm, 'df'))):7.3f}{m['df']:+8.3f}   {text}")
    write(HERE / "differences.csv", diff)
    print(f"\n{'wrong outputs':36}{'visible':>8}{'reported':>9}{'no id':>6}{'used':>7}{'wrong id':>9}{'wrong pos':>10}{'fallback':>9}{'dupl.':>6}{'max err':>8}")
    for lens, cond, arm in product(hb.LENSES, CONDITIONS, list(ARMS)[:-2]):
        g = [r for r in wrong if (r["lens"], r["cond"], r["arm"]) == (lens, cond, arm)]
        if g:
            n = [sum(r[k] for r in g) for k in ("visible", "reported", "no_id", "used", "wrong_id", "wrong_position", "fallback", "duplicate")]
            print(f"{lens:7}{cond:8}{arm:21}{n[0]:8}{n[1]:9}{n[2]:6}{n[3]:7}{n[4]:9}{n[5]:10}{n[6]:9}{n[7]:6}{max(r['max_error'] for r in g):8.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("render", "detect", "report", "control", "model"))
    ap.add_argument("--reps", default="0:12", help="first:end")
    ap.add_argument("--lens", nargs="+", default=list(hb.LENSES))
    ap.add_argument("--cond", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    seqs = list(product(args.lens, args.cond, range(*map(int, args.reps.split(":")))))
    with ProcessPoolExecutor(args.workers) as pool:
        if args.step == "render":
            list(pool.map(render_view, [(*s, i) for s in seqs for i in range(hb.VIEWS)]))
        elif args.step == "detect":
            list(pool.map(detect_sequence, seqs))
        elif args.step == "model":
            for lens, known in product(args.lens, (False, True)):
                print(f"{lens:7}lens model {known!s:6}" + "radial {:+.4f}  rms {:.4f} px".format(*lens_pull(lens, known)))
        elif args.step == "control":
            rows = [r for part in pool.map(control, seqs) for r in part]
            write(HERE / "true_lens.csv", rows)
            for key in product(args.lens, args.cond, "df", ("calibrated lens", "true lens")):
                g = [r for r in rows if (r["lens"], r["cond"], r["arm"], r["source"]) == key]
                print(f"{key[0]:7}{key[1]:8}{key[2]} {key[3]:16}" + "".join(
                    f"{k}{np.median([r[k] for r in g]):+9.4f}  " for k in ("centre", "radial", "reproj", "ray", "df")))
        else:
            done = [s for s in seqs if (OUT / "{}-{}-{:02d}.npz".format(*s)).exists()]
            parts = list(pool.map(evaluate, done))
            report([r for p in parts for r in p[0]], [r for p in parts for r in p[1]])
            pairs = [(l, r) for l, c, r in done if c == "sharp" and (l, "defocus", r) in done]
            rows = list(pool.map(blur_gradient, pairs))
            write(HERE / "blur_gradient.csv", rows)
            rng = np.random.default_rng(607)
            print("\nblur-gradient coefficient [95 %], and what e05 predicts for its coefficient of", hb.KAPPA)
            for lens in args.lens:
                g = [r for r in rows if r["lens"] == lens]
                for k in list(g[0])[2:]:
                    print(f"{lens:7}{k:11}" + "{:+.4f} [{:+.4f}, {:+.4f}]".format(*interval(np.array([r[k] for r in g]), rng)))


if __name__ == "__main__":
    main()
