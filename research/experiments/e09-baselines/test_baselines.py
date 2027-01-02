"""Checks of the patterns, the discs and the corner boards, and that e06 still renders what it did."""

import hashlib
import subprocess

import baselines as b
import numpy as np
import pytest
from PIL import Image

e06, hb = b.e06, b.hb
CAM = e06.camera("strong")
needs_boards = pytest.mark.skipif(not b.CT_PYTHON.exists(), reason="needs tools/out/venv-e09, see README.md")


@pytest.mark.parametrize("lens, cond, digest", [
    ("strong", "sharp", "205326c2c15991a63858972eb4d9e8532b1801c899be8cc5aff0c760c549ffa2"),
    ("mild", "defocus", "cd033d6c9b6dbbf9c18889498d13cd88e5d53c3f050b994116f01e385e0c0f50"),
])
def test_ring_images_are_those_of_e06(lens, cond, digest):
    """Digests come from e06 before its renderer took the pattern as an argument."""
    g = b.view_image(lens, cond, 0, 3, e06.rings(e06.words(b.COLS * b.ROWS)))
    assert hashlib.sha256(g.tobytes()).hexdigest() == digest
    stored = e06.OUT / f"{lens}-{cond}-00.npz"
    if stored.exists():  # the ring detections that this experiment reads
        found = e06.detector(e06.ringgrid.CircleRefinementMethod.PROJECTIVE_CENTER).detect(g)
        now = np.array(list(e06.rows_of(3, found, "projective_center")), float)
        then = np.load(stored)["pc"]
        assert np.array_equal(now, then[then[:, 0] == 3], equal_nan=True)


@needs_boards
@pytest.mark.parametrize("target", ["C", "P"])
def test_pattern_is_the_drawing_of_the_library(target):
    png = b.boards()[target + "_png"] < 128
    mm = 25.4 / 150  # the drawing has 150 dpi, 14 mm squares and a margin of 10 mm
    v, u = np.indices(png.shape)
    x = ((u + 0.5) * mm - 10) / 14 - b.COLS / 2
    y = ((v + 0.5) * mm - 10) / 14 - b.ROWS / 2
    ink = b.pattern(target)(x * b.PITCH, y * b.PITCH, np.full(x.shape, 1e-6))
    wrong = (ink > 0.5) != png
    assert 0.4 < png.mean() < 0.7 and wrong.mean() < 1e-3


@needs_boards
@pytest.mark.parametrize("target", ["C", "P", "D"])
def test_wide_samples_see_their_mean_ink(target):
    ink, rng, width = b.pattern(target), np.random.default_rng(1), 0.25
    x, y = rng.uniform(-198, 198, 4000), rng.uniform(-178, 178, 4000)
    o = ((np.arange(40) + 0.5) / 40 - 0.5) * width
    ox, oy = (a.ravel()[:, None] for a in np.meshgrid(o, o))
    fine = ink(x + ox, y + oy, np.full((1600, 4000), 1e-6)).mean(0)
    error = ink(x, y, np.full(4000, width)) - fine
    print(np.abs(error).max(), error.mean())
    assert ((fine > 0.02) & (fine < 0.98)).sum() > 50  # the check sees edges
    assert np.abs(error).max() < 0.06 and abs(error.mean()) < 1e-3


def steep():
    return hb.rot(np.array([0.5, 0.45, 0.0])), np.array([8.0, -5, 290])


def test_disc_model_agrees_with_brute_force():
    """Centroid of all image points whose ray meets the disc, 20 per pixel along each axis."""
    R, t = steep()
    X = b.points("D")
    at = hb.project(CAM, R, t, X)
    exact = hb.centroid(CAM, R, t, X, b.RO)
    seen = np.flatnonzero(((at > 40) & (at < [e06.W - 40, e06.H - 40])).all(1))
    far = seen[np.argsort(-np.linalg.norm(at[seen] - CAM[2:4], axis=1))[:3]]
    for k in [*far, seen[len(seen) // 2]]:
        g = np.arange(-40, 40, 0.05) + 0.025
        uv = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2) + np.round(at[k])
        d = hb.rays(CAM, uv)
        p = d * ((R[:, 2] @ t) / (d @ R[:, 2]))[:, None]
        board = (p - t) @ R
        inside = np.linalg.norm(board[:, :2] - X[k, :2], axis=1) < b.RO
        assert np.linalg.norm(uv[inside].mean(0) - exact[k]) < 1e-3
    assert np.linalg.norm(exact[far] - at[far], axis=1).min() > 0.05  # the bias it has to model


def test_centroid_detector_finds_the_model_centroid_from_any_start():
    R, t = steep()
    X = b.points("D")
    at, exact = hb.project(CAM, R, t, X), hb.centroid(CAM, R, t, X, b.RO)
    g = np.rint(e06.render(CAM, R, t, b.discs(), 0, np.random.default_rng(0), s=6)).astype(np.uint8)
    found = [b.centroids(g, at + d) for d in ([0, 0], [0.7, -0.7])]
    ok = np.isfinite(found).all((0, 2))
    assert ok.sum() > 300
    assert np.abs(found[0] - found[1])[ok].max() < 2e-3
    error = (found[0] - exact)[ok]
    print(error.mean(0), error.std(0), np.abs(error).max())
    assert np.abs(error.mean(0)).max() < 1e-3 and np.abs(error).max() < 0.02


def test_disc_calibration_removes_the_bias_and_does_not_depend_on_the_start():
    V, X, rng = e06.views(0)[:8], b.points("D")[::5], np.random.default_rng(0)
    keep = [e06.inside(CAM, R, t, X) for R, t in V]
    pts = [X[k] for k in keep]
    clean = [hb.centroid(CAM, R, t, x, b.RO) for (R, t), x in zip(V, pts)]
    est, res = b.fit(CAM, V, pts, clean, disc=True)
    assert np.abs(res).max() < 1e-6 and np.abs(est - CAM).max() < 1e-5
    noisy = [c + rng.normal(0, 0.01, c.shape) for c in clean]
    here, _ = b.fit(CAM, V, pts, noisy, disc=True)
    there, _ = b.fit(CAM + [3, -3, 2, 2, 0.01, -0.01, 1e-4, 1e-4], V, pts, noisy, disc=True)
    assert np.abs(here - there).max() < 1e-3
    assert hb.ray_error(hb.calibrate(CAM, V, pts, clean)[0], CAM)[0] > 0.01  # centroids taken for centres


def test_fit_is_the_calibration_of_e05_and_trimming_drops_the_gross_errors():
    V, X, rng = e06.views(1), b.points("C"), np.random.default_rng(0)
    at = [hb.project(CAM, R, t, X) for R, t in V]
    keep = [((p > 0) & (p < [e06.W, e06.H])).all(1) for p in at]
    pts = [X[k] for k in keep]
    obs = [p[k] + rng.normal(0, 0.03, (k.sum(), 2)) for p, k in zip(at, keep)]
    here, res = b.fit(CAM, V, pts, obs)
    there, rms = hb.calibrate(CAM, V, pts, obs, iters=30)
    assert np.abs(here - there).max() < 1e-4 and b.rms_of(res) == pytest.approx(rms, abs=1e-8)
    spoilt = [o.copy() for o in obs]
    spoilt[3][:5] += 2.0
    _, res = b.fit(CAM, V, pts, spoilt)
    cut, _, dropped = b.trimmed(CAM, V, pts, spoilt, res, False)
    assert 5 <= dropped < 10 and np.abs(cut - here).max() < 0.05


def test_common_region():
    every = {"R": b.COLS * b.ROWS, "D": b.COLS * b.ROWS, "C": (b.COLS - 1) * (b.ROWS - 1), "P": (b.COLS - 1) * (b.ROWS - 1)}
    obs = {}
    for arm, t in b.ARMS.items():
        v, k = (a.ravel() for a in np.indices((hb.VIEWS, every[t])))
        obs[arm] = v, k, None
    assert all(m.all() for m in b.common_region(obs).values())
    v, k, _ = obs["C1 ChArUco"]
    lost = (v == 2) & (k == 5 * (b.COLS - 1) + 7)  # corner between rows 5, 6 and columns 7, 8
    obs["C1 ChArUco"] = v[~lost], k[~lost], None
    masks = b.common_region(obs)
    gone = np.flatnonzero(~masks["D1 discs, centroid"]) - 2 * every["D"]
    assert sorted(gone) == [5 * b.COLS + 7, 5 * b.COLS + 8, 6 * b.COLS + 7, 6 * b.COLS + 8]
    assert masks["C1 ChArUco"].all()
    assert np.flatnonzero(~masks["P1 PuzzleBoard"]).tolist() == [2 * every["P"] + 5 * (b.COLS - 1) + 7]


@needs_boards
@pytest.mark.parametrize("target", ["C", "P"])
def test_corner_detector_shares_our_positions_and_pixel_centre(target, tmp_path):
    pin, t = np.r_[CAM[:4], 0, 0, 0, 0], np.array([3.3, -2.2, 430.0])  # frontal, the whole board in the image
    g = np.rint(e06.render(pin, np.eye(3), t, b.pattern(target), 0, np.random.default_rng(0), s=6)).astype(np.uint8)
    Image.fromarray(g).save(tmp_path / "view.png")
    subprocess.run([b.CT_PYTHON, b.HERE / "corners.py", "detect", target, tmp_path / "out.npz", tmp_path / "view.png"], check=True)
    d = np.load(tmp_path / "out.npz")["rows"]
    X = b.points(target)
    k = np.rint((d[:, 2] - 1) * (b.COLS - 1) + d[:, 1] - 1).astype(int)
    assert sorted(k) == list(range(len(X)))  # every inner corner of the board, once
    for column in (3, 5):  # default and joint refiner
        error = d[:, column : column + 2] - hb.project(pin, np.eye(3), t, X)[k]
        assert np.abs(error).max() < 0.05 and np.abs(error.mean(0)).max() < 0.001
