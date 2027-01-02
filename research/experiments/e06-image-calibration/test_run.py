"""Checks of the renderer against the exact geometry of e05, and of the calibration start."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import run
from run import hb

CAM = run.camera("strong")
R, T = hb.rot(np.array([0.5, 0.35, 0])), np.array([8.0, -5, 300])
COLS, PITCH = 9, 30.0  # sparse, so that a window holds the whole blurred marker
X = run.board(COLS, COLS, PITCH)
BLUR = 15.0


def moments(image, at):
    """Ink mass, centroid and mean second central moment in a window of 41 px around each point."""
    out = []
    for x, y in np.rint(at).astype(int):
        w = (run.PAPER - image[y - 41 : y + 42, x - 41 : x + 42]) / (run.PAPER - run.INK)
        v, u = np.mgrid[y - 41 : y + 42, x - 41 : x + 42]
        m = w.sum()
        c = np.array([(w * u).sum(), (w * v).sum()]) / m
        out.append((m, *c, (w * ((u - c[0]) ** 2 + (v - c[1]) ** 2)).sum() / m / 2))
    return np.array(out).T


@pytest.fixture(scope="module")
def scene():
    solid = np.zeros((len(X), 16), bool)  # no white sector: the ink is an annulus
    at = hb.project(CAM, R, T, X)
    keep = ((at > 45) & (at < [run.W - 45, run.H - 45])).all(1)
    images = [run.render(CAM, R, T, run.rings(solid, COLS, PITCH), b, np.random.default_rng(1)) for b in (0, BLUR)]
    return keep, at[keep], [moments(g, at[keep]) for g in images]


def annulus(keep):
    outer, inner = (hb.centroid(CAM, R, T, X[keep], r) for r in (run.RO, run.RI))
    q = run.RI**2 / (run.RO**2 - run.RI**2)
    return outer + q * (outer - inner)


def test_sharp_centroid_is_the_exact_one(scene):
    keep, at, (sharp, _) = scene
    exact = annulus(keep)
    assert keep.sum() > 30
    assert np.abs(sharp[1:3].T - exact).max() < 0.005
    assert np.linalg.norm(exact - at, axis=1).max() > 0.1  # the check can see the bias


def test_defocus_adds_the_intended_variance_and_little_centroid_shift(scene):
    keep, _, (sharp, soft) = scene
    sigma = BLUR * np.abs(run.defocus(R, T, X[keep]))
    added = np.sqrt(np.maximum(soft[3] - sharp[3], 0))
    strong = sigma > 1
    assert strong.sum() > 15 and sigma.max() > 3
    # Lens distortion scales the blur in the image; its local scale is the root of the area factor.
    e = 1e-3
    J = np.stack([(hb.project(CAM, R, T, X + e * d) - hb.project(CAM, R, T, X - e * d)) / (2 * e) for d in np.eye(3)[:2]], -1)
    pin = np.r_[CAM[:4], 0, 0, 0, 0]
    P = np.stack([(hb.project(pin, R, T, X + e * d) - hb.project(pin, R, T, X - e * d)) / (2 * e) for d in np.eye(3)[:2]], -1)
    scale = np.sqrt(np.linalg.det(J) / np.linalg.det(P))[keep]
    print(np.c_[sigma * scale, added][strong])
    assert np.allclose(added[strong], (sigma * scale)[strong], rtol=0.05)


def test_worst_visible_marker_has_the_stated_blur():
    a = run.aperture("mild", 1)
    cam, board = run.camera("mild"), run.board()
    worst = [a * np.abs(run.defocus(r, t, board[run.inside(cam, r, t, board)])).max() for r, t in run.views(1)]
    assert max(worst) == pytest.approx(run.WORST)


def test_calibration_minimum_does_not_depend_on_the_start():
    board, rng = run.board(), np.random.default_rng(4)
    V = run.views(2)
    uv = [hb.project(CAM, r, t, board) for r, t in V]
    keep = [((p > 0) & (p < [run.W, run.H])).all(1) for p in uv]
    pts, obs = [board[k] for k in keep], [p[k] + rng.normal(0, 0.1, (k.sum(), 2)) for p, k in zip(uv, keep)]
    a, _ = hb.calibrate(CAM, V, pts, obs, iters=30)
    b, _ = hb.calibrate(CAM + [20, -15, 8, 6, 0.05, -0.05, 1e-3, 1e-3], V, pts, obs, iters=30)
    assert np.abs(a - b).max() < 1e-4


def test_reported_ids_are_the_rendered_ones():
    cam = run.camera("mild")
    r, t = run.views(0)[0]
    g = run.render(cam, r, t, run.rings(run.words(run.COLS * run.ROWS)), 0, np.random.default_rng(0), s=3)
    found = run.detector(run.ringgrid.CircleRefinementMethod.PROJECTIVE_CENTER).detect(np.rint(g).astype(np.uint8))
    true = hb.project(cam, r, t, run.board())
    err = [np.linalg.norm(true[m.id] - m.center) for m in found.detected_markers]
    assert len(err) > 300 and max(err) < 0.3


def test_thin_lens_moves_the_ink_centroid_by_sigma_grad_sigma():
    """Sign and size of the blur gradient, without a detector.

    The view from an off-centre aperture point foreshortens a tilted plane differently, so a
    defocused marker is heavier on its blurrier side: the centroid moves by sigma * grad(sigma).
    """
    pin, blur = np.r_[CAM[:4], 0, 0, 0, 0], 20.0
    at = hb.project(pin, R, T, X)
    sigma = blur * np.abs(run.defocus(R, T, X))
    keep = ((at > 60) & (at < [run.W - 60, run.H - 60])).all(1) & (sigma < 4.5)
    solid = np.zeros((len(X), 16), bool)
    sharp, *soft = (moments(run.render(pin, R, T, run.rings(solid, COLS, PITCH), b, np.random.default_rng(s)), at[keep])[1:3].T
                    for s, b in enumerate((0, blur, blur, blur)))
    field = hb.fields(pin, [(R, T)], X, np.random.default_rng(0))["defocus"][0][keep] / hb.KAPPA * (blur / 15) ** 2
    k = ((np.mean(soft, 0) - sharp) * field).sum() / (field**2).sum()
    print(k)
    assert keep.sum() > 30 and k == pytest.approx(1, abs=0.15)
