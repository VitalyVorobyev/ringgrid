"""Checks of the tilted projection, its Jacobian and the calibrations."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import camera_models as cm
from camera_models import hb

R, T = hb.rot(np.array([0.5, -0.3, 0.2])), np.array([12.0, -8, 290])
RICH = [0.05, 0.03, -0.02, 0.01]  # k3 to k6


def camera(tilt=(0, 0), rich=(0, 0, 0, 0)):
    cam = cm.true_camera("strong", tilt)
    cam[8:12] = rich
    return cam


def test_no_tilt_is_the_camera_of_e05():
    cam = camera()
    assert np.array_equal(hb.project(cam, R, T, cm.board()), hb.project(cam[:8], R, T, cm.board()))
    assert np.array_equal(hb.rays(cam, hb.GRID), hb.rays(cam[:8], hb.GRID))


@pytest.mark.parametrize("tilt", [(10, 0), (0, 10), (10, 10), (-5, 2)])
def test_tilted_projection_meets_a_tilted_plane(tilt):
    """Intersect each ray with a plane through (0, 0, 1) and read the point in the axes of that plane."""
    cam = camera(tilt)
    a, b = np.deg2rad(tilt)
    Q = hb.rot(np.array([0, -b, 0])) @ hb.rot(np.array([-a, 0, 0]))  # lens frame to sensor frame
    X = cm.board()[::7]
    p = X @ R.T + T
    x = np.c_[hb.distort(p[:, :2] / p[:, 2:], cam[4:]), np.ones(len(p))]
    for ray, uv in zip(x, hb.project(cam, R, T, X)):
        u, v, _ = np.linalg.solve(np.stack((Q[0], Q[1], -ray), 1), [0, 0, -1])
        assert np.allclose(uv, [u, v] * cam[:2] + cam[2:4], atol=1e-9)


def test_jacobian_of_the_full_camera():
    """Camera columns against the complex step, which has no truncation error; pose columns against a smaller step."""
    cam, X = camera((10, 5), RICH), cm.board()
    J = hb.jacobian(cam, R, T, X)
    for i in range(len(cam)):
        c = cam.astype(complex)
        c[i] += 1e-30j
        assert np.allclose(J[:, i], hb.project(c, R, T, X).imag.ravel() / 1e-30, rtol=1e-6, atol=1e-5)
    for i, d in enumerate(np.eye(3)):
        turn = (hb.project(cam, hb.rot(2e-5 * d) @ R, T, X) - hb.project(cam, hb.rot(-2e-5 * d) @ R, T, X)) / 4e-5
        move = (hb.project(cam, R, T + 1e-2 * d, X) - hb.project(cam, R, T - 1e-2 * d, X)) / 2e-2
        assert np.allclose(J[:, 14 + i], turn.ravel(), rtol=1e-5, atol=1e-3)
        assert np.allclose(J[:, 17 + i], move.ravel(), rtol=1e-5, atol=1e-5)


def test_rays_invert_the_tilted_projection():
    cam = camera((10, 10), RICH)
    assert np.allclose(hb.project(cam, np.eye(3), np.zeros(3), hb.rays(cam, hb.GRID)), hb.GRID, atol=1e-6)


@pytest.mark.parametrize("case", [c for c in cm.CASES if c != "D k2 left out"])
def test_exact_points_return_the_true_camera(case):
    tilt, B, _ = cm.CASES[case]
    cam, views, pts, uv, *_ = cm.scene("strong", tilt, 0)
    off = B @ (B.T @ np.array([3, 3, 2, -2, 5e-3, -5e-3, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 5e-3, -5e-3]))
    est, _, res, _ = cm.calibrate(cam + off, views, pts, uv, B)
    assert hb.ray_error(est, cam)[0] < 1e-5 and cm.rms(res) < 1e-6
    if "k4" not in case:  # there the parameters themselves are barely determined
        assert np.abs(est - cam).max() < 1e-4


def test_all_six_radial_terms_are_degenerate_for_a_polynomial_lens():
    """(1 + k1 r2 + k2 r4)(1 + a r2) / (1 + a r2) is the same lens for every a."""
    cam, a = camera(), 0.1
    k1, k2 = cam[4:6]
    same = cam.copy()
    same[[4, 5, 8, 9]] = k1 + a, k2 + a * k1, a * k2, a
    X = cm.board()
    assert np.allclose(hb.project(same, R, T, X), hb.project(cam, R, T, X), atol=1e-9)
