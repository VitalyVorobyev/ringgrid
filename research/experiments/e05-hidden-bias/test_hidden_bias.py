"""Checks of the experiment itself and of the closed form for the distortion pull."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import hidden_bias as hb

CAM = np.array([hb.F, hb.F, 647.0, 475.0, -0.35, 0.12, 4e-4, -3e-4])


def scene(seed=3):
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(-9, 10) * 12.0, np.arange(-7, 8) * 12.0), -1).reshape(-1, 2)
    X = np.concatenate((g, np.zeros((len(g), 1))), 1)
    views = hb.poses(rng)
    return views, [X] * len(views), [hb.project(CAM, R, t, X) for R, t in views]


def test_exact_points_return_the_true_camera():
    views, pts, uv = scene()
    start = CAM + [5, -4, 3, -2, 0.01, -0.01, 1e-4, 1e-4]
    est, rms = hb.calibrate(start, views, pts, uv)
    assert np.abs(est - CAM).max() < 1e-5 and rms < 1e-7
    assert hb.ray_error(est, CAM)[0] < 1e-5


def test_ray_error_ignores_a_common_rotation_only():
    assert hb.ray_error(CAM, CAM)[0] < 1e-9
    longer = CAM + [1.2, 1.2, 0, 0, 0, 0, 0, 0]
    assert hb.ray_error(longer, CAM)[0] > 0.1


@pytest.mark.parametrize("n,c", [(1, 3.0), (2, 9.0)])
def test_pull_of_a_radial_term_is_the_next_lower_radial_term(n, c):
    """Centroid shift of x r^(2n) over a disc of radius R is 3/2 n (n + 1) R^2 x r^(2n - 2)."""
    k, R = 1e-4, 1e-2
    cam = np.array([1, 1, 0, 0, k if n == 1 else 0, k if n == 2 else 0, 0, 0], float)
    X = np.array([[0.3, 0.0, 0], [0.2, -0.35, 0], [-0.1, 0.25, 0]])
    eye, t = np.eye(3), np.array([0, 0, 1.0])
    # The quadrature derivative step must be small against the disc.
    shift = hb.centroid(cam, eye, t, X, R) - hb.project(cam, eye, t, X)
    r2 = (X[:, :2] ** 2).sum(1, keepdims=True)
    expected = c * k * R**2 * X[:, :2] * r2 ** (n - 1)
    assert np.allclose(shift, expected, rtol=3e-3, atol=1e-15)  # components of 1e-9, rounding of 1e-19


def test_two_rims_cancel_the_pull_to_fourth_order():
    X = np.array([[40.0, 30.0, 0], [-60.0, 20.0, 0]])
    R, t = hb.rot(np.array([0.6, 0.2, 0])), np.array([5.0, 0, 280])
    true = hb.project(CAM, R, t, X)
    left = []
    for s in (1.0, 0.5):
        i, o = (hb.centroid(CAM, R, t, X, s * r) for r in (hb.RHO_IN, hb.RHO))
        k = hb.RHO_IN**2 / (hb.RHO**2 - hb.RHO_IN**2)
        left.append(np.linalg.norm(i + k * (i - o) - true, axis=1))
    assert np.allclose(left[0] / left[1], 16, rtol=0.1)


def test_blur_of_a_defocused_plane_is_affine_in_the_ideal_image():
    R, t = hb.rot(np.array([0.5, 0.3, 0])), np.array([10.0, -5, 300])
    g = np.stack(np.meshgrid(np.arange(-5, 6) * 10.0, np.arange(-5, 6) * 10.0), -1).reshape(-1, 2)
    P = np.concatenate((g, np.zeros((len(g), 1))), 1) @ R.T + t
    A = np.concatenate((P[:, :2] / P[:, 2:], np.ones((len(g), 1))), 1)
    _, res, _, _ = np.linalg.lstsq(A, 1 / P[:, 2], rcond=None)
    assert res.max() < 1e-20
