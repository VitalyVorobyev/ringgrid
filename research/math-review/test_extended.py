"""Analytic controls for the additional synthetic experiments."""

from types import SimpleNamespace

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from boards import N, image
from compare import Q, conic, pair, read_local
from panel import raster, transfer


def test_pair():
    for k in [0, 0.15, -0.31]:
        h = np.array([[0.9, 0.12, 0.17], [0.09, 1.1, -0.12], [k, 0.05, 1]])
        inv = np.linalg.inv(h)
        a, b = [inv.T @ np.diag([1, 1, -v]) @ inv for v in [1, Q]]
        est = pair(3 * a, 0.2 * b)
        assert set(est) == {"eigen", "rank1"}
        for p in est.values():
            np.testing.assert_allclose(p, h[:2, 2], atol=1e-12, rtol=0)


def test_ellipse_convention():
    e = SimpleNamespace(cx=4.0, cy=5.0, angle=0.76, a=2.0, b=1.0)
    o = np.array([0.3, 1])
    c = conic(e, o, 3)
    t = np.arange(20) * 0.4
    z = (e.a * np.cos(t) + 1j * e.b * np.sin(t)) * np.exp(1j * e.angle)
    p = np.c_[(np.c_[z.real + e.cx, z.imag + e.cy] - o) / 3, np.ones_like(t)]
    np.testing.assert_allclose(np.sum(p * (p @ c), axis=1), 0, atol=1e-12)


def test_transfer():
    x = np.arange(-15, 16)
    for w in [0.3, 1.1]:
        weights = transfer(x, np.array([0.17]), w, 0.8).toarray()[:, 0]
        np.testing.assert_allclose(sum(weights), w, atol=1e-12, rtol=0)
        ref = quad(
            lambda u: ndtr((0.5 - u) / 0.8) - ndtr((-0.5 - u) / 0.8),
            0.17 - w / 2,
            0.17 + w / 2,
        )[0]
        np.testing.assert_allclose(weights[15], ref, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        transfer(x, np.arange(-60, 61) * 0.71, 0.71, 0.8) @ np.ones(121),
        1,
        atol=1e-11,
        rtol=0,
    )


def test_shapes():
    a, ta = raster(30, 0, "arc")
    b, tb = raster(30, 0, "equal")
    assert abs(a.sum() / b.sum() - 1) < 0.001 and np.abs(a - b).sum() > 10
    np.testing.assert_array_equal(ta, tb)
    for kind in ["arc", "equal"]:
        im, t = image(32, 0, 1, 7, np.arange(N), kind, 0.8)
        for i in [0, 20, 41]:
            x, y = t[i]
            e = SimpleNamespace(cx=x, cy=y, a=16, b=16, angle=0.7)
            assert read_local(im, e) == i
