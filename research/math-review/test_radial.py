"""Reference quadrature and geometry invariants for the isolated marker."""

import math

import numpy as np

from boards import BITS, WORDS
from isolated import polar
from radial import BASE, center, lattice, optical, read
from radial_check import TEST, refine, render


def test_grid():
    for n in [12, 48, 96]:
        x = lattice(n)
        assert len(x) == math.comb(n - 1, 3)
        w = np.diff(np.c_[np.zeros(len(x)), x, np.ones(len(x))], axis=1)
        assert np.all(w > 0)
        np.testing.assert_allclose(w.sum(1), 1)
        assert np.isclose(w[:, 1], w[:, 3]).sum() == (n // 2 - 1) ** 2


def test_angular_quadrature():
    for d, s, b, c in [
        (20, 1.6, 0.71, 0.83),
        (40, 1.6, 0.87, 0.96),
        (32, 1.2, 0.01, 0.99),
    ]:
        z, w = polar(b * d / 2, c * d / 2, np.pi / 16, 64, 48)
        p = (b + c) * d / 4 * np.exp(1j * np.arange(16) * np.pi / 8)
        exact = np.exp(-0.5 * (abs(p[:, None] - z) / s) ** 2) @ w / (2 * np.pi * s * s)
        model = optical(np.array([[b, c]]), d, s)[0, 0]
        np.testing.assert_allclose(exact, model, atol=2e-5, rtol=0)


def test_radial_bounds():
    bias, noise, valid = center(BASE[None], 20, 1.6)
    assert valid.all() and (bias > 0).all() and (noise > 0).all()
    g, b = read(BITS[None].astype(float))
    assert g[0] == 1 and b[0] == 0


def test_phase_blind():
    im, t = render(BASE, 2, 0)
    d, tilt, *_ = TEST[2]
    p, dec = refine(im, t + 0.3, BASE, d, tilt)
    assert np.mean(dec == np.arange(len(WORDS))) > 0.99
    assert np.sqrt(np.mean(((p - t) ** 2).sum(1))) < 0.02


def test_joint_weights():
    from radial_final import weight
    from radial_joint import compute

    x = np.array([BASE, [0.62, 0.73, 0.87], [0.31, 0.45, 0.93]])
    metrics, w = compute(x)
    np.testing.assert_array_equal(w, [weight(v) for v in x])
    np.testing.assert_allclose(
        metrics[:, 2] ** 2, metrics[:, 0] ** 2 + metrics[:, 1] ** 2
    )
