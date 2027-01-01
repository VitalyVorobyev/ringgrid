"""Small deterministic invariants. No private observations or images."""

import re

import numpy as np

from boards import (
    BITS,
    H1,
    HOLE,
    PROFILES,
    ROOT,
    R,
    assignments,
    evaluate,
    image,
)
from hexcheck import HEX, groups
from isolated import SEEDS, SHAPES, basis
from isolated import evaluate as isolated_cases


def test_codebook_and_phase():
    rust = (ROOT / "crates/ringgrid/src/marker/codebook.rs").read_text()
    for ident, key in [("CODEBOOK", "base"), ("CODEBOOK_EXTENDED", "extended")]:
        table = rust.split("pub const " + ident + ":")[1].split("];")[0]
        codes = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", table)]
        assert codes == [int(x, 16) for x in PROFILES[key]["codewords"]]
    assert abs(H1).min() > 1e-8
    word = np.arange(65536)
    bits = (word[:, None] >> np.arange(16)) & 1
    zero = abs(bits @ np.exp(2j * np.pi * np.arange(16) / 16)) < 1e-10
    assert np.array_equal(zero, word >> 8 == word % 256)
    assert zero.sum() == 256


def test_pairs_and_hex():
    ids = assignments()
    lo, hi = BITS[ids["low"]], BITS[ids["high"]]
    assert np.array_equal(lo.sum(1), hi.sum(1))
    assert np.array_equal(
        (lo != np.roll(lo, 1, 1)).sum(1), (hi != np.roll(hi, 1, 1)).sum(1)
    )
    assert all(len(set(g)) == len(HEX) == 203 for g in groups().values())


def test_areas_and_integration():
    for k in SHAPES:
        r, w, _ = SHAPES[k]
        area = (
            np.pi * (R**2 - HOLE**2) / 16
            if k == "plain"
            else (np.pi * w * w if k.startswith("dot") else r * w * np.pi / 8)
        )
        computed = basis(32, 0.8, SEEDS[2], k).sum((1, 2)) / (16 / R) ** 2
        np.testing.assert_allclose(computed, area, atol=1e-9, rtol=0)
    for d, s in [(20, 1.6), (32, 0.8)]:
        a = list(isolated_cases(d, s, phases=SEEDS[:1]))
        b = list(isolated_cases(d, s, q=2, phases=SEEDS[:1]))
        for x, y in zip(a, b, strict=True):
            assert abs(x["rms"] - y["rms"]) < 1e-7
            assert x["correct"] == y["correct"] and x["wrong"] == y["wrong"]


def test_ellipse_parameter():
    # Project (cos t, sin t) under (x,y)/(1+q*x), whiten the exact ellipse.
    t = np.linspace(-np.pi, np.pi, 1001)
    for q in (0.0, 0.04, 0.2):
        x, y = np.cos(t), np.sin(t)
        u, v = x / (1 + q * x), y / (1 + q * x)
        z = (1 - q * q) * u + q + 1j * np.sqrt(1 - q * q) * v
        np.testing.assert_allclose(abs(z), 1, atol=1e-12, rtol=0)
        err = np.max(abs(np.angle(z * np.exp(-1j * t))))
        assert abs(err - 2 * np.arcsin(q / (1 + np.sqrt(1 - q * q)))) < 2e-6


def test_end_to_end_and_blur():
    ids = np.arange(42)
    for blur in (0.8, 2.4):
        im, t = image(20, 0, 1, 5, ids, "arc", blur)
        results = list(evaluate(im, t, ids, 20, True))
        assert results[0][0]["found"] == 42
        for row, _ in results[1:]:
            assert row["wrong"] == row["extra"] == 0
            if blur == 0.8:
                assert row["found"] == 42 and row["rms"] < 0.02 and row["anchored"]
            else:
                assert not row["anchored"] and row["found"] == 0
