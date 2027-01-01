"""The theorem by enumeration, and controls of the two measurements."""

import csv
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import BITS, H1, HOLE, PROFILES, ROOT, R, image
from linear_response import evaluate as linear_response
from optics import SEEDS, SHAPES, basis
from paired import assignments, evaluate

HERE = Path(__file__).resolve().parent


def test_zero_harmonic_means_half_turn_symmetry():
    """All 65536 words: the theorem, by enumeration."""
    word = np.arange(65536)
    bits = (word[:, None] >> np.arange(16)) & 1
    zero = abs(bits @ np.exp(2j * np.pi * np.arange(16) / 16)) < 1e-10
    assert np.array_equal(zero, word >> 8 == word % 256)
    assert zero.sum() == 256


def test_codebook_is_the_shipped_one():
    rust = (ROOT / "crates/ringgrid/src/marker/codebook.rs").read_text()
    for ident, key in [("CODEBOOK", "base"), ("CODEBOOK_EXTENDED", "extended")]:
        table = rust.split("pub const " + ident + ":")[1].split("];")[0]
        codes = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", table)]
        assert codes == [int(x, 16) for x in PROFILES[key]["codewords"]]
    assert abs(H1).min() > 1e-8


def test_pairs():
    ids = assignments()
    lo, hi = BITS[ids["low"]], BITS[ids["high"]]
    assert np.array_equal(lo.sum(1), hi.sum(1))
    assert np.array_equal(
        (lo != np.roll(lo, 1, 1)).sum(1), (hi != np.roll(hi, 1, 1)).sum(1)
    )
    assert round(abs(H1[ids["low"]]).mean(), 3) == 0.041
    assert round(abs(H1[ids["high"]]).mean(), 3) == 0.212


def test_areas_and_integration():
    for k, (r, w, _) in SHAPES.items():
        area = {
            "plain": np.pi * (R**2 - HOLE**2) / 16,
            "arc": r * w * np.pi / 8,
            "dot_equal": np.pi * w * w,
        }[k]
        computed = basis(32, 0.8, SEEDS[2], k).sum((1, 2)) / (16 / R) ** 2
        np.testing.assert_allclose(computed, area, atol=1e-9, rtol=0)
    for d, s in [(20, 1.6), (32, 0.8)]:
        a = linear_response(d, s, phases=SEEDS[:1])
        b = linear_response(d, s, q=2, phases=SEEDS[:1])
        assert abs(a["rms"] - b["rms"]) < 1e-7


def test_recorded_linear_response():
    with (HERE / "results/linear_response.csv").open() as f:
        rows = {(int(r["d"]), float(r["sigma"])): r for r in csv.DictReader(f)}
    for k, v in linear_response(20, 1.6).items():
        np.testing.assert_allclose(v, float(rows[20, 1.6][k]), rtol=1e-9)


def test_end_to_end():
    ids = np.arange(42)
    for blur in (0.8, 2.4):
        im, t = image(20, 0, 1, 5, ids, "arc", blur)
        for _, err in evaluate(im, t, ids, 20):
            found = np.isfinite(err[:, 0])
            if blur == 0.8:
                assert found.all() and np.sqrt((err**2).sum(1).mean()) < 0.02
            else:
                assert not found.any()
