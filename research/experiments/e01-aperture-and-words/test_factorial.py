"""Consistency of the recorded results, and controls of the display model."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import H1, WORDS, N
from display import raster, transfer
from factor_report import RESULTS, read
from factorial import ARMS, CONDITIONS, SIZES, scores


def test_frozen():
    _, s = scores()
    with (RESULTS / "subset.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([int(r["id"]) for r in rows])
    assert len(set(ids)) == N
    np.testing.assert_array_equal(ids, np.lexsort((np.arange(len(s)), abs(H1), -s))[:N])
    assert all(int(r["hex"], 16) == WORDS[i] for r, i in zip(rows, ids, strict=True))


def test_blocks():
    for name, n, nc in [
        ("main", 32, len(CONDITIONS)),
        ("random", 16, 3),
        ("fixed", 16, 3),
        ("hex", 12, 3),
        ("guard", 24, 3),
    ]:
        count = 203 if name == "hex" else N
        data = read(name)
        groups = defaultdict(list)
        assert len(data) == n * nc * len(SIZES) * 4
        for r in data:
            groups[r["rep"], r["scene"], r["size"]].append(r)
            assert 0 <= r["common"] <= r["ok"] <= r["visible"] <= count
            assert r["common_sse"] <= r["sse"] + 1e-10
            assert r["success"] == int(
                r["anchor"] and r["ok"] > 0 and not (r["wrong"] or r["extra"])
            )
            if not r["size"]:
                assert r["visible"] == count
        for group in groups.values():
            assert [r["arm"] for r in group] == (
                list(ARMS)
                if name != "guard"
                else ["arc_opt", "arc_guard", "equal_opt", "equal_guard"]
            )
            for k in ("visible", "common"):
                assert len({r[k] for r in group}) == 1


def test_missing_center_not_zero():
    with (RESULTS / "factor_summary.csv").open() as f:
        for r in csv.DictReader(f):
            assert bool(r["common_rms"]) == bool(int(r["common"]))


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


def test_equal_area():
    a, ta = raster(30, 0, "arc")
    b, tb = raster(30, 0, "equal")
    assert abs(a.sum() / b.sum() - 1) < 0.001 and np.abs(a - b).sum() > 10
    np.testing.assert_array_equal(ta, tb)
