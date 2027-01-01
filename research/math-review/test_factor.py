"""Dataset consistency tests. Run after the complete factorial sweep."""

import csv
from collections import defaultdict

import numpy as np

from boards import H1, WORDS, N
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
