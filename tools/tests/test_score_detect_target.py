"""Sparse-target identity scoring in ``score_detect_target``."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import score_detect_target as sdt  # noqa: E402


def _gt(cells):
    return {
        "lattice": {"kind": "rect"},
        "codebook_profile": "base",
        "codebook_base_n": 893,
        "code_period": 2,
        "cells": [
            {"u": u, "v": 0, "visible": True, "true_image_center": [10.0 * u, 0.0],
             "board_xy_mm": [u, 0.0], **({"id": i} if i is not None else {})}
            for u, i in cells
        ],
    }


def _pred(u, ident):
    return {"center": [10.0 * u, 0.0], "id": ident, "grid_coord": [u, 0]}


def _score(gt, markers):
    return sdt.score(gt, {"board_frame": {"kind": "absolute", "complete": False}, "detected_markers": markers}, 4.0)


def test_sparse_scoring_counts_coded_ids_and_plain_violations() -> None:
    gt = _gt([(0, 5), (1, None), (2, 6), (3, None)])
    good = _score(gt, [_pred(0, 5), _pred(1, None), _pred(2, 6), _pred(3, None)])
    assert (good["id_accuracy"], good["n_id_wrong"]) == (1.0, 0)
    assert (good["n_matched_coded"], good["n_matched_plain"]) == (2, 2)
    assert good["coord_accuracy"] == 1.0

    bad = _score(gt, [_pred(0, 5), _pred(1, 7), _pred(2, 9), _pred(3, None)])
    assert bad["id_accuracy"] == 0.5  # coded cells only: one of two
    assert bad["n_plain_id_violations"] == 1
    assert bad["n_id_wrong"] == 2  # one wrong coded ID + one ID on a plain cell


def test_fully_coded_scoring_has_no_sparse_keys() -> None:
    gt = _gt([(0, 5), (1, 6)])
    del gt["code_period"]
    result = _score(gt, [_pred(0, 5), _pred(1, 6)])
    assert result["id_accuracy"] == 1.0
    assert "n_plain_id_violations" not in result
