"""Helpers of ``run_sparse_sparsity_study``: window geometry, scoring, statistics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

study = pytest.importorskip("run_sparse_sparsity_study")


def test_window_sizes_span_k_to_6k_without_repeats():
    assert study.window_sizes(1) == [2, 3, 4, 6]
    assert study.window_sizes(3) == [3, 5, 6, 9, 12, 18]
    assert study.window_sizes(4) == [4, 6, 8, 12, 16, 24]


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("tilt", [0.0, 25.0])
def test_view_homography_centres_the_window_at_the_requested_scale(mirror, tilt):
    scale, side = 3.125, 400
    centre = (123.0, -45.0)
    H = study.view_homography(centre, side, scale, 37.0, tilt, 80.0, mirror)

    def project(p):
        v = H @ np.array([p[0], p[1], 1.0])
        return v[:2] / v[2]

    assert project(centre) == pytest.approx([side / 2, side / 2], abs=1e-9)
    # One mm along the board axes moves the image by ~scale px at the centre.
    step = project((centre[0] + 1e-3, centre[1])) - project(centre)
    assert np.linalg.norm(step) / 1e-3 == pytest.approx(scale, rel=0.1)
    # Mirroring reverses orientation; a tilted plane view alone does not.
    J = (H[:2, :2] - np.outer(project(centre), H[2, :2]))
    assert (np.linalg.det(J) < 0) == mirror


def test_corner_window_has_its_edge_half_a_cell_beyond_the_first_cell():
    bounds = (0.0, 0.0, 100.0, 100.0)
    side = 5 * study.cell_side_mm("rect")
    cx, cy = study.window_centre(bounds, side, "rect", (0.0, 1.0))
    half = 0.5 * study.cell_side_mm("rect")
    assert cx - side / 2 == pytest.approx(0.0 - half)
    assert cy + side / 2 == pytest.approx(100.0 + half)
    mid = study.window_centre(bounds, side, "rect", (0.5, 0.5))
    assert mid == pytest.approx((50.0, 50.0))


def test_hex_cell_side_gives_a_window_with_about_n_squared_cells():
    spec = study.target_spec("hex", 1, 40, 35, "extended")
    cells = study.generate_cells(spec["lattice"])
    side = 10 * study.cell_side_mm("hex")
    xs = np.array([c[2] for c in cells])
    ys = np.array([c[3] for c in cells])
    cx, cy = xs.mean(), ys.mean()
    inside = (abs(xs - cx) <= side / 2) & (abs(ys - cy) <= side / 2)
    assert inside.sum() == pytest.approx(100, rel=0.15)


def test_wilson_interval_brackets_the_proportion():
    lo, hi = study.wilson(10, 10)
    assert hi == pytest.approx(1.0) and 0.65 < lo < 0.75
    lo, hi = study.wilson(0, 0)
    assert (lo, hi) == (0.0, 1.0)
    lo, hi = study.wilson(50, 100)
    assert lo < 0.5 < hi and hi - lo < 0.22


def test_count_coded_matches_the_period_rule():
    spec = study.target_spec("rect", 3, 10, 10, "base")
    assert study.count_coded(spec) == (100, 16)  # ceil(10 / 3)^2
    spec = study.target_spec("rect", 1, 10, 10, "base")
    assert study.count_coded(spec) == (100, 100)


# A ringgrid (>= 0.20) result's board frame for an anchored view.
ABSOLUTE = {"kind": "absolute", "complete": False}


def _gt(side=200):
    cells = [
        {"u": 0, "v": 0, "id": 5, "true_image_center": [50.0, 50.0], "visible": True},
        {"u": 1, "v": 0, "true_image_center": [100.0, 50.0], "visible": True},
        # Centre inside the frame but the marker is cut by the border.
        {"u": 2, "v": 0, "true_image_center": [198.0, 50.0], "visible": True},
    ]
    return {"cells": cells, "lattice": {"kind": "rect"}}


def _marker(xy, grid_coord=None, id_=None):
    m = {"center": list(xy)}
    if grid_coord is not None:
        m["grid_coord"] = list(grid_coord)
    if id_ is not None:
        m["id"] = id_
    return m


def test_score_view_counts_correct_labels_and_visible_cells():
    pred = {"board_frame": ABSOLUTE, "detected_markers": [
        _marker((50, 50), (0, 0), 5), _marker((100, 50), (1, 0))]}
    s = study.score_view(_gt(), pred, 200, 15.0)
    assert s["n_vis"] == 2 and s["n_vis_coded"] == 1  # the cut cell is not counted
    assert s["n_labelled"] == 2 and s["n_ident_coded"] == 1
    assert s["n_wrong"] == 0


def test_score_view_flags_wrong_id_and_spurious_labelled_detection():
    pred = {"board_frame": ABSOLUTE, "detected_markers": [
        _marker((50, 50), (0, 0), 6),  # wrong ID on a coded cell
        _marker((100, 50), (1, 0)),
        _marker((150, 150), (3, 3), 9),  # nothing there, yet labelled
    ]}
    s = study.score_view(_gt(), pred, 200, 15.0)
    assert s["n_spurious"] == 1
    assert s["n_wrong"] == 2


def test_score_view_unanchored_view_reports_no_labels():
    pred = {"board_frame": None, "detected_markers": [_marker((50, 50)), _marker((100, 50))]}
    s = study.score_view(_gt(), pred, 200, 15.0)
    assert not s["anchored"] and s["n_labelled"] == 0 and s["n_wrong"] == 0


def _rec(k, n, anchored, kind="rect"):
    return {"kind": kind, "k": k, "n": n, "anchored": anchored, "n_vis": 10,
            "n_vis_coded": 3, "n_ident_coded": 3 if anchored else 0,
            "n_labelled": 10 if anchored else 0, "n_wrong": 0}


def test_min_window_needs_every_larger_window_to_pass_with_enough_views():
    recs = ([_rec(2, 4, True)] * 10 + [_rec(2, 4, False)] * 20      # 33 %
            + [_rec(2, 6, True)] * 30                               # 100 %
            + [_rec(2, 8, True)] * 25 + [_rec(2, 8, False)] * 2)    # 93 %: fails
    assert study.min_window(recs, "rect", 2) is None
    recs = [r for r in recs if r["n"] != 8]
    n, s = study.min_window(recs, "rect", 2)
    assert n == 6 and s["n"] == 30
    # Too few views: no conclusion.
    assert study.min_window([_rec(3, 5, True)] * (study.MIN_N - 1), "rect", 3) is None
