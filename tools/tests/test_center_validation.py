"""Check matching, paired coverage and the distorted validation renderer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_center_accuracy import MODES, by_tilt, score, summarize
from gen_center_validation import CAMERA
from gen_synth import distort_pixel, undistort_pixel


def test_camera_round_trip():
    for x, y in [(0, 479), (240, 240), (431.3, 25.7)]:
        u, v = undistort_pixel(CAMERA, np.asarray(x), np.asarray(y))
        np.testing.assert_allclose(
            distort_pixel(CAMERA, u, v), [x, y], atol=1e-5, rtol=0
        )


def test_paired_coverage():
    gt = {
        "markers": [
            {"id": i, "visible": True, "true_image_center": [30 * i, 0]}
            for i in range(4)
        ]
    }
    preds = [{"id": i, "center": [30 * i, 0]} for i in range(4)]
    for m in preds:
        m["center_source"] = {"kind": "projective_center"}
    left = score(gt, preds, "projective-center")
    right = score(
        gt,
        [
            {"id": 0, "center": [3, 0]},
            preds[0],
            {"id": 3, "center": [30, 0]},
            {"center": [60, 0]},
        ],
        "projective-center",
    )
    result = summarize([(left, right)] * (2 * len(MODES)), 2)["calibrated"]
    assert result["common"] == 2
    assert result["coverage"] == {
        "visible": [8, 8],
        "correct": [8, 2],
        "wrong": [0, 2],
        "unmatched": [0, 2],
        "unlabelled": [0, 2],
        "fallback": [0, 0],
    }
    assert result["condition_coverage"] == [result["coverage"]]
    assert result["rms_px"] == result["delta_ci95_px"] == [0, 0]


def test_roll_aligned_bias_and_empty_tilt():
    pair = [({1: [1, 0]}, []), ({1: [0, 0]}, [])]
    empty = [({}, []), ({}, [])]
    h = [[0, -2, 0], [2, 0, 0], [0, 0, 1]]
    rows = by_tilt([pair, empty], [{"tilt_deg": t, "homography": h} for t in (15, 45)])
    assert rows[15]["signed_mean_px"] == [-1, 0]
    assert rows[45] == {"common": 0, "images_without_pairs": 1}
