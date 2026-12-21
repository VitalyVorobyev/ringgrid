"""Check the conic metadata separately from projected point ground truth."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gen_synth import fit_ellipse_from_points


def test_translated_rotated_ellipse():
    phase = np.arange(64) * (2 * np.pi / 64)
    angle = 0.41
    c, s = np.cos(angle), np.sin(angle)
    xy = np.column_stack((17 * np.cos(phase), 7 * np.sin(phase)))
    pts = xy @ np.array([[c, s], [-s, c]]) + [1668, 943]
    fit = fit_ellipse_from_points(pts)
    np.testing.assert_allclose(
        [fit[k] for k in ("cx", "cy", "a", "b", "angle")],
        [1668, 943, 17, 7, angle],
        atol=1e-8,
        rtol=0,
    )
