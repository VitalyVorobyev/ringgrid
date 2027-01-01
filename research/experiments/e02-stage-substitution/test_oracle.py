"""Geometry of the truth, scoring, and consistency of the recorded summaries."""

import csv

import numpy as np
from run import ARMS, CASES, HERE, R, scene, score


def test_conic():
    for case in ("clean", "oblique", "steep"):
        for cell in scene(case, 2, True, 3)[2]["cells"]:
            w = np.linspace(0, 2 * np.pi, 73)
            p = np.array(cell["h"]) @ np.stack(
                [R * np.cos(w), R * np.sin(w), np.ones_like(w)]
            )
            x, y, a, b, t = cell["ellipse"]
            dx, dy = p[:2] / p[2] - np.array([[x], [y]])
            u = (np.cos(t) * dx + np.sin(t) * dy) / a
            v = (np.cos(t) * dy - np.sin(t) * dx) / b
            assert np.max(abs(u * u + v * v - 1)) < 1e-10


def test_crop():
    _, _, full = scene("tilted", 3, False, 3)
    _, _, crop = scene("tilted", 3, True, 3)
    delta = np.array(
        [
            np.subtract(a["p"], b["p"])
            for a, b in zip(full["cells"], crop["cells"], strict=True)
        ]
    )
    assert np.allclose(delta, np.round(delta[0]))


def test_rejections():
    s = scene("small", 1, False, 3)[2]
    c = s["cells"][0]
    m = {"id": c["id"], "center": c["p"]}
    out = {"detected_markers": [m], "board_frame": {"kind": "absolute"}}
    assert score(s, out, [])[0]["success"]
    out["detected_markers"].append(m)
    assert score(s, out, [])[0]["extra"] == 1
    out["detected_markers"] = [{**m, "id": -1}]
    row = score(s, out, [])[0]
    assert row["wrong"] == 1 and not row["success"]


def test_summaries():
    for ss in (7, 11):
        with (HERE / f"summary{ss}.csv").open() as f:
            rows = {(r["case"], r["field"], r["arm"]): r for r in csv.DictReader(f)}
        assert len(rows) == (len(CASES) + 1) * 2 * len(ARMS)
        for (case, field, arm), r in rows.items():
            assert 0 <= int(r["success"]) <= (36 if case == "all" else 6)
            assert 0 <= int(r["read"]) <= int(r["keep"]) <= int(r["visible"])
            if case == "all":
                parts = [int(rows[c, field, arm]["success"]) for c in CASES]
                assert sum(parts) == int(r["success"])
