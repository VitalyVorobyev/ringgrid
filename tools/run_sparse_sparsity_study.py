#!/usr/bin/env python3
"""Which sparsity (``code_period`` k) should I print? Capacity, anchoring, runtime.

Three measurements for k = 1..4 on rect and hex lattices; the sparse coded
targets section of ``docs/studies/anchoring.md`` holds this script's
``report.md`` tables.

1. **Capacity.** The largest board each (lattice, k, codebook profile) admits,
   found by bisection against the real validation (``ringgrid gen`` on a
   recipe, JSON output only), with the coded-cell count cross-checked against
   the Python mirror of the placement rule (``gen_synth_target.codes_cell``).
2. **Anchoring versus the visible part of the board.** A large sparse board per
   (lattice, k) is seen through N x N-cell windows (N from about k to 6k) at
   board corners, edges, centre and interior points, with in-plane rotations
   (0, 90, 180 degrees and random), tilt 25 degrees and a mirrored view. Marker
   diameter 30 px, blur 1 px. Per view: did the detector return an absolute
   board frame, how many coded cells were fully visible and identified, what
   fraction of the visible cells came back with a correct label, and whether
   anything was wrong (wrong ID, wrong cell, an ID or label on a spurious
   detection). Anything wrong is a precision bug and the script exits non-zero.
3. **Runtime.** ``ringgrid-dev bench`` on one image per (lattice, k), the same
   image size and cell count for every k, single-pass and adaptive, projective
   and photometric; arms interleaved over rounds, medians reported.

Reuses ``gen_synth_target`` (Board, render_sample), ``score_detect_target``
(match_by_center) and ``run_coding_ablation.score_image``.

Usage (the doc's tables come from the second command):
    cargo build --release -p ringgrid --features cli --bin ringgrid \\
        -p ringgrid-cli --bin ringgrid-dev
    .venv/bin/python tools/run_sparse_sparsity_study.py --quick
    .venv/bin/python tools/run_sparse_sparsity_study.py --out_dir tools/out/sparse_sparsity
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gen_synth_target import TARGET_SCHEMA, Board, codes_cell, generate_cells, render_sample
from run_coding_ablation import score_image
from score_detect_target import match_by_center

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
DEV = ROOT / "target" / "release" / "ringgrid-dev"
CLI = ROOT / "target" / "release" / "ringgrid"

KS = (1, 2, 3, 4)
LATTICES = ("rect", "hex")
SQRT3 = math.sqrt(3.0)

# Marker geometry shared by every study board: the default coded markers
# (outer radius 4.8 mm, ring width 1.152 mm). Rect pitch 14 mm, hex pitch 8 mm
# (neighbour distance 8 sqrt 3 = 13.86 mm), as the ablation and the examples.
MARKER = {"outer_radius_mm": 4.8, "inner_radius_mm": 3.2}
RING_WIDTH_MM = 1.152
PITCH_MM = {"rect": 14.0, "hex": 8.0}
NEIGHBOUR_MM = {"rect": 14.0, "hex": 8.0 * SQRT3}

# Capacity example board sizes are quoted at this neighbour spacing.
EXAMPLE_SPACING_MM = 10.0

# Anchoring study board: Extended so even k = 1 can code every cell.
STUDY_ROWS = 40
STUDY_HEX_COLS = 35
MARKER_DIAMETER_PX = 30.0
BLUR_PX = 1.0
NOISE_SIGMA = 0.01
ILLUM = 0.15
TILT_DEG = 25.0
WINDOW_FACTORS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # N = factor * k
QUICK_FACTORS = (1.5, 3.0, 6.0)
ANCHOR_TARGET = 0.95  # fraction of views that must anchor for a window to "work"
MIN_N = 20  # no conclusion from fewer views than this

# View conditions: name -> (in-plane rotation deg or None = random, tilt, mirrored)
CASES = {
    "rot0": (0.0, 0.0, False),
    "rot90": (90.0, 0.0, False),
    "rot180": (180.0, 0.0, False),
    "tilt25_a": (None, TILT_DEG, False),
    "tilt25_b": (None, TILT_DEG, False),
    "mirror": (None, 0.0, True),
}
QUICK_CASES = ("rot0", "tilt25_a", "mirror")

# Window position as fractions of the centre's free range along each axis.
POSITIONS = {
    "corner_nw": (0.0, 0.0), "corner_ne": (1.0, 0.0),
    "corner_sw": (0.0, 1.0), "corner_se": (1.0, 1.0),
    "edge_n": (0.5, 0.0), "edge_s": (0.5, 1.0),
    "edge_w": (0.0, 0.5), "edge_e": (1.0, 0.5),
    "centre": (0.5, 0.5),
    "inner_a": (0.27, 0.61), "inner_b": (0.73, 0.35),
}
QUICK_POSITIONS = ("corner_nw", "edge_e", "centre", "inner_a")


def position_class(name: str) -> str:
    return name.split("_")[0]


# ── Targets ─────────────────────────────────────────────────────────────


def lattice_json(kind: str, rows: int, cols: int) -> dict:
    if kind == "rect":
        return {"kind": "rect", "rows": rows, "cols": cols, "pitch_mm": PITCH_MM["rect"]}
    return {"kind": "hex", "rows": rows, "long_row_cols": cols, "pitch_mm": PITCH_MM["hex"]}


def target_spec(kind: str, k: int, rows: int, cols: int, profile: str,
                marker=None, ring_width_mm=RING_WIDTH_MM, pitch_mm=None) -> dict:
    lattice = lattice_json(kind, rows, cols)
    if pitch_mm is not None:
        lattice["pitch_mm"] = pitch_mm
    coding = {"kind": "coded16", "ring_width_mm": ring_width_mm,
              "codebook_profile": profile}
    if k > 1:
        coding["code_period"] = k
    return {"schema": TARGET_SCHEMA, "name": f"sparsity_{kind}_k{k}",
            "lattice": lattice, "marker": marker or dict(MARKER), "coding": coding}


def count_coded(spec: dict) -> tuple[int, int]:
    """(cells, coded cells) of a spec by the Python mirror of the placement rule."""
    cells = generate_cells(spec["lattice"])
    k = int(spec["coding"].get("code_period", 1))
    first = cells[0][:2]
    return len(cells), sum(codes_cell(first, c[:2], k) for c in cells)


# ── 1. Capacity ─────────────────────────────────────────────────────────


def hex_cols_for(rows: int) -> int:
    """Long-row length that makes the hex board about as wide as it is tall."""
    return max(2, round(rows * 1.5 / SQRT3))


def board_dims(kind: str, size: int) -> tuple[int, int]:
    return (size, size) if kind == "rect" else (size, hex_cols_for(size))


def validates(spec: dict) -> bool:
    """Whether the library accepts the target (``ringgrid gen`` on its recipe)."""
    lat = spec["lattice"]
    recipe = {
        "name": "capacity", "fiducials": "none", "lattice": lat,
        "marker": {**spec["marker"], "ring_width_mm": spec["coding"]["ring_width_mm"]},
        "coding": {"kind": "coded", **{k: v for k, v in spec["coding"].items()
                                       if k in ("codebook_profile", "code_period")}},
        "render": {"formats": ["json"]},
    }
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "r.json"
        path.write_text(json.dumps(recipe))
        r = subprocess.run([str(CLI), "gen", str(path), "--out", d],
                           capture_output=True, text=True)
    if r.returncode != 0 and "codebook holds only" not in r.stderr:
        raise RuntimeError(f"unexpected gen failure for {recipe}: {r.stderr[-400:]}")
    return r.returncode == 0


def max_board(kind: str, k: int, profile: str) -> dict:
    """Largest square-ish board the validation accepts, by bisection on its size."""
    n_words = {"base": 893, "extended": 2180}[profile]
    # Square boards hold about size^2 / k^2 coded cells (hex 0.87x that): 1.5x
    # the size that would just fit is safely invalid, and 2 is valid.
    lo, hi = 2, int(1.5 * k * math.sqrt(n_words)) + 4
    while hi - lo > 1:
        mid = (lo + hi) // 2
        rows, cols = board_dims(kind, mid)
        if validates(target_spec(kind, k, rows, cols, profile)):
            lo = mid
        else:
            hi = mid
    rows, cols = board_dims(kind, lo)
    spec = target_spec(kind, k, rows, cols, profile)
    n_cells, n_coded = count_coded(spec)
    # The Python count must agree with the validation on both sides of the limit.
    over = target_spec(kind, k, *board_dims(kind, lo + 1), profile)
    assert n_coded <= n_words < count_coded(over)[1], (kind, k, profile)
    pitch = EXAMPLE_SPACING_MM / NEIGHBOUR_MM[kind] * PITCH_MM[kind]
    cells = generate_cells(lattice_json(kind, rows, cols) | {"pitch_mm": pitch})
    xs, ys = [c[2] for c in cells], [c[3] for c in cells]
    # Cell-centre extent plus one marker diameter (outer radius ~ 0.34 spacing,
    # ring half-width included).
    margin = 2.0 * 0.38 * EXAMPLE_SPACING_MM
    return {
        "kind": kind, "k": k, "profile": profile, "rows": rows, "cols": cols,
        "n_cells": n_cells, "n_coded": n_coded,
        "width_mm": max(xs) - min(xs) + margin, "height_mm": max(ys) - min(ys) + margin,
    }


def capacity_table(rows: list[dict]) -> str:
    out = ["| lattice | k | profile | board (rows x cols) | cells | coded | "
           f"size at {EXAMPLE_SPACING_MM:g} mm spacing (mm) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(
            f"| {r['kind']} | {r['k']} | {r['profile']} | {r['rows']} x {r['cols']} | "
            f"{r['n_cells']} | {r['n_coded']} | "
            f"{r['width_mm']:.0f} x {r['height_mm']:.0f} |")
    return "\n".join(out)


# ── 2. Anchoring vs visible part of the board ───────────────────────────


def window_sizes(k: int, factors=WINDOW_FACTORS) -> list[int]:
    """Window sides (cells): factor * k, rounded, at least 2, without repeats."""
    seen = []
    for f in factors:
        n = max(2, int(math.floor(f * k + 0.5)))
        if n not in seen:
            seen.append(n)
    return seen


def cell_side_mm(kind: str) -> float:
    """Side of the square holding one cell on average (cell area ** 0.5)."""
    d = NEIGHBOUR_MM[kind]
    return d if kind == "rect" else d * math.sqrt(SQRT3 / 2.0)


def window_centre(bounds, side_mm: float, kind: str, frac) -> tuple[float, float]:
    """Centre (mm) of a window ``side_mm`` wide placed at ``frac`` of the free
    range, where frac 0 / 1 puts a window edge half a cell outside the board's
    first / last cell centres (a board corner view)."""
    x0, y0, x1, y1 = bounds
    half_cell = 0.5 * cell_side_mm(kind)
    lo_x, hi_x = x0 - half_cell + side_mm / 2, x1 + half_cell - side_mm / 2
    lo_y, hi_y = y0 - half_cell + side_mm / 2, y1 + half_cell - side_mm / 2
    return (lo_x + frac[0] * (hi_x - lo_x), lo_y + frac[1] * (hi_y - lo_y))


def view_homography(centre_mm, side_px, scale, theta_deg, tilt_deg, tilt_axis_deg,
                    mirror) -> np.ndarray:
    """Board (mm) -> image (px) for a square image of ``side_px`` showing the
    board around ``centre_mm`` at ``scale`` px/mm: shift, optional mirror
    (x -> -x), in-plane rotation, then a pinhole view of the plane tilted by
    ``tilt_deg`` about an in-plane axis through the image centre."""
    cx, cy = centre_mm
    th = math.radians(theta_deg)
    shift = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    flip = np.diag([-1.0 if mirror else 1.0, 1.0, 1.0])
    rot = np.array([[math.cos(th), -math.sin(th), 0],
                    [math.sin(th), math.cos(th), 0], [0, 0, 1.0]])
    a = math.radians(tilt_axis_deg)
    ax = np.array([math.cos(a), math.sin(a), 0.0])
    t = math.radians(tilt_deg)
    kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    rt = np.eye(3) + math.sin(t) * kx + (1 - math.cos(t)) * (kx @ kx)
    f = 1.5 * side_px
    z = f / scale
    pose = np.column_stack([rt[:, 0], rt[:, 1], [0.0, 0.0, z]])
    cam = np.array([[f, 0, side_px / 2], [0, f, side_px / 2], [0, 0, 1.0]])
    return cam @ pose @ rot @ flip @ shift


def fully_visible(cell, side_px: int, margin_px: float) -> bool:
    x, y = cell["true_image_center"]
    return (margin_px <= x <= side_px - margin_px) and (margin_px <= y <= side_px - margin_px)


def study_spec(kind: str, k: int) -> dict:
    rows, cols = STUDY_ROWS, (STUDY_ROWS if kind == "rect" else STUDY_HEX_COLS)
    return target_spec(kind, k, rows, cols, "extended")


def view_tasks(kinds, ks, factors, positions, cases, seed):
    tasks = []
    for kind in kinds:
        for k in ks:
            for n in window_sizes(k, factors):
                for pos in positions:
                    for case in cases:
                        tasks.append({"kind": kind, "k": k, "n": n, "pos": pos,
                                      "case": case})
    for i, t in enumerate(tasks):
        t["seed"] = seed + i
    return tasks


def run_view(task: dict) -> dict:
    """Render one window of the study board, detect, score. One record."""
    kind, k, n = task["kind"], task["k"], task["n"]
    spec = study_spec(kind, k)
    board = Board(spec)
    rng = np.random.RandomState(task["seed"])
    scale = MARKER_DIAMETER_PX / (2.0 * MARKER["outer_radius_mm"])
    side_mm = n * cell_side_mm(kind)
    side_px = int(math.ceil(side_mm * scale))
    centre = window_centre(board.bounds_mm(), side_mm, kind, POSITIONS[task["pos"]])
    theta, tilt, mirror = CASES[task["case"]]
    if theta is None:
        theta = rng.uniform(-180.0, 180.0)
    axis = rng.uniform(0.0, 360.0)
    H = view_homography(centre, side_px, scale, theta, tilt, axis, mirror)
    args = Namespace(img_w=side_px, img_h=side_px, blur_px=BLUR_PX,
                     illum_strength=ILLUM, noise_sigma=NOISE_SIGMA,
                     seed=task["seed"])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        spec_path = d / "target_spec.json"
        spec_path.write_text(json.dumps(spec))
        gt = render_sample(0, d, args, board, rng, H)
        det = d / "det.json"
        r = subprocess.run(
            [str(DEV), "detect", "--target", str(spec_path), "--image",
             str(d / "img_0000.png"), "--out", str(det),
             "--marker-diameter", f"{MARKER_DIAMETER_PX:.3f}"],
            capture_output=True, text=True, env={**os.environ, "RAYON_NUM_THREADS": "1"})
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
        pred = json.loads(det.read_text())
    return {**task, **score_view(gt, pred, side_px, MARKER_DIAMETER_PX / 2.0)}


def score_view(gt, pred, side_px: int, radius_px: float, gate_px: float = 8.0) -> dict:
    """Per-view anchoring and label quality. ``n_wrong`` is the precision count:
    matched markers with a wrong ID or cell, plus detections matching no cell
    (nothing real is there) that still carry an ID or a label."""
    margin = 1.2 * radius_px
    cells = gt["cells"]
    full = {i for i, c in enumerate(cells) if fully_visible(c, side_px, margin)}
    coded_full = {i for i in full if "id" in cells[i]}
    scored = score_image(gt, pred, [1.0])
    ok = {r["cell"] for r in scored["rows"] if not r["wrong"] and not r["unlabelled"]}
    preds = pred.get("detected_markers", [])
    matched = {m["pred_idx"] for m in match_by_center(cells, preds, gate_px)}
    spurious = sum(1 for i, p in enumerate(preds) if i not in matched
                   and (p.get("id") is not None or p.get("grid_coord") is not None))
    return {
        "frame": scored["frame"],
        "anchored": scored["frame"] == "absolute",
        "n_vis": len(full), "n_vis_coded": len(coded_full),
        "n_ident_coded": len(ok & coded_full),
        "n_labelled": len(ok & full),
        "n_wrong": sum(r["wrong"] for r in scored["rows"]) + spurious,
        "n_spurious": spurious,
        "wrong_cells": [r["cell"] for r in scored["rows"] if r["wrong"]],
    }


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k / n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def group(records, key):
    out = {}
    for r in records:
        out.setdefault(key(r), []).append(r)
    return out


def summarize(recs: list[dict]) -> dict:
    n = len(recs)
    anchored = [r for r in recs if r["anchored"]]
    vis = sum(r["n_vis"] for r in recs)
    lo, hi = wilson(len(anchored), n)
    return {
        "n": n, "anchor": len(anchored) / n, "anchor_lo": lo, "anchor_hi": hi,
        "vis_coded_med": statistics.median(r["n_vis_coded"] for r in recs),
        "ident_coded_med": statistics.median(r["n_ident_coded"] for r in recs),
        "vis_med": statistics.median(r["n_vis"] for r in recs),
        "recall": (sum(r["n_labelled"] for r in recs) / vis) if vis else float("nan"),
        "recall_anchored": (sum(r["n_labelled"] for r in anchored)
                            / max(1, sum(r["n_vis"] for r in anchored))),
        "n_wrong": sum(r["n_wrong"] for r in recs),
    }


def fmt_n(n: int) -> str:
    return f"{n}" if n >= MIN_N else f"{n}\\*"


def anchoring_table(records, kind: str) -> str:
    out = [f"**{kind}** — per window side N (cells) over every position and view case; "
           "`n` = views, anchored with a 95 % Wilson interval; coded / ident = median "
           "fully visible coded cells and how many of them came back with their ID; "
           "recall = correct labels / fully visible cells (all views, anchored views).",
           "",
           "| k | N | n | anchored | coded | ident | cells | recall (all) | "
           "recall (anchored) | wrong |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    recs = [r for r in records if r["kind"] == kind]
    for (k, n), g in sorted(group(recs, lambda r: (r["k"], r["n"])).items()):
        s = summarize(g)
        out.append(
            f"| {k} | {n} | {fmt_n(s['n'])} | {100 * s['anchor']:.0f} % "
            f"[{100 * s['anchor_lo']:.0f}, {100 * s['anchor_hi']:.0f}] | "
            f"{s['vis_coded_med']:g} | {s['ident_coded_med']:g} | {s['vis_med']:g} | "
            f"{100 * s['recall']:.0f} % | {100 * s['recall_anchored']:.0f} % | "
            f"{s['n_wrong']} |")
    return "\n".join(out)


def min_window(records, kind: str, k: int, threshold=ANCHOR_TARGET):
    """Smallest N from which every larger sampled N anchors in >= ``threshold``
    of the views, with its coded-cell median; None if no sampled N does."""
    groups = group([r for r in records if r["kind"] == kind and r["k"] == k],
                   lambda r: r["n"])
    ns = sorted(groups)
    best = None
    for n in reversed(ns):
        s = summarize(groups[n])
        if s["anchor"] >= threshold and s["n"] >= MIN_N:
            best = (n, s)
        else:
            break
    return best


def rule_table(records) -> str:
    out = ["| lattice | k | smallest N anchoring >= 95 % of views | "
           "median coded cells visible there | anchored (95 % CI) | n |",
           "|---|---|---|---|---|---|"]
    for kind in LATTICES:
        for k in KS:
            b = min_window(records, kind, k)
            if b is None:
                out.append(f"| {kind} | {k} | none among sampled N | | | |")
                continue
            n, s = b
            out.append(f"| {kind} | {k} | {n} | {s['vis_coded_med']:g} | "
                       f"{100 * s['anchor']:.0f} % [{100 * s['anchor_lo']:.0f}, "
                       f"{100 * s['anchor_hi']:.0f}] | {s['n']} |")
    return "\n".join(out)


CODED_BINS = ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 11), (12, 10**6))


def by_coded_visible_table(records) -> str:
    out = ["Anchoring against the number of fully visible coded cells, pooled over "
           "every k, lattice, window and case (so the codebook size varies with k: "
           "the 400-1600 coded cells of k = 1 and the 100 of k = 4 are all in "
           "here).", "",
           "| coded cells visible | n | anchored (95 % CI) | mean decoded of visible |",
           "|---|---|---|---|"]
    for lo, hi in CODED_BINS:
        g = [r for r in records if lo <= r["n_vis_coded"] <= hi]
        if not g:
            continue
        n_a = sum(r["anchored"] for r in g)
        l, h = wilson(n_a, len(g))
        label = f"{lo}" if lo == hi else (f"{lo}+" if hi >= 10**6 else f"{lo}-{hi}")
        dec = np.mean([r["n_ident_coded"] / r["n_vis_coded"] if r["n_vis_coded"] else 0
                       for r in g])
        out.append(f"| {label} | {fmt_n(len(g))} | {100 * n_a / len(g):.0f} % "
                   f"[{100 * l:.0f}, {100 * h:.0f}] | {100 * dec:.0f} % |")
    return "\n".join(out)


def by_case_table(records) -> str:
    """Anchoring per view case and position class, over windows holding >= 3
    fully visible coded cells (the regime where the case, not the lack of
    codes, decides)."""
    out = ["Non-mirrored windows with at least 3 fully visible coded cells only.", "",
           "| view | n | anchored (95 % CI) |", "|---|---|---|"]
    rich = [r for r in records if r["n_vis_coded"] >= 3]
    for name, key in (("case", lambda r: r["case"]),
                      ("position", lambda r: position_class(r["pos"]))):
        for v, g in sorted(group(rich, key).items()):
            n_a = sum(r["anchored"] for r in g)
            l, h = wilson(n_a, len(g))
            out.append(f"| {name} `{v}` | {fmt_n(len(g))} | {100 * n_a / len(g):.0f} % "
                       f"[{100 * l:.0f}, {100 * h:.0f}] |")
    return "\n".join(out)


def precision_summary(records) -> str:
    n_wrong = sum(r["n_wrong"] for r in records)
    n_labelled = sum(r["n_labelled"] for r in records)
    n_anch = sum(r["anchored"] for r in records)
    return (f"{len(records)} views, {n_anch} anchored, {n_labelled} correctly labelled "
            f"visible cells; wrong IDs / wrong cells / spurious labelled detections: "
            f"**{n_wrong}**.")


def mirror_summary(records) -> str:
    m = [r for r in records if r["case"] == "mirror"]
    if not m:
        return ""
    n_a = sum(r["anchored"] for r in m)
    rich = [r for r in m if r["n_vis_coded"] >= 3]
    n_r = sum(r["anchored"] for r in rich)
    return (f"Mirrored views ({len(m)}; {len(rich)} with >= 3 coded cells visible): "
            f"{n_a} anchored, {n_r} of the {len(rich)} rich ones. Wrong labels among "
            f"them are counted in the line above.")


# ── 3. Runtime ──────────────────────────────────────────────────────────

RUNTIME_MODES = (("single", False), ("adaptive", True))
RUNTIME_REFINES = (("projective", "projective-center"), ("photometric", "photometric"))


def make_runtime_image(kind: str, k: int, n_cells: int, out: Path, seed: int) -> dict:
    """One tilted n x n-cell view of the study board, written under ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    spec = study_spec(kind, k)
    board = Board(spec)
    scale = MARKER_DIAMETER_PX / (2.0 * MARKER["outer_radius_mm"])
    side_mm = n_cells * cell_side_mm(kind)
    side_px = int(math.ceil(side_mm * scale))
    centre = window_centre(board.bounds_mm(), side_mm, kind, (0.5, 0.5))
    rng = np.random.RandomState(seed)
    H = view_homography(centre, side_px, scale, 17.0, 15.0, 40.0, False)
    args = Namespace(img_w=side_px, img_h=side_px, blur_px=BLUR_PX,
                     illum_strength=ILLUM, noise_sigma=NOISE_SIGMA, seed=seed)
    (out / "target_spec.json").write_text(json.dumps(spec))
    gt = render_sample(0, out, args, board, rng, H)
    return {"side_px": side_px, "n_visible": sum(c["visible"] for c in gt["cells"])}


def bench_once(spec: Path, image: Path, refine: str, adaptive: bool, repeats: int) -> dict:
    with tempfile.TemporaryDirectory() as d:
        rep = Path(d) / "b.json"
        cmd = [str(DEV), "bench", "--image", str(image), "--target", str(spec),
               "--out", str(rep), "--repeats", str(repeats), "--warmup", "1",
               "--marker-diameter", f"{MARKER_DIAMETER_PX:.3f}", "--refine", refine]
        if adaptive:
            cmd.append("--adaptive")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
        return json.loads(rep.read_text())["images"][0]


def run_runtime(kinds, ks, n_cells, rounds, repeats, out_dir: Path, seed: int) -> list[dict]:
    imgs = {}
    for kind in kinds:
        for k in ks:
            d = out_dir / f"runtime_{kind}_k{k}"
            info = make_runtime_image(kind, k, n_cells, d, seed)
            imgs[(kind, k)] = (d / "target_spec.json", d / "img_0000.png", info)
    arms = [(kind, k, mode, refine) for kind in kinds for mode in RUNTIME_MODES
            for refine in RUNTIME_REFINES for k in ks]
    samples = {a: [] for a in arms}
    meta = {}
    for _ in range(rounds):  # interleave: every arm once per round
        for a in arms:
            kind, k, (mname, adaptive), (rname, rflag) = a
            spec, img, _ = imgs[(kind, k)]
            res = bench_once(spec, img, rflag, adaptive, repeats)
            samples[a].append(res["total_ms"])
            meta[a] = {"labelled": res["labelled"], "markers": res["markers"]}
    return [{"kind": a[0], "k": a[1], "mode": a[2][0], "refine": a[3][0],
             "median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v),
             "n": len(v), **meta[a], "side_px": imgs[(a[0], a[1])][2]["side_px"],
             "visible": imgs[(a[0], a[1])][2]["n_visible"]}
            for a, v in samples.items()]


def runtime_table(rows: list[dict]) -> str:
    out = ["| lattice | mode | refine | k=1 ms | k=2 ms | k=3 ms | k=4 ms | "
           "ratio k2/k1 | k3/k1 | k4/k1 | labelled (k=1..4) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r["kind"], r["mode"], r["refine"]) for r in rows})
    for kind, mode, refine in keys:
        by_k = {r["k"]: r for r in rows
                if (r["kind"], r["mode"], r["refine"]) == (kind, mode, refine)}
        base = by_k[1]["median_ms"]
        cells = [f"{by_k[k]['median_ms']:.0f}" if k in by_k else "" for k in KS]
        ratios = [f"{by_k[k]['median_ms'] / base:.2f}" if k in by_k else "" for k in KS[1:]]
        lab = "/".join(str(by_k[k]["labelled"]) if k in by_k else "-" for k in KS)
        out.append(f"| {kind} | {mode} | {refine} | " + " | ".join(cells) + " | "
                   + " | ".join(ratios) + f" | {lab} |")
    n = rows[0]["n"]
    side = sorted({(r["kind"], r["side_px"], r["visible"]) for r in rows})
    out.append("")
    spread = [r["max_ms"] / r["min_ms"] for r in rows]
    out.append(f"Within one arm the slowest round took {statistics.median(spread):.2f}x "
               f"(median over arms; max {max(spread):.2f}x) the fastest: the machine "
               f"was shared, so ratios inside that spread are not differences.")
    out.append("")
    out.append(f"Medians of {n} interleaved rounds. Images (lattice, side px, cells "
               f"inside the frame): {side}.")
    return "\n".join(out)


# ── Driver ──────────────────────────────────────────────────────────────


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default="tools/out/sparse_sparsity")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run under ~2 minutes (n per cell is too small to conclude)")
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["capacity", "anchoring", "runtime"],
                    help="do not recompute these sections; load the JSON a previous "
                    "run left in --out_dir and re-render them")
    args = ap.parse_args()
    for b in (DEV, CLI):
        if not b.exists():
            sys.exit(f"missing {b}; see the usage in the module docstring")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = [f"<!-- generated by tools/run_sparse_sparsity_study.py "
              f"{'--quick ' if args.quick else ''}--seed {args.seed} -->", ""]
    status = 0

    def reuse(name):
        return json.load(open(out_dir / name))

    if True:
        t0 = time.time()
        if "capacity" in args.skip:
            rows = reuse("capacity.json")
        else:
            rows = [max_board(kind, k, profile) for kind in LATTICES for k in KS
                    for profile in ("base", "extended")]
            json.dump(rows, open(out_dir / "capacity.json", "w"), indent=1)
        report += ["## Capacity", "", capacity_table(rows), ""]
        print(f"capacity: {len(rows)} boards in {time.time() - t0:.0f} s")

    if True:
        t0 = time.time()
        if "anchoring" in args.skip:
            records = reuse("anchoring.json")
        else:
            tasks = view_tasks(
                LATTICES, KS, QUICK_FACTORS if args.quick else WINDOW_FACTORS,
                QUICK_POSITIONS if args.quick else tuple(POSITIONS),
                QUICK_CASES if args.quick else tuple(CASES), args.seed)
            print(f"anchoring: {len(tasks)} views on {args.jobs} workers")
            with ProcessPoolExecutor(args.jobs) as ex:
                records = list(ex.map(run_view, tasks, chunksize=4))
            json.dump(records, open(out_dir / "anchoring.json", "w"))
        # A mirrored view is not a projection of the printed face (the lattice
        # maps are orientation-preserving), so it is reported on its own and
        # kept out of the anchoring tables; it still counts for precision.
        all_records, records = records, [r for r in records if r["case"] != "mirror"]
        report += ["## Anchoring", "", precision_summary(all_records), "",
                   mirror_summary(all_records), "",
                   "Smallest window from which the anchored fraction stays at or "
                   f"above {ANCHOR_TARGET:.0%} for every larger sampled N:", "",
                   rule_table(records), ""]
        for kind in LATTICES:
            report += [anchoring_table(records, kind), ""]
        report += ["Anchoring by number of fully visible coded cells:", "",
                   by_coded_visible_table(records), "",
                   "Anchoring by view condition:", "", by_case_table(records), "",
                   f"\\* n < {MIN_N} views: indicative only.", ""]
        print(f"anchoring: done in {time.time() - t0:.0f} s; "
              f"{precision_summary(all_records)}")
        bad = [r for r in all_records if r["n_wrong"]]
        if bad:
            status = 1
            print("PRECISION FAILURE: wrong IDs / cells in these views (rerun with the "
                  "task fields to reproduce):", file=sys.stderr)
            for r in bad:
                print(json.dumps({k: r[k] for k in
                                  ("kind", "k", "n", "pos", "case", "seed", "n_wrong",
                                   "n_spurious", "wrong_cells")}), file=sys.stderr)

    if True:
        t0 = time.time()
        if "runtime" in args.skip:
            rows = reuse("runtime.json")
        else:
            rows = run_runtime(
                ("rect",) if args.quick else LATTICES, KS, 12 if args.quick else 20,
                2 if args.quick else 7, 3, out_dir, args.seed)
            json.dump(rows, open(out_dir / "runtime.json", "w"), indent=1)
        report += ["## Runtime", "", runtime_table(rows), ""]
        print(f"runtime: done in {time.time() - t0:.0f} s")

    (out_dir / "report.md").write_text("\n".join(report))
    print(f"report: {out_dir / 'report.md'}")
    return status


if __name__ == "__main__":
    sys.exit(main())
