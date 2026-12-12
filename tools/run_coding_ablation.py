#!/usr/bin/env python3
"""Matched coding ablation: coded rings vs plain rings, nothing else varied.

Arms render the same rect lattice, image size, pose, blur and noise
realisation (identical seeds, and the framing pinned with ``--board_span_mm``
so the arms' differing marker radii cannot rescale the scene):

  C   coded16, radii (R, r), ring width w   -> ink edges r-h, r+h, R-h, R+h
  P1  plain,  outer R+h, inner r-h          -> coded footprint with the gap inked
  P2  plain,  outer R,   inner r            -> thin plain annulus
  S2, S3  sparse coded16 (code_period 2, 3) -> C's marker on every k-th row and
          column, P1's filled footprint on every other cell (ADR-030)

(h = w/2.) Plain arms carry the origin-dot triad that the existing plain
target-matrix cases use; the coded and sparse arms are anchored by their IDs.
The sparse arms run under both centre methods, like the other arms, and are
reported per cell kind: their coded cells against C and their plain cells
against P1, on the same image and cell. Centre error is
scored identically in all arms: ``score_detect_target.match_by_center`` pairs
detections to ground-truth cells by position, so the error is detection centre
minus the true image of the cell centre whatever the marker kind.

Reuses ``gen_synth_target`` (Board, generate_one_sample) and
``score_detect_target`` (match_by_center, symmetry search); detection runs the
``ringgrid-dev detect`` binary with ``--refine projective-center`` and
``--refine photometric`` on the same image.

Usage (see docs/studies/center-precision.md):
    cargo build --release -p ringgrid-cli --bin ringgrid-dev
    .venv/bin/python tools/run_coding_ablation.py --out_dir tools/out/coding_ablation
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from gen_synth_target import TARGET_SCHEMA, Board, generate_one_sample
from score_detect_target import ROTATIONS, best_symmetry_map, board_frame_kind, match_by_center

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
BIN = ROOT / "target" / "release" / "ringgrid-dev"

# Geometry of the default rect_coded board, scaled to one pitch.
ROWS = COLS = 12
PITCH_MM = 14.0
R_MM, SMALL_R_MM, W_MM = 4.8, 3.2, 1.152
H_MM = W_MM / 2.0
DOT_RADIUS_MM = 1.4
SPAN_MM = (COLS - 1) * PITCH_MM + 2.0 * (R_MM + H_MM)  # same for every arm
FILL = 0.7  # gen_synth.make_random_homography: board spans 70% of the image

ARMS = ("C", "P1", "P2")
SPARSE_ARMS = {"S2": 2, "S3": 3}  # arm -> code_period
METHODS = {"proj": "projective-center", "phot": "photometric"}
SPARSE_METHODS = ("proj", "phot")
POSES = {"frontal": 0.3, "tilted": 3.0}  # gen_synth_target --tilt_strength
BLURS = (0.5, 1.0, 2.0, 3.0)
DIAMETERS = (16, 24, 32, 48)  # nominal outer diameter 2R in px
MIN_COMMON = 300  # fewer commonly-scored markers: no paired ratio is reported
SPARSE_MIN_COMMON = 100  # a k = 3 board has 16 coded cells: ~160 per 10 images
NOISE_SIGMA = 0.01  # of the 0..1 intensity range (about 2.5 grey levels)


def arm_spec(arm: str) -> dict:
    lattice = {"kind": "rect", "rows": ROWS, "cols": COLS, "pitch_mm": PITCH_MM}
    if arm == "C" or arm in SPARSE_ARMS:
        marker = {"outer_radius_mm": R_MM, "inner_radius_mm": SMALL_R_MM}
        coding = {"kind": "coded16", "ring_width_mm": W_MM}
        if arm in SPARSE_ARMS:
            coding["code_period"] = SPARSE_ARMS[arm]
        extra = {"coding": coding}
    else:
        if arm == "P1":
            marker = {
                "outer_radius_mm": R_MM + H_MM,
                "inner_radius_mm": SMALL_R_MM - H_MM,
            }
        else:
            marker = {"outer_radius_mm": R_MM, "inner_radius_mm": SMALL_R_MM}
        extra = {
            "coding": {"kind": "plain"},
            "fiducials": {"dot_radius_mm": DOT_RADIUS_MM},
        }
    return {
        "schema": TARGET_SCHEMA,
        "name": f"coding_ablation_{arm}",
        "lattice": lattice,
        "marker": marker,
        **extra,
    }


def scene(diameter: int):
    scale = diameter / (2.0 * R_MM)  # px per mm
    img = int(math.ceil(scale * SPAN_MM / FILL))
    return scale, img


def seed_for(di, pose, bi, base):
    return base + 1000 * di + 100 * list(POSES).index(pose) + 10 * bi


def run_task(task: dict) -> dict:
    """Generate one (diameter, pose, blur, arm) set, detect twice, score."""
    d, pose, blur, arm = task["d"], task["pose"], task["blur"], task["arm"]
    out = Path(task["out"])
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "records.json"
    if res_path.exists() and not task["force"]:
        return json.load(open(res_path))

    spec = arm_spec(arm)
    spec_path = out / "target_spec.json"
    json.dump(spec, open(spec_path, "w"), indent=2)
    board = Board(spec)
    scale, img = scene(d)
    args = Namespace(
        img_w=img, img_h=img, blur_px=blur, illum_strength=0.15,
        noise_sigma=NOISE_SIGMA, tilt_strength=POSES[pose], rot_max_deg=180.0,
        seed=task["seed"], board_span_mm=SPAN_MM,
    )
    rng = np.random.RandomState(task["seed"])
    marker_d = 2.0 * spec["marker"]["outer_radius_mm"] * scale
    env = {**os.environ, "RAYON_NUM_THREADS": "1"}

    methods = {m: METHODS[m] for m in task["methods"]}
    records = {m: [] for m in methods}
    for idx in range(task["n_images"]):
        gt = generate_one_sample(idx, out, args, board, rng)
        # Local anisotropy of the board->image map at the visible cell centres.
        H = np.array(gt["homography"])
        aniso = []
        for c in gt["cells"]:
            if not c["visible"]:
                continue
            x, y = c["board_xy_mm"]
            w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
            p = H @ np.array([x, y, 1.0])
            J = (H[:2, :2] - np.outer(p[:2] / w, H[2, :2])) / w
            sv = np.linalg.svd(J, compute_uv=False)
            aniso.append(float(sv[0] / sv[1]))
        for m, refine in methods.items():
            det = out / f"det_{m}_{idx:04d}.json"
            r = subprocess.run(
                [str(BIN), "detect", "--target", str(spec_path), "--image",
                 str(out / f"img_{idx:04d}.png"), "--out", str(det),
                 "--marker-diameter", f"{marker_d:.4f}", "--refine", refine],
                capture_output=True, text=True, env=env,
            )
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-2000:])
            records[m].append(score_image(gt, json.load(open(det)), aniso))
            det.unlink()  # keep the output tree small; the records hold what is scored
        (out / f"img_{idx:04d}.png").unlink()
    json.dump(records, open(res_path, "w"))
    return records


def score_image(gt, pred, aniso, gate_px=8.0):
    """Per-marker errors for one image; labels checked against the truth."""
    cells = gt["cells"]
    preds = pred.get("detected_markers", [])
    frame = board_frame_kind(pred)
    matches = match_by_center(cells, preds, gate_px)

    pairs = []
    for m in matches:
        coord = preds[m["pred_idx"]].get("grid_coord")
        c = cells[m["gt_idx"]]
        pairs.append((tuple(coord) if coord is not None else None, (c["u"], c["v"])))
    labelled = [p for p in pairs if p[0] is not None]
    if frame == "absolute":
        rot, trans = ((1, 0), (0, 1)), (0, 0)
    else:
        _, rot, trans = best_symmetry_map(labelled, ROTATIONS[gt["lattice"]["kind"]])

    rows = []
    for m, (pc, gc) in zip(matches, pairs):
        pr = preds[m["pred_idx"]]
        c = cells[m["gt_idx"]]
        coded = "id" in c  # a sparse target has plain cells next to coded ones
        wrong = False
        if pc is not None and rot is not None:
            (a, b), (cc, dd) = rot
            wrong = (a * pc[0] + b * pc[1] + trans[0],
                     cc * pc[0] + dd * pc[1] + trans[1]) != gc
        # A coded marker is identified by its ID; a plain one by its lattice
        # label. Neither present = the board was not resolved (fail closed).
        unlabelled = (pr.get("id") is None) if coded else (pc is None)
        if coded and pr.get("id") is not None and pr["id"] != c["id"]:
            wrong = True
        if not coded and pr.get("id") is not None:
            wrong = True  # a plain cell must carry no ID
        gx, gy = c["true_image_center"]
        rows.append({
            "cell": m["gt_idx"], "dx": pr["center"][0] - gx,
            "dy": pr["center"][1] - gy, "wrong": wrong,
            "unlabelled": unlabelled, "coded": coded,
        })
    return {
        "n_visible": sum(1 for c in cells if c["visible"]),
        "n_visible_coded": sum(1 for c in cells if c["visible"] and "id" in c),
        "n_pred": len(preds), "frame": frame,
        "aniso_median": float(np.median(aniso)), "aniso_max": float(np.max(aniso)),
        "rows": rows,
    }


# ── Statistics ──────────────────────────────────────────────────────────


def usable(img):
    """Matched, labelled, and labelled correctly: the markers whose error is scored."""
    return [r for r in img["rows"] if not r["wrong"] and not r["unlabelled"]]


def arm_stats(imgs):
    ok = [r for i in imgs for r in usable(i)]
    e2 = np.array([r["dx"] ** 2 + r["dy"] ** 2 for r in ok])
    e = np.sqrt(e2)
    n_vis = sum(i["n_visible"] for i in imgs)
    n_match = sum(len(i["rows"]) for i in imgs)
    out = {
        "n_scored": len(ok), "n_visible": n_vis,
        "recall": n_match / n_vis,
        "n_wrong": sum(r["wrong"] for i in imgs for r in i["rows"]),
        "n_frame_none": sum(i["frame"] is None for i in imgs),
        "n_unlabelled": sum(r["unlabelled"] for i in imgs for r in i["rows"]),
        "n_false_pos": sum(i["n_pred"] - len(i["rows"]) for i in imgs),
        "frames": sorted({i["frame"] or "none" for i in imgs}),
    }
    if len(ok) == 0:
        return out
    per = [(sum((r["dx"] ** 2 + r["dy"] ** 2) for r in usable(i)), len(usable(i)))
           for i in imgs]
    rms = math.sqrt(e2.mean())
    boot = _boot_rms(np.array(per), 1000)
    out.update(
        rms=rms, rms_se=float(np.std(boot)), median=float(np.median(e)),
        p95=float(np.percentile(e, 95)), max=float(e.max()),
        bias=[float(np.mean([r["dx"] for r in ok])), float(np.mean([r["dy"] for r in ok]))],
    )
    return out


def _boot_rms(per, n_boot, seed=0):
    """Cluster bootstrap over images of sqrt(sum e^2 / n); per = (S, N) rows."""
    rng = np.random.RandomState(seed)
    k = len(per)
    idx = rng.randint(0, k, size=(n_boot, k))
    s = per[idx, 0].sum(1)
    n = per[idx, 1].sum(1)
    return np.sqrt(s / np.maximum(n, 1))


def of_kind(imgs, coded):
    """The images reduced to their coded (or plain) cells, for a sparse arm.

    ``n_pred`` is set to the kept rows, so false positives (which belong to no
    cell kind) are reported on the whole arm only.
    """
    out = []
    for i in imgs:
        rows = [r for r in i["rows"] if r["coded"] == coded]
        n_vis = i["n_visible_coded"] if coded else i["n_visible"] - i["n_visible_coded"]
        out.append({**i, "rows": rows, "n_visible": n_vis, "n_pred": len(rows)})
    return out


def paired(arm_imgs, arms=ARMS, pairs=(("C", "P1"), ("C", "P2"), ("P1", "P2")),
           min_common=MIN_COMMON):
    """RMS on the cells every arm scored (same image, same cell, label right)."""
    n_img = len(arm_imgs[arms[0]])
    keep = []
    for i in range(n_img):
        sets = [{r["cell"] for r in usable(arm_imgs[a][i])} for a in arms]
        keep.append(set.intersection(*sets))
    per = {}
    for a in arms:
        rows = []
        for i in range(n_img):
            s = sum(r["dx"] ** 2 + r["dy"] ** 2 for r in usable(arm_imgs[a][i])
                    if r["cell"] in keep[i])
            rows.append((s, len(keep[i])))
        per[a] = np.array(rows, dtype=float)
    n = int(per[arms[0]][:, 1].sum())
    if n < min_common:
        return None
    rng = np.random.RandomState(1)
    idx = rng.randint(0, n_img, size=(1000, n_img))
    boots = {a: np.sqrt(per[a][idx, 0].sum(1) / np.maximum(per[a][idx, 1].sum(1), 1))
             for a in arms}
    rms = {a: math.sqrt(per[a][:, 0].sum() / n) for a in arms}
    out = {"n_common": n, "rms": rms}
    for num, den in pairs:
        lr = np.log(boots[num] / boots[den])
        lr = lr[np.isfinite(lr)]
        out[f"{num}/{den}"] = {
            "ratio": rms[num] / rms[den],
            "lo": float(np.exp(np.percentile(lr, 2.5))),
            "hi": float(np.exp(np.percentile(lr, 97.5))),
            "log_se": float(np.std(lr)),
        }
    return out


# ── Report ──────────────────────────────────────────────────────────────


def fmt_ratio(r):
    sig = "*" if (r["lo"] > 1 or r["hi"] < 1) else " "
    return f"{r['ratio']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]{sig}"


def aggregate_ratio(cells, key, sel=lambda c: True):
    """Geometric mean of per-condition ratios and its SE (conditions independent)."""
    return aggregate_pairs([c["paired"][key] for c in cells if sel(c) and c["paired"]])


def aggregate_pairs(sub):
    if not sub:
        return None
    lr = np.array([math.log(s["ratio"]) for s in sub])
    se = math.sqrt(sum(s["log_se"] ** 2 for s in sub)) / len(sub)
    g = lr.mean()
    return {"ratio": math.exp(g), "lo": math.exp(g - 1.96 * se),
            "hi": math.exp(g + 1.96 * se), "n": len(sub),
            "n_sig_lt": sum(1 for s in sub if s["hi"] < 1),
            "n_sig_gt": sum(1 for s in sub if s["lo"] > 1)}


def build_tables(results):
    L = []
    pairs = ("C/P1", "C/P2", "P1/P2")
    for m in METHODS:
        cells = [c for c in results if c["method"] == m]
        L.append(f"### Method `{METHODS[m]}`: per-condition RMS (px) and paired ratios\n")
        L.append("`n` is the scored-marker count per arm (C/P1/P2); `wrong` counts "
                 "label errors (excluded from the RMS); ratios are RMS ratios on the "
                 "cells all three arms scored, with a 95% cluster-bootstrap interval; "
                 "`*` marks an interval excluding 1.\n")
        L.append("| D (P1 inked) | blur | pose | n C/P1/P2 | detect recall C/P1/P2 | wrong C/P1/P2 | unlab C/P1/P2 "
                 "| RMS C | RMS P1 | RMS P2 | C/P1 | C/P2 | P1/P2 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in cells:
            s = c["arms"]
            if any("rms" not in s[a] for a in ARMS) or not c["paired"]:
                L.append(f"| {c['d']} | {c['blur']} | {c['pose']} | "
                         f"{'/'.join(str(s[a]['n_scored']) for a in ARMS)} | "
                         f"{'/'.join(format(s[a]['recall'], '.2f') for a in ARMS)} | "
                         f"{'/'.join(str(s[a]['n_wrong']) for a in ARMS)} | "
                         f"{'/'.join(str(s[a]['n_unlabelled']) for a in ARMS)} | "
                         + " | ".join(f"{s[a]['rms']:.3f}±{s[a]['rms_se']:.3f}" if "rms" in s[a]
                                      else "-" for a in ARMS)
                         + " | - | - | - |")
                continue
            p = c["paired"]
            L.append(
                f"| {c['d']} ({c['d'] * (R_MM + H_MM) / R_MM:.1f}) | {c['blur']} | {c['pose']} | "
                + "/".join(str(s[a]["n_scored"]) for a in ARMS) + " | "
                + "/".join(f"{s[a]['recall']:.2f}" for a in ARMS) + " | "
                + "/".join(str(s[a]["n_wrong"]) for a in ARMS) + " | "
                + "/".join(str(s[a]["n_unlabelled"]) for a in ARMS) + " | "
                + " | ".join(f"{s[a]['rms']:.3f}±{s[a]['rms_se']:.3f}" for a in ARMS) + " | "
                + " | ".join(fmt_ratio(p[k]) for k in pairs) + " |")
        L.append("")
        L.append(f"#### Distribution and bias, `{METHODS[m]}` (all arms, per condition)\n")
        L.append("| D | blur | pose | arm | median | p95 | max | bias (dx, dy) | false pos | frames unresolved |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for c in cells:
            for a in ARMS:
                s = c["arms"][a]
                if "rms" not in s:
                    continue
                L.append(f"| {c['d']} | {c['blur']} | {c['pose']} | {a} | {s['median']:.3f} "
                         f"| {s['p95']:.3f} | {s['max']:.3f} | ({s['bias'][0]:+.3f}, {s['bias'][1]:+.3f}) "
                         f"| {s['n_false_pos']} | {s['n_frame_none']} |")
        L.append("")
        L.append(f"#### Geometric-mean RMS ratio over conditions, `{METHODS[m]}`\n")
        L.append("| slice | " + " | ".join(pairs) + " | conditions (sig<1 / sig>1 for C/P1, C/P2) |")
        L.append("|---|---|---|---|---|")
        slices = [("all", lambda c: True)]
        slices += [(f"D={d}", (lambda d: lambda c: c["d"] == d)(d)) for d in DIAMETERS]
        slices += [(f"blur={b}", (lambda b: lambda c: c["blur"] == b)(b)) for b in BLURS]
        slices += [(f"pose={p}", (lambda p: lambda c: c["pose"] == p)(p)) for p in POSES]
        for name, sel in slices:
            ag = {k: aggregate_ratio(cells, k, sel) for k in pairs}
            if not ag["C/P1"]:
                continue
            L.append(f"| {name} | " + " | ".join(fmt_ratio(ag[k]) for k in pairs)
                     + f" | {ag['C/P1']['n']} ({ag['C/P1']['n_sig_lt']}/{ag['C/P1']['n_sig_gt']},"
                     f" {ag['C/P2']['n_sig_lt']}/{ag['C/P2']['n_sig_gt']}) |")
        L.append("")
    # method effect per arm
    L.append("### Photometric / projective RMS ratio (same images, per arm)\n")
    L.append("| arm | geometric mean phot/proj over conditions |")
    L.append("|---|---|")
    for a in ARMS:
        ratios = []
        for c in (x for x in results if x["method"] == "phot"):
            q = next(x for x in results if x["method"] == "proj" and x["d"] == c["d"]
                     and x["blur"] == c["blur"] and x["pose"] == c["pose"])
            if "rms" in c["arms"][a] and "rms" in q["arms"][a]:
                ratios.append(c["arms"][a]["rms"] / q["arms"][a]["rms"])
        L.append(f"| {a} | {math.exp(np.mean(np.log(ratios))):.3f} (n={len(ratios)}) |")
    L.append("")
    return "\n".join(L)


def sparse_condition(arm_imgs):
    """Per-cell-kind statistics of the sparse arms of one condition.

    Coded cells are paired with arm C and plain cells with P1 (same image, same
    cell, both labelled correctly): the sparse board's coded cell should be as
    good as a fully coded one, its plain cell as good as the filled-footprint
    plain arm.
    """
    out = {}
    for sa in SPARSE_ARMS:
        coded = of_kind(arm_imgs[sa], True)
        plain = of_kind(arm_imgs[sa], False)
        out[sa] = {
            "all": arm_stats(arm_imgs[sa]),
            "coded": {
                "stats": arm_stats(coded),
                "paired": paired({sa: coded, "C": arm_imgs["C"]}, (sa, "C"),
                                 ((sa, "C"),), SPARSE_MIN_COMMON),
            },
            "plain": {
                "stats": arm_stats(plain),
                "paired": paired({sa: plain, "P1": arm_imgs["P1"]}, (sa, "P1"),
                                 ((sa, "P1"),), SPARSE_MIN_COMMON),
            },
        }
    return out


def build_sparse_tables(results, n_images):
    """Arm S: the sparse boards next to C / P1, one section per centre method."""
    L = []
    for m in SPARSE_METHODS:
        L += sparse_method_tables([c for c in results if "sparse" in c and c["method"] == m], m)
    L.append("#### Recall and anchoring per arm (`projective-center`, all conditions)\n")
    L.append("`images unresolved` = images where the pipeline reported no board frame; "
             "`unlabelled` = matched markers without the label their kind needs (an ID "
             "on a coded cell, a lattice label on a plain cell); `wrong` = wrong IDs or "
             "cells, and any ID on a plain cell.\n")
    L.append("| arm | images | images unresolved | recall | matched unlabelled | wrong | false pos |")
    L.append("|---|---|---|---|---|---|---|")
    for a in (*ARMS, *SPARSE_ARMS):
        sts = [c["arms"][a] if a in ARMS else c["sparse"][a]["all"]
               for c in results if c["method"] == "proj"]
        vis = sum(x["n_visible"] for x in sts)
        L.append(
            f"| {a} | {n_images * len(sts)} | {sum(x['n_frame_none'] for x in sts)} | "
            f"{sum(x['recall'] * x['n_visible'] for x in sts) / vis:.3f} | "
            f"{sum(x['n_unlabelled'] for x in sts)} | {sum(x['n_wrong'] for x in sts)} | "
            f"{sum(x['n_false_pos'] for x in sts)} |")
    L.append("")
    return "\n".join(L)


def sparse_method_tables(cells, m):
    """Per-condition and aggregated sparse-arm ratios for one centre method."""
    L = [f"### Arm S: sparse boards (`{METHODS[m]}`)\n",
         "Each sparse board (k = 2: 36 of 144 cells coded; k = 3: 16) is scored per "
         "cell kind. `S/C` is the RMS ratio of its coded cells to the same cells "
         "on the fully coded board, `S/P1` of its plain cells to the same cells on "
         "the filled-footprint plain board (cells both scored, 95% cluster-bootstrap "
         "interval, `*` = excludes 1). Plain cells of S carry no origin dots and are "
         "labelled through the ID-anchored grid.\n"]
    L.append("| arm | D | blur | pose | n coded / plain | RMS coded | RMS plain "
             "| S/C (coded cells) | S/P1 (plain cells) | recall | unlabelled (all cells) | frames unresolved |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")

    def rms(st):
        return f"{st['rms']:.3f}±{st['rms_se']:.3f}" if "rms" in st else "-"

    for sa in SPARSE_ARMS:
        for c in cells:
            e = c["sparse"][sa]
            cp, pp = e["coded"]["paired"], e["plain"]["paired"]
            L.append(
                f"| {sa} | {c['d']} | {c['blur']} | {c['pose']} | "
                f"{e['coded']['stats']['n_scored']} / {e['plain']['stats']['n_scored']} | "
                f"{rms(e['coded']['stats'])} | {rms(e['plain']['stats'])} | "
                f"{fmt_ratio(cp[f'{sa}/C']) if cp else '-'} | "
                f"{fmt_ratio(pp[f'{sa}/P1']) if pp else '-'} | "
                f"{e['all']['recall']:.2f} | {e['all']['n_unlabelled']} | "
                f"{e['all']['n_frame_none']} |")
    L.append("")
    L.append("#### Geometric-mean RMS ratio over conditions (both arms resolved, >= "
             f"{SPARSE_MIN_COMMON} common markers)\n")
    L.append("| arm | slice | S/C, coded cells | S/P1, plain cells | conditions (coded, plain) |")
    L.append("|---|---|---|---|---|")
    slices = [("all", lambda c: True)] + [
        (f"pose={p}", (lambda p: lambda c: c["pose"] == p)(p)) for p in POSES]
    for sa in SPARSE_ARMS:
        for name, sel in slices:
            cs = aggregate_pairs([c["sparse"][sa]["coded"]["paired"][f"{sa}/C"]
                                  for c in cells if sel(c) and c["sparse"][sa]["coded"]["paired"]])
            ps = aggregate_pairs([c["sparse"][sa]["plain"]["paired"][f"{sa}/P1"]
                                  for c in cells if sel(c) and c["sparse"][sa]["plain"]["paired"]])
            L.append(f"| {sa} | {name} | {fmt_ratio(cs) if cs else '-'} | "
                     f"{fmt_ratio(ps) if ps else '-'} | "
                     f"{cs['n'] if cs else 0}, {ps['n'] if ps else 0} |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out_dir", default="tools/out/coding_ablation")
    ap.add_argument("--n_images", type=int, default=10)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--diameters", type=int, nargs="+", default=list(DIAMETERS))
    ap.add_argument("--blurs", type=float, nargs="+", default=list(BLURS))
    ap.add_argument("--poses", nargs="+", choices=list(POSES), default=list(POSES))
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not BIN.exists():
        sys.exit(f"build first: cargo build --release -p ringgrid-cli --bin ringgrid-dev ({BIN})")

    out_root = Path(args.out_dir)
    tasks = []
    for (di, d), pose, (bi, blur), arm in product(
        enumerate(DIAMETERS), args.poses, enumerate(BLURS), (*ARMS, *SPARSE_ARMS)
    ):
        if d not in args.diameters or blur not in args.blurs:
            continue
        tasks.append({
            "d": d, "pose": pose, "blur": blur, "arm": arm,
            "methods": list(SPARSE_METHODS if arm in SPARSE_ARMS else METHODS),
            "n_images": args.n_images, "force": args.force,
            "seed": seed_for(di, pose, bi, args.seed),
            "out": str(out_root / f"d{d}_{pose}_b{blur}" / arm),
        })
    t0 = time.monotonic()
    with ProcessPoolExecutor(args.jobs) as ex:
        recs = []
        for i, r in enumerate(ex.map(run_task, tasks), 1):
            recs.append(r)
            if i % 12 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} tasks, {time.monotonic() - t0:.0f}s", flush=True)

    by = {(t["d"], t["pose"], t["blur"], t["arm"]): r for t, r in zip(tasks, recs)}
    results = []
    for d, pose, blur in sorted({(t["d"], t["pose"], t["blur"]) for t in tasks},
                                key=lambda k: (k[1], k[0], k[2])):
        for m in METHODS:
            arm_imgs = {a: by[(d, pose, blur, a)][m] for a in ARMS}
            first = arm_imgs["C"]
            sparse = {}
            if m in SPARSE_METHODS:
                sparse = {"sparse": sparse_condition(
                    {**arm_imgs, **{a: by[(d, pose, blur, a)][m] for a in SPARSE_ARMS}})}
            results.append({
                **sparse,
                "d": d, "pose": pose, "blur": blur, "method": m,
                "aniso_median": float(np.median([i["aniso_median"] for i in first])),
                "aniso_max": float(np.max([i["aniso_max"] for i in first])),
                "arms": {a: arm_stats(arm_imgs[a]) for a in ARMS},
                "paired": paired(arm_imgs),
            })
    json.dump(results, open(out_root / "results.json", "w"), indent=1)
    tables = build_tables(results) + "\n" + build_sparse_tables(results, args.n_images)
    (out_root / "tables.md").write_text(tables)
    print(tables)


if __name__ == "__main__":
    main()
