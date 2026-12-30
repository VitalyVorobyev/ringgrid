"""Paired center comparison on matched, distorted coded scenes.

Supply one directory per blur level, in the same seed order. Each must
contain gt_*.json and its PNGs. The same image draw is resampled together
across blur levels, camera modes and detectors. See docs/studies/center-validation.md.

With --across-methods the two sides are the projective and the photometric
centres of the --candidate binary instead of two binaries with one method.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from run_synth_eval import camera_cli_args_from_gt
from score_detect_target import match_by_center

MODES = ("raw", "calibrated", "self")
METHODS = ("projective-center", "photometric")


def detect(binary, method, mode, file, gt, output, diameter):
    flags = {
        "raw": [],
        "calibrated": camera_cli_args_from_gt(gt),
        "self": ["--self-undistort"],
    }
    if not flags["calibrated"]:
        raise ValueError(f"{file} has no camera")
    output.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        [
            binary,
            "detect",
            "--image",
            file.parent / gt["image_file"],
            "--marker-diameter",
            str(diameter),
            "--refine",
            method,
            "--out",
            output,
            *flags[mode],
            *(["--target", file.parent / gt["target"]] if "target" in gt else []),
        ],
        env={**os.environ, "RAYON_NUM_THREADS": "1", "RUST_LOG": "error"},
        check=True,
    )
    return json.loads(output.read_text())["detected_markers"]


def score(gt, predictions, method):
    cells = [m for m in gt["markers"] if m["visible"]]
    matches = match_by_center(cells, predictions, gate_px=8)
    errors = {}
    wrong = fallback = unlabelled = 0
    unmatched = len(predictions) - len(matches)
    for match in matches:
        m = predictions[match["pred_idx"]]
        cell = cells[match["gt_idx"]]
        key = cell["id"]
        if m.get("id") is None:
            unlabelled += 1
        elif m["id"] != key:
            wrong += 1
        else:
            errors[key] = np.subtract(m["center"], cell["true_image_center"])
            fallback += m["center_source"]["kind"] != method.replace("-", "_")
    return errors, [len(cells), len(errors), wrong, unmatched, unlabelled, fallback]


def compare_image(pair):
    (left, counts_l), (right, counts_r) = pair
    ids = sorted(left.keys() & right.keys())
    # Keep zero-match images in coverage and in the cluster bootstrap.
    d = np.array([[left[k], right[k]] for k in ids]).reshape(-1, 2, 2)
    return d, [counts_l, counts_r]


def by_tilt(pairs, scenes):
    """Pool matched errors in the renderer's roll-aligned image axes."""
    groups = {}
    for pair, gt in zip(pairs, scenes, strict=True):
        if "tilt_deg" not in gt or "homography" not in gt:
            return {}
        x, y = np.asarray(gt["homography"])[:2, 0]
        axis = np.array([-y, x]) / np.hypot(x, y)
        errors, _ = compare_image(pair)
        groups.setdefault(gt["tilt_deg"], []).append((errors, errors @ axis))

    report = {}
    for tilt, rows in sorted(groups.items()):
        errors, signed = (np.concatenate(items) for items in zip(*rows))
        norms = np.linalg.norm(errors, axis=2)
        stats = {
            "common": len(errors),
            "images_without_pairs": sum(len(e) == 0 for e, _ in rows),
        }
        if len(errors):
            stats.update(
                rms_px=np.sqrt(np.mean(norms**2, axis=0)).tolist(),
                signed_mean_px=signed.mean(axis=0).tolist(),
                max_px=norms.max(axis=0).tolist(),
                over_01_px=(norms > 0.1).sum(axis=0).tolist(),
            )
        report[tilt] = stats
    return report


def summarize(pairs, n_images):
    deltas, counts = zip(*(compare_image(p) for p in pairs))
    # modes x blur levels x images x [count, sum squared left, sum squared right]
    sums = np.array([[len(d), *(d * d).sum(axis=(0, 2))] for d in deltas])
    sums = sums.reshape(len(MODES), -1, n_images, 3)
    counts = np.asarray(counts).reshape(*sums.shape[:3], 2, 6)
    draws = np.random.default_rng(42).integers(n_images, size=(5000, n_images))
    result = {}
    for label, indices in [
        ("raw", [0]),
        ("calibrated", [1]),
        ("self", [2]),
        ("uncalibrated", [0, 2]),
    ]:
        group = sums[indices]

        def rms(totals, label=label):
            if np.any(totals[..., 0] == 0):
                raise ValueError(
                    f"No paired detections in a {label} condition or resample"
                )
            return np.sqrt((totals[..., 1:] / totals[..., :1]).mean(axis=(0, 1)))

        sampled = group[:, :, draws, :].sum(axis=3)
        # Some resamples draw only unresolved boards at severe blur.
        # RMS is undefined there. Report how often that happened.
        valid = (sampled[..., 0] > 0).all(axis=(0, 1))
        if valid.mean() < 0.975:
            raise ValueError(f"Too few resolved images for a {label} interval")
        boot = rms(sampled[:, :, valid, :])
        per_mode = len(deltas) // len(MODES)
        rows = np.concatenate(
            [d for i in indices for d in deltas[i * per_mode : (i + 1) * per_mode]]
        )
        totals = counts[indices].sum(axis=(0, 1, 2))
        keys = ("visible", "correct", "wrong", "unmatched", "unlabelled", "fallback")
        result[label] = {
            "rms_px": rms(group.sum(axis=2)).tolist(),
            "condition_rms_px": [
                rms(group[:, i : i + 1].sum(axis=2)).tolist()
                for i in range(group.shape[1])
            ],
            "delta_ci95_px": np.quantile(
                boot[:, 1] - boot[:, 0], [0.025, 0.975]
            ).tolist(),
            "common": len(rows),
            "empty_resamples": int((~valid).sum()),
            "images_without_pairs": int((group[..., 0] == 0).sum()),
            "bias_xy_px": rows.mean(axis=0).tolist(),
            "p95_px": np.percentile(np.linalg.norm(rows, axis=2), 95, axis=0).tolist(),
            "coverage": dict(zip(keys, totals.T.tolist())),
            "condition_coverage": [
                dict(zip(keys, row.T.tolist()))
                for row in counts[indices].sum(axis=(0, 2))
            ],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path, nargs="+")
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--baseline", type=Path)
    reference.add_argument(
        "--across-methods",
        action="store_true",
        help="Compare the candidate's two methods on the rings both return",
    )
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--accepted-only",
        action="store_true",
        help="Restrict both accuracy and coverage to requested center sources",
    )
    parser.add_argument("--diameter", type=float, default=32)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    # Each comparison is a pair of (output folder, binary, method).
    if args.across_methods:
        comparisons = {
            "photometric-vs-projective": [
                ("candidate", args.candidate, method) for method in METHODS
            ]
        }
    else:
        comparisons = {
            method: [
                ("baseline", args.baseline, method),
                ("candidate", args.candidate, method),
            ]
            for method in args.methods
        }
    scenes = [sorted(d.glob("gt_*.json")) for d in args.scenes]
    seeds = [[json.loads(f.read_text())["seed"] for f in files] for files in scenes]
    if (
        len(seeds[0]) < 2
        or len(set(seeds[0])) != len(seeds[0])
        or any(s != seeds[0] for s in seeds)
    ):
        parser.error(
            "Use two or more images per condition and identical seeds across conditions"
        )
    args.out.mkdir(parents=True, exist_ok=False)

    def evaluate(task):
        sides, mode, condition, file = task
        gt = json.loads(file.read_text())
        result = []
        for name, binary, method in sides:
            path = args.out / name / method / mode / str(condition) / file.name
            pred = detect(binary.resolve(), method, mode, file, gt, path, args.diameter)
            if args.accepted_only:
                pred = [
                    m
                    for m in pred
                    if m["center_source"]["kind"] == method.replace("-", "_")
                ]
            result.append(score(gt, pred, method))
        return result

    report = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for label, sides in comparisons.items():
            tasks = [
                (sides, mode, i, f)
                for mode in MODES
                for i, files in enumerate(scenes)
                for f in files
            ]
            pairs = list(pool.map(evaluate, tasks))
            report[label] = summarize(pairs, len(seeds[0]))
            truth = [json.loads(f.read_text()) for files in scenes for f in files]
            for i, mode in enumerate(MODES):
                block = pairs[i * len(truth) : (i + 1) * len(truth)]
                if table := by_tilt(block, truth):
                    report[label][mode]["by_tilt_deg"] = table
    text = json.dumps(report, indent=2)
    (args.out / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
