"""Summary and paired block bootstrap. Each replicate keeps all crops and scenes."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import output, save
from factorial import ARMS, CONDITIONS, SIZES

RESULTS = output(__file__)
LABELS = ["Arcs", "Arcs + selection", "Windows", "Windows + selection"]
NAMES = [
    "Sharp display",
    "Gray display",
    "RGB display",
    "Binary display",
    "Defocused display",
    "Print 0°",
    "Print 35°",
    "Print 35°, D 32",
]
CONTRASTS = {
    "shape_base": [-1, 0, 1, 0],
    "shape_opt": [0, -1, 0, 1],
    "book_arc": [-1, 1, 0, 0],
    "book_equal": [0, 0, -1, 1],
    "combined": [-1, 0, 0, 1],
    "interaction": [1, -1, -1, 1],
    "opt_arc_minus_base_equal": [0, 1, -1, 0],
}


def read(name):
    with (RESULTS / f"factor_{name}.csv").open() as f:
        return [
            {
                k: v if k in ("scene", "arm") else float(v) if "sse" in k else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def aggregate(name, rows):
    data = defaultdict(list)
    for r in rows:
        for scene in [r["scene"], "all"]:
            data[scene, r["size"], r["arm"]].append(r)
    for (scene, size, arm), rs in data.items():
        rec = {
            "trial": name,
            "scene": scene,
            "size": size,
            "arm": arm,
            "frames": len(rs),
        }
        for k in (
            "success",
            "anchor",
            "wrong",
            "extra",
            "direct",
            "misread",
            "visible",
            "ok",
            "common",
        ):
            rec[k] = sum(r[k] for r in rs)
        for k, n in [("sse", "ok"), ("common_sse", "common")]:
            rec[k.replace("sse", "rms")] = (
                (sum(r[k] for r in rs) / rec[n]) ** 0.5 if rec[n] else ""
            )
        yield rec


def contrasts(name, rows):
    reps = sorted({r["rep"] for r in rows})
    rng = np.random.default_rng(8644)
    indices = rng.integers(len(reps), size=(10000, len(reps)))
    for size in dict.fromkeys(r["size"] for r in rows):
        group = [r for r in rows if r["size"] == size]
        x = np.array(
            [
                [
                    np.mean(
                        [
                            r["success"]
                            for r in group
                            if r["rep"] == rep and r["arm"] == arm
                        ]
                    )
                    for arm in ARMS
                ]
                for rep in reps
            ]
        )
        for k, c in CONTRASTS.items():
            delta = x @ c * 100
            lo, hi = np.percentile(delta[indices].mean(1), [2.5, 97.5])
            yield {
                "trial": name,
                "size": size,
                "contrast": k,
                "pp": delta.mean(),
                "lo": lo,
                "hi": hi,
            }


def plot(rows):
    fig, axes = plt.subplots(1, 4, figsize=(12, 5.1), sharey=True, layout="constrained")
    for ax, arm, title in zip(axes, ARMS, LABELS, strict=True):
        values = {
            (r["scene"], r["size"]): r["success"]
            for r in rows
            if r["arm"] == arm and r["trial"] == "main"
        }
        mat = np.array([[values[c, s] for s in SIZES] for c in CONDITIONS])
        ax.imshow(mat, vmin=0, vmax=32, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(5), ["3.8", "4.3", "5.2", "6.1", "Full"])
        ax.set_yticks(range(8), NAMES)
        ax.set_title(title, weight="bold", pad=10)
        ax.tick_params(length=0, pad=6)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(
                j,
                i,
                str(v),
                ha="center",
                va="center",
                color="white" if v >= 19 else "#142e43",
            )
        ax.spines[:].set_visible(False)
    fig.suptitle(
        "Correct absolute placement: successful frames out of 32",
        weight="bold",
        fontsize=14,
    )
    fig.supxlabel(
        "Side of the crop in marker diameters; last column: the full board",
        fontsize=11,
    )
    fig.savefig(RESULTS / "factor.png", dpi=135)


if __name__ == "__main__":
    summary = []
    diffs = []
    for name in ("main", "random", "fixed", "hex", "guard"):
        records = read(name)
        summary.extend(aggregate(name, records))
        if name != "guard":
            diffs.extend(contrasts(name, records))
    save(RESULTS / "factor_summary.csv", summary)
    save(RESULTS / "factor_contrasts.csv", diffs)
    plot(summary)
