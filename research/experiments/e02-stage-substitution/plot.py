"""Frame counts, not point-level statistics."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

here = Path(__file__).resolve().parent
arms = [
    "base",
    "bank",
    "tilt",
    "ray",
    "tilt+ray",
    "add+snap",
    "add+snap+ray",
    "phase",
    "map+phase",
    "origin",
    "id",
    "add+snap+id",
    "photo",
]
labels = [
    "Baseline",
    "7 voting shapes",
    "Known tilt",
    "Known rim search",
    "Tilt + rim search",
    "All true seeds",
    "Seeds + rim search",
    "Known phase",
    "Projection + phase",
    "Grid placement",
    "ID + rotation",
    "Seeds + ID + rotation",
    "Photometric",
]
cases = ["clean", "small", "oblique", "blur", "tilted", "steep"]
ticks = [
    "0°\n32 / .8",
    "0°\n20 / 1.6",
    "35°\n20 / 1.6",
    "0°\n20 / 2.1",
    "55°\n32 / 1",
    "65°\n32 / 1",
]
with (here / "summary7.csv").open() as f:
    data = {
        (r["field"], r["arm"], r["case"]): int(r["success"]) for r in csv.DictReader(f)
    }
fig, axes = plt.subplots(1, 2, figsize=(11, 6.6), layout="constrained")
colors = LinearSegmentedColormap.from_list("o", ["#f2f4f7", "#87cebf", "#075260"])
for ax, field in zip(axes, ["full", "crop"], strict=True):
    z = np.array([[data[field, a, c] for c in cases] for a in arms])
    ax.imshow(z, cmap=colors, vmin=0, vmax=6, aspect="auto")
    for (i, j), v in np.ndenumerate(z):
        ax.text(
            j,
            i,
            str(v),
            ha="center",
            va="center",
            color="white" if v > 4 else "#10243b",
        )
    ax.set_xticks(range(len(ticks)), ticks, fontsize=9)
    ax.set_yticks(range(len(arms)), labels if field == "full" else [""] * len(arms))
    ax.set_title(
        "Full board" if field == "full" else "Crop spanning 5.2 diameters", pad=12
    )
    ax.set_xlabel("Tilt, diameter / blur σ (px)", labelpad=9)
    ax.tick_params(length=0, pad=6)
    for i in [0, 1, 6, 11]:
        ax.axhline(i + 0.5, c="white", lw=2)
    for edge in ax.spines.values():
        edge.set_visible(False)
fig.suptitle("Correct absolute placements out of six paired views", fontsize=16)
fig.savefig(here / "placements.png", dpi=165)
