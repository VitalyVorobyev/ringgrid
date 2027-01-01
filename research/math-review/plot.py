"""Publish the aggregate tables and a figure from the local runs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from boards import OUT

dst = Path(__file__).parent / "results"
dst.mkdir(exist_ok=True)
data = {}
for name in [
    "isolated",
    "radius",
    "flips",
    "summary",
    "paired",
    "crops",
    "common_hex",
    "validation",
]:
    s = (OUT / f"{name}.csv").read_text()
    (dst / f"{name}.csv").write_text(s)
    data[name] = list(csv.DictReader(s.splitlines()))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
colors = ["#415773", "#00837c", "#cd542e", "#8562a0"]
names = ["Штатный", "Малая |H₁|", "Контраст битов", "Смешанный"]
row = data["common_hex"][0]
assert row["case"] == "full_0_2.4_projective_center"
for i, key in enumerate(["base", "harmonic", "margin", "mix"]):
    t = next(
        r
        for r in data["crops"]
        if r["tilt"] == "0"
        and r["sigma"] == "2.4"
        and r["stage"] == "projective_center"
        and r["group"] == key
    )
    for a, val, label in [
        (ax, float(row[key]), f"{float(row[key]):.4f}"),
        (bx, int(t["anchored"]), t["anchored"] + " / 8"),
    ]:
        a.barh(i, val, color=colors[i], height=0.56)
        a.annotate(
            label, (val, i), xytext=(5, 0), textcoords="offset points", va="center"
        )
for a, limit, title, x in [
    (ax, 0.078, "Полная доска · 608 общих точек", "RMS центра, пиксели   ↓"),
    (bx, 8, "Фрагменты · 4 пары кадров", "Успешные привязки   ↑"),
]:
    a.set(xlim=(0, limit), ylim=(3.6, -0.6), xlabel=x)
    a.set_title(title, loc="left", pad=12, weight="bold")
    a.set_yticks(range(4), names if a is ax else [""] * 4)
    a.spines[:].set_visible(False)
    a.tick_params(length=0, pad=6)
    a.grid(axis="x", alpha=0.22)
    a.set_axisbelow(True)
fig.suptitle(
    "RingGrid   /   синтетика   •   203 ячейки   •   D = 20 px   •   σ = 2.4 px   •   0°   •   projective_center",
    fontsize=11,
    color="#415773",
)
fig.savefig(dst / "tradeoff.png", dpi=155)
