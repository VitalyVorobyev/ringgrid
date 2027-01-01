"""Show translation and local error separately for the display model."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compare import RESULTS

with (RESULTS / "panel.csv").open() as f:
    rows = list(csv.DictReader(f))
fig, axs = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, layout="constrained")
for ax, p in zip(axs, ["30", "60"], strict=True):
    data = [r for r in rows if r["p"] == p]
    assert [r["mode"] for r in data] == ["binary", "gray", "gamma", "corrected", "rgb"]
    y = np.arange(5)
    for k, color, title, offset in [
        ("raw", "#39546e", "До коррекции", -0.18),
        ("residual", "#169484", "После вычитания сдвига", 0.18),
    ]:
        vals = [float(r[k]) for r in data]
        ax.barh(y + offset, vals, height=0.32, color=color, label=title)
        for a, b in zip(y + offset, vals, strict=True):
            ax.text(b + 0.0006, a, f"{b:.4f}", va="center", fontsize=9)
    ax.set(
        yticks=y,
        yticklabels=[
            "Бинарная",
            "16 уровней",
            "γ = 2.2",
            "С коррекцией γ",
            "RGB-полосы",
        ],
        xlim=(0, 0.061),
        ylim=(4.6, -0.6),
        xlabel="RMS центра, пиксели камеры",
    )
    ax.set_title(
        f"{p} пикселей дисплея на диаметр", loc="left", weight="bold", fontsize=11
    )
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
fig.legend(
    *axs[0].get_legend_handles_labels(),
    loc="outside upper center",
    ncol=2,
    frameon=False,
)
fig.savefig(RESULTS / "display.png", dpi=135)
