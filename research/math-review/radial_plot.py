"""Plot measured trade-offs. Model labels are not empirical optimality claims."""

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tables import RESULTS, groups, save


def finish():
    out = []
    for (name, key), rs in groups(
        RESULTS / "radial_final.csv", ["name", "weight"]
    ).items():
        for ss in [9, 15]:
            records = [r for r in rs if int(r["ss"]) == ss]
            for j in [-1, 0, 1, 2, 3, 4]:
                data = [r for r in records if j == -1 or int(r["scene"]) == j]
                stats = {
                    k: sum(int(r[k]) for r in data)
                    for k in ("total", "right", "wrong", "extra", "proposal", "tail")
                }
                out.append(
                    {
                        "name": name,
                        "weight": key,
                        "ratio": rs[0]["ratio"],
                        "ss": ss,
                        "scene": j,
                        **stats,
                        "rms": np.sqrt(
                            sum(float(r["sse"]) for r in data) / stats["proposal"]
                        ),
                    }
                )
    save("radial_confirm.csv", out)
    return [r for r in out if r["scene"] == -1 and r["ss"] == 9]


def plot(rows):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    colors = ["#555c72", "#087d78", "#cb5c26", "#774394"]
    for ((name,), rs), label, color in zip(
        groups(RESULTS / "radial_shift.csv", ["family"]).items(),
        ["2.624 / 0.448", "3.262 / 0.686", "2.870 / 0.448", "2.910 / 0.560"],
        colors,
        strict=True,
    ):
        ax.plot(
            [float(r["offset"]) for r in rs],
            [float(r["rms"]) for r in rs],
            label=label,
            color=color,
            marker="o",
            ms=4,
        )
    ax.axvline(0, color="#8897a3", ls="--", lw=1)
    ax.legend(title="Отверстие / полоса, мм", frameon=False, fontsize=9)
    ax.set(
        xlabel="Сдвиг от равных толщин, мм  → наружу",
        ylabel="RMS центра, пиксели камеры",
    )
    ax.set_title("Сдвиг полосы при весах по длине", loc="left", weight="bold")
    names = ["base", "middle", "symmetric", "mirror", "free_precision"]
    for key, label, color in zip(
        ["equal", "length", "model"],
        ["Равные", "По длине", "По модели"],
        colors,
        strict=False,
    ):
        y = [
            next(r["rms"] for r in rows if r["name"] == name and r["weight"] == key)
            for name in names
        ]
        bx.plot(range(len(y)), y, marker="o", label=label, color=color)
    bx.set_xticks(
        range(len(names)),
        ["Штатный", "Внутрь", "По центру", "Наружу", "Широкая\nполоса"],
        fontsize=9,
    )
    bx.set(ylabel="RMS центра, пиксели камеры")
    bx.set_title("Проверка трёх способов взвешивания", loc="left", weight="bold")
    bx.legend(frameon=False, loc="upper left")
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.22)
        a.set_ylim(bottom=0)
    fig.savefig(RESULTS / "radial.png", dpi=145)


if __name__ == "__main__":
    plot(finish())
