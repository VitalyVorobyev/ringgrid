"""Measured single-marker results for geometry-dependent profile weights."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge

from boards import BITS, R
from tables import RESULTS, groups, save


def results():
    summary = []
    for (name,), rs in groups(RESULTS / "radial_joint_frames.csv", ["name"]).items():
        for j in [-1, 0, 1, 2, 3, 4]:
            selected = [r for r in rs if j == -1 or int(r["scene"]) == j]
            stats = {
                k: sum(int(r[k]) for r in selected)
                for k in ("right", "wrong", "total", "tail", "proposal", "extra")
            }
            rms = (sum(float(r["sse"]) for r in selected) / stats["proposal"]) ** 0.5
            summary.append(
                {
                    "name": name,
                    "scene": j,
                    **stats,
                    "rms": rms,
                    "success": stats["right"] / stats["total"],
                    "error": stats["wrong"] / stats["total"],
                }
            )
    save("radial_joint_summary.csv", summary)
    return {r["name"]: r for r in summary if r["scene"] == -1}


def plot(data):
    src = groups(RESULTS / "radial_joint.csv", ["name"])
    src["mirror",] = [{"r0": 2.910, "r1": 3.975, "r2": 4.535}]
    src["symmetric",] = [{"r0": 2.910, "r1": 3.863, "r2": 4.423}]
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.8))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.81, bottom=0.29, wspace=0.04)
    for ax, key, title in zip(
        axes,
        ["base", "symmetric", "mirror", "free_balanced", "free_read"],
        [
            "Штатный",
            "Полоса 0.560 мм",
            "Сдвиг наружу",
            "Двойная ширина",
            "Тонкие ободки",
        ],
        strict=True,
    ):
        a, b, c = [float(src[key,][0][k]) for k in ("r0", "r1", "r2")]
        r = data[key]
        ax.add_patch(Circle((0, 0), R, color="#162b40", lw=0))
        ax.add_patch(Circle((0, 0), a, color="white", lw=0))
        for i, bit in enumerate(BITS[0]):
            if bit:
                ax.add_patch(
                    Wedge(
                        (0, 0),
                        c,
                        180 + i * 22.5,
                        180 + (i + 1) * 22.5,
                        width=c - b,
                        color="white",
                        lw=0,
                    )
                )
        ax.set(xlim=(-R * 1.05, R * 1.05), ylim=(R * 1.05, -R * 1.05), aspect="equal")
        ax.axis("off")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.text(
            0.5,
            -0.05,
            f"{b - a:.3f}   /   {c - b:.3f}   /   {R - c:.3f}",
            ha="center",
            va="top",
            transform=ax.transAxes,
            color="#526779",
        )
        ax.text(
            0.5,
            -0.20,
            f"ID {100 * r['success']:.1f}%  ·  RMS {r['rms']:.4f} px",
            ha="center",
            transform=ax.transAxes,
            weight="bold",
            fontsize=10,
            color="#007366",
        )
    fig.suptitle(
        "Одинаковый внешний диаметр 10.752 мм   ·   вес контуров подобран для каждой геометрии",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.025,
        "Размеры в мм   /   внутренний ободок, кодовая полоса, внешний ободок",
        ha="center",
        fontsize=10,
    )
    fig.savefig(RESULTS / "radial_markers.png", dpi=145)


if __name__ == "__main__":
    plot(results())
