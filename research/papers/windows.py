"""Equal-area candidates. Run from the repository root with .venv/bin/python."""

from math import gamma, pi, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

area = 4 * (pi / 8) * 0.448
theta = np.linspace(0, 2 * pi, 4097)
fig, axes = plt.subplots(2, 3, figsize=(10, 7), layout="constrained")
for ax, (label, span, power) in zip(
    axes.flat,
    [
        ("Full sector", 1, None),
        ("Gapped sector", 0.72, None),
        ("Tangential ellipse", 0.64, 2),
        ("Circle", sqrt(area / pi), 2),
        ("Rounded rectangle", 0.59, 4),
        ("Radial ellipse", 0.34, 2),
    ],
    strict=True,
):
    if power is None:
        a = span * pi / 16
        b = 0.224 / span
        angle = np.linspace(-a, a, 1025)
        z = np.r_[(4 + b) * np.exp(1j * angle), (4 - b) * np.exp(-1j * angle)]
    else:
        a = span
        b = area * gamma(1 + 2 / power) / (4 * a * gamma(1 + 1 / power) ** 2)
        v = np.exp(1j * theta)
        z = 4 + v / (abs(v.real / b) ** power + abs(v.imag / a) ** power) ** (1 / power)
    assert abs(np.angle(z)).max() <= pi / 16 + 1e-12
    assert 2.624 < abs(z).min() and abs(z).max() < 5.376
    assert abs((z.conj() * np.roll(z, -1)).imag.sum() / 2 - area) < 1e-5
    for radius, color in [(5.376, "#152b42"), (2.624, "white")]:
        ax.add_patch(Circle((0, 0), radius, color=color))
    for j, bit in enumerate("1101001110010010"):
        if bit == "1":
            pts = z * np.exp(1j * (j + 0.5) * pi / 8)
            ax.fill(pts.real, pts.imag, color="white", lw=0.25)
    ax.set(aspect="equal", xlim=(-5.6, 5.6), ylim=(-5.6, 5.6))
    ax.set_title(label)
    ax.axis("off")
fig.savefig(Path(__file__).with_suffix(".png"), dpi=160)
