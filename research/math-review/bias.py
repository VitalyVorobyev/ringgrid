"""Separate frame translation from residual center error on sharp display views."""

import csv

import numpy as np

from boards import N, rg
from compare import RESULTS
from panel import display


def check():
    for p in (30, 60):
        for rep in range(4):
            for mode in ("binary", "gray", "gamma", "corrected", "rgb"):
                im, t = display(p, rep, "arc", 32, 0.8, mode)
                cfg = rg.DetectConfig(
                    rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152)
                )
                cfg.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * 32, 1.25 * 32))
                cfg.circle_refinement = rg.CircleRefinementMethod("photometric")
                out = rg.Detector.with_config(cfg).detect(im)
                pts = sorted(out.detected_markers, key=lambda m: m.id)
                assert [m.id for m in pts] == list(range(N))
                e = np.array([m.center for m in pts]) - t
                assert np.max(abs(e)) < 1
                u = e.mean(0)
                yield {
                    "p": p,
                    "rep": rep,
                    "mode": mode,
                    "dx": u[0],
                    "dy": u[1],
                    "raw": np.mean((e**2).sum(1)) ** 0.5,
                    "residual": np.mean(((e - u) ** 2).sum(1)) ** 0.5,
                }


if __name__ == "__main__":
    with (RESULTS / "bias.csv").open("w") as f:
        for i, row in enumerate(check()):
            if i == 0:
                w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                w.writeheader()
            w.writerow(row)
