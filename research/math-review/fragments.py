"""Test the shipping decoder on the same display views and a fixed central crop."""

import numpy as np

from boards import rg
from panel import display
from tables import save


def frames():
    cfg = rg.DetectConfig(rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152))
    cfg.scale = rg.FixedScale(rg.MarkerScalePrior(13, 25))
    cfg.circle_refinement = rg.CircleRefinementMethod("projective_center")
    detector = rg.Detector.with_config(cfg)
    for rep in range(4):
        for p in (30, 60):
            for kind in ("arc", "equal"):
                for mode in ("gray", "rgb", "gamma", "corrected", "binary"):
                    im, truth = display(p, rep, kind, 20, 1.6, mode)
                    for border in (0, 59, 77, 82):
                        sub = im[border : 240 - border, border : 240 - border].copy()
                        target = truth - border
                        res, diag = detector.detect_with_diagnostics(sub)
                        visible = ((target >= 11) & (target <= len(sub) - 12)).all(1)
                        ok = wrong = read = bad = total = 0
                        seen = set()
                        for m, q in zip(
                            res.detected_markers, diag.markers, strict=True
                        ):
                            dist = np.linalg.norm(target - m.center, axis=1)
                            i = int(dist.argmin())
                            if dist[i] >= 5 or i in seen:
                                wrong += 1
                                continue
                            seen.add(i)
                            if m.id is not None and m.id != i:
                                wrong += 1
                            if visible[i]:
                                total += 1
                                ok += int(m.id == i)
                                if q.decode is not None:
                                    read += int(q.decode.best_id == i)
                                    bad += int(q.decode.best_id != i)
                        yield {
                            "rep": rep,
                            "p": p,
                            "kind": kind,
                            "mode": mode,
                            "border": border,
                            "visible": sum(visible),
                            "returned": total,
                            "read": read,
                            "bad": bad,
                            "ok": ok,
                            "wrong_extra": wrong,
                            "anchor": int(
                                bool(
                                    res.board_frame and res.board_frame.origin_resolved
                                )
                            ),
                        }


if __name__ == "__main__":
    save("fragments.csv", list(frames()))
