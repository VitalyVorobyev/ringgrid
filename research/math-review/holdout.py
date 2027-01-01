"""New dictionary assignments, phases and crops, one paired outcome per board."""

import numpy as np

from boards import WORDS, N, rg
from panel import display
from tables import save


def run(ss=8):
    for rep in range(48):
        rng = np.random.default_rng(51510 + rep)
        ids = rng.choice(len(WORDS), N, replace=False).tolist()
        x, y = rng.integers(43, 112, size=2)
        spec = rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152).to_dict()
        spec["coding"]["id_assignment"] = ids
        cfg = rg.DetectConfig(rg.TargetLayout.from_dict(spec))
        cfg.scale = rg.FixedScale(rg.MarkerScalePrior(13, 25))
        cfg.circle_refinement = rg.CircleRefinementMethod("projective_center")
        detector = rg.Detector.with_config(cfg)
        row = {"rep": rep, "x": x, "y": y}
        for kind in ("arc", "equal"):
            im, t = display(30, rep + 100, kind, 20, 1.6, "gray", ss=ss, ids=tuple(ids))
            sub = im[y : y + 86, x : x + 86].copy()
            t = t - [x, y]
            visible = ((t >= 11) & (t <= 74)).all(1)
            row["visible"] = int(sum(visible))
            out = detector.detect(sub)
            good = wrong = 0
            seen = set()
            for m in out.detected_markers:
                dist = np.linalg.norm(t - m.center, axis=1)
                i = int(dist.argmin())
                if dist[i] >= 5 or i in seen or (m.id is not None and m.id != ids[i]):
                    wrong += 1
                elif visible[i] and m.id == ids[i]:
                    good += 1
                seen.add(i)
            row[kind + "_anchor"] = int(
                bool(out.board_frame and out.board_frame.origin_resolved)
            )
            row[kind + "_ok"] = good
            row[kind + "_wrong_extra"] = wrong
        yield row


if __name__ == "__main__":
    save("holdout.csv", list(run()))
    save("holdout16.csv", list(run(16)))
