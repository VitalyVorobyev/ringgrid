"""Transfer the frozen ranking to 203 coded cells and new poses."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import H1, output, rg, save
from factorial import ARMS, evaluate, scores
from hexboard import HEX, render


def block(args):
    rep, opt = args
    rng = np.random.default_rng(515850 + rep)
    perm = rng.permutation(len(HEX))
    off = rng.integers(-65, 66, size=2)
    data = {}
    for arm in ARMS:
        shape, book = arm.split("_")
        ids = opt[perm] if book == "opt" else perm
        spec = rg.TargetLayout.default_hex().to_dict()
        spec["coding"]["id_assignment"] = ids.tolist()
        cfg = rg.DetectConfig(rg.TargetLayout.from_dict(spec))
        cfg.scale = rg.FixedScale(rg.MarkerScalePrior(13, 25))
        cfg.circle_refinement = rg.CircleRefinementMethod("projective_center")
        det = rg.Detector.with_config(cfg)
        for name, tilt, b in [
            ("print", 0, 1.6),
            ("tilt", 35, 1.6),
            ("defocus_print", 0, 2.0),
        ]:
            im, t = render(tilt, b, rep + 100, ids, shape=shape)
            for size in (86, 104, 122, 166, 0):
                w = size or len(im)
                x, y = 240 - w // 2 + off if size else (0, 0)
                sub = im[y : y + w, x : x + w].copy()
                stats, e = evaluate(det, sub, t - [x, y], 20, ids)
                row = {"rep": rep, "scene": name, "size": size, "arm": arm, **stats}
                data.setdefault((name, size), []).append((row, e))
    for group in data.values():
        common = set.intersection(*(set(e) for _, e in group))
        assert len({r["visible"] for r, _ in group}) == 1
        for row, e in group:
            row.update(common=len(common), common_sse=sum(e[i] for i in sorted(common)))
    return [r for g in data.values() for r, _ in g]


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    out = output(__file__, smoke)
    _, score = scores()
    opt = np.lexsort((np.arange(len(score)), abs(H1), -score))[: len(HEX)]
    save(out / "subset203.csv", [{"index": i, "id": v} for i, v in enumerate(opt)])
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = []
        for i, part in enumerate(pool.map(block, [(j, opt) for j in range(1 if smoke else 12)])):
            rows.extend(part)
            print(i + 1, flush=True)
        save(out / "factor_hex.csv", rows)
