"""Paired 2x2 trial. The word subset is frozen on isolated optical predictions.

`--smoke` runs one repetition and writes to tools/out/ instead of results/.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import ANGLES, BITS, H1, WORDS, N, R, image, output, rg, save
from display import display
from optics import SEEDS, basis, sample

ARMS = ("arc_base", "arc_opt", "equal_base", "equal_opt")
CONDITIONS = {
    "sharp": (20, 0, 0.8),
    "gray": (20, 0, 1.6),
    "rgb": (20, 0, 1.6),
    "binary": (20, 0, 1.6),
    "defocus": (20, 0, 1.9),
    "print": (20, 0, 1.6),
    "tilt": (20, 35, 1.6),
    "large": (32, 35, 2.4),
}
SIZES = (76, 86, 104, 122, 0)


def scores():
    margins = []
    for d, b in [(24, 1.8), (24, 2.2), (28, 2.5)]:
        for phase in SEEDS:
            x, y, a = phase
            loc = x + 1j * y + 2 * d / R * np.exp(1j * (ANGLES + a))
            ink = sample(basis(d, b, phase, "plain").sum(0, keepdims=True), loc)
            for shape in ("arc", "dot_equal"):
                s = BITS @ sample(basis(d, b, phase, shape), loc) - ink
                margins.append(
                    np.where(BITS, s, np.inf).min(1) - np.where(BITS, -np.inf, s).max(1)
                )
    # Worst geometry after normalizing contrast by within-condition rank.
    m = np.array(margins)
    ranks = np.argsort(np.argsort(m, axis=1, kind="stable"), axis=1, kind="stable") / (
        len(WORDS) - 1
    )
    robust = np.quantile(ranks.reshape(-1, 2, len(WORDS)), 0.1, axis=0)
    return robust, robust.min(0)


def detector(ids, d):
    spec = rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152).to_dict()
    spec["coding"]["id_assignment"] = ids.tolist()
    cfg = rg.DetectConfig(rg.TargetLayout.from_dict(spec))
    cfg.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * d, 1.25 * d))
    cfg.circle_refinement = rg.CircleRefinementMethod("projective_center")
    return rg.Detector.with_config(cfg)


def evaluate(det, im, t, d, ids):
    out, diag = det.detect_with_diagnostics(im)
    margin = 0.55 * d
    visible = ((t >= margin) & (t <= len(im) - 1 - margin)).all(1)
    wrong = extra = direct = misread = 0
    err = {}
    seen = set()
    for m, q in zip(out.detected_markers, diag.markers, strict=True):
        dist = np.linalg.norm(t - m.center, axis=1)
        i = int(dist.argmin())
        if dist[i] >= d / 4 or i in seen:
            extra += 1
            continue
        seen.add(i)
        if m.id is not None and m.id != ids[i]:
            wrong += 1
        if visible[i]:
            if q.decode is not None:
                direct += int(q.decode.best_id == ids[i])
                misread += int(q.decode.best_id != ids[i])
            if m.id == ids[i]:
                err[i] = dist[i] ** 2
    anchor = int(bool(out.board_frame and out.board_frame.origin_resolved))
    return {
        "visible": int(visible.sum()),
        "anchor": anchor,
        "success": int(anchor and not wrong and not extra and bool(err)),
        "wrong": wrong,
        "extra": extra,
        "direct": direct,
        "misread": misread,
        "ok": len(err),
        "sse": sum(err.values()),
    }, err


def block(args):
    """One paired block: same order of cells, noise and crop offset for all four arms."""
    rep, opt, control, *alt = args
    rng = np.random.default_rng(76300 + rep)
    order = rng.permutation(N)
    base = alt[0] if alt else np.arange(N)
    if control == "random":
        base = rng.choice(len(WORDS), N, replace=False)
    if control == "fixed":
        order = np.arange(N)
    offset = rng.integers(-32, 33, 2)
    data = {}
    for arm in ARMS:
        shape, book = arm.split("_")
        ids = (opt if book == "opt" else base)[order]
        for name, (d, tilt, sigma) in CONDITIONS.items():
            if control != "main" and name not in ("gray", "tilt", "defocus"):
                continue
            if name in ("print", "tilt", "large"):
                im, t = image(d, tilt, rep % 6, 7, ids, shape, sigma, seed=98100 + rep)
            else:
                mode = name if name in ("binary", "rgb") else "gray"
                im, t = display(30, rep + 1000, shape, d, sigma, mode, ids=tuple(ids))
            det = detector(ids, d)
            for size in SIZES:
                w = round(size * d / 20) if size else len(im)
                x, y = (
                    (len(im) - w) // 2 + np.rint(offset * d / 20).astype(int)
                    if size
                    else (0, 0)
                )
                sub = im[y : y + w, x : x + w].copy()
                assert sub.shape == (w, w)
                stats, err = evaluate(det, sub, t - [x, y], d, ids)
                row = {"rep": rep, "scene": name, "size": size, "arm": arm, **stats}
                data.setdefault((name, size), []).append((row, err))
    for group in data.values():
        common = set.intersection(*(set(e) for _, e in group))
        assert len({r["visible"] for r, _ in group}) == 1
        for row, e in group:
            row.update(common=len(common), common_sse=sum(e[i] for i in sorted(common)))
    return [r for g in data.values() for r, _ in g]


def main(smoke):
    out = output(__file__, smoke)
    robust, score = scores()
    opt = np.lexsort((np.arange(len(score)), abs(H1), -score))[:N]
    save(
        out / "subset.csv",
        [
            {
                "index": i,
                "id": v,
                "hex": hex(int(WORDS[v])),
                "arc": robust[0, v],
                "equal": robust[1, v],
                "h1": abs(H1[v]),
            }
            for i, v in enumerate(opt)
        ],
    )
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name, n, start in [("main", 32, 0), ("random", 16, 50), ("fixed", 16, 80)]:
            rows = []
            n = 1 if smoke else n
            for j, part in enumerate(
                pool.map(block, [(i, opt, name) for i in range(start, start + n)])
            ):
                rows.extend(part)
                if j % 4 == 3:
                    print(name, j + 1, flush=True)
            save(out / f"factor_{name}.csv", rows)


if __name__ == "__main__":
    main("--smoke" in sys.argv)
