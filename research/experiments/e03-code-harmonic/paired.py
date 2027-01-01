"""Does the first harmonic of the code move the centre in the shipped detector?

Two boards differ only in their words, matched cell by cell. `--smoke` runs one
repetition of one condition and writes to tools/out/ instead of results/.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from boards import BITS, COLS, H1, PITCH, ROWS, N, image, output, rg, save

ROLLS = [0, 7, -12, 16, 3, -6]  # degrees, as in boards.image


def assignments():
    """Two sets of 42 words: paired bit counts, small against large first harmonic."""
    # Match the number of white bits and transitions exactly at every cell.
    weight = BITS.sum(1)
    trans = (BITS != np.roll(BITS, 1, axis=1)).sum(1)
    pairs = []
    for w, t in sorted(set(zip(weight, trans))):
        ids = np.flatnonzero((weight == w) & (trans == t))
        order = ids[np.argsort(abs(H1[ids]), kind="stable")]
        for a, b in zip(order[: len(ids) // 2], order[::-1]):
            pairs.append((abs(H1[b]) - abs(H1[a]), a, b))
    matched = np.array(sorted(pairs, reverse=True)[:N])[:, 1:].astype(int)
    np.random.default_rng(413).shuffle(matched)
    return {"low": matched[:, 0], "high": matched[:, 1]}


def evaluate(im, truth, ids, d):
    """Signed centre errors (px) of the correctly identified cells, per refinement."""
    spec = rg.TargetLayout.coded_rect(PITCH, ROWS, COLS, 4.8, 3.2, 1.152).to_dict()
    spec["coding"]["id_assignment"] = ids.tolist()
    target = rg.TargetLayout.from_dict(spec)
    for mode in ("projective_center", "photometric"):
        config = rg.DetectConfig(target)
        config.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * d, 1.25 * d))
        config.circle_refinement = rg.CircleRefinementMethod(mode)
        err = np.full_like(truth, np.nan)
        for m in rg.Detector.with_config(config).detect(im).detected_markers:
            ds = np.linalg.norm(truth - m.center, axis=1)
            i = ds.argmin()
            if ds[i] < 0.25 * d and m.id is not None:
                assert m.id == ids[i] and np.isnan(err[i, 0]), "wrong ID or duplicate"
                err[i] = m.center - truth[i]
        yield mode, err


def condition(args):
    ss, reps, d, tilt, sigma = args
    sets = assignments()
    errors = {}
    for rep in range(reps):
        for name, ids in sets.items():
            im, truth = image(d, tilt, rep, ss, ids, "arc", sigma)
            for mode, err in evaluate(im, truth, ids, d):
                errors.setdefault((mode, name), []).append(err)
    rows = []
    for mode in ("projective_center", "photometric"):
        low, high = (np.array(errors[mode, k]) for k in ("low", "high"))
        mask = np.isfinite(low[:, :, 0]) & np.isfinite(high[:, :, 0])
        row = {
            "ss": ss,
            "case": f"{d}_{tilt}_{sigma}_{mode}",
            "common": int(mask.sum()),
        }
        if not mask.any():
            continue
        for name, e in [("low", low), ("high", high)]:
            row[name] = np.sqrt(np.mean(np.sum(e[mask] ** 2, axis=1)))
        # One real gain from the harmonic, rotated with the view, to the error.
        # A proxy: the local perspective is ignored, and gain and explained share
        # are computed on the same data.
        roll = np.deg2rad(ROLLS[:reps])
        x = np.stack([np.exp(1j * roll[:, None]) * H1[sets[g]] for g in sets])[:, mask]
        y = np.stack([e[:, :, 0] + 1j * e[:, :, 1] for e in (low, high)])[:, mask]
        row["gain"] = (x.conj() * y).real.sum() / np.sum(abs(x) ** 2)
        row["explained"] = (
            row["gain"] ** 2 * np.sum(abs(x) ** 2) / np.sum(abs(y) ** 2)
        )
        rows.append(row)
    return rows


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    jobs = [
        (ss, reps, d, tilt, sigma)
        for ss, reps in [(5, 6), (9, 2)]
        for d in (32, 20)
        for tilt in (0, 35)
        for sigma in (0.8, 1.6, 2.4)
    ]
    if smoke:
        jobs = [(5, 1, 20, 0, 1.6)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for part in pool.map(condition, jobs) for row in part]
    save(output(__file__, smoke) / "paired.csv", rows)
