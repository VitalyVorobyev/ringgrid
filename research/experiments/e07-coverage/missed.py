"""Which visible markers does ringgrid miss? Reads the stored detections of e06."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "e06-image-calibration"), str(HERE.parent / "e05-hidden-bias")]
import hidden_bias as hb  # noqa: E402
import run as e06  # noqa: E402

RUNS = {"joint fit": "pc", "joint fit, lens": "pc_lens"}
BINS = {
    "short diameter, px": [0, 16, 19, 22, 25, 28, 99],
    "long diameter, px": [0, 19, 22, 25, 28, 32, 99],
    "rim to image edge, px": [0, 2, 5, 10, 20, 50, 999],
    "angle of view, deg": [0, 20, 30, 40, 50, 90],
}


def sequence(lens, rep):
    cam, X = e06.camera(lens), e06.board()
    data = np.load(e06.OUT / f"{lens}-sharp-{rep:02d}.npz")
    a = np.arange(48) * np.pi / 24
    rim = X[:, None] + e06.RO * np.stack((np.cos(a), np.sin(a), 0 * a), -1)
    rows = []
    for i, (R, t) in enumerate(e06.views(rep)):
        keep = e06.inside(cam, R, t, X)
        p = hb.project(cam, R, t, rim)
        d = np.linalg.norm(p[:, :24] - p[:, 24:], axis=-1)
        edge = np.minimum(p.min(1), [hb.W - 1, hb.H - 1] - p.max(1)).min(-1)
        ray = X @ R.T + t
        angle = np.degrees(np.arccos(np.abs(ray @ R[:, 2]) / np.linalg.norm(ray, axis=1)))
        found = [np.isin(np.arange(len(X)), data[r][data[r][:, 0] == i, 1]) for r in RUNS.values()]
        rows.append(np.column_stack((d.min(1), d.max(1), edge, angle, np.full(len(X), i), *found))[keep])
    return np.concatenate(rows)


if __name__ == "__main__":
    for lens in hb.LENSES:
        seq = [sequence(lens, r) for r in range(12)]
        T = np.concatenate(seq)
        print(f"\n{lens} lens: {len(T)} visible, found " + ", ".join(f"{k} {T[:, 5 + j].mean():.0%}" for j, k in enumerate(RUNS)))
        for c, (name, bins) in enumerate(BINS.items()):
            print(f"  {name}")
            for lo, hi in zip(bins, bins[1:]):
                s = (T[:, c] >= lo) & (T[:, c] < hi)
                if s.sum() >= 50:
                    print(f"    {lo:>4}–{hi:<4} {s.sum():6}  " + "  ".join(f"{T[s, 5 + j].mean():5.0%}" for j in range(2)))
        good = (T[:, 0] >= 22) & (T[:, 2] >= 10)
        print(f"  short diameter >= 22 px and 10 px from the edge: {good.sum()}, " + "  ".join(f"{T[good, 5 + j].mean():.1%}" for j in range(2)))
        share = [[s[s[:, 4] == i][:, 5 + j].mean() for s in seq for i in range(hb.VIEWS) if (s[:, 4] == i).any()] for j in range(2)]
        for k, v in zip(RUNS, share):
            print(f"  views, {k}: nothing found in {np.mean(np.array(v) == 0):.0%}, less than half in {np.mean(np.array(v) < .5):.0%} of {len(v)}")
