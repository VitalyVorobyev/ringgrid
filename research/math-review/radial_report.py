"""Aggregate the pixel checks and the model Pareto set."""

import numpy as np

from radial import row
from radial_check import TEST, designs
from tables import OUT, RESULTS, groups, save


def aggregate(rows):
    counts = {
        k: sum(int(r[k]) for r in rows)
        for k in ("total", "proposal", "extra", "right", "wrong", "rejected")
    }
    return {
        **counts,
        "success": counts["right"] / counts["total"],
        "error": counts["wrong"] / counts["total"],
    }


def front(x, m):
    legal = (m[:, 5] == 1) & (m[:, 1] <= m[0, 1])
    same = np.isclose(x[:, 1] - x[:, 0], 1 - x[:, 2])
    for name, mask in [("free", legal), ("sym", legal & same)]:
        best = -1
        for i in np.lexsort((m[:, 1], -m[:, 0], m[:, 4])):
            if mask[i] and m[i, 0] > best:
                yield row(name, x[i], m[i])
                best = m[i, 0]


def summarize():
    rows = groups(RESULTS / "radial_frames.csv", ["name"])
    with np.load(OUT / "radial_errors.npz") as f:
        for name in designs():
            for j in [*range(len(TEST)), -1]:
                sel = [r for r in rows[name,] if j < 0 or int(r["scene"]) == j]
                err = np.concatenate(
                    [f[f"{name}_{r['scene']}_{r['rep']}"] for r in sel]
                )
                norm = np.linalg.norm(err, axis=1)
                yield {
                    "name": name,
                    "scene": j,
                    **aggregate(sel),
                    "rms": np.sqrt(np.nanmean(norm**2)),
                    "p95": np.nanpercentile(norm, 95),
                    "over_0_1": int((norm > 0.1).sum()),
                }


def offsets():
    for (name, delta), rs in groups(
        RESULTS / "radial_offsets.csv", ["family", "offset"]
    ).items():
        stats = aggregate(rs)
        yield {
            "family": name,
            "offset": delta,
            **stats,
            "rms": np.sqrt(sum(float(r["sse"]) for r in rs) / stats["proposal"]),
        }


if __name__ == "__main__":
    save("radial_summary.csv", list(summarize()))
    with np.load(OUT / "radial96.npz") as f:
        save("radial_front.csv", list(front(f["x"], f["m"])))
    save("radial_shift.csv", list(offsets()))
