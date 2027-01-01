"""Aggregate four poses per setting. RMS uses paired cells across shapes AND methods."""

import csv
from collections import defaultdict

import numpy as np

from boards import rms
from compare import OUT, RESULTS


def groups(path, keys):
    data = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            data[tuple(r[k] for k in keys)].append(r)
    return data


def save(name, rows):
    with (RESULTS / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def aggregate():
    keys = ["mode", "p", "d", "tilt", "sigma"]
    frames = groups(OUT / "compare.csv", [*keys, "kind"])
    paired = groups(OUT / "compare_pair.csv", keys)
    rows = []
    for group, rs in frames.items():
        assert len(rs) == 4
        row = dict(zip([*keys, "kind"], group, strict=True))
        for k in rs[0]:
            if k not in row and k != "rep" and not k.endswith("_rms"):
                row[k] = sum(int(r[k]) for r in rs)
        pts = paired[group[:-1]]
        row["paired"] = len(pts)
        for k in ("outer", "extrap", "rank1", "eigen", "pole", "joint", "photo"):
            row[k] = rms(np.array([float(r[group[-1] + "_" + k]) for r in pts]))
        rows.append(row)
    save("comparison.csv", rows)
    rows = []
    for (p, mode), rs in groups(RESULTS / "bias.csv", ["p", "mode"]).items():
        row = {"p": p, "mode": mode}
        for k in ("raw", "residual", "dx", "dy"):
            x = np.array([float(r[k]) for r in rs])
            row[k] = rms(x) if k in ("raw", "residual") else x.mean()
        rows.append(row)
    save("panel.csv", rows)


if __name__ == "__main__":
    aggregate()
