"""Run one release CLI process per intervention on common pixels.

run.py [7|11] [--smoke]: samples per pixel side; --smoke runs one view only.
Writes tools/out/e02-stage-substitution/frames<7|11>.csv.
"""

import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from build import HERE, OUT
from PIL import Image

sys.path.insert(0, str(HERE.parent / "common"))
from boards import WORDS, XY, N, R, image, rg

CASES = {
    "clean": (32, 0, 0.8),
    "small": (20, 0, 1.6),
    "oblique": (20, 35, 1.6),
    "tilted": (32, 55, 1.0),
    "steep": (32, 65, 1.0),
    "blur": (20, 0, 2.1),
}
ARMS = [
    "base",
    "add",
    "snap",
    "add+snap",
    "scale",
    "phase",
    "map",
    "map+phase",
    "id",
    "center",
    "center+id",
    "add+snap+id",
    "view",
    "seed",
    "local",
    "tilt",
    "bank",
    "bank+loose",
    "tilt+loose",
    "loose",
    "origin",
    "ellipse",
    "photo",
    "ray",
    "add+snap+ray",
    "tilt+affine",
    "tilt+ray",
    "add+snap+affine",
]


def scene(case, rep, crop, ss=7):
    d, tilt, sigma = CASES[case]
    ids = np.random.default_rng(311 + rep).permutation(N)
    im, t = image(d, tilt, rep, ss, ids, "arc", sigma, seed=1703 + rep)
    a = np.deg2rad([0, 7, -12, 16, 3, -6][rep])
    q = np.deg2rad(tilt)
    if crop:
        size = round(5.2 * d)
        off = np.rint(
            (len(im) - size) / 2
            + np.random.default_rng(171 + rep).uniform(-1, 1, 2) * d
        ).astype(int)
        x, y = off
        im = im[y : y + size, x : x + size]
        t = t - off
    scale = d / (2 * R)
    h = np.array(
        [
            [np.cos(a) * np.cos(q) * scale, -np.sin(a) * scale, 0.0],
            [np.sin(a) * np.cos(q) * scale, np.cos(a) * scale, 0.0],
            [np.sin(q) * scale / 600, 0, 1.0],
        ]
    )
    h[:2] += t.mean(0)[:, None] * h[2]  # recover exact translation below
    z = np.c_[XY, np.ones(N)] @ h.T
    h[:2] += (t - z[:, :2] / z[:, 2:]).mean(0)[:, None] * h[2]
    cells = []
    for (x, y), p, i in zip(XY, t, ids, strict=True):
        m = h @ np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]])
        assert np.allclose(m[:2, 2] / m[2, 2], p, rtol=0, atol=1e-10)
        inv = np.linalg.inv(m)
        c = inv.T @ np.diag([1, 1, -R * R]) @ inv
        center = -np.linalg.solve(c[:2, :2], c[:2, 2])
        radius = np.sqrt(
            -(c[2, 2] + center @ c[:2, 2]) / np.linalg.eigvalsh(c[:2, :2])[0]
        )
        values, axes = np.linalg.eigh(c[:2, :2])
        angle = float(np.arctan2(axes[1, 0], axes[0, 0]))
        minor = radius * np.sqrt(values[0] / values[1])
        cells.append(
            {
                "ellipse": [*center, radius, minor, angle],
                "p": p.tolist(),
                "radius": float(radius),
                "h": m.tolist(),
                "id": int(i),
                "word": int(WORDS[i]),
                "visible": bool(
                    np.all((p >= 0.55 * d) & (p <= len(im) - 1 - 0.55 * d))
                ),
            }
        )
    target = rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152).to_dict()
    target["coding"]["id_assignment"] = ids.tolist()
    return (
        im,
        target,
        {
            "cells": cells,
            "d": d,
            "h": h.tolist(),
            "tilt": [float(np.cos(q)), float(a + np.pi / 2)],
        },
    )


def call(path, arm):
    binary = (
        arm
        if arm == "stock"
        else "local"
        if arm.split("+")[0] in ("local", "tilt", "bank")
        else "locked"
    )
    dest = path / (arm + ".json")
    r = subprocess.run(
        [
            OUT / binary,
            "detect",
            "--image",
            "im.png",
            "--target",
            "target.json",
            "--config",
            "config.json",
            "--out",
            dest,
            *(["--refine", "photometric"] if arm == "photo" else []),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=path,
        env=dict(os.environ, ORACLE=arm, RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "2")),
    )
    if r.returncode:
        raise RuntimeError(r.stderr[-900:])
    return json.loads(dest.read_text()), [
        line.split()[1:] for line in r.stderr.splitlines() if line.startswith("TRACE ")
    ]


def score(s, result, trace):
    t = np.array([c["p"] for c in s["cells"]])
    ids = [c["id"] for c in s["cells"]]
    vis = {i for i, c in enumerate(s["cells"]) if c["visible"]}

    def match(p):
        ds = np.linalg.norm(t - p, axis=1)
        i = int(ds.argmin())
        return (i if ds[i] < s["d"] / 4 else None, float(ds[i]))

    sets = defaultdict(set)
    bad = off = resolved = 0
    rejects = defaultdict(int)
    for stage, x, y, *code in trace:
        if stage == "origin":
            resolved += 1
            continue
        i, _ = match([float(x), float(y)])
        if stage == "prop" and i is None:
            off += 1
        if i not in vis:
            continue
        if stage == "reject":
            rejects[code[0]] += 1
            continue
        sets[stage].add(i)
        if stage == "keep" and int(code[0]) >= 0:
            if int(code[0]) == ids[i]:
                sets["read"].add(i)
            else:
                bad += 1
    anchor = (result.get("board_frame") or {}).get("kind") == "absolute"
    err = {}
    wrong = extra = 0
    seen = set()
    for m in result["detected_markers"]:
        i, d = match(m["center"])
        if i is None or i in seen:
            extra += 1
            continue
        seen.add(i)
        if m.get("id") is not None and m["id"] != ids[i]:
            wrong += 1
        elif anchor and m.get("id") == ids[i] and i in vis:
            err[i] = d * d
    good = bool(anchor and err and not wrong and not extra)
    counts = {k: len(sets[k]) for k in ("peak", "prop", "input", "fit", "keep", "read")}
    return (
        dict(
            visible=len(vis),
            **counts,
            resolved=resolved,
            rejects=json.dumps(rejects, sort_keys=True),
            off=off,
            bad=bad,
            anchor=int(anchor),
            wrong=wrong,
            extra=extra,
            success=int(good),
            points=len(err),
            sq=sum(err.values()),
        ),
        err,
        {k: sorted(v) for k, v in sets.items()},
    )


def trial(case, rep, crop, ss=7):
    im, target, s = scene(case, rep, crop, ss)
    d = s["d"]
    cfg = {
        "scale": {
            "mode": "fixed",
            "diameter_min_px": 0.65 * d,
            "diameter_max_px": 1.25 * d,
        }
    }
    rows = []
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp)
        for k, v in (("config", cfg), ("scene", s), ("target", target)):
            (path / f"{k}.json").write_text(json.dumps(v))
        Image.fromarray(im).save(path / "im.png")
        stock, _ = call(path, "stock")
        for arm in ARMS:
            result, trace = call(path, arm)
            metrics, err, sets = score(s, result, trace)
            if arm == "base":
                assert result == stock, (case, rep, crop)
                base = err
            if arm in ("view", "seed"):
                assert err.keys() == base.keys()
            common = sorted(base.keys() & err.keys())
            rows.append(
                dict(
                    case=case,
                    rep=rep,
                    field="crop" if crop else "full",
                    arm=arm,
                    **metrics,
                    paired=len(common),
                    base_sq=sum(base[i] for i in common),
                    arm_sq=sum(err[i] for i in common),
                    stages=json.dumps(sets, separators=(",", ":")),
                    errors=json.dumps(err, separators=(",", ":")),
                )
            )
    return rows


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    args = sys.argv[1:]
    smoke = "--smoke" in args
    ss = int(next((a for a in args if a.isdigit()), 7))
    jobs = [(c, r, k, ss) for c in CASES for r in range(6) for k in (False, True)]
    if smoke:
        jobs = jobs[:2]
    dest = OUT / f"frames{ss}{'-smoke' if smoke else ''}.csv"
    with ThreadPoolExecutor(4) as pool, dest.open("w") as f:
        for i, rows in enumerate(pool.map(lambda j: trial(*j), jobs)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(jobs[i], flush=True)
