"""Paired pinhole views. Only the sector geometry goes through the full detector."""

import csv
import json
from pathlib import Path

import numpy as np
import ringgrid as rg
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tools/out/math-review"
OUT.mkdir(exist_ok=True, parents=True)
PROFILES = json.loads((ROOT / "tools/codebook.json").read_text())["profiles"]
WORDS = np.array([int(w, 16) for w in PROFILES["base"]["codewords"]])
BITS = (WORDS[:, None] >> np.arange(16)) & 1
ANGLES = (np.arange(16) + 0.5) * np.pi / 8 - np.pi
H1 = BITS @ np.exp(1j * ANGLES) / 16
R = 5.376
HOLE = 2.624
PITCH = 14.0
ROWS, COLS = 6, 7
N = ROWS * COLS
Y, X = np.indices((ROWS, COLS))
XY = (np.c_[X.ravel(), Y.ravel()] - [(COLS - 1) / 2, (ROWS - 1) / 2]) * PITCH


def assignments():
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
    return {"base": np.arange(N), "low": matched[:, 0], "high": matched[:, 1]}


def image(d, tilt, rep, ss, ids, kind, sigma, seed=None):
    # Inverse pinhole mapping, Gaussian optical blur before square pixel integration.
    rng = np.random.default_rng(9100 + rep if seed is None else seed)
    roll = np.deg2rad([0, 7, -12, 16, 3, -6][rep])
    t = np.deg2rad(tilt)
    a, b = np.cos(roll), np.sin(roll)
    scale = d / (2 * R)
    f = 600.0
    side = int(np.ceil(14 * d))
    origin = (side - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    x, y = XY.T * scale
    z = 1 + np.sin(t) * x / f
    u, v = x * np.cos(t) / z, y / z
    centers = origin + np.c_[a * u - b * v, b * u + a * v]
    assert np.min(np.minimum(centers, side - 1 - centers)) > d * 0.6
    ax = (np.arange(side * ss, dtype=np.float32) + 0.5) / ss - 0.5
    rx, ry = ax[None, :] - origin[0], ax[:, None] - origin[1]
    u = a * rx + b * ry
    den = np.cos(t) - u * np.sin(t) / f
    assert den.min() > 0
    xx = u / (den * scale) + PITCH * (COLS - 1) / 2
    yy = (-b * rx + a * ry) * np.cos(t) / (den * scale) + PITCH * (ROWS - 1) / 2
    ink = pattern(xx, yy, ids, kind)
    blur = gaussian_filter(ink.astype(np.float32), sigma * ss, mode="constant")
    gray = (
        180
        - 100 * blur.reshape(side, ss, side, ss).mean((1, 3))
        + rng.normal(0, 1.5, (side, side))
    )
    return np.rint(gray).clip(0, 255).astype(np.uint8), centers


def evaluate(im, truth, ids, d, full, layout=None):
    spec = (
        layout or rg.TargetLayout.coded_rect(PITCH, ROWS, COLS, 4.8, 3.2, 1.152)
    ).to_dict()
    spec["coding"]["id_assignment"] = ids.tolist()
    target = rg.TargetLayout.from_dict(spec)
    lo, hi = 0.65 * d, 1.25 * d
    prop = rg.propose(im, target=target, marker_diameter_min=lo, marker_diameter_max=hi)
    pts = np.array([(p.x, p.y) for p in prop]).reshape(-1, 2)
    dist = cdist(truth, pts)
    gate = 0.25 * d
    nearest = dist.min(1, initial=np.inf)
    near = nearest < gate
    yield (
        {
            "stage": "rsd",
            "found": sum(near),
            "extra": sum(dist.min(0) >= gate),
            "wrong": "",
            "unplaced": "",
            "photo": "",
            "rms": rms(nearest[near]),
            "anchored": "",
        },
        None,
    )
    if not full:
        return
    for mode in ("projective_center", "photometric"):
        config = rg.DetectConfig(target)
        config.scale = rg.FixedScale(rg.MarkerScalePrior(lo, hi))
        config.circle_refinement = rg.CircleRefinementMethod(mode)
        out = rg.Detector.with_config(config).detect(im)
        err = np.full_like(truth, np.nan)
        wrong = extra = unplaced = photo = 0
        for m in out.detected_markers:
            ds = np.linalg.norm(truth - m.center, axis=1)
            assert np.isfinite(ds).all()
            i = ds.argmin()
            if ds[i] >= gate:
                extra += 1
            elif m.id is None:
                unplaced += 1
            elif m.id != ids[i]:
                wrong += 1
            elif np.isfinite(err[i, 0]):
                extra += 1
            else:
                err[i] = m.center - truth[i]
                photo += m.photometric is not None
        good = np.isfinite(err[:, 0])
        yield (
            {
                "stage": mode,
                "found": sum(good),
                "extra": extra,
                "wrong": wrong,
                "unplaced": unplaced,
                "photo": photo,
                "rms": rms(np.linalg.norm(err[good], axis=1)),
                "anchored": int(
                    bool(out.board_frame and out.board_frame.origin_resolved)
                ),
            },
            err,
        )


def rms(x):
    return float(np.sqrt(np.mean(x * x))) if len(x) else ""


def run(ss=5, reps=6):
    groups = assignments()
    logs = []
    errors = {}
    for d in [32, 20]:
        for tilt in (0, 35):
            for sigma in (0.8, 1.6, 2.4):
                print(d, tilt, sigma, flush=True)
                for rep in range(reps):
                    for name in ("base", "low", "high", "dots", "plain"):
                        ids = groups.get(name, groups["base"])
                        full = name in groups
                        im, truth = image(
                            d, tilt, rep, ss, ids, "arc" if full else name, sigma
                        )
                        for row, err in evaluate(im, truth, ids, d, full):
                            logs.append(
                                dict(
                                    d=d,
                                    tilt=tilt,
                                    sigma=sigma,
                                    rep=rep,
                                    group=name,
                                    **row,
                                )
                            )
                            if err is not None:
                                errors.setdefault(
                                    (d, tilt, sigma, name, row["stage"]), []
                                ).append(err)
    with (OUT / f"boards{ss}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=logs[0])
        writer.writeheader()
        writer.writerows(logs)
    np.savez(
        OUT / f"errors{ss}.npz", **{"_".join(map(str, k)): v for k, v in errors.items()}
    )


if __name__ == "__main__":
    run()


def pattern(xx, yy, ids, kind):
    i = np.rint(xx / PITCH).astype(int).clip(0, COLS - 1)
    j = np.rint(yy / PITCH).astype(int).clip(0, ROWS - 1)
    dx, dy = xx - i * PITCH, yy - j * PITCH
    rr = dx**2 + dy**2
    ink = (rr <= R**2) & (rr >= HOLE**2)
    if kind == "equal":
        sector = np.floor((np.arctan2(dy, dx) / np.pi + 1) * 8).astype(int) % 16
        window = (dx - 4 * np.cos(ANGLES[sector])) ** 2 + (
            dy - 4 * np.sin(ANGLES[sector])
        ) ** 2 <= 0.224
        ink &= ~(window & (BITS[ids[j * COLS + i], sector] == 1))
    elif kind != "plain":
        mask = (rr >= 3.776**2) & (rr <= 4.224**2)
        theta = np.arctan2(dy[mask], dx[mask])
        sector = np.floor((theta / np.pi + 1) * 8).astype(int) % 16
        light = BITS[ids[j[mask] * COLS + i[mask]], sector].astype(bool)
        if kind == "dots":
            light &= (dx[mask] - 4 * np.cos(ANGLES[sector])) ** 2 + (
                dy[mask] - 4 * np.sin(ANGLES[sector])
            ) ** 2 <= 0.224**2
        ink[mask] = ~light
    return ink
