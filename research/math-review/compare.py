"""Common fitted rims, no ground truth inside center estimators."""

import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from boards import HOLE, OUT, N, R, image, rg, rms
from isolated import LUT
from panel import display

Q = (HOLE / R) ** 2
RESULTS = Path(__file__).parent / "results"


def conic(e, o, s):
    a, b = np.cos(e.angle), np.sin(e.angle)
    rot = np.array([[a, -b], [b, a]])
    shape = rot @ np.diag((s / np.array([e.a, e.b])) ** 2) @ rot.T
    z = (np.array([e.cx, e.cy]) - o) / s
    c = np.eye(3)
    c[:2, :2] = shape
    c[:2, 2] = c[2, :2] = -shape @ z
    c[2, 2] = z @ shape @ z - 1
    return c


def pair(A, B):
    # Outer A, inner B. Normalize relative scale from det(B)/det(A).
    B = B * np.cbrt(Q * np.linalg.det(A) / np.linalg.det(B))
    vals, vec = np.linalg.eigh(B - A)
    line = vec[:, -1]
    pole = np.linalg.solve(A, line)
    ans = {}
    if (
        vals[-1] > 0
        and np.linalg.norm(vals[:2]) < 0.25 * vals[-1]
        and abs(pole[2]) > 1e-6
    ):
        ans["rank1"] = pole[:2] / pole[2]
    ev, v = np.linalg.eig(np.linalg.solve(A, B))
    i = np.argmin(abs(ev - Q))
    if (
        abs(ev[i] - Q) < 0.15
        and abs(ev[i].imag) < 1e-9
        and abs(v[2, i]) > 1e-6
        and np.max(abs(np.delete(ev, i) - 1)) < 0.35
    ):
        ans["eigen"] = (v[:2, i] / v[2, i]).real
    return ans


def centers(m, H):
    a, b = m.ellipse_outer, m.ellipse_inner
    o = np.array([a.cx, a.cy])
    s = a.a
    inner = np.array([b.cx, b.cy])
    A = conic(a, o, s)
    B = conic(b, o, s)
    pts = {k: o + s * v for k, v in pair(A, B).items()}
    pts.update(outer=o, extrap=(inner - Q * o) / (1 - Q), joint=np.array(m.center))
    if H is not None:
        l = np.linalg.inv(H)[2]
        pole = np.linalg.solve(A, np.r_[s * l[:2], l[2] + l[:2] @ o])
        if abs(pole[2]) > 1e-12:
            pts["pole"] = o + s * pole[:2] / pole[2]
    return pts


def read_local(im, e):
    # Unknown rotation. Maximize variance over phase, classify on the full base dictionary.
    n = 16
    a = np.arange(16 * n) * 2 * np.pi / (16 * n)
    z = (e.a * np.cos(a) + 1j * e.b * np.sin(a)) * np.exp(1j * e.angle) * 4 / R
    intensity = map_coordinates(
        im.astype(float, copy=False), [e.cy + z.imag, e.cx + z.real], order=1
    )
    profiles = np.mean([np.roll(intensity, i) for i in range(-3, 4)], axis=0).reshape(
        16, n
    )
    v = profiles[:, profiles.var(0).argmax()]
    if np.ptp(v) < 7.65:
        return -1
    t = (v.max() + v.min()) / 2
    for _ in range(10):
        t = (v[v > t].mean() + v[v <= t].mean()) / 2
    return int(LUT[(v > t) @ (1 << np.arange(16))])


def run(im, truth, d):
    cfg = rg.DetectConfig(rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152))
    cfg.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * d, 1.25 * d))
    allpts = {}
    row = {}
    gray = im.astype(float)
    for mode, key in [("projective_center", "joint"), ("photometric", "photo")]:
        cfg.circle_refinement = rg.CircleRefinementMethod(mode)
        out = rg.Detector.with_config(cfg).detect(im)
        seen = set()
        found = wrong = fit = local = bad = total = 0
        for m in out.detected_markers:
            distances = np.linalg.norm(truth - m.center, axis=1)
            i = int(distances.argmin())
            if i in seen or distances[i] >= d / 4:
                wrong += 1
                continue
            seen.add(i)
            if key == "joint" and m.ellipse_outer is not None:
                idx = read_local(gray, m.ellipse_outer)
                local += int(idx == i)
                bad += int(idx >= 0 and idx != i)
                total += 1
            if m.id is None:
                continue
            if m.id != i:
                wrong += 1
                continue
            found += 1
            fit += int(m.photometric is not None)
            if key == "joint" and m.ellipse_outer and m.ellipse_inner:
                allpts[i] = centers(m, out.homography)
            if key == "photo" and i in allpts:
                allpts[i]["photo"] = np.array(m.center)
        row[key + "_found"] = found
        row[key + "_wrong_extra"] = wrong
        row[key + "_anchor"] = int(
            bool(out.board_frame and out.board_frame.origin_resolved)
        )
        if key == "joint":
            row.update(local_n=total, local_ok=local, local_bad=bad)
        else:
            row["photo_fit"] = fit
    keys = ["outer", "extrap", "rank1", "eigen", "pole", "joint", "photo"]
    common = [i for i, v in allpts.items() if all(k in v for k in keys)]
    row.update(pairs=len(allpts), common=len(common))
    for k in keys:
        row[k + "_n"] = sum(k in v for v in allpts.values())
        row[k + "_rms"] = rms(
            np.array([np.linalg.norm(allpts[i][k] - truth[i]) for i in common])
        )
    return row, {
        i: {k: np.linalg.norm(p - truth[i]) for k, p in allpts[i].items()}
        for i in common
    }


def scenes():
    for rep in range(4):
        for kind in ("arc", "equal"):
            for d, t, b in [
                (32, 0, 0.8),
                (32, 35, 0.8),
                (32, 35, 2.4),
                (20, 0, 1.6),
                (20, 35, 1.6),
                (20, 0, 2.4),
            ]:
                yield (
                    (rep, kind, "print", 0, d, t, b),
                    image(d, t, rep, 7, np.arange(N), kind, b),
                )
            for p in (30, 60):
                for mode in ("gray", "rgb", "gamma", "corrected", "binary"):
                    for d, b in [(32, 0.8), (20, 1.6)]:
                        yield (
                            (rep, kind, mode, p, d, 0, b),
                            display(p, rep, kind, d, b, mode),
                        )


def main():
    paired = {}
    with (OUT / "compare.csv").open("w") as f:
        for i, (meta, (im, truth)) in enumerate(scenes()):
            if i % 26 == 0:
                print(i, meta, flush=True)
            row = dict(
                zip(
                    ["rep", "kind", "mode", "p", "d", "tilt", "sigma"],
                    meta,
                    strict=True,
                )
            )
            stats, errors = run(im, truth, meta[4])
            row.update(stats)
            paired[meta] = errors
            if i == 0:
                w = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                w.writeheader()
            w.writerow(row)
            f.flush()

    with (OUT / "compare_pair.csv").open("w") as f:
        writer = None
        for meta, arc in paired.items():
            rep, kind, mode, p, d, t, b = meta
            if kind != "arc":
                continue
            dots = paired[rep, "equal", mode, p, d, t, b]
            for i in sorted(arc.keys() & dots.keys()):
                obs = {
                    "rep": rep,
                    "mode": mode,
                    "p": p,
                    "d": d,
                    "tilt": t,
                    "sigma": b,
                    "cell": i,
                }
                for name, group in [("arc", arc), ("equal", dots)]:
                    obs.update({name + "_" + k: v for k, v in group[i].items()})
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=obs, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(obs)


if __name__ == "__main__":
    main()
