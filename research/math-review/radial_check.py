"""Independent image formation, RSD proposals, local refinement, unknown angular phase."""

import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from boards import BITS, OUT, WORDS, R, rg
from isolated import LUT
from panel import transfer
from tables import RESULTS, save

# D, tilt, optical sigma, display pixels per D (zero for continuous), noise
TEST = [
    (18, 0, 1.35, 0, 1.5),
    (22, 0, 1.85, 0, 1.5),
    (28, 0, 0.9, 0, 1.5),
    (22, 30, 1.45, 0, 1.5),
    (34, 42, 2.1, 0, 1.5),
    (22, 0, 1.55, 30, 1.5),
    (22, 0, 1.55, 60, 1.5),
    (26, 0, 1.65, 0, 4.0),
]
NW = len(WORDS)


def render(x, scene, rep, ss=9, config=None):
    d, t, s, p, noise = TEST[scene] if config is None else config
    rng = np.random.default_rng(128400 + scene * 100 + rep)
    w = 2 * d
    origin = (w - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    a = np.cos(np.deg2rad(t))
    angle = rng.uniform(-np.pi, np.pi)
    # Continuous patches use subpixel rectangular emitters. Display uses area coverage.
    scale = d / p if p else 1 / ss
    sub = ss if p else 1
    n = 2 * int(np.ceil(d * 0.65 / scale))
    shift = rng.uniform(-0.5, 0.5, 2) * scale if p else np.zeros(2)
    axis = ((np.arange(n * sub) + 0.5) / sub - n / 2) * scale
    u = (axis[None, :] + shift[0]) / a
    v = axis[:, None] + shift[1]
    rr = np.hypot(u, v) * 2 / d
    sector = np.floor((np.arctan2(v, u) - angle + np.pi) * 8 / np.pi).astype(int) % 16

    def cover(mask):
        return mask.reshape(n, sub, n, sub).mean((1, 3))

    def matrix(k):
        loc = (np.arange(n) + 0.5 - n / 2) * scale + shift[k]
        return transfer(np.arange(w) - origin[k], loc, scale, s)

    h, vert = matrix(0), matrix(1)

    def blur(ink):
        return (h @ (vert @ ink).T).T.ravel()

    ring = cover((rr >= x[0]) & (rr <= 1))
    band = (rr >= x[1]) & (rr <= x[2])
    atoms = np.array([cover(band & (sector == j)) for j in range(16)])
    if p:
        # Quantize the combined display image, including cells crossing bit boundaries.
        y, k = np.where(atoms.sum(0) > 0)
        base = np.rint(ring * 15) / 15
        values = np.rint(15 * (ring[y, k] - BITS @ atoms[:, y, k])) / 15
        rows = []
        for i in range(0, NW, 32):
            z = np.tile(base, (len(values[i : i + 32]), 1, 1))
            z[:, y, k] = values[i : i + 32]
            rows.extend(blur(a) for a in z)
        patch = np.array(rows)
    else:
        patch = blur(ring) - BITS @ np.array([blur(atom) for atom in atoms])
    patch = (
        np.rint(180 - 100 * patch + rng.normal(0, noise, patch.shape))
        .clip(0, 255)
        .astype("uint8")
    )
    grid = np.full((896, w, w), 180, dtype="uint8")
    grid[:NW] = patch.reshape(NW, w, w)
    im = grid.reshape(28, 32, w, w).transpose(0, 2, 1, 3).reshape(28 * w, 32 * w)
    origins = np.c_[np.arange(NW) % 32, np.arange(NW) // 32] * w
    return im, origins + origin


def seeds(im, d):
    result = rg.propose(
        im,
        target=rg.TargetLayout.default_hex(),
        marker_diameter_min=0.65 * d,
        marker_diameter_max=1.25 * d,
    )
    pts = np.array([(p.x, p.y) for p in result]).reshape(-1, 2)
    # One proposal per isolated tile, closest to tile midpoint. No subpixel truth.
    tile = 2 * d
    center = np.c_[np.arange(NW) % 32, np.arange(NW) // 32] * tile + (tile - 1) / 2
    distance, indices = cKDTree(pts).query(center)
    valid = distance < 0.25 * d
    center[valid] = pts[indices[valid]]
    return center, valid, len(pts) - int(valid.sum())


def refine(im, z, x, d, t, equal=False, ratio=None):
    # Known scale and foreshortening. Pairwise residual on opposite rims.
    a = np.cos(np.deg2rad(t))
    theta = np.arange(48) * np.pi / 48
    u = np.c_[a * np.cos(theta), np.sin(theta)]
    pts = np.vstack([u * x[0], u]) * d / 2
    weights = np.repeat([1.0 if equal else x[0], 1.0], 48)
    if ratio is not None:
        weights[:48] = ratio
    arr = im.astype(float)

    def sample(v):
        xy = z[:, None, :] + v
        return map_coordinates(arr, [xy[:, :, 1], xy[:, :, 0]], order=1)

    def diff(shift):
        return (sample(pts + shift) - sample(-pts + shift)) / 2

    for _ in range(5):
        e = diff(0)
        dx = diff([0.5, 0]) - diff([-0.5, 0])
        dy = diff([0, 0.5]) - diff([0, -0.5])
        J = np.stack([dx, dy], axis=2)
        JT = (J * weights[None, :, None]).transpose(0, 2, 1)
        h = JT @ J
        delta = np.linalg.solve(h + 1e-6 * np.eye(2), JT @ e[:, :, None])[:, :, 0]
        z = z - delta / np.maximum(1, np.linalg.norm(delta, axis=1))[:, None]
    n = 16
    angles = np.arange(16 * n) * 2 * np.pi / (16 * n)
    loc = np.c_[a * np.cos(angles), np.sin(angles)] * (x[1] + x[2]) * d / 4
    sig = sample(loc)
    profiles = np.mean([np.roll(sig, k, axis=1) for k in range(-3, 4)], axis=0).reshape(
        NW, 16, n
    )
    values = profiles[np.arange(NW), :, profiles.var(1).argmax(1)]
    lo, hi = values.min(1), values.max(1)
    threshold = (lo + hi) / 2
    for _ in range(10):
        b = values > threshold[:, None]
        threshold = 0.5 * (
            (values * b).sum(1) / b.sum(1).clip(1)
            + (values * ~b).sum(1) / (~b).sum(1).clip(1)
        )
    dec = LUT[(values > threshold[:, None]) @ (1 << np.arange(16))]
    dec[hi - lo < 7.65] = -1
    return z, dec


def run(args):
    name, x, scene, rep = args
    d, t, *_ = TEST[scene]
    im, truth = render(x, scene, rep)
    z, ok, extra = seeds(im, d)
    fit, dec = refine(im, z, x, d, t)
    err = fit - truth
    right = ok & (dec == np.arange(NW))
    bad = ok & (dec >= 0) & ~right
    row = {
        "name": name,
        "scene": scene,
        "rep": rep,
        "total": NW,
        "proposal": ok.sum(),
        "extra": extra,
        "right": right.sum(),
        "wrong": bad.sum(),
        "rejected": NW - right.sum() - bad.sum(),
    }
    err[~ok] = np.nan
    return row, err


def designs():
    with (RESULTS / "radial_picks.csv").open() as f:
        return {
            r["name"][4:]: np.array([float(r[k]) for k in ("r0", "r1", "r2")]) / R
            for r in csv.DictReader(f)
            if r["name"].startswith("384_")
        }


def main():
    variants = designs()
    rows = []
    errors = {}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for scene in range(len(TEST)):
            print(scene, flush=True)
            data = list(
                pool.map(
                    run,
                    [(k, x, scene, j) for k, x in variants.items() for j in range(4)],
                )
            )
            for row, err in data:
                rows.append(row)
                errors[row["name"], scene, row["rep"]] = err
    save("radial_frames.csv", rows)
    np.savez_compressed(
        OUT / "radial_errors.npz",
        **{"_".join(map(str, k)): v for k, v in errors.items()},
    )


if __name__ == "__main__":
    main()
