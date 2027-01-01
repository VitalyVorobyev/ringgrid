"""Full 203-cell default hexagon lattice, rendered directly in the pinhole image."""

import numpy as np
import ringgrid as rg
from scipy.ndimage import gaussian_filter

from boards import BITS, H1, HOLE, OUT, R, evaluate
from isolated import write
from validate import predict

HEX = np.array(
    [
        [(col - (13 - j % 2) / 2) * 8 * np.sqrt(3), 12 * (j - 7)]
        for j in range(15)
        for col in range(14 - j % 2)
    ]
)


def render(tilt, blur, rep, ids, ss=6, shape="arc"):
    d = 20
    f = 650
    side = 480
    rng = np.random.default_rng(43300 + rep)
    ox, oy = (side - 1) / 2 + rng.uniform(-0.5, 0.5, 2)
    a, b = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    roll = np.deg2rad([1, 6, -9, 12][rep % 4])
    s, c = np.sin(roll), np.cos(roll)
    scale = d / (2 * R)
    x, y = HEX.T * scale
    den = 1 + b * x / f
    centers = np.c_[ox + (c * a * x - s * y) / den, oy + (s * a * x + c * y) / den]
    ink = np.zeros((side * ss, side * ss), np.float32)
    axis = (np.arange(side * ss) + 0.5) / ss - 0.5
    for (mx, my), (cx, cy), idx in zip(HEX, centers, ids):
        assert min(cx, cy, side - 1 - cx, side - 1 - cy) > 1.1 * d
        cols = slice(int(cx - d) * ss, int(cx + d + 1) * ss)
        rows = slice(int(cy - d) * ss, int(cy + d + 1) * ss)
        dx = axis[None, cols] - ox
        dy = axis[rows, None] - oy
        u = c * dx + s * dy
        v = c * dy - s * dx
        z = (a - u * b / f) * scale
        assert z.min() > 0
        xx, yy = u / z - mx, v * a / z - my
        rr = xx * xx + yy * yy
        patch = (rr >= HOLE**2) & (rr <= R**2)
        band = (rr >= 3.776**2) & (rr <= 4.224**2)
        if shape == "equal":
            band = (rr > 3.5**2) & (rr < 4.5**2)
        bit = (
            np.floor((np.arctan2(yy[band], xx[band]) / np.pi + 1) * 8).astype(int) % 16
        )
        light = BITS[idx, bit] == 1
        if shape == "equal":
            phi = (bit + 0.5) * np.pi / 8 - np.pi
            light &= (xx[band] - 4 * np.cos(phi)) ** 2 + (
                yy[band] - 4 * np.sin(phi)
            ) ** 2 <= 0.224
        patch[band] = ~light
        assert not patch[[0, -1]].any() and not patch[:, [0, -1]].any()
        ink[rows, cols] += patch
    assert ink.max() == 1
    intensity = 180 - 100 * gaussian_filter(ink, blur * ss).reshape(
        side, ss, side, ss
    ).mean((1, 3))
    return np.rint(intensity + rng.normal(0, 1.5, intensity.shape)).clip(0, 255).astype(
        "uint8"
    ), centers


def groups():
    margin = predict()
    rng = np.random.default_rng(125)
    robust = np.argsort(-margin)
    low = np.argsort(abs(H1))
    # Hybrid reserves 42 strong codes and fills remaining positions with low dipole.
    hybrid = np.r_[robust[:42], [i for i in low if i not in robust[:42]][:161]]
    return {
        "base": np.arange(203),
        "harmonic": rng.permutation(low[:203]),
        "margin": rng.permutation(robust[:203]),
        "mix": rng.permutation(hybrid),
    }


def run():
    paired = {}
    for t, sigma in [(0, 2.4), (35, 1.6), (35, 2.0), (0, 0.8)]:
        print(t, sigma, flush=True)
        for rep in range(4):
            for name, ids in groups().items():
                im, truth = render(t, sigma, rep, ids)
                for crop, dx in [("full", None), ("left", -65), ("right", 65)]:
                    if dx is None:
                        frame, points = im, truth
                    else:
                        x0 = 157 + dx
                        frame = im[157:323, x0 : x0 + 166].copy()
                        points = truth - [x0, 157]
                    visible = ((points >= 12) & (points <= frame.shape[0] - 13)).all(
                        axis=1
                    )
                    for row, err in evaluate(
                        frame, points, ids, 20, True, rg.TargetLayout.default_hex()
                    ):
                        if err is not None:
                            err[~visible] = np.nan
                            good = np.isfinite(err[:, 0])
                            row["found"] = int(good.sum())
                            row["rms"] = (
                                np.sqrt((err[good] ** 2).sum() / good.sum())
                                if good.any()
                                else ""
                            )
                            key = f"{crop}_{t}_{sigma}_{row['stage']}_{name}"
                            paired.setdefault(key, []).append(err)
                        elif dx is not None:
                            continue
                        yield dict(
                            crop=crop,
                            visible=int(visible.sum()),
                            tilt=t,
                            sigma=sigma,
                            rep=rep,
                            group=name,
                            **row,
                        )
    np.savez(OUT / "hex-errors.npz", **paired)


if __name__ == "__main__":
    write("hex.csv", run())
