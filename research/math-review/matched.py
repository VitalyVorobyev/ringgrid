"""Shape-aware refinement on the continuous target, given optical sigma and estimated H."""

import numpy as np

from boards import N, image, pattern, rg, rms
from panel import transfer
from tables import save


def fit(im, h, m, kind, sigma, d, ss=9):
    # Fixed local warp from measured homography. Pixel-integrated templates.
    xy = np.array(m.board_xy_mm)
    p = h @ np.r_[xy, 1]
    p = p[:2] / p[2]
    inv = np.linalg.inv(h)
    center = np.rint(m.center)
    a = np.arange(-int(d * 0.56), int(d * 0.56) + 1)
    margin = int(np.ceil(5 * sigma)) + 2
    b = np.arange((a[0] - margin) * ss, (a[-1] + margin) * ss + 1) / ss
    x = b[None, :] + center[0]
    y = b[:, None] + center[1]
    den = inv[2, 0] * x + inv[2, 1] * y + inv[2, 2]
    u, v = [(r[0] * x + r[1] * y + r[2]) / den for r in inv[:2]]
    ink = pattern(u, v, np.arange(N), kind).astype(float)
    obs = im[np.ix_(a + int(center[1]), a + int(center[0]))].astype(float)
    mask = (a[:, None] ** 2 + a[None, :] ** 2) < (0.55 * d) ** 2
    delta = np.array(m.center) - p
    for _ in range(3):
        hmat, vmat = [transfer(a - z, b, 1 / ss, sigma) for z in delta]
        ref = (hmat @ (vmat @ ink).T).T
        gy, gx = np.gradient(ref)
        # Least-squares change in contrast, background and translation.
        design = np.stack([ref, np.ones_like(ref), -gx, -gy], axis=-1)
        w = np.linalg.lstsq(design[mask], obs[mask], rcond=None)[0]
        if w[0] > -20:
            return None
        delta += w[2:] / w[0]
    result = p + delta
    if np.linalg.norm(result - m.center) > 0.5:
        return None
    return result


def experiment():
    for d, t, b in [(32, 0, 0.8), (32, 35, 0.8), (20, 0, 1.6), (20, 35, 1.6)]:
        print(d, t, b, flush=True)
        for rep in range(4):
            groups = []
            for kind in ("arc", "equal"):
                im, truth = image(d, t, rep, 7, np.arange(N), kind, b)
                cfg = rg.DetectConfig(
                    rg.TargetLayout.coded_rect(14, 6, 7, 4.8, 3.2, 1.152)
                )
                cfg.scale = rg.FixedScale(rg.MarkerScalePrior(0.65 * d, 1.25 * d))
                cfg.circle_refinement = rg.CircleRefinementMethod("projective_center")
                out = rg.Detector.with_config(cfg).detect(im)
                errs = {}
                for m in out.detected_markers:
                    if m.id is None:
                        continue
                    assert np.linalg.norm(m.center - truth[m.id]) < d / 4
                    pt = fit(im, np.array(out.homography), m, kind, b, d)
                    if pt is not None:
                        errs[m.id] = [
                            np.linalg.norm(z - truth[m.id]) for z in (m.center, pt)
                        ]
                groups.append(errs)
            ids = groups[0].keys() & groups[1].keys()
            row = {"d": d, "tilt": t, "sigma": b, "rep": rep, "common": len(ids)}
            for k, g in zip(["arc", "equal"], groups, strict=True):
                row[k + "_n"] = len(g)
                for j, mode in enumerate(["joint", "matched"]):
                    row[k + "_" + mode] = rms(np.array([g[i][j] for i in ids]))
            yield row


if __name__ == "__main__":
    save("matched.csv", list(experiment()))
