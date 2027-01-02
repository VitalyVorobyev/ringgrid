"""Which centre biases does a planar calibration hide? No images, exact correspondences.

Each repetition draws a pose set, adds one bias field to the true projections, calibrates
(pinhole, k1 k2 p1 p2, all poses free) and compares the result with the true camera.
Run from the repository root: .venv/bin/python research/experiments/e05-hidden-bias/hidden_bias.py

A camera is fx, fy, cx, cy, k1, k2, p1, p2, optionally followed by k3, k4, k5, k6 and two sensor tilts in rad (e11).
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

W, H, F = 1280, 960, 1200.0
PITCH, RHO, RHO_IN = 8.0, 4.8, 3.2  # mm, lattice pitch, outer and inner ring radius
COLS, ROWS, VIEWS = 25, 19, 16
KAPPA = 1.24  # blur-gradient coefficient of a photometric ring centre
LENSES = {"mild": (-0.10, 0.02), "strong": (-0.35, 0.12)}


def distort(x, d):
    k1, k2, p1, p2, k3, k4, k5, k6 = (*d[:8], 0, 0, 0, 0)[:8]
    r2 = (x**2).sum(-1, keepdims=True)
    a, b = x[..., :1], x[..., 1:]
    t = np.concatenate((2 * p1 * a * b + p2 * (r2 + 2 * a * a), p1 * (r2 + 2 * b * b) + 2 * p2 * a * b), -1)
    return x * (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3) + t


def sensor(tilt):
    """Homography from the image plane to a sensor turned about x, then y, around the point on the optical axis."""
    (cx, cy), (sx, sy) = np.cos(tilt), np.sin(tilt)
    Q = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, sx], [0, -sx, cx]])
    return np.array([[Q[2, 2], 0, -Q[0, 2]], [0, Q[2, 2], -Q[1, 2]], [0, 0, 1]]) @ Q


def warp(M, x):
    p = x @ M[:, :2].T + M[:, 2]
    return p[..., :2] / p[..., 2:]


def rot(w):
    a = np.linalg.norm(w)
    k = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if a < 1e-12:
        return np.eye(3) + k
    return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / a**2 * k @ k


def project(cam, R, t, X):
    p = X @ R.T + t
    x = distort(p[..., :2] / p[..., 2:], cam[4:])
    return (warp(sensor(cam[12:]), x) if len(cam) > 12 else x) * cam[:2] + cam[2:4]


def poses(rng):
    out = []
    for i in range(VIEWS):
        tilt, az = np.deg2rad(rng.uniform(0, 45) if i else 0), rng.uniform(0, 2 * np.pi)
        R = rot(tilt * np.array([np.cos(az), np.sin(az), 0])) @ rot(np.array([0, 0, rng.uniform(-np.pi, np.pi)]))
        z = rng.uniform(0.75, 1.25) * F * RHO / 20  # outer radius 16 to 27 px, 20 px on average
        out.append((R, np.array([*(rng.uniform(-0.12, 0.12, 2) * z), z])))
    return out


def disc(n_r=6, n_t=24):
    """Quadrature of the unit disc."""
    s, w = np.polynomial.legendre.leggauss(n_r)
    r, a = np.sqrt((s + 1) / 2), 2 * np.pi * (np.arange(n_t) + 0.5) / n_t
    return (r[:, None, None] * np.stack((np.cos(a), np.sin(a)), -1)).reshape(-1, 2), np.repeat(w / 2 / n_t, n_t)


def centroid(cam, R, t, X, rho):
    """Image-area centroid of a printed disc, exact up to quadrature."""
    q, w = disc()
    pts = np.repeat(X[:, None, :], len(q), 1)
    pts[..., :2] += rho * q
    e = 1e-3
    c = project(cam, R, t, pts)
    du = (project(cam, R, t, pts + [e, 0, 0]) - project(cam, R, t, pts - [e, 0, 0])) / (2 * e)
    dv = (project(cam, R, t, pts + [0, e, 0]) - project(cam, R, t, pts - [0, e, 0])) / (2 * e)
    m = w * np.abs(du[..., 0] * dv[..., 1] - du[..., 1] * dv[..., 0])
    return (m[..., None] * c).sum(1) / m.sum(1, keepdims=True)


def fields(cam, views, X, rng):
    """Bias in pixels for every view and every board point."""
    pin = cam.copy()
    pin[4:12] = 0
    code = rng.normal(size=(len(X), 2))
    out = {k: [] for k in ("perspective", "distortion", "two rims", "defocus", "code", "white")}
    for R, t in views:
        persp = centroid(pin, R, t, X, RHO) - project(pin, R, t, X)
        out["perspective"].append(persp)
        out["distortion"].append(centroid(cam, R, t, X, RHO) - project(cam, R, t, X) - persp)
        # Both pulls grow with the radius squared: extrapolate the two rims to radius zero.
        k = RHO_IN**2 / (RHO**2 - RHO_IN**2)
        inner, outer = (centroid(cam, R, t, X, r) for r in (RHO_IN, RHO))
        out["two rims"].append(inner + k * (inner - outer) - project(cam, R, t, X))
        # Defocus of a plane: signed blur is affine in 1/Z; 3 px at 20 % off the focus distance.
        zf = F * RHO / 20
        blur = lambda P: 15.0 * (1 - zf / (P @ R.T + t)[:, 2])
        e = 1e-3
        J = np.stack([(project(cam, R, t, X + e * d) - project(cam, R, t, X - e * d)) / (2 * e) for d in np.eye(3)[:2]], -1)
        g = np.stack([(blur(X + e * d) - blur(X - e * d)) / (2 * e) for d in np.eye(3)[:2]], -1)
        grad = np.linalg.solve(np.swapaxes(J, 1, 2), g[..., None])[..., 0]
        out["defocus"].append(KAPPA * blur(X)[:, None] * grad)
        out["code"].append(code @ R[:2, :2].T)
        out["white"].append(rng.normal(size=(len(X), 2)))
    return out


def jacobian(cam, R, t, X, free=None):
    """Central differences of one view: a column per free direction of the camera, 6 pose columns (left perturbation)."""
    cols = []
    for v in (np.eye(len(cam)) if free is None else free).T:
        h = 1e-2 if v[:4].any() else 1e-5
        cols.append((project(cam + h * v, R, t, X) - project(cam - h * v, R, t, X)) / (2 * h))
    for d in np.eye(3) * 1e-6:
        cols.append((project(cam, rot(d) @ R, t, X) - project(cam, rot(-d) @ R, t, X)) / 2e-6)
    for d in np.eye(3) * 1e-3:
        cols.append((project(cam, R, t + d, X) - project(cam, R, t - d, X)) / 2e-3)
    return np.stack([c.ravel() for c in cols], -1)


def normal(cam, views, pts, res, free=None):
    """Normal equations of the camera without the poses (Schur complement), and what is needed to get the poses back."""
    n = len(cam) if free is None else free.shape[1]
    A, g, parts = np.zeros((n, n)), np.zeros(n), []
    for (R, t), X, r in zip(views, pts, res):
        J = jacobian(cam, R, t, X, free)
        s = np.linalg.norm(J, axis=0)
        C, P = J[:, :n], J[:, n:] / s[n:]
        q, rr = np.linalg.qr(P)
        C2, r2 = C - q @ (q.T @ C), r.ravel() - q @ (q.T @ r.ravel())
        A += C2.T @ C2
        g += C2.T @ r2
        parts.append((C, q, rr, s[n:], r.ravel()))
    return A, g, parts


def solve(cam, views, pts, res, free=None):
    """One Gauss-Newton step; `free` has a column per free direction of the camera, by default every parameter."""
    A, g, parts = normal(cam, views, pts, res, free)
    d = 1 / np.sqrt(np.diag(A))
    dc = d * np.linalg.solve(A * d[:, None] * d, d * g)
    dp = [np.linalg.solve(rr, q.T @ (r - C @ dc)) / s for C, q, rr, s, r in parts]
    return dc if free is None else free @ dc, dp


def fit(cam, views, pts, obs, iters=12, free=None):
    """Camera, poses and residuals of the calibration."""
    cam, views = cam.copy(), list(views)
    for _ in range(iters):
        res = [o - project(cam, R, t, X) for (R, t), X, o in zip(views, pts, obs)]
        dc, dp = solve(cam, views, pts, res, free)
        cam += dc
        views = [(rot(p[:3]) @ R, t + p[3:]) for (R, t), p in zip(views, dp)]
        if np.abs(dc[:4]).max() < 1e-7:
            break
    return cam, views, [o - project(cam, R, t, X) for (R, t), X, o in zip(views, pts, obs)]


def calibrate(cam, views, pts, obs, iters=12):
    cam, _, res = fit(cam, views, pts, obs, iters)
    return cam, np.sqrt(np.mean(np.concatenate([r.ravel() for r in res]) ** 2) * 2)


def rays(cam, uv):
    y = (uv - cam[2:4]) / cam[:2]
    if len(cam) > 12:
        y = warp(np.linalg.inv(sensor(cam[12:])), y)
    x = y.copy()
    for _ in range(60):
        x = x + y - distort(x, cam[4:])
    v = np.concatenate((x, np.ones((len(x), 1))), -1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


GRID = np.stack(np.meshgrid(np.linspace(20, W - 20, 25), np.linspace(20, H - 20, 19)), -1).reshape(-1, 2)


def ray_angles(cam, true):
    """Angles between the rays of GRID after the best common rotation, in pixels at the image centre."""
    a, b = rays(cam, GRID), rays(true, GRID)
    u, _, vt = np.linalg.svd(a.T @ b)
    a = a @ (u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt)
    return F * 2 * np.arcsin(np.clip(np.linalg.norm(a - b, axis=1) / 2, 0, 1))


def ray_error(cam, true):
    """RMS and 95th percentile of `ray_angles`."""
    ang = ray_angles(cam, true)
    return np.sqrt(np.mean(ang**2)), np.percentile(ang, 95)


def one(job):
    lens, rep = job
    rng = np.random.default_rng([20270101, rep])
    cam = np.array([F, F, W / 2 + 7, H / 2 - 5, *LENSES[lens], 4e-4, -3e-4])
    gx, gy = np.meshgrid(np.arange(COLS) - (COLS - 1) / 2, np.arange(ROWS) - (ROWS - 1) / 2)
    X = np.stack((gx.ravel() * PITCH * 1.5, gy.ravel() * PITCH * 1.5, 0 * gx.ravel()), -1)
    views = poses(rng)
    bias = fields(cam, views, X, rng)
    uv = [project(cam, R, t, X) for R, t in views]
    keep = [((p > 25) & (p < [W - 25, H - 25])).all(1) for p in uv]
    pts = [X[k] for k in keep]
    uv = [p[k] for p, k in zip(uv, keep)]
    rows = []
    for name, b in bias.items():
        b = [v[k] for v, k in zip(b, keep)]
        rms = np.sqrt(np.mean(np.concatenate([v.ravel() for v in b]) ** 2) * 2)
        raw = name in ("perspective", "distortion", "two rims", "defocus")
        for scale, target in (("as is", None), ("0.05 px", 0.05)):
            if (target is None and not raw) or (target and name == "two rims"):
                continue
            s = 1.0 if target is None else target / rms
            sb = [v * s for v in b]
            dc, _ = solve(cam, views, pts, sb)
            est, reproj = calibrate(cam, views, pts, [p + v for p, v in zip(uv, sb)])
            e, p95 = ray_error(est, cam)
            lin, _ = ray_error(cam + dc, cam)
            rows.append(dict(lens=lens, rep=rep, field=name, scale=scale, points=sum(map(len, pts)), bias_rms=rms * s,
                             reproj_rms=reproj, ray_rms=e, ray_p95=p95, ray_first_order=lin,
                             df=est[0] - cam[0], dk1=est[4] - cam[4]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "hidden_bias.csv")
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for rs in pool.map(one, [(l, i) for l in LENSES for i in range(args.reps)]) for r in rs]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"{'lens':7}{'field':12}{'scale':9}{'bias':>8}{'reproj':>8}{'hidden':>8}{'ray rms':>9}{'p95':>8}{'1st ord':>9}{'df':>8}")
    for lens in LENSES:
        for name in ("perspective", "distortion", "two rims", "defocus", "code", "white"):
            for scale in ("as is", "0.05 px"):
                g = [r for r in rows if (r["lens"], r["field"], r["scale"]) == (lens, name, scale)]
                if g:
                    m = {k: np.median([r[k] for r in g]) for k in ("bias_rms", "reproj_rms", "ray_rms", "ray_p95", "ray_first_order", "df")}
                    hid = np.median([1 - (r["reproj_rms"] / r["bias_rms"]) ** 2 for r in g])
                    print(f"{lens:7}{name:12}{scale:9}{m['bias_rms']:8.4f}{m['reproj_rms']:8.4f}{hid:8.3f}{m['ray_rms']:9.4f}{m['ray_p95']:8.4f}{m['ray_first_order']:9.4f}{m['df']:8.3f}")


if __name__ == "__main__":
    main()
