"""Known-pose coded targets for compare_center_accuracy.py.

Integrate each camera pixel on a regular subpixel grid. Undistort each
sample before intersecting it with the board. No intermediate image warp.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from gen_synth import (
    apply_anisotropic_blur,
    apply_illumination_gradient,
    apply_noise,
    distort_pixel,
    project_point,
    undistort_pixel,
    write_png_gray,
)
from gen_synth_target import PAPER, Board, ink_marker
from run_coding_ablation import arm_spec

SIDE = 480
FOCAL = 450.0
CAMERA = {
    "intrinsics": {"fx": FOCAL, "fy": FOCAL, "cx": SIDE / 2, "cy": SIDE / 2},
    "distortion": {"k1": -0.15, "k2": 0.05, "p1": 0.001, "p2": -0.001, "k3": 0},
}


def rays(samples, camera):
    coords = (np.arange(SIDE * samples) + 0.5) / samples - 0.5
    x, y = np.meshgrid(coords, coords)
    u, v = undistort_pixel(camera, x, y)
    return np.stack((u.ravel(), v.ravel(), np.ones(u.size)))


def pose(board, tilt, rng):
    x0, y0, x1, y1 = board.bounds_mm()
    center = np.array([[1, 0, -(x0 + x1) / 2], [0, 1, -(y0 + y1) / 2], [0, 0, 1]])
    roll = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(roll), np.sin(roll)
    a = np.deg2rad(tilt)
    tx, ty = rng.uniform(-4, 4, size=2)
    depth = FOCAL * 2 * board.marker["outer_radius_mm"] / 32
    plane = np.array(
        [[c, -s * np.cos(a), tx], [s, c * np.cos(a), ty], [0, np.sin(a), depth]]
    )
    k = np.array([[FOCAL, 0, SIDE / 2], [0, FOCAL, SIDE / 2], [0, 0, 1]])
    return k @ plane @ center


def render(board, h, grid, samples, camera):
    world = np.linalg.inv(h) @ grid
    x, y = (world[:2] / world[2]).reshape(2, SIDE * samples, SIDE * samples)
    canvas = np.full(x.shape, PAPER)
    truth = []
    for (_, _, mx, my), word, marker_id in zip(board.cells, board.codewords, board.ids):
        u, v = project_point(h, mx, my)
        ix, iy = distort_pixel(camera, u, v)
        truth.append(
            {
                "id": marker_id,
                "visible": 0 <= ix < SIDE and 0 <= iy < SIDE,
                "true_image_center": [ix, iy],
            }
        )

        # The window only bounds the work. Check that the projected footprint
        # fits inside it by checking the complete perimeter in board space.
        def span(p):
            return slice(
                max(0, int((p - 48) * samples)), max(0, int((p + 48) * samples))
            )

        win = span(iy), span(ix)
        dx, dy = x[win] - mx, y[win] - my
        r2 = dx * dx + dy * dy
        radius = board.marker["outer_radius_mm"] + board.ring_half_width_mm
        if r2.size and min(r2[:, [0, -1]].min(), r2[[0, -1]].min()) < radius**2:
            dx, dy = x - mx, y - my
            win = np.s_[:, :]
            r2 = dx * dx + dy * dy
        ink_marker(
            canvas[win], r2, dx, dy, board.marker, word, board.ring_half_width_mm
        )
    return canvas.reshape(SIDE, samples, SIDE, samples).mean(axis=(1, 3)), truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--seed", type=int, default=45317)
    parser.add_argument(
        "--no-distortion",
        action="store_true",
        help="Render a pinhole control with the same poses",
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Independent poses per tilt"
    )
    args = parser.parse_args()
    if args.samples < 1 or args.repeats < 1:
        parser.error("--samples and --repeats must be positive")
    camera = CAMERA.copy()
    if args.no_distortion:
        camera["distortion"] = dict.fromkeys(CAMERA["distortion"], 0.0)
    spec = arm_spec("C")
    spec["lattice"].update(rows=7, cols=7)
    board = Board(spec)
    grid = rays(args.samples, camera)
    args.out.mkdir(parents=True, exist_ok=False)
    for i, tilt in enumerate([0, 15, 30, 45] * args.repeats):
        seed = args.seed + i
        h = pose(board, tilt, np.random.RandomState(seed))
        image, truth = render(board, h, grid, args.samples, camera)
        for blur in [1, 2, 3]:
            folder = args.out / str(blur)
            folder.mkdir(exist_ok=True)
            (folder / "target.json").write_text(json.dumps(spec))
            rng = np.random.RandomState(seed + 1000)
            gray = apply_anisotropic_blur(image, blur, rng)
            gray = apply_noise(apply_illumination_gradient(gray, rng), rng, 0.01)
            name = f"img_{i:04d}.png"
            write_png_gray(str(folder / name), gray)
            gt = {
                "seed": seed,
                "image_file": name,
                "markers": truth,
                "camera": camera,
                "tilt_deg": tilt,
                "blur_px": blur,
                "homography": h.tolist(),
                "target": "target.json",
            }
            (folder / f"gt_{i:04d}.json").write_text(json.dumps(gt))


if __name__ == "__main__":
    main()
