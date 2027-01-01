"""Recall against the configured diameter range, on one freshly rendered sequence per lens (sharp)."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from missed import e06, hb
from PIL import Image

rg = e06.ringgrid
RANGES = ((22.0, 64.0), (14.0, 64.0), (10.0, 80.0))  # px


def view(job):
    lens, i = job
    cam, X, (R, t) = e06.camera(lens), e06.board(), e06.views(0)[i]
    e06.render_view((lens, "sharp", 0, i))
    gray = np.array(Image.open(e06.folder(lens, "sharp", 0) / f"{i:02d}.png"))
    visible, true = e06.inside(cam, R, t, X), hb.project(cam, R, t, X)
    out = []
    for px in RANGES:
        cfg = rg.DetectConfig(rg.TargetLayout.coded_rect(e06.PITCH, e06.ROWS, e06.COLS, e06.R_LINE, e06.R_SMALL, e06.WIDTH))
        cfg.scale = rg.FixedScale(rg.MarkerScalePrior(*px))
        found = [m for m in rg.Detector(cfg).detect_with_mapper(gray, e06.lens_model(cam)).detected_markers if m.id is not None]
        wrong = sum(np.linalg.norm(true[m.id] - m.center) > e06.WRONG for m in found)
        out.append((sum(visible[m.id] for m in found), wrong, visible.sum()))
    return lens, out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = list(pool.map(view, [(lens, i) for lens in hb.LENSES for i in range(0, hb.VIEWS, 2)]))
    for lens in hb.LENSES:
        for px, (found, wrong, visible) in zip(RANGES, np.array([o for k, o in rows if k == lens]).sum(0)):
            print(f"{lens} lens, {px[0]:.0f} to {px[1]:.0f} px: {found / visible:.0%} of {visible} found, {wrong} wrong")
