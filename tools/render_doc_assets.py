#!/usr/bin/env python3
"""Render the README and book illustrations into ``book/src/assets/``.

Every image is synthetic and reproducible: targets come from the published
CLI (``ringgrid gen``), camera views from ``gen_synth_target.render_sample``
through a fixed camera pose and seed, detections from ``ringgrid detect``, and
the overlays are drawn here. Running the script twice writes byte-identical
PNGs.

Assets:

- ``hero.png``: a sparse coded hex board (``code_period = 2``) seen at a
  30 degree tilt with blur and a lighting gradient, with the detected outer
  ellipses, the decoded ID of every coded cell and a dot on every plain cell.
- ``targets.png``: four printed targets at one common scale (centre crops):
  coded hex, sparse coded rect (``code_period = 3``), plain hex and plain
  rect with origin dots.
- ``marker-zoom.png``: the coded and the plain marker of the hero view whose
  projective-centre and photometric centre estimates disagree most,
  enlarged, with the fitted ellipses, both centres, the true centre of the
  render, and a detail of the pixel the centres fall in.

Usage (from the repository root)::

    .venv/bin/python tools/render_doc_assets.py

Needs numpy, Pillow and matplotlib (for its bundled DejaVu fonts) and a Rust
toolchain; the CLI is built with ``cargo build --release``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
ASSETS = REPO / "book" / "src" / "assets"
sys.path.insert(0, str(TOOLS))

from gen_synth import fft_convolve2d  # noqa: E402
from gen_synth_target import Board, render_sample  # noqa: E402

# ── Style: one palette and one typeface for every asset ─────────────────

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_REGULAR = FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = FONT_DIR / "DejaVuSans-Bold.ttf"

BACKGROUND = (255, 255, 255)
TEXT = (31, 35, 40)
TEXT_MUTED = (87, 96, 106)
FRAME = (208, 215, 222)
FIT = (9, 105, 218)  # fitted ellipses
CODED_ID = (10, 48, 105)  # decoded IDs
PLAIN = (188, 76, 0)  # plain-cell marks
PROJECTIVE = (207, 34, 46)  # projective-centre estimate
PHOTOMETRIC = (26, 127, 55)  # photometric centre estimate
TRUTH = (31, 35, 40)  # true centre (from the render's homography)

SUPERSAMPLE = 4  # overlays are drawn at 4x and downsampled (anti-aliasing)


def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), round(size))


def photo_palette(accents) -> Image.Image:
    """A 256-colour palette for a grey photo with overlays in ``accents``.

    Grey levels in steps of 2, each accent, and each accent blended at 1/4,
    1/2 and 3/4 over six grey levels (the anti-aliased edges of overlay
    strokes and text). Unlike an adaptive palette it keeps the accents exact.
    """
    colours = [(g, g, g) for g in range(0, 256, 2)] + [(255, 255, 255)]
    for accent in accents:
        colours.append(accent)
        for grey in (26, 90, 150, 200, 225, 255):
            for t in (0.25, 0.5, 0.75):
                colours.append(tuple(round(t * c + (1 - t) * grey) for c in accent))
    if len(colours) > 256:
        raise ValueError(f"{len(colours)} colours do not fit a PNG palette")
    flat = [c for colour in colours for c in colour]
    palette = Image.new("P", (1, 1))
    palette.putpalette(flat + [0] * (768 - len(flat)))
    return palette


def save_png(image: Image.Image, name: str, palette: Image.Image | None = None) -> Path:
    """Write an asset; PIL writes no timestamp, so equal pixels give equal bytes.

    With a ``palette`` (see ``photo_palette``) a photographic image is stored
    as indexed colour, about a quarter of its RGB size.
    """
    path = ASSETS / name
    if palette is not None:
        image = image.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
    image.save(path, format="PNG", optimize=True)
    print(f"wrote {path.relative_to(REPO)} ({image.width}x{image.height}, "
          f"{path.stat().st_size / 1024:.0f} KB)")
    return path


class Overlay:
    """A transparent layer drawn at ``SUPERSAMPLE`` x and composited at 1x.

    Coordinates are image pixel coordinates with pixel centres at integers
    (ringgrid's convention), shifted by ``origin`` and scaled by ``zoom``.
    """

    def __init__(self, size, zoom: float = 1.0, origin=(0.0, 0.0)):
        self.size = size
        self.zoom = zoom
        self.origin = origin
        self.layer = Image.new(
            "RGBA", (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE), (0, 0, 0, 0)
        )
        self.draw = ImageDraw.Draw(self.layer)

    def xy(self, x: float, y: float):
        s = SUPERSAMPLE * self.zoom
        return ((x - self.origin[0] + 0.5) * s, (y - self.origin[1] + 0.5) * s)

    def ellipse(self, e: dict, color, width_px: float, n: int = 256) -> None:
        ca, sa = math.cos(e["angle"]), math.sin(e["angle"])
        pts = []
        for k in range(n + 1):
            t = 2.0 * math.pi * k / n
            u, v = e["a"] * math.cos(t), e["b"] * math.sin(t)
            pts.append(self.xy(e["cx"] + ca * u - sa * v, e["cy"] + sa * u + ca * v))
        self.draw.line(pts, fill=color, width=max(1, round(width_px * SUPERSAMPLE)),
                       joint="curve")

    def dot(self, x: float, y: float, radius_px: float, color) -> None:
        cx, cy = self.xy(x, y)
        r = radius_px * SUPERSAMPLE
        self.draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=color)

    def cross(self, x: float, y: float, arm_px: float, width_px: float, color,
              diagonal: bool = False) -> None:
        cx, cy = self.xy(x, y)
        a = arm_px * SUPERSAMPLE
        w = max(1, round(width_px * SUPERSAMPLE))
        if diagonal:
            d = a / math.sqrt(2.0)
            self.draw.line((cx - d, cy - d, cx + d, cy + d), fill=color, width=w)
            self.draw.line((cx - d, cy + d, cx + d, cy - d), fill=color, width=w)
        else:
            self.draw.line((cx - a, cy, cx + a, cy), fill=color, width=w)
            self.draw.line((cx, cy - a, cx, cy + a), fill=color, width=w)

    def text_centered(self, x: float, y: float, text: str, size_px: float, color,
                      bold: bool = True) -> None:
        cx, cy = self.xy(x, y)
        self.draw.text((cx, cy), text, fill=color, anchor="mm",
                       font=font(size_px * SUPERSAMPLE, bold))

    def composite_onto(self, base: Image.Image, at=(0, 0)) -> None:
        small = self.layer.resize(self.size, Image.Resampling.LANCZOS)
        base.alpha_composite(small, dest=at)


def text_box(text: str, size_px: float, bold: bool = True):
    """Width and height (px) of ``text`` set at ``size_px``."""
    x0, y0, x1, y1 = font(size_px, bold).getbbox(text, anchor="mm")
    return x1 - x0, y1 - y0


# ── CLI ─────────────────────────────────────────────────────────────────


class Cli:
    """The published ``ringgrid`` CLI, built once in release mode."""

    def __init__(self) -> None:
        subprocess.run(
            ["cargo", "build", "--release", "-q", "-p", "ringgrid", "--features", "cli",
             "--bin", "ringgrid"],
            cwd=REPO, check=True, capture_output=True,
        )
        target_dir = Path(os.environ.get("CARGO_TARGET_DIR", REPO / "target"))
        self.exe = target_dir / "release" / "ringgrid"

    def run(self, *args) -> None:
        done = subprocess.run([str(self.exe), *map(str, args)], cwd=REPO,
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"ringgrid {args[0]} failed:\n{done.stderr}")

    def gen(self, recipe: str, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "recipe.toml"
        path.write_text(recipe)
        self.run("gen", path, "--out", out_dir)
        return out_dir

    def detect(self, image: Path, target: Path, refine: str) -> dict:
        out = image.with_name(f"{image.stem}_{refine}.json")
        self.run("detect", "--image", image, "--target", target, "--out", out,
                 "--refine", refine)
        return json.loads(out.read_text())


def recipe(name: str, lattice: str, coding: str, fiducials: str, marker: str,
           dpi: int, formats: str) -> str:
    """A TOML recipe for ``ringgrid gen`` (fields as in ``ringgrid example``)."""
    return (
        f'name = "{name}"\ncoding = {coding}\nfiducials = "{fiducials}"\n\n'
        f"[lattice]\n{lattice}\n\n[marker]\n{marker}\n\n"
        f"[render]\ndpi = {dpi}\nscale_bar = false\nformats = {formats}\n"
    )


HEX_15x14 = 'kind = "hex"\nrows = 15\nlong_row_cols = 14\npitch_mm = 8.0'
CODED_MARKER = "outer_radius_mm = 4.8\ninner_radius_mm = 3.2\nring_width_mm = 1.152"


# ── Camera view ─────────────────────────────────────────────────────────


def rotation(axis: str, deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_homography(sheet, size, tilt_deg, yaw_deg, roll_deg, distance, fill):
    """Board-mm -> pixel homography of a pinhole camera looking at the sheet.

    The sheet (``x0, y0, x1, y1`` in board mm) is rotated by roll * yaw *
    tilt about its centre, placed ``distance`` sheet-widths in front of the camera,
    and the projection is scaled and centred so its bounding box spans
    ``fill`` of the image.
    """
    x0, y0, x1, y1 = sheet
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    rot = rotation("z", roll_deg) @ rotation("y", yaw_deg) @ rotation("x", tilt_deg)
    dist = distance * max(x1 - x0, y1 - y0)
    proj = np.column_stack([rot[:, 0], rot[:, 1], [0.0, 0.0, dist]]) @ np.array(
        [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]]
    )
    corners = [proj @ np.array([x, y, 1.0]) for x in (x0, x1) for y in (y0, y1)]
    px = [p[0] / p[2] for p in corners]
    py = [p[1] / p[2] for p in corners]
    w, h = size
    s = min(fill * w / (max(px) - min(px)), fill * h / (max(py) - min(py)))
    fit = np.array([
        [s, 0.0, 0.5 * w - 0.5 * s * (max(px) + min(px))],
        [0.0, s, 0.5 * h - 0.5 * s * (max(py) + min(py))],
        [0.0, 0.0, 1.0],
    ])
    return fit @ proj


def add_sheet_edge(image_path: Path, H: np.ndarray, sheet, blur_px: float,
                   table: float) -> None:
    """Darken everything outside the printed sheet to a table tone.

    The sheet mask is backward-mapped through ``H`` and blurred like the
    render, so its edge is as soft as the markers'.
    """
    img = np.asarray(Image.open(image_path), dtype=np.float64)
    h, w = img.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    pts = np.linalg.inv(H) @ np.vstack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    bx = (pts[0] / pts[2]).reshape(h, w)
    by = (pts[1] / pts[2]).reshape(h, w)
    x0, y0, x1, y1 = sheet
    mask = ((bx >= x0) & (bx <= x1) & (by >= y0) & (by <= y1)).astype(np.float64)
    half = int(math.ceil(3 * blur_px))
    k = np.arange(-half, half + 1, dtype=np.float64)
    g = np.exp(-0.5 * (k / blur_px) ** 2)
    kernel = np.outer(g, g) / np.outer(g, g).sum()
    # Pad with the edge value: the zero-padded FFT convolution would darken
    # the image border.
    padded = np.pad(mask, half, mode="edge")
    mask = fft_convolve2d(padded, kernel)[half:half + h, half:half + w]
    out = img * (table + (1.0 - table) * np.clip(mask, 0.0, 1.0))
    Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8)).save(image_path)


HERO_TILT_DEG = 30.0
HERO_BLUR_PX = 1.3


@dataclass
class View:
    image: Path
    projective: dict
    photometric: dict
    truth: list  # true image centre of every cell, from the render's homography

    def true_centre(self, marker: dict):
        """The true centre nearest a detected marker's centre."""
        return min(self.truth, key=lambda t: math.dist(t, marker["center"]))


def hero_view(cli: Cli, work: Path) -> View:
    """A 9 x 9 sparse coded hex board (k = 2) at a 30 degree tilt."""
    target_dir = cli.gen(
        recipe(
            "hero_hex_k2",
            'kind = "hex"\nrows = 9\nlong_row_cols = 9\npitch_mm = 8.0',
            '{ kind = "coded", code_period = 2 }',
            "none",
            CODED_MARKER,
            300,
            '["json"]',
        ),
        work / "hero_target",
    )
    spec_path = target_dir / "target_spec.json"
    board = Board(json.loads(spec_path.read_text()))

    bx0, by0, bx1, by1 = board.bounds_mm()
    pad = board.marker["outer_radius_mm"] + board.ring_half_width_mm + 7.0
    sheet = (bx0 - pad, by0 - pad, bx1 + pad, by1 + pad)
    # Rendered with a border that is cropped off afterwards: the render's
    # zero-padded blur darkens the outermost pixels.
    border = 8
    size = (1400 + 2 * border, 1040 + 2 * border)
    H = camera_homography(sheet, size, tilt_deg=-HERO_TILT_DEG, yaw_deg=12.0,
                          roll_deg=-4.0, distance=3.2, fill=0.93)

    args = argparse.Namespace(img_w=size[0], img_h=size[1], blur_px=HERO_BLUR_PX,
                              illum_strength=0.35, noise_sigma=0.0, seed=11)
    out_dir = work / "hero_view"
    out_dir.mkdir()
    gt = render_sample(0, out_dir, args, board, np.random.RandomState(11), H)
    image = out_dir / "img_0000.png"
    add_sheet_edge(image, H, sheet, blur_px=HERO_BLUR_PX, table=0.72)
    full = Image.open(image)
    full.crop((border, border, full.width - border, full.height - border)).save(image)

    return View(
        image=image,
        projective=cli.detect(image, spec_path, "projective-center"),
        photometric=cli.detect(image, spec_path, "photometric"),
        truth=[(c["true_image_center"][0] - border, c["true_image_center"][1] - border)
               for c in gt["cells"]],
    )


# ── hero.png ────────────────────────────────────────────────────────────


def fits_in_ellipse(e: dict, w: float, h: float, inset_px: float) -> bool:
    """Whether a ``w`` x ``h`` box centred on ``e`` clears its edge by ``inset_px``."""
    ca, sa = math.cos(e["angle"]), math.sin(e["angle"])
    a, b = e["a"] - inset_px, e["b"] - inset_px
    for sx in (-0.5, 0.5):
        for sy in (-0.5, 0.5):
            dx, dy = sx * w, sy * h
            u, v = ca * dx + sa * dy, -sa * dx + ca * dy
            if (u / a) ** 2 + (v / b) ** 2 > 1.0:
                return False
    return True


def legend_strip(width: int, height: int, items, note: str) -> Image.Image:
    """A caption strip: ``items`` are (draw_symbol, label) pairs, left to right."""
    strip = Image.new("RGBA", (width, height), BACKGROUND + (255,))
    draw = ImageDraw.Draw(strip)
    label_font = font(21)
    x = 24
    mid = height // 2
    for symbol, label in items:
        x = symbol(strip, x, mid)
        draw.text((x + 10, mid), label, fill=TEXT, font=label_font, anchor="lm")
        x += 10 + round(draw.textlength(label, font=label_font)) + 40
    if note:
        draw.text((width - 24, mid), note, fill=TEXT_MUTED, font=font(18), anchor="rm")
    return strip


def symbol_coded(strip: Image.Image, x: int, mid: int) -> int:
    ov = Overlay((60, 60))
    ov.ellipse({"cx": 29.5, "cy": 29.5, "a": 24.0, "b": 19.0, "angle": 0.0}, FIT, 1.6)
    ov.text_centered(29.5, 29.5, "17", 19, CODED_ID)
    ov.composite_onto(strip, (x, mid - 30))
    return x + 60


def symbol_plain(strip: Image.Image, x: int, mid: int) -> int:
    ov = Overlay((60, 60))
    ov.ellipse({"cx": 29.5, "cy": 29.5, "a": 24.0, "b": 19.0, "angle": 0.0}, FIT, 1.6)
    ov.dot(29.5, 29.5, 4.0, PLAIN)
    ov.composite_onto(strip, (x, mid - 30))
    return x + 60


def render_hero(view: View) -> None:
    photo = Image.open(view.image).convert("RGBA")
    ov = Overlay(photo.size)
    id_size = 19.0
    for m in view.photometric["detected_markers"]:
        outer, inner = m.get("ellipse_outer"), m.get("ellipse_inner")
        if outer is None:
            continue
        ov.ellipse(outer, FIT, 1.6)
        x, y = m["center"]
        if "id" in m:
            label = str(m["id"])
            w, h = text_box(label, id_size)
            # The ID sits in the marker's hole, clear of the blurred ink edge.
            if inner is None or not fits_in_ellipse(inner, w, h, 2.0 * HERO_BLUR_PX):
                raise SystemExit(f"ID {label} does not fit inside its marker's hole")
            ov.text_centered(x, y, label, id_size, CODED_ID)
        else:
            ov.dot(x, y, 3.6, PLAIN)
    ov.composite_onto(photo)

    strip_h = 64
    figure = Image.new("RGBA", (photo.width, photo.height + strip_h), BACKGROUND + (255,))
    figure.paste(photo, (0, 0))
    n = len(view.photometric["detected_markers"])
    n_coded = sum(1 for m in view.photometric["detected_markers"] if "id" in m)
    strip = legend_strip(
        photo.width,
        strip_h,
        [(symbol_coded, "coded cell → decoded ID"),
         (symbol_plain, "plain cell → grid position")],
        f"synthetic view, {HERO_TILT_DEG:.0f}\u00b0 tilt, blur \u03c3 {HERO_BLUR_PX} px \u2014 "
        f"{n} markers, {n_coded} decoded",
    )
    figure.alpha_composite(strip, (0, photo.height))
    save_png(figure.convert("RGB"), "hero.png",
             palette=photo_palette([FIT, CODED_ID, PLAIN, TEXT, TEXT_MUTED]))


# ── targets.png ─────────────────────────────────────────────────────────

GALLERY_DPI = 600  # rendered at 600 dpi, area-downsampled for anti-aliasing
GALLERY_DOWNSAMPLE = 4
GALLERY_CROP_MM = 112.0
GALLERY_BAR_MM = 20


def render_targets(cli: Cli, work: Path) -> None:
    targets = [
        ("Coded hex", "every ring carries a 16-sector ID",
         recipe("hex_coded", HEX_15x14, '{ kind = "coded" }', "none", CODED_MARKER,
                GALLERY_DPI, '["png"]')),
        ("Sparse coded rect, k = 3", "IDs on every third row and column",
         recipe("rect_coded_k3",
                'kind = "rect"\nrows = 20\ncols = 20\npitch_mm = 14.0',
                '{ kind = "coded", code_period = 3 }', "none", CODED_MARKER,
                GALLERY_DPI, '["png"]')),
        ("Plain hex + origin dots", "uncoded rings, anchored by three dots",
         recipe("hex_plain_dots", HEX_15x14, '{ kind = "plain" }', "auto",
                "outer_radius_mm = 4.8\ninner_radius_mm = 3.2", GALLERY_DPI, '["png"]')),
        ("Plain rect + origin dots", "uncoded rings, anchored by three dots",
         recipe("rect_plain_dots",
                'kind = "rect"\nrows = 24\ncols = 24\npitch_mm = 14.0',
                '{ kind = "plain" }', "auto",
                "outer_radius_mm = 5.6\ninner_radius_mm = 2.8", GALLERY_DPI, '["png"]')),
    ]

    px_per_mm = GALLERY_DPI / 25.4
    crop_src = round(GALLERY_CROP_MM * px_per_mm / GALLERY_DOWNSAMPLE) * GALLERY_DOWNSAMPLE
    tile = crop_src // GALLERY_DOWNSAMPLE
    gutter, pad, caption_h, footer_h = 40, 32, 78, 40
    width = 2 * tile + gutter + 2 * pad
    height = pad + 2 * (tile + caption_h) + gutter + footer_h + 16
    figure = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(figure)

    for i, (title, subtitle, rec) in enumerate(targets):
        out = cli.gen(rec, work / f"gallery_{i}")
        page = Image.open(out / "target_print.png").convert("L")
        # Without a scale bar or margin the page is centred on the board, so
        # a centre crop shows the middle of every board (and its dots).
        cx, cy = page.width // 2, page.height // 2
        x0, y0 = cx - crop_src // 2, cy - crop_src // 2
        crop = page.crop((x0, y0, x0 + crop_src, y0 + crop_src))
        crop = crop.reduce(GALLERY_DOWNSAMPLE)

        col, row = i % 2, i // 2
        tx = pad + col * (tile + gutter)
        ty = pad + row * (tile + caption_h + gutter)
        figure.paste(crop.convert("RGB"), (tx, ty))
        draw.rectangle((tx - 1, ty - 1, tx + tile, ty + tile), outline=FRAME, width=1)
        draw.text((tx, ty + tile + 16), title, fill=TEXT, font=font(24, bold=True))
        draw.text((tx, ty + tile + 48), subtitle, fill=TEXT_MUTED, font=font(19))

    # One scale bar for all four: they share the scale.
    bar_px = round(GALLERY_BAR_MM * px_per_mm / GALLERY_DOWNSAMPLE)
    by = height - 16 - footer_h // 2
    draw.rectangle((pad, by - 4, pad + bar_px, by + 4), fill=TEXT)
    draw.text((pad + bar_px + 14, by), f"{GALLERY_BAR_MM} mm \u2014 all four at the same scale",
              fill=TEXT_MUTED, font=font(19), anchor="lm")

    save_png(figure, "targets.png")


# ── marker-zoom.png ─────────────────────────────────────────────────────

ZOOM_PANEL_PX = 540  # minimum side of each enlarged marker (an integer zoom of its crop)
DETAIL_PX = 220  # side of each centre detail
DETAIL_WINDOW_PX = 1.0  # image pixels across a centre detail


def marker_pair(view: View, coded: bool):
    """The coded (or plain) marker whose two centre estimates differ most,
    as (photometric, projective) detections."""
    proj = {tuple(m["grid_coord"]): m for m in view.projective["detected_markers"]
            if "grid_coord" in m}
    best = None
    for m in view.photometric["detected_markers"]:
        if ("id" in m) != coded or "grid_coord" not in m:
            continue
        p = proj.get(tuple(m["grid_coord"]))
        if p is None or "ellipse_inner" not in m:
            continue
        key = (math.dist(m["center"], p["center"]), tuple(m["grid_coord"]))
        if best is None or key > best[0]:
            best = (key, m, p)
    return best[1], best[2]


def centre_marks(ov: Overlay, photometric: dict, projective: dict, arm_px: float) -> None:
    ov.cross(*projective["center"], arm_px=arm_px, width_px=2.4, color=PROJECTIVE)
    ov.cross(*photometric["center"], arm_px=arm_px, width_px=2.4, color=PHOTOMETRIC,
             diagonal=True)


def zoom_panel(photo: np.ndarray, photometric: dict, projective: dict, half: int,
               zoom: int) -> Image.Image:
    """An enlarged crop around one marker with its fits and both centres."""
    cx, cy = photometric["center"]
    x0, y0 = round(cx) - half, round(cy) - half
    n = 2 * half + 1
    crop = Image.fromarray(photo[y0:y0 + n, x0:x0 + n]).convert("RGBA")
    big = crop.resize((n * zoom, n * zoom), Image.Resampling.NEAREST)
    ov = Overlay(big.size, zoom=zoom, origin=(x0, y0))
    for key in ("ellipse_outer", "ellipse_inner"):
        ov.ellipse(photometric[key], FIT, 2.0)
    centre_marks(ov, photometric, projective, arm_px=14)
    ov.composite_onto(big)
    return big


def centre_detail(photo: np.ndarray, photometric: dict, projective: dict,
                  truth) -> Image.Image:
    """The pixels around the two centre estimates, ``DETAIL_PX / DETAIL_WINDOW_PX``
    times enlarged, with the pixel boundaries."""
    mx = 0.5 * (photometric["center"][0] + projective["center"][0])
    my = 0.5 * (photometric["center"][1] + projective["center"][1])
    zoom = DETAIL_PX / DETAIL_WINDOW_PX
    # Overlay maps x to (x - origin + 0.5) * zoom; put the window's corner at 0.
    origin = (mx - 0.5 * DETAIL_WINDOW_PX + 0.5, my - 0.5 * DETAIL_WINDOW_PX + 0.5)
    detail = Image.new("RGBA", (DETAIL_PX, DETAIL_PX), BACKGROUND + (255,))
    ov = Overlay(detail.size, zoom=zoom, origin=origin)
    lo_x = math.floor(mx - 0.5 * DETAIL_WINDOW_PX + 0.5)
    lo_y = math.floor(my - 0.5 * DETAIL_WINDOW_PX + 0.5)
    hi_x = math.ceil(mx + 0.5 * DETAIL_WINDOW_PX - 0.5)
    hi_y = math.ceil(my + 0.5 * DETAIL_WINDOW_PX - 0.5)
    for py in range(lo_y, hi_y + 1):
        for px in range(lo_x, hi_x + 1):
            g = int(photo[py, px])
            ax, ay = ov.xy(px - 0.5, py - 0.5)
            bx, by = ov.xy(px + 0.5, py + 0.5)
            ov.draw.rectangle((ax, ay, bx, by), fill=(g, g, g, 255),
                              outline=FRAME + (255,), width=SUPERSAMPLE)
    ov.dot(*truth, radius_px=6.5, color=BACKGROUND + (255,))
    ov.dot(*truth, radius_px=4.5, color=TRUTH)
    centre_marks(ov, photometric, projective, arm_px=16)
    ov.composite_onto(detail)
    return detail


def render_marker_zoom(view: View) -> None:
    photo = np.asarray(Image.open(view.image).convert("L"))
    pairs = [marker_pair(view, coded) for coded in (True, False)]
    half = math.ceil(1.3 * max(max(m["ellipse_outer"]["a"], m["ellipse_outer"]["b"])
                               for m, _ in pairs))
    zoom = math.ceil(ZOOM_PANEL_PX / (2 * half + 1))
    side = (2 * half + 1) * zoom

    pad, gutter = 32, 48
    detail_top = side + 18
    column_h = detail_top + DETAIL_PX + 34
    legend_h = 60
    width = 2 * side + gutter + 2 * pad
    height = pad + column_h + legend_h + 12
    figure = Image.new("RGBA", (width, height), BACKGROUND + (255,))
    draw = ImageDraw.Draw(figure)
    title_font, body_font = font(24, bold=True), font(19)

    for i, (phot, proj) in enumerate(pairs):
        tx, ty = pad + i * (side + gutter), pad
        figure.alpha_composite(zoom_panel(photo, phot, proj, half, zoom), (tx, ty))
        draw.rectangle((tx - 1, ty - 1, tx + side, ty + side), outline=FRAME, width=1)

        dx = tx + side - DETAIL_PX
        dy = ty + detail_top
        truth = view.true_centre(phot)
        figure.alpha_composite(centre_detail(photo, phot, proj, truth), (dx, dy))
        draw.rectangle((dx - 1, dy - 1, dx + DETAIL_PX, dy + DETAIL_PX), outline=FRAME,
                       width=1)
        draw.text((dx, dy + DETAIL_PX + 8),
                  f"centre detail, {DETAIL_WINDOW_PX:g} px across", fill=TEXT_MUTED,
                  font=font(17))

        # Left of the detail: the scale bar, then the caption.
        bar_px = 10
        by = ty + detail_top + 6
        draw.rectangle((tx, by, tx + bar_px * zoom, by + 7), fill=TEXT)
        draw.text((tx + bar_px * zoom + 12, by + 3), f"{bar_px} px", fill=TEXT,
                  font=body_font, anchor="lm")
        title = f"Coded marker, ID {phot['id']}" if "id" in phot else "Plain marker"
        lines = [(title, TEXT, title_font, 40),
                 ("distance to the true centre:", TEXT_MUTED, body_font, 78),
                 (f"projective {math.dist(proj['center'], truth):.3f} px",
                  PROJECTIVE, body_font, 106),
                 (f"photometric {math.dist(phot['center'], truth):.3f} px",
                  PHOTOMETRIC, body_font, 132)]
        for text, color, f, y in lines:
            if draw.textlength(text, font=f) > side - DETAIL_PX - 24:
                raise SystemExit(f"caption {text!r} overlaps the centre detail")
            draw.text((tx, ty + detail_top + y), text, fill=color, font=f)

    def sym_ellipse(strip, x, mid):
        ov = Overlay((44, 44))
        ov.ellipse({"cx": 21.5, "cy": 21.5, "a": 18.0, "b": 13.0, "angle": 0.0}, FIT, 2.0)
        ov.composite_onto(strip, (x, mid - 22))
        return x + 44

    def sym_cross(color, diagonal):
        def sym(strip, x, mid):
            ov = Overlay((44, 44))
            ov.cross(21.5, 21.5, 13, 2.4, color, diagonal)
            ov.composite_onto(strip, (x, mid - 22))
            return x + 44
        return sym

    def sym_truth(strip, x, mid):
        ov = Overlay((44, 44))
        ov.dot(21.5, 21.5, 4.5, TRUTH)
        ov.composite_onto(strip, (x, mid - 22))
        return x + 44

    strip = legend_strip(
        width, legend_h,
        [(sym_ellipse, "fitted outer and inner ellipse"),
         (sym_cross(PROJECTIVE, False), "projective centre"),
         (sym_cross(PHOTOMETRIC, True), "photometric centre"),
         (sym_truth, "true centre")],
        "",
    )
    figure.alpha_composite(strip, (0, height - legend_h - 12))
    save_png(figure.convert("RGB"), "marker-zoom.png")


def render_all(cli: Cli, work: Path) -> None:
    view = hero_view(cli, work)
    render_hero(view)
    render_marker_zoom(view)
    render_targets(cli, work)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="Keep the intermediate targets, views and detections here "
                    "(default: a temporary directory, removed afterwards).")
    args = ap.parse_args()
    ASSETS.mkdir(parents=True, exist_ok=True)
    cli = Cli()
    if args.work_dir is not None:
        args.work_dir.mkdir(parents=True, exist_ok=False)
        render_all(cli, args.work_dir)
        return
    with tempfile.TemporaryDirectory(prefix="ringgrid_doc_assets_") as tmp:
        render_all(cli, Path(tmp))


if __name__ == "__main__":
    main()
