"""The part of e09 that needs calib-targets: draw the two corner boards and detect them.

Runs in its own environment (see README.md); `baselines.py` calls it.
    corners.py boards OUT.npz
    corners.py detect TARGET OUT.npz IMAGE...
"""

import io
import re
import sys
from pathlib import Path

import calib_targets as ct
import numpy as np
from PIL import Image

COLS, ROWS = 31, 28  # squares
SQUARE, MARGIN = 14.0, 10.0  # mm of the drawing; the experiment scales it to its own pitch
MARKER, DICTIONARY = 0.75, "DICT_4X4_1000"  # 434 markers, the coarsest code that has as many
SUB = 8  # a marker cell is 1/8 of a square: 0.75 / (4 + 2 border)


def drawing(spec):
    page = ct.PageSpec(size=ct.PageSize.custom(COLS * SQUARE + 2 * MARGIN, ROWS * SQUARE + 2 * MARGIN), margin_mm=MARGIN)
    return ct.render_target_bundle(ct.PrintableTargetDocument(spec, page, ct.RenderOptions(png_dpi=150)))


def shapes(svg, tag, keys):
    """Attributes in squares from the corner of the board, and the ink, in drawing order."""
    for m in re.finditer(rf"<{tag} ([^>]*)/>", svg):
        a = dict(re.findall(r'(\S+)="([^"]*)"', m[1]))
        yield [float(a[k]) / SQUARE for k in keys], {"#000000": 1, "#ffffff": 0}[a["fill"]]


def boards(out):
    """Both boards from the library's own vector drawings, exact: unit squares, marker cells, dots."""
    edge = MARGIN / SQUARE
    save = {}
    for name, spec in (
        ("C", ct.CharucoTargetSpec(ROWS, COLS, SQUARE, MARKER, DICTIONARY)),
        ("P", ct.PuzzleBoardTargetSpec(ROWS, COLS, SQUARE)),
    ):
        bundle = drawing(spec)
        svg = bundle.svg_text
        cells = np.zeros((ROWS * SUB, COLS * SUB), np.uint8)
        for (x, y, w, h), ink in list(shapes(svg, "rect", ("x", "y", "width", "height")))[1:]:  # 0 is the page
            box = np.array([x - edge, y - edge, x - edge + w, y - edge + h]) * SUB
            i = np.rint(box).astype(int)
            assert np.abs(box - i).max() < 1e-3 and i.min() >= 0, "not on the lattice of marker cells"
            cells[i[1] : i[3], i[0] : i[2]] = ink
        save[name] = cells
        save[name + "_png"] = np.array(Image.open(io.BytesIO(bundle.png_bytes)).convert("L"))
        if name == "P":
            # Dots at the middle of every inner edge: between columns, then between rows. -1: no dot.
            between_cols, between_rows = np.full((ROWS, COLS + 1), -1, np.int8), np.full((ROWS + 1, COLS), -1, np.int8)
            for (x, y, r), ink in shapes(svg, "circle", ("cx", "cy", "r")):
                x, y = x - edge, y - edge
                assert abs(r - 1 / 6) < 1e-4
                if abs(x - round(x)) < 1e-3:
                    between_cols[int(y), round(x)] = ink
                else:
                    between_rows[round(y), int(x)] = ink
            save |= dict(P_between_cols=between_cols, P_between_rows=between_rows)
    np.savez_compressed(out, **save)


def detector(target):
    """image -> detection, and the optional second refinement of the library. Defaults everywhere."""
    if target == "C":
        board = ct.CharucoBoardSpec(ROWS, COLS, 1.0, MARKER, DICTIONARY)
        sweep = ct.CharucoParams.sweep_for_board(board)
        return lambda g: ct.detect_charuco_best(g, sweep), lambda g, d: ct.refine_charuco_corners(g, board, d)[0]
    sweep = ct.PuzzleBoardParams.sweep_for_board(ct.PuzzleBoardSpec(ROWS, COLS, 1.0))
    return lambda g: ct.detect_puzzleboard_best(g, sweep), lambda g, d: ct.refine_puzzleboard_corners(g, d)[0]


def detect(target, out, images):
    """Rows: view, column and row of the corner in squares from the board's corner, x, y, refined x, y."""
    find, refine = detector(target)
    rows = []
    for i, path in enumerate(images):
        g = np.array(Image.open(path))
        d = find(g)
        if d is None:
            continue
        joint = {c.id: c.position for c in refine(g, d).corners}
        nan = (np.nan, np.nan)
        rows += [(i, *c.target_position, *c.position, *joint.get(c.id, nan)) for c in d.corners]
    np.savez(out, rows=np.array(rows, float).reshape(-1, 7))


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    if step == "boards":
        boards(Path(args[0]))
    else:
        detect(args[0], Path(args[1]), args[2:])
