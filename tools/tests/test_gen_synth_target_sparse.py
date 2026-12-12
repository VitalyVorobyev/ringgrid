"""Cross-check of ``gen_synth_target``'s sparse-coding rule against the Rust renderer.

The target JSON written by ``ringgrid gen`` carries no per-cell IDs, so the
check is pictorial: render each example recipe with the Rust CLI at 300 dpi,
render the same spec with ``gen_synth_target.render_board`` at the same scale,
and compare the two binarised images cell by cell. Which cells are coded, the
IDs (a different codeword is a different band pattern), the sector order and
the plain-cell footprint all show up as pixel differences far above the
anti-aliasing mismatch at ring edges.

Skipped when ``cargo`` is unavailable. The first run builds the CLI.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))

gen_synth_target = pytest.importorskip("gen_synth_target")
Image = pytest.importorskip("PIL.Image")

PX_PER_MM = 300.0 / 25.4  # the recipes render at 300 dpi
EDGE_MISMATCH = 0.03  # per-cell fraction of differing pixels: edge aliasing only

EXAMPLES = ["hex_coded_k2", "hex_coded_k3", "rect_coded_k2", "rect_coded_k3"]


def _cargo_ringgrid(*args: str) -> None:
    subprocess.run(
        ["cargo", "run", "-q", "-p", "ringgrid", "--features", "cli",
         "--bin", "ringgrid", "--", *args],
        cwd=REPO, check=True, capture_output=True,
    )


@pytest.fixture(scope="module")
def rust_boards(tmp_path_factory):
    if shutil.which("cargo") is None:
        pytest.skip("cargo not available")
    root = tmp_path_factory.mktemp("sparse_rust")
    out = {}
    for name in EXAMPLES:
        recipe = root / f"{name}.toml"
        _cargo_ringgrid("example", "--name", name, "--out", str(recipe))
        # No scale bar: the page is then the board alone, centred, which
        # `_cell_mismatch` relies on.
        text = recipe.read_text()
        assert text.count("[render]\n") == 1
        recipe.write_text(text.replace("[render]\n", "[render]\nscale_bar = false\n"))
        _cargo_ringgrid("gen", str(recipe), "--out", str(root / name),
                        "--formats", "json,png")
        out[name] = root / name
    return out


def _cell_mismatch(board, png: np.ndarray, period_spec: dict):
    """Per-cell fraction of differing pixels, Rust PNG vs Python render."""
    height, width = png.shape
    x0, y0, x1, y1 = board.bounds_mm()
    ox = width / PX_PER_MM / 2 - (x0 + x1) / 2  # content is centred on the page
    oy = height / PX_PER_MM / 2 - (y0 + y1) / 2
    H = np.array([[PX_PER_MM, 0, ox * PX_PER_MM], [0, PX_PER_MM, oy * PX_PER_MM],
                  [0, 0, 1.0]])
    py = gen_synth_target.render_board(
        width, height, board.cells, period_spec.codewords, H, board.marker,
        board.ring_half_width_mm, [], None,
    )
    differs = (py < 0.5) != (png < 0.5)
    yy, xx = np.mgrid[0:height, 0:width]
    radius = (board.marker["outer_radius_mm"] + board.ring_half_width_mm) * PX_PER_MM + 2
    fractions = []
    for _u, _v, mx, my in board.cells:
        disc = (xx - (mx + ox) * PX_PER_MM) ** 2 + (yy - (my + oy) * PX_PER_MM) ** 2 <= radius**2
        fractions.append(differs[disc].mean())
    return np.array(fractions)


@pytest.mark.parametrize("name", EXAMPLES)
def test_python_cell_rule_matches_rust_render(rust_boards, name) -> None:
    folder = rust_boards[name]
    spec = json.loads((folder / "target_spec.json").read_text())
    k = spec["coding"]["code_period"]
    board = gen_synth_target.Board(spec)
    png = np.array(Image.open(folder / "target_print.png").convert("L"), dtype=float) / 255

    n_coded = sum(i is not None for i in board.ids)
    assert 0 < n_coded < len(board.cells)

    assert _cell_mismatch(board, png, board).max() < EDGE_MISMATCH

    # The comparison must be able to fail: the same target at another period
    # (hence other coded cells and IDs) disagrees on whole cells.
    for wrong_k in (k + 1, 1):
        wrong = copy.deepcopy(spec)
        wrong["coding"]["code_period"] = wrong_k
        wrong_board = gen_synth_target.Board(wrong)
        assert _cell_mismatch(board, png, wrong_board).max() > 2 * EDGE_MISMATCH


@pytest.mark.parametrize("k", [1, 2, 3])
def test_ids_are_ranks_among_coded_cells(k: int) -> None:
    spec = {
        "schema": "ringgrid.target.v6", "name": "t",
        "lattice": {"kind": "hex", "rows": 15, "long_row_cols": 14, "pitch_mm": 8.0},
        "marker": {"outer_radius_mm": 4.8, "inner_radius_mm": 3.2},
        "coding": {"kind": "coded16", "ring_width_mm": 1.152, "code_period": k},
    }
    board = gen_synth_target.Board(spec)
    coded = [i for i in board.ids if i is not None]
    assert coded == list(range(len(coded)))
    assert len(coded) == {1: 203, 2: 56, 3: 23}[k]


@pytest.mark.parametrize(("k", "n_coded", "n_edges"), [(1, 203, 552), (2, 56, 139), (3, 23, 50)])
def test_coded_hex_positions_and_k_step_adjacency(k: int, n_coded: int, n_edges: int) -> None:
    """The ID tools see the coded cells only, neighbours being k lattice steps apart."""
    import board_adjacency_report
    import target_json

    spec = {
        "lattice": {"kind": "hex", "rows": 15, "long_row_cols": 14, "pitch_mm": 8.0},
        "coding": {"kind": "coded16", "code_period": k},
    }
    positions, period = target_json.coded_hex_positions(spec)
    assert period == k
    assert len(positions) == n_coded
    assert len(board_adjacency_report.build_adjacency(positions, period)) == n_edges
