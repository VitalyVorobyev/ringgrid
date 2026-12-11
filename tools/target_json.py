"""Read ringgrid target specs (`ringgrid.target.v6`) for the Python tools.

`load_target_spec` accepts any v6 target (the coverage scorer handles every
lattice and coding). `optimize_id_assignment.py` and `board_adjacency_report.py`
only handle the hex lattice with 16-sector coded rings; `load_hex_coded_spec`
rejects anything else with a clear message instead of a `KeyError` deep in the
lattice code. Sparse boards (`coding.code_period` k > 1, ADR-030) are handled
through `coded_hex_positions`: only the coded cells take codewords, and two of
them are neighbours when one k-step apart along a lattice axis.
"""

from __future__ import annotations

import json
from pathlib import Path

from gen_synth_target import codes_cell, generate_hex_lattice

TARGET_SCHEMA = "ringgrid.target.v6"

# The six hex neighbours of an axial cell (q, r).
HEX_DIRECTIONS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]


def load_target_spec(path: str | Path) -> dict:
    """Load a v6 target JSON (any lattice, any coding)."""
    with open(path) as f:
        spec = json.load(f)
    schema = spec.get("schema")
    if schema != TARGET_SCHEMA:
        raise SystemExit(
            f"{path}: unsupported target schema {schema!r}; expected {TARGET_SCHEMA!r} "
            "(convert an older file by loading it with ringgrid 0.15 and re-saving)"
        )
    return spec


def load_hex_coded_spec(path: str | Path) -> dict:
    """Load a v6 target JSON and require a hex lattice with coded16 markers."""
    spec = load_target_spec(path)
    lattice = spec["lattice"]
    coding = spec["coding"]
    if lattice.get("kind") != "hex" or coding.get("kind") != "coded16":
        raise SystemExit(
            f"{path}: this tool needs a hex lattice with coded16 markers, "
            f"got lattice={lattice.get('kind')!r} coding={coding.get('kind')!r}"
        )
    return spec


def coded_hex_positions(spec: dict) -> tuple[list[tuple[int, int]], int]:
    """Axial (q, r) of the coded cells in generation order, and the code period.

    The i-th entry takes ``id_assignment[i]`` (or ID i): the one definition of
    which cells carry codewords, shared with the renderer
    (``gen_synth_target.codes_cell``). With the default period 1 every cell.
    """
    lattice = spec["lattice"]
    period = int(spec["coding"].get("code_period", 1))
    cells = generate_hex_lattice(
        lattice["rows"], lattice["long_row_cols"], lattice["pitch_mm"]
    )
    first = cells[0][:2]
    return [
        (q, r) for q, r, _x, _y in cells if codes_cell(first, (q, r), period)
    ], period
