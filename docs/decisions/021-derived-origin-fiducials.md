# ADR-021: Origin fiducials are derived from the lattice, not stored

**Context.** A plain target is anchored by an asymmetric triad of dots in the lattice gaps. Stored as
absolute millimetres, the dots are independent state that can disagree with the lattice: the
`rect_24x24` triad copied onto a 12 × 12 board constructs with every dot off the marker field. Every
useful triad is three of the four gaps around one cell, so the coordinates carry nothing beyond that
cell.

**Decision.**

1. Rect lattice coordinates are centred, so cell `(0, 0)` always exists and is central, as on hex.
   Generation order stays row-major from the physical top-left: millimetres and sequential IDs do not
   depend on the labels.
2. `OriginFiducials` stores only `dot_radius_mm`. `origin_dot_positions_mm(lattice)` is the one
   definition of the positions, used by constructors, recipes, rendering and the anchor:
   - rect: the gap at `(+pitch/2, +pitch/2)` from cell `(0, 0)`, plus that gap's neighbours one pitch
     in `-x` and one pitch in `+y`;
   - hex: the triangle holes at 30°, 90° and 150° around cell `(0, 0)`.

**Rejected.**

- Store an anchor cell and a radius: still asks the author for a coordinate, and the anchor that
  reproduces the printed `rect_24x24` board would need offsets specific to 24 × 24.
- Keep explicit `dots_mm` as an escape hatch: no caller needs it, and it keeps the stale state this
  decision removes.
- Keep rect 0-based and use the gap nearest the board centroid: hex and rect would differ, and
  placement would be a search instead of an addressable cell.

**Consequences.**

- The rule reproduces the printed `rect_24x24` board exactly
  (`rect_24x24_derived_dots_match_the_printed_board`); changing it orphans printed boards.
- A rect board needs at least 3 columns and 4 rows to hold the triad (`OriginDotsOutsideBoard`).
- `tools/gen_synth_target.py` mirrors the rule in Python; `tools/tests/test_gen_synth_target.py` holds
  the two together.
