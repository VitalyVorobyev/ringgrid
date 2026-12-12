# ADR-021: Origin Fiducials Are Derived From the Lattice, Not Stored

- **Status:** accepted
- **Author role:** pipeline-architect

## Context

A plain target is anchored to its board frame by an asymmetric triad of origin
dots in the lattice gaps. If the dot positions were stored as absolute board
millimetres they would be independent state that can disagree with the lattice
they belong to: change the rows, columns or pitch and the stored triad no
longer sits in the gaps, yet nothing rejects it (the `rect_24x24` triad
`[161,161] [147,161] [161,175]` mm copied onto a 12 × 12 / 14 mm board, whose
cells span 0–154 mm, constructs with every dot off the marker field). Placing
dots by hand also means computing gap centres and satisfying clearance and
rotational-asymmetry validation. Every useful triad is "three of the four
lattice gaps around one cell", so the coordinates carry no information beyond
that cell.

## Decision

1. **Rect lattice coordinates are centred.** Each rect axis runs
   `-(n-1)/2 ..= n-1-(n-1)/2`, so cell `(0, 0)` always exists and is central,
   as on hex. Generation order is row-major from the physical top-left, so
   board millimetres, the `[0,0]` mm anchor and sequential coded-ID
   assignment do not depend on the labels.
2. **Dot positions are derived; only the size is stored.** `OriginFiducials`
   is `{ dot_radius_mm }`. Positions come from
   `origin_dot_positions_mm(lattice)`, an asymmetric L of three lattice gaps
   anchored at cell `(0, 0)`:
   - **rect:** the gap at `(+pitch/2, +pitch/2)` from cell `(0, 0)`, plus that
     gap's neighbours one pitch in `-x` and one pitch in `+y`;
   - **hex:** the three adjacent triangle holes around cell `(0, 0)` at 30°,
     90°, 150°.

   `TargetLayout` caches the derived positions with its cell cache, so the
   detector's per-candidate projection cost does not depend on the rule.
3. **Schema v6.** `fiducials` carries `dot_radius_mm` only.

## Consequences

- **The printed `rect_24x24` board is reproduced exactly**
  (`rect_24x24_derived_dots_match_the_printed_board` pins the literal
  coordinates). On hex the rule places the dots around the cell nearest the
  board centroid on every geometry tested, deterministically.
- **Invalid input is unrepresentable.** Missing dots, non-finite coordinates
  and rotationally symmetric patterns cannot be expressed. What is validated
  is what the caller chooses: a dot radius that would overlap a marker, and a
  board too small to hold the triad inside its marker field
  (`OriginDotsOutsideBoard`; rect needs ≥ 3 columns, ≥ 4 rows).
- **One rule, one place.** `origin_dot_positions_mm` is the single source of
  truth for the constructors, `with_auto_fiducials`, the `rect_24x24` preset,
  the recipe's `fiducials = "auto"`, rendering and the origin resolver. The
  Python mirror in `tools/gen_synth_rect.py` is held to it by
  `tools/tests/test_gen_synth_rect.py` over six geometries.

### Alternatives rejected

- **Store an anchor cell and a radius** (`{ anchor: [11, 12], dot_radius_mm }`)
  — still asks the author for a coordinate, and the anchor that reproduces the
  printed board is not symmetric: mapping it to `(0, 0)` needs per-axis
  offsets that are an artifact of 24 × 24, not a rule.
- **Keep `dots_mm` as an escape hatch for arbitrary patterns** — no caller
  needs one (both existing triads fit the derived rule), and it keeps exactly
  the stale state this decision removes.
- **Keep rect 0-based and anchor on the board-centroid gap** — leaves the
  hex/rect asymmetry in `grid_coord` and describes placement by a centroid
  search instead of an addressable cell.

## Affected Modules

`target/{lattice,fiducials,layout,schema}.rs`, `target_generation.rs`,
`cli/recipe.rs`, `pipeline/anchor/`.
