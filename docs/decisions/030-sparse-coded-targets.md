# ADR-030: Sparse coded targets

- **Status:** accepted (target model and rendering; detection follows)
- **Date:** 2026-12-11
- **Author role:** pipeline-architect
- **Supersedes:** none
- **Evidence:** `docs/studies/sparse-coding-ablation.md` (PR #138)

## Context

Before this change a coded target coded every cell, so a board could hold at
most as many markers as its codebook profile has words: 893 (`base`) or 2180
(`extended`), at most a 29 × 29 or 46 × 46 square board. Larger boards could
only be plain, which needs origin dots or a complete-board view to anchor.
Every coded cell also prints a code band, and the code band is what limits
decoding at low resolution.

Sparse coding keeps codes on some cells and makes the rest plain rings. The
ablation measured whether a plain ring locates its centre better than a coded
one, varying only the marker kind. A thin annulus at the coded rings'
centerlines (P2) beats the coded marker by 16 % RMS under `projective-center`.
The coded marker with the gap filled in (P1) beats it by 5 %. Under
`photometric` the three arms are within about 5 % with no consistent sign. The
plain-cell geometry therefore buys little precision, so the choice is made on
model simplicity.

## Decision

1. **Placement is a property of the coded spec.** `CodedRingSpec` gains
   `code_period: NonZeroU32` (default 1, omitted from JSON when 1, so every
   existing v6 file round-trips byte for byte). A cell is coded when both its
   lattice coordinates differ from the first generated cell's by multiples of
   `k`: `(col, row)` on rect, axial `(q, r)` on hex. In axial coordinates this
   is `kZ²`, a hex lattice of index `k²`. Each lattice symmetry is an integer
   linear map on coordinates, so about a coded cell it maps coded cells to
   coded cells (test
   `code_period_sublattice_is_preserved_by_every_lattice_symmetry`).
2. **Plain cells fill the coded footprint.** A plain cell on a coded target is
   an annulus from `r − h` to `R + h`: the coded marker with the gap between
   its rings inked in. The board keeps one hole edge and one outer edge, so the
   drawn extent, spacing validation and marker scale stay per-target.
   `ring::filled_footprint` is the one definition. The renderer uses it, and
   detection should apply it to estimated radii too.
3. **IDs belong to coded cells.** Plain cells have `id: None`. Sequential IDs
   and `id_assignment[i]` index the coded cells in generation order, so for
   `k = 1` they keep their meaning. The capacity and `id_assignment` length
   checks compare against `TargetLayout::n_coded_cells()`.
4. Coded targets, sparse ones included, still take no origin dots.

### Alternatives rejected

- **Thin plain annulus (P2)** gives two marker geometries on one board: a
  different outer edge per cell kind breaks the per-target drawn extent and
  marker scale. Its precision gain mostly disappears under `photometric`.
- **A new `MarkerCoding` variant**: sparse coding is still 16-sector coding
  with the same profile, ring width and IDs. A third variant would duplicate
  every coded match arm.
- **An enum `Every | Sublattice { period }`** has two spellings of `k = 1`, or
  needs a `period ≥ 2` invariant. One `NonZeroU32` has one representation per
  state.
- **Non-periodic placements** (random, blue-noise, border-only) are not
  preserved by the lattice symmetries, so anchoring would need per-placement
  logic. Nothing needs them.

## Consequences

**Positive:**
- Capacity scales with `k²`. A rect board of `a·k × b·k` cells codes `a·b`,
  so `base` reaches 3 572 cells at `k = 2` and `extended` reaches 19 620 at
  `k = 3`.
- Existing targets, JSON and renderings are unchanged.

**Negative:**
- Until detection handles it, a sparse target detects only its coded cells.
  The plain cells are fitted but get no label.

**Neutral:**
- `TargetValidationError::CodebookCapacityExceeded` reports `n_coded_cells`.

## Affected Modules

- `crates/ringgrid/src/target/` (`ring.rs`, `layout.rs`, `schema.rs`, `error.rs`)
- `crates/ringgrid/src/target_generation.rs`, `target_generation/screen.rs`
- `crates/ringgrid/src/cli/recipe.rs`, `crates/ringgrid/examples/targets/`
