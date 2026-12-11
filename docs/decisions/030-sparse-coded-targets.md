# ADR-030: Sparse coded targets

- **Status:** accepted (target model, rendering and detection)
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
5. **Detection identifies cells; the ID is a cell attribute.** On an anchored
   board a marker is identified by its cell (`grid_coord`, `board_xy_mm`);
   `id` is `Some` exactly when that cell carries one. The back half asks "does
   this cell carry an ID?" (`TargetLayout::id_of`) wherever it asked "is the
   target coded?". A fully coded target is the case where every cell does, a
   plain target the case where none does; there is no sparse path. The
   remaining target-level questions are about *evidence*: a target with codes
   anchors by decoded-ID vote (and falls back to decode-anchored RANSAC), a
   plain one by origin dots — see [Detection](#detection).

## Detection

Rules, stage by stage (`pipeline/finalize/`, `detector/completion.rs`):

- **Anchor** (`pipeline/anchor/`). The ADR-027 chance model counts the cells a
  misread can name: `C(n, v) · (p_t^v + (R − 1) · p_o^v) · n_coded^(1 − v)`.
  Decoding accepts only exact matches of the target's own codewords, so a
  misread names a near-uniform random *coded* cell; cells without an ID are
  never named. Counting all cells made agreement look `(n_cells /
  n_coded)^(v−1)` times rarer than it is. Minimum agreeing votes for `n`
  decoded labeled rings (hex, `R = 6`, `MAX_CHANCE_WINNER = 1e-3`; rect differs
  only at 400 coded cells, `n = 2`: 2):

  | coded cells | n = 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 | 20 | 30 | 50 |
  |---|---|---|---|---|---|---|---|---|---|---|---|
  | 23 (hex 203, `k = 3`) | none | 3 | 4 | 4 | 4 | 4 | 5 | 5 | 6 | 7 | 9 |
  | 49 / 56 (rect 400 `k = 3` / hex 203 `k = 2`) | none | 3 | 3 | 3 | 4 | 4 | 4 | 5 | 5 | 6 | 7 |
  | 100 (rect 400, `k = 2`) | none | 3 | 3 | 3 | 3 | 4 | 4 | 4 | 4 | 5 | 6 |
  | 203 (hex 203, `k = 1`) | none | 3 | 3 | 3 | 3 | 3 | 3 | 4 | 4 | 4 | 5 |
  | 1156 (rect 100², `k = 3`) | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 4 |

  On the 23-coded board, counting 203 cells would have let 3 votes of 10
  anchor; it now takes 5. Fully coded boards: unchanged.

  *Extra evidence considered and not added.* "An undecoded ring on a coded
  cell" or "a decode on an uncoded cell" cannot separate the voted placements:
  every vote maps its voter's coset onto the coded sublattice, so all
  placements that collect votes put the coded/uncoded partition in the same
  place over the labeled patch (the sublattice is preserved by every symmetry
  about a coded cell, decision 1). Both facts are left to identification.
- **Identify** (`finalize/grid.rs`). Every labeled ring takes its cell's ID,
  `None` on a cell without one. A decode naming another cell — including any
  decode on a cell without an ID — takes the ring out of the labeling
  (ADR-023 contradicted-decode rule, now on every cell).
- **Join + completion.** An anchored board (any coding) lets decoded dropped
  rings join and grows then sweeps with the labeler's dropped rings as the
  adoption pool; an unanchored labeling (plain only) grows in its relative
  frame. Completion targets every board cell with `id: Option<usize>`;
  `require_perfect_decode` applies to cells with an ID, a refit that decodes
  on a cell without one is rejected (`DecodeOnUncodedCell`), and local support
  is required by cells with an ID and by every refit of the board sweep.
  For an anchored plain target this is new (it used to grow without the pool
  and without the sweep). Measured on the GT-checked plain views
  (`plain_partial_views`, `plain_anchor_blur`): 6 of 18 change, +53 cells
  (largest centre error 0.78 px), one view also drops 20 (net +11); every
  reported position stays within a quarter spacing of the truth. The
  target-matrix benchmark's plain cases are identical.
- **Correspondence sync** (`finalize/common.rs`). In the absolute frame a
  marker with an ID takes that ID's cell; an ID that contradicts the marker's
  label is cleared with the label. A marker without an ID keeps its label
  only on a board cell without an ID (off the board, or on a coded cell, it
  is cleared). In the relative frame (unanchored plain) labels are kept.
  Fail closed: no output carries an ID and a cell that disagree.
- **Marker fixup** (inner-as-outer recovery + axis-ratio filter) runs on every
  path; a recovered refit whose decode contradicts its cell is rejected.
- **Geometric verify.** Cell-keyed; unchanged. The code-confirmed-neighbourhood
  test (#132) still needs 8 decodes within 3 steps: reachable at `k = 2`
  (at most 10 hex / 16 rect coded cells in the neighbourhood), almost never at
  `k ≥ 3`, where uncoded rings are judged by the homography tests alone, as on
  a plain target. The radius is not scaled by `k`; it rests on distortion
  being near-projective over a few cells.
- **Fallback** (`finalize/fallback.rs`). Triggered, as before, when a target
  with codes is not anchored on the grid. ID correction runs only where it
  has evidence: a hex target whose coded cells' neighbours carry IDs
  (`id_correction::applies_to`) — never on a sparse target, where no two
  coded cells are neighbours. The decode-anchored RANSAC filter needs 6
  consistent decodes; below that nothing is labeled.
- **Views the codes cannot anchor** come back without IDs, labels, board
  positions or homography (`board_frame: None`) — not in a relative frame. A
  sparse target's plain rings alone cannot be placed, and a target with codes
  promises absolute output.
- **Undecoded-ring evidence (outer fit).** Unchanged: hypotheses are still
  ranked by decode confidence. Measured over 12 synthetic scenes (hex/rect,
  `k = 2, 3`, tilt 30–35°, blur 0.6–2 px; 2283 proposals on uncoded cells,
  447 on coded ones): the winning hypothesis was the right one 100 % of the
  time with the current score and with `max(decode, plain-ring evidence)`;
  they picked different hypotheses in 14 cases, both correct. The plain-ring
  score does not separate the two kinds (uncoded q05–q95 0.161–0.243, decoded
  coded 0.155–0.211), so it buys nothing here. Raw decodes on uncoded cells
  (`plain_cell_decodes_are_rare_and_never_reported`): 1 of 2095 fits — a small
  ellipse on the rect `k = 2` board at 2 px blur read a base codeword — and it
  is removed by identification (0 reported).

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
- A view needs enough codes to anchor: with 23 coded cells of 203, a crop
  must hold 3–5 agreeing decodes (table above) where a fully coded board
  needs 3. Views with fewer are reported without labels.
- On the hardest views measured (rect 20 × 20, tilt 30°, 2 px blur) a sparse
  board reports fewer cells than a fully coded one: 178 (`k = 1`), 135
  (`k = 2`), 120 (`k = 3`) of 400, all correct — fewer decodes reach the
  labeling and anchor. At tilt 35° and 1.2 px blur the three are within 1 %
  (343 / 343 / 340).
- The photometric stage does not yet model a sparse target's plain cells; it
  skips them (`NoBoardPosition`) and keeps their projective centres (see
  Follow-ups).

**Neutral:**
- `TargetValidationError::CodebookCapacityExceeded` reports `n_coded_cells`.

## Follow-ups

- Photometric refinement on sparse targets (`detector/photometric_refine.rs`,
  `ring/photometric_center*.rs`): `PrintedBoard::new` locates a marker by its
  ID and requires a codeword, so uncoded cells are skipped; the nominal radii
  and free-radius count are chosen per target (`is_coded()`), and
  `residuals.rs` orders fixed radii the same way. It needs a per-cell model:
  board position from `grid_coord`, codeword `None`, the filled-footprint
  radii (`ring::filled_footprint`, applied to estimated print radii too).

## Affected Modules

- `crates/ringgrid/src/target/` (`ring.rs`, `layout.rs`, `schema.rs`, `error.rs`)
- `crates/ringgrid/src/target_generation.rs`, `target_generation/screen.rs`
- `crates/ringgrid/src/cli/recipe.rs`, `crates/ringgrid/examples/targets/`
- `crates/ringgrid/src/pipeline/{anchor,finalize}/`, `pipeline/geometric_verify.rs`,
  `detector/{completion,inner_as_outer_recovery}.rs`, `detector/id_correction/`
- `crates/ringgrid/tests/sparse_target_e2e.rs`
