# ADR-030: Sparse coded targets

- **Status:** accepted (target model, rendering, detection and photometric
  refinement)
- **Date:** 2026-12-11
- **Author role:** pipeline-architect
- **Supersedes:** none
- **Evidence:** `docs/studies/sparse-coding-ablation.md` (PR #138);
  choosing `k` (capacity, anchoring against the visible part of the board,
  runtime): `docs/studies/sparse-coded-targets.md`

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
- **Join + completion.** A board anchored by decoded IDs (dense or sparse)
  lets decoded dropped rings join and grows then sweeps with the labeler's
  dropped rings as the adoption pool. Completion targets every board cell
  with `id: Option<usize>`; `require_perfect_decode` applies to cells with an
  ID, a refit that decodes on a cell without one is rejected
  (`DecodeOnUncodedCell`), and local support is required by cells with an ID
  and by every refit of the board sweep. A plain target keeps its own
  completion unchanged: anchored by origin dots it only grows (no pool, no
  sweep); unanchored it grows in its relative frame. Giving plain targets the
  pool and sweep changed 6 of 18 GT-checked plain views (+53 cells, −20 in
  one, re-adopted centres moved up to 0.6 px) without evidence that it is
  more precise; that study is ALGO-030 (`docs/backlog.md`).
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

## Photometric refinement

With `CircleRefinementMethod::Photometric` every labelled marker of a sparse
target is refined, each with its own cell's print
(`detector/photometric_refine.rs`):

- **Placement by cell.** In the absolute frame a marker's cell is its label
  (`grid_coord`; its ID's cell only when it has no label); the relative frame
  of an unanchored plain target is unchanged. The fit's codeword is `Some`
  exactly when the cell carries an ID, and the marker must carry that ID: an
  ID-less marker on a coded cell, or an ID on another cell, is not fitted
  (`no_board_position`; it cannot occur after the correspondence sync, so it
  fails closed).
- **Model per cell.** A cell with an ID is the coded marker; every other cell
  the filled footprint of the coded marker's radii (`ring::filled_footprint`,
  also of radii estimated per image). The neighbours' ink discs are the outer
  edge `R + h`, which both kinds share by construction.
- **Print radii per edge, from the markers that print it.** The coded
  markers' consensus (3 free radii) when there is one, as on a fully coded
  board; the plain cells take its footprint. Without one (too few coded
  markers in view: fewer than six converged free-radii fits), the hole edge,
  which every cell prints, is estimated from the cells without a code (1
  free radius, as on a plain target) and the code band stays nominal.
  Measured (`photometric_print_radii_study`, every ink edge printed 0.1 mm
  into or out of the paper): on full views and crops with ≥ 6 codes,
  deriving the plain cells from the coded consensus and estimating them on
  their own give the same centres (within 0.0003 px RMS); on crops with 3–5
  codes the coded consensus is unavailable, and the plain-cell hole edge
  took the plain cells' centre RMS from 0.018–0.049 px (nominal radii) to
  0.012–0.026 px and the coded cells' from 0.012–0.18 px to 0.014–0.045 px.
  With the nominal radii instead, the same misprint raised the photometric
  RMS on full views (`photometric_sparse_matrix`, `MATRIX_PRINT_GAIN_MM=±0.1`)
  from 0.006–0.025 px to 0.027–0.050 px (coded cells) and 0.011–0.028 px
  (plain cells). Fully coded and plain boards take the same path as before (only
  one kind is present).
- **Blur-gradient coefficient and covariance** need nothing per kind: `κ`
  is one envelope over coded and plain targets, and the covariance floor
  (`center_floor_rel`) one value for both. The filled footprint is a plain
  marker with a wider stroke and was not part of the `κ` calibration. On a
  plain hex board of the footprint geometry (`center_error_model`,
  `CEM_KINDS=plain_hex,plain_hex_footprint CEM_PSFS=gauss,gauss_scatter`,
  outer radius 8.5/12/17 px, σ 0.8–3) its measured `κ` is −1.3 … −1.93,
  against −0.8 … −1.2 for the thin plain annulus of the same board, and
  exceeds the envelope's `κ` by up to 12 % in 9 of 17 cells (−1.93 vs −1.71
  at 17 px, σ 2). The total error covariance still covers the error
  (χ²/dof of `center_error_cov()` ≤ 0.89, 97.7–100 % of markers within two
  total σ; the thin annulus 0.65 and 99.5–100 %), because the statistical
  covariance and the floor absorb the excess. A filled footprint is a wider
  stroke, and the envelope should be revisited if it is to bound the
  systematic part on its own (Follow-ups). Stated against Monte-Carlo centre
  scatter (`photometric_sparse_matrix`, 10 seeds, floor 0, outer radius
  17/25 px, blur 1/2.5, tilt 0/30°) the sparse board's plain cells report
  0.98–1.30× the scatter (0.88–0.98× the error against the truth, which also
  holds bias), as the plain footprint board does (0.97–1.28×, 0.83–0.98×);
  its coded cells 0.96–1.10× (0.80–1.03×).

Accuracy against ground truth (`photometric_sparse_matrix`, hex `k = 3`,
720×540, contrast 80, tilt 0/30°, 6 seeds; photometric RMS, projective RMS
of seed 0 in parentheses):

| outer radius, blur | sparse coded cells | sparse plain cells | fully coded board | plain footprint board |
|---|---|---|---|---|
| 17 px, 1.0 | 0.0081–0.0087 (0.075–0.110) | 0.0098–0.0100 (0.090–0.141) | 0.0087–0.0094 (0.080–0.121) | 0.0098–0.0099 (0.082–0.119) |
| 17 px, 2.5 | 0.0209–0.0217 (0.314–0.358) | 0.0181–0.0196 (0.322–0.335) | 0.0209–0.0216 (0.332–0.414) | 0.0178–0.0192 (0.290–0.352) |
| 25 px, 1.0 | 0.0065–0.0074 (0.069–0.158) | 0.0079–0.0082 (0.083–0.205) | 0.0066–0.0074 (0.078–0.200) | 0.0078–0.0079 (0.088–0.173) |
| 25 px, 2.5 (tilt 0) | 0.0157 (0.262) | 0.0153 (0.318) | 0.0161 (0.335) | 0.0166 (0.321) |

Sparse plain cells match the plain footprint board and sparse coded cells
the fully coded one. At 25 px, blur 2.5, tilt 30° the sparse board was not
anchored (too few codes read; the fully coded board was). Under projective
centres the sparse board's plain cells are 3–6 % worse than the footprint
board's (`projective_centres_by_origin_study` in `sparse_target_e2e`, 16
views, tilt 0/30°, blur 1/2): already on
fit-decode rings (0.227 vs 0.215 px at tilt 0), and under tilt more of them
come from completion (215 vs 46 of ~1400), whose rings are worse (0.250 px).
The photometric centres do not show the gap.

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
- A sparse view with fewer than six coded markers estimates only the hole
  edge of the print; a misprinted code band then biases the coded cells'
  photometric centres (up to 0.045 px measured at 0.1 mm per edge), as it
  does on a fully coded board seen through so few markers.
- The filled footprint is not separately calibrated for the blur-gradient
  coefficient `κ`, and its measured `κ` exceeds the envelope by up to 12 %
  (see Photometric refinement); the total error covariance still covers it.

**Neutral:**
- `TargetValidationError::CodebookCapacityExceeded` reports `n_coded_cells`.

## Follow-ups

- The blur-gradient coefficient of the filled footprint (`κ` up to 12 %
  beyond `BLUR_GRADIENT_COEFFICIENT`, ALGO-033): widen the envelope or make
  it per marker kind. Either changes `center_systematic_px` (and the golden
  snapshots) of existing targets, so it was left out of the per-cell model.

- The projective-centre gap of plain cells on a sparse board (see Photometric
  refinement): why fit-decode rings of plain cells are 3–6 % worse than on a
  plain board, and why more of them come from completion under tilt.

## Affected Modules

- `crates/ringgrid/src/target/` (`ring.rs`, `layout.rs`, `schema.rs`, `error.rs`)
- `crates/ringgrid/src/target_generation.rs`, `target_generation/screen.rs`
- `crates/ringgrid/src/cli/recipe.rs`, `crates/ringgrid/examples/targets/`
- `crates/ringgrid/src/pipeline/{anchor,finalize}/`, `pipeline/geometric_verify.rs`,
  `detector/{completion,inner_as_outer_recovery}.rs`, `detector/id_correction/`
- `crates/ringgrid/src/detector/photometric_refine.rs` (photometric
  refinement per cell)
- `crates/ringgrid/tests/sparse_target_e2e.rs`,
  `tests/photometric_target_matrix.rs` (sparse family),
  `tests/center_error_model.rs` (`plain_hex_footprint`)
