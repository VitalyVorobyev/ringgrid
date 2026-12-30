# ADR-030: Sparse coded targets

**Context.** A fully coded target holds at most as many markers as its codebook profile has words (893 `base`,
2180 `extended`). A larger board would have to be plain, which needs origin dots or a complete view to anchor.
Coding only some cells removes the limit. Plain rings locate little better than coded ones (2 to 6 % lower RMS
with projective centres, no consistent difference with photometric ones), so the design is chosen for a simple
model. Evidence: [centre precision](../studies/center-precision.md); choosing `k`:
[anchoring](../studies/anchoring.md).

**Decision.**

1. **Placement.** `CodedRingSpec::code_period` `k` (default 1): a cell is coded when both lattice coordinates
   differ from the first generated cell's by multiples of `k`. Every lattice symmetry about a coded cell
   preserves this set, so anchoring needs no special case.
2. **Other cells fill the coded footprint**: one annulus from `r − h` to `R + h` (`h` half the stroke width),
   the coded marker with its gap inked in. All cells share their outer and hole edges, so extent, spacing and
   scale stay per target. `ring::filled_footprint` is the one definition.
3. **IDs belong to coded cells.** Other cells have `id: None`. Sequential IDs and `id_assignment` index the
   coded cells in generation order; capacity is checked against `n_coded_cells()`.
4. **Coded targets take no origin dots**, sparse ones included (ALGO-031).
5. **Detection identifies cells; the ID is an attribute of the cell.** The back half asks "does this cell carry
   an ID?" (`TargetLayout::id_of`), never "is the target coded?". There is no sparse path. Target-level
   questions are only about evidence: codes or dots.

**Detection.**

- **Anchor.** The chance model of [ADR-027](027-phase-aligned-exact-decode.md) counts coded cells, the only ones
  a misread can name. In practice 3 agreeing votes are the minimum; with 23 coded cells it takes 4 of 4
  decodes, 5 of 10 and 9 of 50. Counting all 203 cells would let 3 of 10 through.
- **Identify.** Any decode on a cell without an ID takes the ring out of the labelling.
- **Completion** visits every cell. A refit that decodes on a cell without an ID is rejected.
- **Consistency.** An ID that contradicts the marker's label is cleared with the label; so is the label of an
  ID-less marker on a coded cell or off the board.
- **Unconfirmed-ring test** ([ADR-028](028-plain-recall-tail.md)) needs 8 decodes within 3 steps: reachable at
  `k = 2`, almost never at `k ≥ 3`, where the homography tests judge alone. Do not scale the radius by `k`: the
  test relies on distortion being nearly projective over a few cells.
- **ID correction never runs** on a sparse target: no two coded cells are neighbours.
- **A view the codes cannot anchor has no labels**, not even relative ones: a target with codes promises absolute
  output.

**Photometric refinement.**

- Each labelled marker is fitted with its own cell's print. An ID-less marker on a coded cell, or an ID on another
  cell, is not fitted.
- Print radii come from the coded markers' consensus when at least six converge; plain cells take its footprint.
  Otherwise only the hole edge is estimated, from the plain cells, and the code band stays nominal.
- `κ` and the covariance floor of [ADR-029](029-photometric-confidence-error-model.md) are the same for both kinds.

**Rejected.**

- Thin plain annulus: two outer edges on one board break the per-target extent and scale, and its gain mostly
  disappears under photometric refinement.
- A new `MarkerCoding` variant: duplicates every coded match arm.
- An `Every | Sublattice { period }` enum: two spellings of `k = 1`.
- Random, blue-noise or border-only placement: not preserved by lattice symmetries; nothing needs it.
- "Undecoded ring on a coded cell" or "decode on an uncoded cell" as anchor evidence: every voted placement puts
  the coded cells in the same places over the patch, so it separates nothing.
- Counting plain-ring evidence when ranking outer-fit hypotheses: same correct choices in 12 scenes.
- Plain-target completion with the adoption pool and board sweep: changes 6 of 18 views (+53 cells, −20 in one),
  moves centres up to 0.6 px, not shown to be better (ALGO-030).

**Consequences.**

- A view must hold enough codes. On the hardest scene (rect 20 × 20, tilt 30°, 2 px blur) at `k` = 1, 2, 3 it
  reports 178 / 135 / 120 of 400 cells, all correct.
- With fewer than six coded markers in view, a misprinted code band biases coded centres: up to 0.045 px at 0.1 mm
  per edge.
- The measured `κ` of the filled footprint exceeds the envelope by up to 12 % in 9 of 17 cells; the total covariance
  still covers the error (ALGO-033).
- All evidence is synthetic; no printed `k = 2` or `k = 3` board has been captured (ALGO-034).
