# ADR-025: Plain origin anchoring by anchor cell

**Context.** A plain board is anchored by the dot triad around cell `(0, 0)`
([ADR-021](021-derived-origin-fiducials.md)). Enumerating every placement of the labelled patch grows
with the board, not the view: a 14 × 11 window of a 58 × 58 board admits ~17,000 placements. A camera
that sees a small part of a large plate must still anchor when the triad is in view. Evidence:
[anchoring](../studies/anchoring.md).

**Decision.**

1. **Enumerate by anchor cell.** A placement is a lattice symmetry plus the relative cell that carries
   the triad. Candidate cells are the labelled patch's bounding box, expanded just far enough that any
   farther cell puts every dot outside it. There is no cap.
2. **Fit one homography for scoring.** Placements differ by a lattice isometry, under which the
   normalized DLT is equivariant, so only the winner needs its own fit. A placement is
   orientation-preserving when its determinant has the sign of that homography's Jacobian; do not test
   for `+1`, since the relative frame itself may be mirrored.
3. **Accept on dot evidence.** Each dot site reads present, absent or undecided. The best placement must
   be wrong with posterior probability ≤ 1e-3, against every admissible placement including those whose
   dots are out of view. At least two of its dots are present, and every dot is measured or confirms the
   others from beside a glare.
4. **Anchor again after completion.** The labeller returns one connected component, which can stop short
   of the dots, so an unresolved view is retried once the patch has grown.

**Rejected.**

- Enumerate every placement: a DLT per placement, growing with the board. With a cap of 512, a 14 × 11
  window of a 58 × 58 board never anchors.
- Prune translations by projecting the triad into the image: still enumerates O(board) translations.
- Detect dark blobs, then match the triad: a second detector with its own thresholds; real plates have
  many dust specks in the gaps, and blur breaks blob segmentation.
- Search anchors far beyond the patch: under lens distortion an extrapolated homography is off by a gap,
  and the search picks the placement one cell off. Reach comes from step 4 instead.

**Consequences.**

- A view stays in the relative frame when the triad is out of view, when only one or two dots are in
  view, or when a speck forms a second equally dark triad. Dot sites at the patch's edge are ALGO-028.
- On 56 real views of a 58 × 58 plate, 55 anchor with no label offset; the other has 2 detected rings.
  `tests/plain_partial_views.rs` covers the synthetic windows and the specks.
