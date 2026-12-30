# ADR-025: Plain Origin Anchoring by Anchor Cell

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Evidence:** [anchoring](../studies/anchoring.md#plain-targets-origin-dots)

## Context

A plain board is anchored to its absolute frame by the origin-dot triad around
cell `(0, 0)` (ADR-021). Enumerating every placement of the labelled patch on
the board — each lattice symmetry × each translation that keeps the patch on
the board — grows with the board, not with the view: a 14 × 11-ring window of
a 58 × 58 board admits ~17,000 placements. A precision plate seen through a
camera that shows a small part of it must still anchor when the triad is in
view.

## Decision

1. **Enumerate placements by anchor cell.** The triad surrounds board cell
   `(0, 0)`, so a placement is a symmetry `g` and the relative-frame cell `a`
   that carries the triad (`t = −g·a`). `a` runs over the labelled patch's
   coordinate bounds expanded by one step (`ANCHOR_SEARCH_MARGIN`); placements
   must keep the patch on the board (bounding box first, the full cell test
   only for placements that can still decide). The count follows the patch;
   there is no cap.
2. **One homography for scoring.** A DLT from relative-frame lattice mm
   (`LatticeGeometry::basis_mm · coord`) to pixels, fitted once. A placement
   re-expresses board mm by a lattice isometry, under which the normalized DLT
   is equivariant, so a per-placement fit is needed only for the winner. A
   placement is orientation-preserving iff `det g` has the sign of that
   homography's Jacobian (this still admits the reflected placements when
   canonicalization left the relative frame mirrored).
3. **Acceptance by dot evidence.** Each dot site is read present, absent or
   undecided from a normalized darkness statistic, and the best placement must
   be wrong with posterior probability ≤ 1e-3, with at least two dots present
   and every dot measured, or confirming the others from beside a glare
   ([anchoring](../studies/anchoring.md#the-decision-rule)).
4. **Re-anchor after relative completion.** The labeller returns one connected
   component, which can stop short of the dots. An unresolved plain view is
   anchored once more after completion has grown the patch. Anchored plain
   completion grows from the patch's edge in rounds.

### Alternatives rejected

- **Enumerate every placement, with or without a cap** — correct without a
  cap, but the cost grows with the board (a DLT per placement) for a view whose
  evidence sits in one place; with a cap of 512 a 14 × 11 window of a 58 × 58
  board never anchors.
- **Prune translations by projecting the triad into the image** — still
  enumerates O(board) translations to find the few in view; the anchor-cell
  parameterisation reaches exactly those directly.
- **Detect dark blobs first, then match the triad pattern** — a second
  detector with its own thresholds; real plates show many dust specks in gaps,
  and blur makes blob segmentation fragile. Verifying the predicted gaps
  measures the same darkness with the lattice as the prior.
- **Search the anchor far beyond the patch (extrapolate)** — under lens
  distortion an extrapolated homography can be off by a gap and the search
  would pick the placement shifted to match, a wrong anchor by one cell. The
  margin keeps every dot within two steps of labelled rings; reach comes from
  the re-anchor on the completed patch instead.

## Consequences

- A small window of any board anchors like a small board.
- Placements at and next to the patch compete; dots extrapolated far from
  labelled rings neither win nor block.
- Views without the triad, with one or two dots in view, or with a speck that
  forms a second equally dark triad stay relative.
- Anchor cost follows the view: on a 58 × 58 plate `anchor_ms` is 0.54 ms for
  the full view (3,364 rings), 0.20 ms for a 14 × 11 synthetic window and
  0.27 ms for a real view (release, median of 5).

## Evidence

- `tests/plain_partial_views.rs`: a 58 × 58 plain rect (2 mm pitch) through
  14 × 11, 20 × 16 and 30 × 30 windows at several offsets, rolls (incl. 90°,
  180°, 270°), tilt to 30°, Gaussian blur and a focus gradient; a 1,640-cell
  plain hex board: every board position equals the ground truth. Negatives:
  triad out of view, cut by the image border to two or one dot, specks in far
  gaps (correct anchor), a speck closing the triad's square (unresolved).
- Real plate: 56 views of a 58 × 58 plain plate (2 mm pitch, ~137 px pitch,
  ~14 × 11 rings in view, two cameras, a focus gradient) anchor 55 / 56 with
  projective and with photometric centres (the 56th has 2 detected rings).
  Labelled rings per anchored view: min 5, median 147. In every anchored view
  the three darkest lattice gaps under the reported labels are the triad, so
  no view carries a label offset. Board → image homography residual RMS median
  0.31 px (max 0.84) projective, 0.25 px (0.58) photometric, no camera model.

## Affected Modules

`pipeline/anchor/{mod,dots}.rs`, `pipeline/finalize/grid.rs`,
`detector/completion.rs`.
