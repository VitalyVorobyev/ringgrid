# ADR-026: Recall of Large, Oblique and Blurred Rings

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-023](023-grid-first-finalize.md) (grid labelling),
  [ADR-024](024-fail-closed-finalize.md) (output contract),
  [ADR-028](028-plain-recall-tail.md) (verification on refined centres, joined
  adaptive candidates), [ADR-029](029-photometric-confidence-error-model.md)
  (confidence of photometric centres)
- **Evidence:** [real data](../studies/real-data.md)

## Context

A precision plate — 58 × 58 plain rings at 2 mm pitch, outer / inner radius
0.8 / 0.4 mm, an origin-dot triad — imaged by two 2048 × 1536 cameras from
frontal to strongly oblique (56 views, rings 105–123 px across the major axis,
axis ratio 0.57–0.81, a focus gradient of σ ≈ 0.8–6 px) shows ~240 sharp rings
per oblique view. A per-stage probe (`tools/score_coverage.py`,
`tools/run_ipgs_eval.py`: the expected set comes from a reference fit
independent of the detector under test) followed every expected ring through
the pipeline. The mechanisms that lose rings:

1. **Outer fit on sharp, eccentric rings.** A search within ±1 px of the
   hypothesis's second-harmonic radius model, which is off by up to 3.3 px at
   an axis ratio of 0.56 (1.3 px at 0.70), loses a sharp edge on most rays; a
   blurred edge, wider than the error, survives. On oblique views the in-focus
   band is then the band that never fits (54–83 rings per view), and the hole
   splits the labelled lattice into two components.
2. **Sheared grid labels.** `projective_grid` labels centres from positions
   alone; on a strongly foreshortened rect view the image diagonal is as short
   as the foreshortened axis and it walks a valid but sheared basis of the
   point lattice. A homography fits those labels as tightly (RMS 0.01 px), the
   triad can never match them, and the view stays relative.
3. **Adaptive candidate scoring** that counts decoded IDs (always 0 on a plain
   target) or scores before the output contract lets an unanchored candidate,
   or one whose labelled rings all fall below `min_confidence`, win.
4. **Code-band scale probe on plain rings.** The probe reads the code band's
   angular variance; plain rings have none, and its tiers (68–371 px for
   110 px rings) find nothing at the cost of a full multi-scale pass.
5. **Blurred inner edges.** Blur merges each ring stroke's two edges and pulls
   the inner edge's derivative peak towards the centre. On real defocused
   rings the measured inner/outer ratio falls with the outer edge's relative
   width `w/R` (correlation −0.63; median 0.474 at `w/R` < 0.08, 0.427 at
   0.2–0.25) down to the nominal search window's inner bound 0.408, where every
   `PeakAtSearchWindowEdge` failure sits.

## Decision

1. **Lattice-basis check** (`pipeline/lattice_basis.rs`, called by
   `assign_plain_grid`, every target). Each outer ellipse is the image of a
   circle and measures the local affine map independently of the labels. The
   unit-determinant shapes the frame homography predicts are compared with the
   fitted ones (median Frobenius distance). Labels that predict them stand;
   otherwise the orientation-preserving unimodular relabelling (entries ≤ 2)
   that does, at least 2× better, re-indexes them; if none does, the labelling
   is refused (fail closed). Correct labellings measure a median of 0.03 (p99
   0.18, max 0.56) over the precision sweep and up to 0.26 on the plate;
   sheared ones 1.2–1.7. Gate 0.75.
2. **Ellipse-exact outer fit** (`detector/outer_fit`). The seed pass widens
   the refine window to the model's own error bound `A²/c0` (capped at half the
   dark band along the minor axis; a circle keeps the configured window) and,
   when the aggregated peak and the model's mean radius differ by more than the
   window, samples both centrings and keeps the one finding more edge points.
   Then every ray is re-sampled within the configured window around its
   intersection with the fitted ellipse and refit, up to two rounds while that
   finds more points. The accepted fit keeps every gate (`min_rays_with_ring`,
   angular gap, per-ray expected-radius gate).
3. **Adaptive scoring** counts markers with a board position and scores each
   candidate after the output contract.
4. **No code-band probe for plain targets** without a diameter hint.
5. **Completion refits cells the output contract would drop.** A labelled,
   anchored ring without a corrected centre or below `min_confidence` has its
   cell offered to completion's refit under the same gates; the ring is put
   back when the refit does not take the cell. Unresolved plain labellings are
   left alone. The refit's edge search reaches 1.4 × the cell's expected
   radius (neighbour median), the per-ray expected-radius gate's own bound,
   so completion works at every ring size `detect_adaptive` finds.
6. **Coded completion refits need local support** (`detector/completion.rs`):
   a refit takes the ID of the cell its seed predicts, so on targets with codes
   it is attempted only where at least 3 labelled rings that are not
   themselves refits lie within 3 lattice spacings. Far from any fitted ring
   the seed extrapolates and uncorrected lens distortion shifts it by a whole
   cell at the periphery (refits at division-model distortion 0.20 / 0.25 sat
   exactly on the neighbouring ring with this cell's ID). Plain targets are
   exempt: their labels come from this growth, and the gate costs a third of
   their distorted-view recall.
7. **Blur-aware inner-edge window.** When the nominal inner-edge search ends
   on its inner bound, the search runs once more with the bound moved in by
   `(1 + r_inner) σ / R` (σ from the measured edge ramp width).

### Alternatives rejected

- **Ring-relative sharpness for every centre.** Over the precision harness
  (edge-fitted centres) the ROC AUC of confidence for centre errors beyond
  1 px falls from 0.90 to 0.84 (0.76 without the 3 px floor) and 29 more such
  centres are reported: blur moves an edge-fitted centre in absolute pixels.
- **Only the ellipse-exact resampling, or only the wider seed window.**
  Resampling alone recovers 40 of ~80 lost rings per view (the seed fit often
  has too few points); the seed window alone 67, both together 69–73.
- **Dropping the per-ray expected-radius gate in the resampling pass.**
  Recovers no plate ring and lets 8 bogus double-size fits through on small
  rings at 60° (centre errors 7–10 px).
- **Feeding `projective_grid` oriented evidence** (ellipse-rectified
  neighbour directions) — would prevent the shear at the source but needs
  per-ring neighbour estimation before labelling; the post-hoc check is exact
  (a relabelling moves no point) and fails closed.
- **Completion bounds gate on the predicted ellipse** instead of the centre
  ≥ ROI + 10 px — over all 56 views and every adaptive candidate only 36
  rejected seeds had a predicted ellipse inside the image.
- **Widening the inner-edge window for every ring** — on defocused real rings
  the hole's dome-shaped profile then wins the peak (17 rings in one tile
  removed by the axis-ratio filter at ratios 0.24–0.34).
- **Loosening the outer estimate's per-ray agreement** (0.75 px) to 0.2 R for
  rings near the image border — recovers 7 of 37 missing border cells and
  creates 3 refits failing the 3 px reprojection gate.
- **Changing the target model for the plate's triad offset.** The plate's
  triad sits 28 / 30 columns from the edges on one axis; ringgrid's 58 × 58
  auto layout centres it (29 / 29), so absolute labels differ from the
  plate's reference file by one column. No view reaches the plate edge.

## Consequences

- Plain oblique views anchor and keep their sharp rings; a labelling no
  lattice basis reconciles with the ring shapes is refused rather than
  reported (targets with codes then take the decode-anchored fallback).
- On the plate, with ADR-028 and ADR-029, `detect_adaptive` + photometric
  reports 10,063 of 10,161 fully visible rings (recall 0.990), all 56 views
  anchored, 0 wrong labels, per-view homography RMS 0.04–0.07 px.
- Out of scope (one board per image), `rect-foreign-same` — a second copy of
  the same coded rect board in view — can report the other copy, consistent
  among itself: the outer fit fits enough of the tilted copy for it to win
  the labelling.
- `tests/plain_large_ring_recall.rs`: `sharp_oblique` 108 of 110,
  `focus_gradient` 79 of 79, every position true.

## Affected Modules

`pipeline/{lattice_basis,assign,scale_probe,run}.rs`, `pipeline/finalize/`,
`detector/outer_fit/`, `detector/completion.rs`, `ring/inner_estimate.rs`.
