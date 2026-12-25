# ADR-024: Fail-Closed Finalize

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-023](023-grid-first-finalize.md) (the back half these rules
  govern), [ADR-027](027-phase-aligned-exact-decode.md) (anchor chance model
  with rotation), [ADR-028](028-plain-recall-tail.md) (verification on refined
  centres), [ADR-029](029-photometric-confidence-error-model.md) (confidence of
  photometric centres)

## Context

A wrong reported detection is worse than a missed one: a wrong ID, board
position or centre corrupts a camera calibration. Raw decodes cannot be
trusted alone: the base codebook's minimum cyclic distance is 2 (Extended: 1),
so one or two bit errors yield another valid word; on the precision harness
77 % (197 of 257) of the IDs a decode-only fallback reported without a
homography were wrong.

`tests/precision_audit.rs` is the ground-truth harness for this ADR: about 290
catalogue scenes (default hex, coded rect, 1239-cell Extended hex, plain
hex/rect with origin dots; blur × diameter, tilt to 65°, radial distortion
without a camera model, partial views, an occluder, 1–6 markers, low contrast,
a `dark` low-dynamic-range group, a second board in view, and fail-closed
scenes outside the operating range) plus a 450-scene operating-range grid
(blur σ ∈ {0.8, 1.5, 2.0} px × diameter {20, 24, 32, 44, 56} px × tilt
{0, 30, 50}° × 2 poses × 5 boards). The scorer counts wrong IDs, wrong absolute
positions, relative label errors, wrong homographies (median reprojection of
the true cells off by more than half a lattice spacing) and centres beyond
1 px / `max(2 px, 0.1 · diameter)`.

## Decision

### Acceptance rules

| Rule | Failure it prevents |
|---|---|
| No homography → markers without IDs, board positions or homography | Raw decodes passed through (on `rect d20 b2`, 39 wrong IDs) |
| A fallback homography is accepted only with `min_inliers` inliers that carry their own ring's decode | IDs that ID correction recovered around misread seeds form a self-consistent wrong labelling that RANSAC fits tightly (7/15 inliers at 0.09 px → 110 wrong IDs) |
| Completion refits only cells with three labelled rings within twice the patch's typical ring gap (two lattice steps in a solid patch), and never a ring that already has a label | In the bounding box of a slanted or broken patch, far cells are seeded by extrapolation and their refits run onto neighbouring rings (up to 374 wrong rings in a view; [anchoring](../studies/anchoring.md#completion)) |
| Wrong completed rings cannot vouch for themselves: above the threshold taken from the detection's own labels, a completed ring has to lie within half a pitch of its cell; a refit homography that moves most own rings further than that is not kept | Many wrong completed rings raise the median and MAD of a threshold over all rings (223 px in one view) and pull the refit |
| The fallback keeps its placement only while `min_inliers` rings with their own decode pass geometric verify | Six misreads that agree within RANSAC's 5 px by chance: verification drops some of them and the others stay on the board |
| Fallback completion grows from the patch only | A sweep along a homography extrapolated from a near-side patch (rect 65°: wrong IDs and a wrong H) |
| Anchor winner must beat chance: `R · C(k, v) · n^(1−v) ≤ 1e-3` (R orientation-preserving symmetries, n cells a misread can name, k decodes, v votes; ADR-027 adds the rotation check) | A strict-majority rule rejects decisive minority anchors (8 of 40 votes, runner-up 2) and sends them to the fallback |
| Runner-up must be at chance level (the same expression ≥ 0.1) | A labelling with a skipped row splits correct decodes 7 / 6 between two placements; chance alone would accept the 7 (78 wrong IDs) |
| A ring labelled or adopted at a cell its own on-board decode contradicts never takes the cell's ID (it returns to the pool); off-board decodes are misreads and are overridden | Lattice slips under distortion, rings of a second board |
| The join needs `min_inliers` joined candidates and most identified rings as inliers | Two misread candidates far from a 15-ring patch bend the join homography → completion along it (365 wrong IDs) |
| Geometric-verify global floor 2 px (a MAD term loosens it under distortion) | Foreign rings within 2–8 px of a hidden cell's projection |

### Output contract

- **Perspective-corrected centres only.** With a centre correction
  configured, a marker still carrying its outer-ellipse centre is not reported;
  it still serves as lattice evidence (labelling, anchor votes, homography
  support). Enforced once, on the finished result after the photometric stage,
  which can still correct it. In the operating range outer-only markers have
  median error 0.25–1.0 px against 0.12–0.21 px projective and hold about half
  of the centres beyond 1 px.
- **Ellipse-shape consistency.** Geometric verify compares each outer
  ellipse's axis ratio with the ratio the final homography's local Jacobian
  predicts: `max(0.12, 6 σ)` around the view median. On the remaining errors it
  catches 38 of 46 wrong centres at 0.5 % false rejection. It measures a
  different quantity than the inner/outer axis-ratio filter, which is kept.
- **One board per image.** A second board in view is not a supported scenario.
  The harness's `foreign` scenes are scored and printed but do not gate.
- **Per-marker confidence and `min_confidence`.** `confidence` is a closed form
  over the factors a marker's fits measured
  (`marker_build::marker_confidence`). For an edge-fitted centre:
  evidence × outer fit (inliers, `1/(1 + rms/2)`, `exp(−gap/(π/4))`) × rim
  coverage × inner-edge agreement × `1/(1 + (w/3 px)²)` (outer edge width
  `w`) × `min(1, d/2)` (border distance in radii). A photometric centre
  replaces rim coverage, inner agreement and sharpness by its precision
  (ADR-029). `DetectConfig::min_confidence` (default 0.03) drops markers
  below it on the finished result, with the corrected-centre rule; the
  homography is then refit.
- **Edge depth is contrast-relative** (`edge_sample.min_ring_depth`, 0.03). An
  outer edge point must sit on the edge's full monotone rise along its ray
  (ink plateau to paper plateau, however wide blur makes it; the point's own
  level in the middle 60 % of the rise), and the rise must be at least 0.4 of
  the ray's swing from the marker centre to half a radius past the edge, above
  an absolute noise floor of 0.03 of full scale.

### Confidence: which predictors

`precision_quality_dump` (in-range and dark single-board scenes, 130 k reported
markers, 1.6 % beyond 1 px) measured candidate predictors of a centre error —
ROC AUC beyond 1 px (beyond 0.5 px):

| predictor | AUC > 1 px | AUC > 0.5 px | bad removed at 10 % removed |
|---|---|---|---|
| reprojection residual vs final H | 0.950 | 0.913 | 0.96 |
| outer max angular gap | 0.926 | 0.781 | 0.75 |
| outer arc coverage | 0.902 | 0.763 | 0.70 |
| inner-edge theta consistency | 0.761 | 0.691 | 0.30 |
| border distance (radii) | 0.733 | 0.644 | 0.38 |
| shape residual vs H | 0.723 | 0.680 | 0.39 |
| inner/outer ratio vs view median | 0.705 | 0.637 | 0.32 |
| two-conic shift / radius | 0.666 | 0.617 | 0.28 |
| outer edge width (px) | 0.646 | 0.632 | 0.25 |
| contrast-to-noise, step, fit RMS, inliers, decode distance | 0.51–0.66 | — | ≤ 0.23 |

The reprojection residual is near-oracle on synthetic views (the homography is
exact there), weaker on real ones, and not available when the marker is built,
so it is left out. Logistic combinations (scene-split cross-validation):
coverage + edge width 0.936; + border 0.941; + inner agreement 0.954 — each
factor adds. The adopted closed form reaches AUC 0.950 (0.835 for 0.5 px) and
removes 0.64 / 0.87 / 0.95 of the bad centres at 5 / 10 / 20 % of markers
removed; dark scenes 0.928, tilt 0.930.

`min_confidence` curve (`precision_quality_dump`, operating-range grid;
recall / share > 1 px / share > 0.5 px / median error px):

| min_confidence | hex | Extended | rect | plain hex | plain rect |
|---|---|---|---|---|---|
| 0 | 0.679 / 2.5% / 15.5% / 0.20 | 0.688 / 1.6% / 11.2% / 0.18 | 0.688 / 1.6% / 11.2% / 0.18 | 0.410 / 2.0% / 11.0% / 0.16 | 0.478 / 0.9% / 6.6% / 0.15 |
| 0.02 | 0.672 / 2.0% / 14.7% / 0.20 | 0.683 / 1.3% / 10.6% / 0.18 | 0.681 / 1.0% / 10.3% / 0.18 | 0.407 / 1.4% / 10.1% / 0.16 | 0.474 / 0.5% / 5.7% / 0.15 |
| **0.03** | 0.661 / 1.5% / 13.7% / 0.20 | 0.675 / 1.0% / 10.0% / 0.18 | 0.672 / 0.7% / 9.5% / 0.18 | 0.402 / 1.0% / 9.3% / 0.16 | 0.469 / 0.4% / 5.2% / 0.15 |
| 0.05 | 0.642 / 0.8% / 11.9% / 0.19 | 0.655 / 0.6% / 8.7% / 0.17 | 0.651 / 0.4% / 8.0% / 0.17 | 0.395 / 0.6% / 7.9% / 0.15 | 0.461 / 0.2% / 4.3% / 0.14 |
| 0.08 | 0.593 / 0.3% / 9.0% / 0.17 | 0.606 / 0.2% / 6.3% / 0.16 | 0.601 / 0.1% / 5.7% / 0.16 | 0.378 / 0.1% / 5.9% / 0.14 | 0.434 / 0.1% / 3.0% / 0.14 |

Dark scenes, same columns:

| min_confidence | hex | Extended | rect | plain hex | plain rect |
|---|---|---|---|---|---|
| 0 | 0.564 / 1.5% / 16.2% / 0.27 | 0.533 / 1.7% / 14.3% / 0.26 | 0.539 / 1.7% / 12.1% / 0.25 | 0.214 / 0.9% / 8.3% / 0.21 | 0.173 / 0.7% / 6.5% / 0.21 |
| **0.03** | 0.528 / 0.6% / 13.9% / 0.26 | 0.498 / 0.6% / 11.7% / 0.25 | 0.495 / 0.6% / 9.1% / 0.23 | 0.189 / 0.0% / 5.6% / 0.21 | 0.172 / 0.2% / 4.5% / 0.20 |
| 0.05 | 0.446 / 0.3% / 11.4% / 0.24 | 0.440 / 0.3% / 9.3% / 0.24 | 0.437 / 0.3% / 7.6% / 0.22 | 0.172 / 0.0% / 5.5% / 0.21 | 0.171 / 0.0% / 4.0% / 0.20 |

The default 0.03 is kept although it costs more on the real e-reader captures
(−9 to −13 % decoded IDs against `min_confidence` 0) than on synthetic views:
fail closed.

`placement_homography` rejects collinear placements: a reflected placement
covering a single board line has an undetermined homography whose orientation
sign is set by centre noise, and could otherwise pass as a vote runner-up and
block the true anchor.

### Alternatives rejected

All measured on the precision harness; "recall" is the operating-range grid.

- **Rejecting contradicted decodes at completion refits** — Extended blur
  recall 0.93 → 0.57–0.66 (Extended misreads land on board IDs).
- **Label gate back to 2 px** — plain rect distortion recall 0.92 → 0.54; the
  contradiction rule fixes the same distorted Extended scene.
- **Dropping the whole-board sweep in the grid path** — −2 to −4 points, no
  wrong output removed.
- **Dropping ID correction from the fallback** — RANSAC over raw Extended
  decodes then finds chance 6-inlier homographies (958 wrong IDs on one scene).
- **The anchor chance formula for the fallback homography** (one free vote) —
  not valid for a homography, which any four points fit. With four free votes
  (`C(n, v) · n_cells^(4 − v) ≤ 1e-3`) 5 of 6 agreeing decodes are never
  enough and larger sets need 7–8; the fixed `min_inliers` own-decode rule
  stays.
- **Relaxed outer-edge gates behind `min_confidence`.** Relaxing the outer
  theta consistency (to 0.2) reports wrong IDs on steep views (29 at tilt
  58–65°, 52 plain label errors at confidence 0.03). A lower ring depth alone
  adds no wrong output and +6 to +22 points of dark recall, but its rings'
  centres are not separated by the confidence: at every threshold the dark and
  contrast groups keep 2–18× the share beyond 1 px.
- **Outer-only centres corrected by the homography** (the pole of the
  vanishing line `H⁻ᵀ(0,0,1)ᵀ` with respect to the outer conic, for labelled
  markers without an inner ellipse). Of 7791 visible cells missing while most
  lattice neighbours are reported, 94 % are fitted, identified and verified,
  dropped only for their outer-ellipse centre. The correction lifts grid
  recall (hex 0.694 → 0.789, Extended 0.708 → 0.860, rect 0.697 → 0.839) but
  moves the centre by a median 0.03–0.11 px: the outer edge fit, not
  perspective, is what is wrong. Share beyond 1 px: hex 10.8 % vs 2.7 %
  two-conic, tilt groups 38–41 % vs 1.6–2.5 %; it also exposes rings of a
  second board (3 new wrong IDs on `foreign-same`). A local DLT over each
  marker's two-conic neighbours corrects no better. The recall lever is the
  centre measurement itself (inner-ellipse coverage, or the photometric fit).
- **A neighbour-supported inner retry** (search the inner edge again on the
  median inner/outer ratio of two-conic neighbours, each ray required to show
  an interior extremum of the inner polarity). Every surrounded missing cell
  without an inner ellipse fails the inner-edge estimate, 89 % with theta
  consistency ≤ 0.2, 79 % on rings under 26 px. The retry adds no wrong output
  and +0.3 to +1.0 point of recall, but the recovered centres are much worse:
  share beyond 1 px hex 16.2 % vs 2.7 %, tilt 18–25 % vs 1.6–2.5 %.
- **Edge-depth gates relative to the candidate's median step** (rays whose
  ±2 px step is ≥ f × the median step, or `min(0.08, f × median)`) — dark
  recall +20 points, but new wrong IDs on second-board views, a wrong
  homography (`min(0.08, 0.5 × median)`, rect grid d56 t50) and dark centres
  beyond 1 px up 4–9×. A ±2 px step against a ±4 px swing admits weak
  code-band and inner-ring edges (rings moved 3–6.6 px onto a smaller ring);
  a ±2 px step against the whole ray's swing rejects defocused edges (a plain
  plate blurred to σ = 6 px loses half its rings). The full-rise form above
  is the one that holds on both.

## Consequences

- On the operating-range grid 0 wrong IDs / positions / homographies on all
  450 scenes and every in-scope catalogue scene (the remaining wrong outputs
  are second-board scenes, out of scope, and six isolated plain rings labelled
  as neighbours in the relative frame: 5 label errors).
- Recall is paid for, almost all of it by the corrected-centre contract;
  `--refine photometric` recovers it (catalogue recall hex blur 0.878, rect
  blur 0.865, Extended blur 0.941 at 0 wrong outputs). 1–6 isolated markers
  are reported without IDs.
- Known gaps: projective-centre coverage at small tilted rings
  (20 px at 55°: 143 of 390 identified rings have a corrected centre; backlog
  ALGO-038); a shape/size test for rings of a second board of the same
  layout, and a spacing-vs-ring-size check for plain relative labellings
  (backlog ALGO-039).

## Affected Modules

`pipeline/anchor/`, `pipeline/finalize/`, `pipeline/geometric_verify.rs`,
`detector/{marker_build,completion,global_filter}.rs`,
`ring/edge_sample.rs`; tests `precision_audit.rs`.
