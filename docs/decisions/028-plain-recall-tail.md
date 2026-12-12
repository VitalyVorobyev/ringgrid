# ADR-028: Verification on Refined Centres and Joined Adaptive Candidates

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-024](024-fail-closed-finalize.md) (geometric verification,
  output contract), [ADR-026](026-large-plain-ring-recall.md),
  [ADR-029](029-photometric-confidence-error-model.md) (confidence of a
  photometric centre)

## Context

Geometric verification decides which labelled markers are reported. Three
properties of the verification gate matter once centres are precise:

- **An affine local test fails under perspective.** Comparing each centre with
  the midpoint of its opposite lattice neighbours tests the image of the cell
  between them only under an affine map. Under perspective it misses by a term
  that grows with the square of the pitch in pixels: on
  `plainhex-grid-d56-b1.5-t30-s1` (precision harness) five correct markers sit
  2.48–2.96 px from their midpoints, and the final homography's own second
  difference at those cells is 2.47–2.98 px. Only the scatter of blur-biased
  centres keeps the threshold above that; photometric centres tighten it.
- **Markers no test can reach.** Under uncorrected division-model distortion
  0.25 (`hexext-distortion-l0.25`, no camera model) two corner rings with exact
  centres can carry the neighbouring cell's ID: neither has a labelled
  neighbour, so the local test cannot see them, and the distortion loosens the
  global test to 40.7 px (median residual 11 px).
- **A homography fitted to every centre leans toward an edge-fitted centre a
  pixel or two off**, so verifying photometric centres against it lets bad
  centres through (on `hexext-partial-window-20` a projective centre 2.4 px off
  sits 1.9 px from it and passes the 2 px floor).

`detect_adaptive` also runs several candidates (scale priors) whose results
label different subsets of the same board.

## Decision

1. **Local test on the deviation field, after the global test**
   (`pipeline/geometric_verify.rs`). The second difference is taken of each
   marker's deviation from its cell's projection through the final homography
   (its centre when there is none): the homography's curvature cancels,
   leaving lens distortion's, centre noise and the ~1-pitch jump of a
   mis-celled marker. It runs on the markers the global residual and shape
   tests keep, so a gross blunder does not drag its correct neighbours over the
   tighter threshold. A marker with no opposite neighbour pair is tested
   one-sided — `2 f(c+d) − f(c+2d)` over the directions with both cells
   present, halved, which matches the midpoint residual in what it measures and
   in its noise — against the same threshold.
2. **Unverifiable markers are removed.** A labelled marker neither local test
   reaches is vouched for by the global test alone; where that threshold has
   grown to half a local pitch (the homography's image of one lattice spacing
   at the cell) it cannot tell the cell from the next, and the marker is
   removed (fail closed).
3. **Photometric configurations verify on refined centres**
   (`pipeline/finalize/`). Finalize only annotates the reprojection diagnostic;
   the output contract runs the same gate on the finished result, against the
   homography that best fits the photometric centres (finalize's final-H step
   over them alone). Adaptive candidates scored before the photometric stage
   are verified on their unrefined centres, as finalize would.
4. **Adaptive candidates are joined** (`pipeline/finalize/join.rs`). The
   best-scoring candidate takes the markers other candidates labelled at cells
   it lacks, from every candidate in the same board placement: an absolute
   board frame in the image frame, its labelled centres within 2 px (median) of
   the best candidate's homography — a placement a cell off or mirrored is a
   whole pitch away. A held marker the output contract would drop is replaced
   by another candidate's reportable one at the same cell. The union's
   homography is refit and verified with finalize's own steps; photometric
   refinement still runs once, on the joined result. No candidate runs twice;
   the join costs one refit.
5. **Unconfirmed-ring test.** Geometric verification drops an undecoded ring
   more than 2 px from its cell's image under a homography fitted to the
   decoded rings within three lattice steps (at least eight). Labelling more of
   the board exposes undecoded edge rings 2–3 px off under uncorrected lens
   distortion; on rtv3d the rings this removes sit at a median 1.57 px from the
   same run's photometric centres (rings kept: 0.42 px). The test ships at
   2 px: at 1.5 px it removes 236 rings, 83 of them within 1 px.

The confidence of a photometric centre is
[ADR-029](029-photometric-confidence-error-model.md)'s.

### Alternatives rejected

- **Re-verify pre- and post-photometric, keep a marker passing either** — two
  verdicts per marker and a second state on the record; verifying once on the
  best centres available is simpler and stricter.
- **Keep inner-edge agreement in the photometric confidence** — it measures
  the edge sampler, not the label, and hid the two corner mislabels above by
  accident. Over the photometric precision catalogue the centre covariance
  ranks centre errors beyond 1 px at ROC AUC 0.999 against 0.90 for the edge
  factors. Labels are verification's job (decision 2).
- **Pool every candidate's tiers into one multi-scale merge** — lets the wide
  single priors' double-size and inner-as-outer fits into one labelling;
  joining finished, anchored results keeps each candidate's own gates.
- **A completion bounds gate on the imaged ring instead of the ROI disc** (for
  the border misses) — measured on `sharp_oblique`: the missed border rings are
  then attempted but the outer fit still fails (see below).

## Consequences

- `detect_adaptive` can report markers from several candidates; the returned
  homography is refit over the union.
- On the precision sweep with photometric refinement no in-scope wrong ID
  remains; decision 2 removes the one corner mislabel under distortion 0.25.
- **Remaining plate misses.** Of the plate's 10,161 expected rings 98 are
  missed (0 wrong labels). At `min_confidence = 0`, 60 of them are reported
  (11 within two outer radii of the image border, 49 interior; 30 of the 98
  are on one view); 38 are not detected at all (19 border, 19 interior). The
  border fit failures trace to the outer estimate: its radial scan drops every
  ray whose search window leaves the image (theta coverage 0.85 for a fully
  visible ring 40 px from the bottom edge), the second-harmonic model is then
  extrapolated across the hole, the edge points there are missed and the fit's
  angular-gap gate (π/2) rejects it (reproduced on `plain_large_ring_recall`'s
  `sharp_oblique`, cells [0, 8] and [-2, 9]). Truncating radial scans at the
  image boundary is backlog ALGO-037.

## Evidence

- IPGS plate, `detect_adaptive` + photometric, decisions added one at a time:
  9,562 → 9,584 (1) → 9,634 (3) → 10,021 (photometric confidence, ADR-029) →
  10,063 (4) of 10,161–10,162 (recall 0.941 → 0.990), 0 wrong labels
  throughout, per-view homography RMS 0.04–0.07 px. Reproduce with
  `tools/run_ipgs_eval.py` (private data) and `tools/score_coverage.py`.
- `tests/plain_large_ring_recall.rs`: `sharp_oblique` 108 of 110,
  `focus_gradient` 79 of 79.

## Affected Modules

`pipeline/geometric_verify.rs`, `pipeline/finalize/{mod,common,join}.rs`,
`pipeline/{photometric,run}.rs`.
