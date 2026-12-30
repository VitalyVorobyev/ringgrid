# Backlog

Open work only. Each item: ID · priority · one paragraph, with a link to its
evidence. Priorities: `P0` blocks a release or correctness, `P1` next up, `P2`
planned, `P3` someday. IDs are stable and never reused (`ALGO`, `PERF`,
`INFRA`, `DOCS` streams). When an item is done, delete it; the change itself
goes to `CHANGELOG.md`, and a measured negative result to
[negative results](studies/negative-results.md).

## Sparse coded targets

- `ALGO-034` · P1 — **A real capture of printed k = 2 / k = 3 boards.** The
  biggest evidence gap of sparse coding: every number so far is synthetic.
  Print a k = 2 and a k = 3 board, capture views across distance, tilt and
  blur, and measure the anchored fraction against the visible window, wrong
  IDs and cells, and photometric centre agreement with a fully coded board of
  the same geometry. Evidence: [anchoring](studies/anchoring.md#sparse-coded-targets),
  [centre precision](studies/center-precision.md#sparse-boards).

- `ALGO-031` · P2 — **Origin dots as a second anchor on sparse coded
  targets.** A sparse board anchors only by decoded IDs: no board frame in
  18 % of images for the fully coded board, 24 % for k = 2 and 32 % for k = 3
  (dotted plain boards: 0), concentrated at low resolution and high blur, and
  an unanchored image loses its plain cells' labels too. Coded targets cannot
  carry fiducials (ADR-021, ADR-030 decision 4). Allow fiducials on sparse
  coded targets (validation, the anchor stage taking dots when votes are
  insufficient) and measure the anchored fraction in the same sweep.
  Evidence: [centre precision](studies/center-precision.md#sparse-boards).

- `ALGO-035` · P2 — **Sparse targets in the target-matrix benchmark under
  distortion, 45–60° tilt and 16 px markers.** The anchoring window rule
  (about 3k × 3k cells) is measured only at 30 px, blur 1 and ≤ 25° tilt.
  Add k = 2..4 cases with lens distortion, 45–60° tilt and 16 px markers to
  `tools/run_target_matrix_benchmark.sh` and gate them. Evidence:
  [anchoring](studies/anchoring.md#limits).

- `ALGO-036` · P3 — **A board near codebook capacity.** The anchor's chance
  model depends on the number of coded cells on the board; the window study
  used a 40-row board. Measure the anchoring window on a board whose coded
  count is close to the profile's word count (893 / 2180). Evidence:
  [anchoring](studies/anchoring.md#capacity).

- `ALGO-033` · P2 — **Blur-gradient envelope understates the bias on
  filled-footprint cells.** The plain cells of a sparse target are fitted with
  the coded marker's filled footprint, whose κ (−1.3 … −1.93) exceeds the
  envelope by up to 12 % in 9 of 17 cells (−1.93 vs −1.71 at 17 px, σ 2;
  −1.84 vs −1.65 at 12 px, σ 1.5; −1.86 vs −1.70 at 8.5 px, σ 1). The total
  covariance still covers the error (χ²/dof ≤ 0.89), but
  `center_systematic_px` alone understates it. Widen the envelope or make it
  per marker kind; either changes `center_systematic_px` and confidence of
  existing targets and the golden photometric snapshots. Evidence:
  [centre precision](studies/center-precision.md#κ-the-blur-gradient-coefficient).

- `DOCS-004` · P3 — **A k = 4 example recipe.** Validation and the generator
  accept k = 4 everywhere; the shipped examples stop at `*_coded_k3`. Add
  `*_coded_k4` (a copy of the k = 3 recipe with the period changed) and its
  `ringgrid example --list` entry. Evidence:
  [anchoring](studies/anchoring.md#capacity).

## Detection and recall

- `ALGO-030` · P2 — **Adoption pool and board sweep for plain targets
  anchored by origin dots.** Boards anchored by decoded IDs complete with the
  labeler's dropped rings as an adoption pool and a board sweep; a plain
  target anchored by dots only grows. Giving plain targets the coded path
  changes 6 of 18 GT-checked plain views (`plain_partial_views`,
  `plain_anchor_blur`): +53 cells, −20 in one view, every position within a
  quarter spacing, but cells present in both runs move by up to 0.6 px and
  their mean error rises in 2 of 6 views. Open: does an adopted ring's
  original fit beat a completion refit at the same cell, and does the sweep
  hold up per marker over a wider sweep of blur, tilt and ring size?
  Evidence: [ADR-030](decisions/030-sparse-coded-targets.md).

- `ALGO-028` · P3 — **Dot sites at the labelled patch's edge.** A dot site is
  measured only inside a surrounded frame with a two-sided reference. Large
  rings (displayed rect at 40 px: 30 anchored against 37 for the weakest-dot
  rule; rect near the border at 28 px: 13 against 16), hex at 12 px (3 of 45)
  and some triad-in-view capture views stay unanchored. On a 5-row plain rect
  board the auto triad's third dot sits in the last gap row, so the board
  never anchors once paper surrounds it in the image (`nonsquare_rect_matrix`:
  5 × 8 with dots, 0 of 108 views; 6 × 7 and 8 × 12 anchor in all of them).
  Candidate: a frame extrapolated from one side with its error carried into the
  template. Evidence: [anchoring](studies/anchoring.md#open).

- `ALGO-037` · P2 — **Outer estimate at the image border.** The radial scan
  drops every ray whose search window leaves the image, so a fully visible
  ring near the border gets theta coverage 0.85, its second-harmonic model is
  extrapolated across the hole and the fit's angular-gap gate rejects it
  (`plain_large_ring_recall` `sharp_oblique`, cells [0, 8] and [-2, 9]; most
  missing border cells on rtv3d `target_0`). Truncate radial scans at the
  image boundary instead. Evidence:
  [ADR-028](decisions/028-plain-recall-tail.md),
  [real data](studies/real-data.md#known-failure-modes).

- `ALGO-038` · P3 — **Projective-centre coverage on small tilted rings.** At
  20 px and 55° tilt only 143 of 390 identified rings have a corrected
  centre, so the fail-closed contract drops the rest under the default
  refinement (photometric recovers them). Evidence:
  [ADR-024](decisions/024-fail-closed-finalize.md).

- `ALGO-039` · P3 — **Second board of the same layout; plain relative
  labellings.** A shape / size test for rings of a second board of the same
  layout in view (the remaining wrong IDs of the precision sweep are all on
  such scenes), and a spacing-vs-ring-size check for plain relative
  labellings (isolated plain rings labelled as neighbours). Evidence:
  [ADR-024](decisions/024-fail-closed-finalize.md),
  [ADR-028](decisions/028-plain-recall-tail.md).

- `ALGO-044` · P3 — **Labels on a sheared lattice.** Where strong blur leaves
  few rings, the labeller can take a diagonal or a double step for a
  lattice step, and the labels of the relative frame then match no board
  symmetry. In the default `plain_anchor_blur_sweep` this happens in 2 of 1440
  views (rect board, 40 px rings, σ 4 px, seeds 1436 and 1927, 14 and 8 labelled
  rings). Neither view anchors, so no board position is wrong. Test a label set
  for board spacing or symmetry before it is reported in the relative frame.
  Evidence: [anchoring](studies/anchoring.md#open).

- `ALGO-042` · P2 — **Wide-prior proposal resolution.** A proposal pass blurs
  its votes in proportion to its largest radii, so a scale prior or tier only
  finds rings from about half its upper diameter bound to that bound: the
  default `[14, 66]` px prior detects 32–56 px rings on synthetic views (0 at
  22 px, 0 at 66 px), and `four_tier_wide` has holes at 26 px and 64 px.
  Three proposal-stage fixes were tried and each broke an existing test or
  the runtime budget (negative results, "Resolving small rings in a wide
  proposal pass"): a pass that resolves small rings also resolves the gaps
  between large rings, and large blurred rings need the wide blur. Candidate
  direction: narrow passes by construction at the detection level — derive
  tiers of at most a 2:1 diameter window from any wide prior and run each
  through the per-tier pipeline and size-aware merge (cost about
  `four_tier_wide`'s). Evidence:
  [negative results](studies/negative-results.md#resolving-small-rings-in-a-wide-proposal-pass).

- `ALGO-040` · P2 — **Outer fit at the lower end of a wide prior.** With a
  proposal on every ring (the capped-blur prototype of `ALGO-042`), the
  default `[14, 66]` px prior still detected 3 markers on
  `testdata/target_3_split_00.png` scaled to 22 px rings: 107 proposals, 101
  rejected `no_valid_hypothesis` (the outer estimate returns radius
  hypotheses, none passes the per-hypothesis fit). A `[12, 30]` px prior finds
  100 IDs on the same image. The outer estimate searches around the prior's
  mid radius with a window set by its width; find which hypothesis gate
  rejects the small rings. Matters once `ALGO-042` proposes them. Evidence:
  [negative results](studies/negative-results.md#resolving-small-rings-in-a-wide-proposal-pass).

- `ALGO-041` · P3 — **Low-confidence centres follow their proposal.** A ring
  fitted with low confidence keeps its centre within about 0.7 px of its
  proposal seed. In the capped-blur prototype of `ALGO-042`, the seeds of
  rings 19, 21 and 34 of `testdata/target_3_split_00.png` (confidence
  0.04–0.11, default prior) moved by about 2 px and their centres by
  1.5–2.5 px with them; ring 21 went from 1.61 px to 2.14 px off the
  homography of its 8 nearest neighbours. Completion shows the same: in the
  top row of that image, refits of weak rings (confidence 0.03–0.11) land
  1–3 px apart depending on their start. A centre should not depend on
  where inside the ring the seed lands: find which outer-fit step anchors it
  (edge sampling from the seed, hypothesis scoring). Evidence:
  [negative results](studies/negative-results.md#resolving-small-rings-in-a-wide-proposal-pass).

- `ALGO-046` · P2 — **Keep the first pass's anchor in the second pass.** With a
  lens model the second pass anchors the board again from its own decodes or
  dots. A view at the limit can lose the board positions that the first pass
  had on sufficient evidence. Hand the first pass's placement over as evidence
  and check it against the second pass's labels. Evidence:
  [anchoring](studies/anchoring.md#the-second-pass-with-a-lens-model).

## Photometric centres

- `ALGO-045` · P1 — **Joint rim fit for markers the photometric fit rejects.**
  With `Photometric`, a marker whose fit is rejected keeps the balanced conic
  seed; the joint rim fit runs only in the `ProjectiveCenter` mode. These few
  markers (4–20 of about 4,500 on the distorted and pinhole boards) have
  0.15–0.71 px RMS where the joint fit has 0.09–0.12 px on the same rings, and
  they dominate the method's RMS. Run the joint fit on them, or on every marker
  as the photometric start. Evidence:
  [joint rims](studies/joint-rims.md#against-the-photometric-fit).

- `ALGO-043` · P3 — **Adaptive join judges reportability before the
  photometric stage.** The anchored-candidate join in adaptive selection swaps
  markers in from other candidates by the pre-photometric checks; the
  photometric stage's geometric check can then drop them (seen with a
  `[12, 36] + [24, 72]` candidate on `testdata/target_3_split_00.png`: six
  right-column cells joined 7–9 px off the final homography, adaptive +
  photometric 115 → 109 IDs). Not reachable with the current candidate set; it
  constrains which candidates adaptive may add.

- `ALGO-026` · P3 — **Blur-gradient bias near the validity limit.** On a
  focus-gradient capture the along-gradient error at σ/R 0.2–0.25 is 1.3–5×
  the `center_systematic_px` bound, which holds on every synthetic Gaussian
  and disc PSF. Needs a capture with a known focus field, or an aberrated PSF
  in the renderer; until then consumers can cut σ/R > 0.2. Evidence:
  [centre precision](studies/center-precision.md#real-capture-with-the-model).

- `ALGO-029` · P3 — **Blur-coupled centre shift on tilted sensors.** On a
  tilted-sensor capture the photometric centres shift along the tilt
  direction with blur (−10 … −300 mpx per px of σ per camera). A skew term
  halves the slope but does not cancel it with one gain nor on coded markers;
  the ramp × blur coupling is 4–18 % of it. Reopen with an independent PSF
  measurement (point or knife-edge target) or a capture with a known focus
  field. Evidence:
  [negative results](studies/negative-results.md#odd-psf-and-illumination-coupling-on-a-tilted-sensor-capture).

- `ALGO-025` · P3 — **Coded centres shift once the paper clips.** At gain
  2–2.5 coded centres move 0.003–0.007 px (> 10 SE) toward the less saturated
  side, growing with the illumination asymmetry, with fixed radii too; plain
  centres stay within 0.0015 px. Small against 0.018 px RMS; diagnose before
  acting. Evidence:
  [centre precision](studies/center-precision.md#exposure-and-saturation).

- `ALGO-022` · P3 — **Exposure dependence on a real exposure series.** The
  synthetic series shows no centre change below clipping and a saturation
  gate for heavily clipped fits; the same check on a real exposure series
  needs data. Evidence:
  [centre precision](studies/center-precision.md#exposure-and-saturation).

- `ALGO-024` · P3 — **σ bias on small plain rect annuli.** A 5.6 / 2.8 mm
  plain rect annulus at outer radius 8 px, blur 1.5 keeps a −3 % σ bias even
  with the true print radii; not diagnosed. Reopen when a calibration
  consumer needs σ comparable across images. Evidence:
  [centre precision](studies/center-precision.md#print-radii-and-the-curved-edge).

## Performance

- `PERF-007` · P2 — **Profile, then parallelise, the single-pass fit/decode.**
  Fit/decode is ~37 % of a single pass and runs sequentially; per-proposal
  fits are independent. Profile first, then fan out with the ordered map the
  adaptive path uses (bit-identical output). Needs `PixelMapper: Sync`.
  Evidence: [performance](performance.md#bottlenecks-and-levers).

- `PERF-008` · P2 — **Vote each radius once across adaptive tiers.** An
  adaptive call votes 1052 radii whose union is 141; a cumulative accumulator
  would cut voting from ~210 ms to ~31 ms per call but changes the numerics
  (needs a radsym API and a regression run). Evidence:
  [performance](performance.md#bottlenecks-and-levers).

- `PERF-009` · P3 — **A first finalize profile.** Finalize is ~24 % of a
  single pass and has never been profiled. Evidence:
  [performance](performance.md#bottlenecks-and-levers).

## Infrastructure

- `INFRA-016` · P3 — **An automatic centre-quality reference for rtv3d.** The
  8-neighbour LOO proxy catches about a third of the centres a person flags in
  review, and the display's pixel snapping floors it. Candidates:
  user-confirmed centres from review flags, or a cross-camera / pose check.
  Evidence: [real data](studies/real-data.md#precision-proxies).

- `INFRA-017` · P3 — **Bring the skipped rtv3d strips into the gate.**
  `target_0` and `target_7` are on the eval's skip list although adaptive
  decodes IDs on them; gating them needs a 114-tile baseline. Evidence:
  [real data](studies/real-data.md#limits).

- `INFRA-018` · P3 — **Drop the legacy print path of `tools/gen_synth.py`.**
  `--print_png` / `--print_svg` / `--print_all` keep a second scale-bar
  layout (`_scale_bar_params`, `_append_scale_bar_svg`,
  `_draw_scale_bar_raster`) that still fits the bar inside the margin and can
  overlap the board; the library renderer (`ringgrid gen`) is the one
  printable target. Remove the flags and the copy.
