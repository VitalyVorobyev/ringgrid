# Backlog

## Status Values
- `todo` — not started
- `in-progress` — actively being worked
- `blocked` — waiting on something
- `done` — completed

## Priority Values
- `P0` — blocking release or correctness
- `P1` — next up
- `P2` — planned
- `P3` — someday

## ID Model
- Backlog ids (`INFRA-011`, `ALGO-014`, `DOCS-003`) are the stable planning ids used in this file.

---

## Active Sprint

_None currently assigned._

## Up Next

_None currently assigned._

## Backlog

Context for the blur items below: calibration-rs `docs/notes/scheimpflug-literature.md`
(literature review 2026-11-21) and ADR-022 / ADR-029 here. On a tilted-focus
camera the per-marker blur is also a calibration observation (the plane of
sharp focus, the tilt direction, the depth of field), so its value and its
uncertainty are wanted next to the centre.

- `ALGO-024` · P3 · todo — **σ bias on small plain rect annuli.** A
  5.6 / 2.8 mm plain rect annulus at outer radius 8 px, blur 1.5 keeps a
  −3 % σ bias even with the true print radii (photometric target matrix);
  not diagnosed. Pooled or known print radii as a detector input stay
  decided against for now (no centre gain,
  [center metrology](studies/center-metrology.md#measurements-and-decision));
  reopen when a calibration consumer needs σ comparable across images.

- `ALGO-022` · P3 · todo — **Exposure dependence on a real exposure
  series.** The synthetic half is done
  ([exposure and saturation](studies/center-metrology.md#exposure-and-saturation-algo-022)):
  below clipping, gain and response leave centres put (≤ 0.0007 px) and the
  per-image radii absorb the response's stroke-width change; heavily
  saturated fits are now rejected (saturation gate). Remaining: the same
  check on a real exposure series (needs data).

- `ALGO-025` · P3 · todo — **Coded centres shift once the paper clips.**
  With the paper saturated (gain 2–2.5), coded centres move 0.003–0.007 px
  (> 10 SE) toward the less saturated side; the shift grows with the
  illumination asymmetry across the marker (0.0003 / 0.0029 / 0.0050 px at
  0 / ±15 / ±50 % gradient) and survives fixed radii; plain centres stay
  within 0.0015 px. Small against 0.018 px RMS; diagnose before acting.

- `ALGO-026` · P3 · todo — **Blur-gradient bias near the validity limit.**
  On a focus-gradient capture the along-gradient centre error at σ/R
  0.2–0.25 is 1.3–5× the `center_systematic_px` bound, which holds on every
  synthetic Gaussian and disc PSF
  ([centre error model](studies/center-error-model.md#open)). Needs a
  capture with a known focus field, or an aberrated PSF in the renderer,
  to model; until then consumers can cut σ/R > 0.2.

- `ALGO-028` · P3 · todo — **Dot sites at the labeled patch's edge.** A
  dot site is measured only inside a surrounded frame of labeled rings with
  a two-sided reference of equivalent sites (the image border excuses a
  side; [plain anchoring](studies/plain-anchor-dots.md#open)). At 40 px
  rings a few synthetic views the old anchor resolved stay unresolved
  (displayed rect in view 37 → 30, rect near the border at 28 px 16 → 10),
  hex at 12 px anchors 3 of 39 labeled views, and 19 triad-in-view views of
  a focus-gradient capture stay unanchored. Not the cause of the
  small-board regression fixed after 0.19.0 (clipping, see the study);
  the displayed-rect 40 px views it left are a glare within a spacing of
  the third dot (the glare rule leaves it unread) or a dot at the labeled
  patch's edge without a reference on one side. Candidates: a frame
  extrapolated from one side with its error carried into the template, or a
  reference that models the empty-site level's gradient instead of
  requiring both sides.

- `ALGO-029` · P3 · todo — **Blur-coupled centre shift on tilted sensors.**
  On a tilted-sensor capture the photometric centres carry a shift along the
  sensor tilt direction that grows with blur (calibration slope −10 … −300
  mpx per px of σ per camera). The images show an odd PSF component that
  follows signed defocus; an Edgeworth skew term (per marker or per-image
  field) halves the slope but cancels it neither with one gain nor on coded
  markers (held-out RMS 0.165 → 0.178 px coded, 0.143 → 0.129 px plain), and
  the ramp × blur coupling is 4–18 % of it; nothing adopted
  ([study](studies/tilted-sensor-psf.md)). Reopen with an independent PSF
  measurement (point or knife-edge target) or a capture with a known focus
  field, to model the tilted-sensor defocus PSF and its centre convention.

- `ALGO-030` · P2 · todo — **Anchored plain targets: adopt dropped rings /
  board sweep in completion.** Boards anchored by decoded IDs (dense or
  sparse coded, ADR-030) complete by growing with the grid labeler's
  dropped rings as an adoption pool, then sweeping the whole board; an
  anchored plain target (origin dots) only grows, without pool or sweep —
  kept so in #142 deliberately. Evidence so far, giving plain targets the
  coded path, on the GT-checked plain views (`plain_partial_views`,
  `plain_anchor_blur`; 6 of 18 views changed, every reported position
  within a quarter spacing of the truth; errors in px against the
  projected truth):

  | view | cells base → unified | lost / gained | gained max err | mean err | max err |
  |---|---|---|---|---|---|
  | hex window | 164 → 166 | 0 / 2 | 0.047 | 0.133 → 0.130 | 1.479 → 1.479 |
  | blur view A | 482 → 493 | 20 / 31 | 0.628 | 0.249 → 0.256 | 0.751 → 0.751 |
  | rect 20×16 | 305 → 308 | 0 / 3 | 0.211 | 0.103 → 0.104 | 1.085 → 1.085 |
  | rect 14×11 (b) | 141 → 142 | 0 / 1 | 0.111 | 0.145 → 0.136 | 0.754 → 0.509 |
  | rect 14×11 (a) | 138 → 152 | 0 / 14 | 0.289 | 0.169 → 0.158 | 0.498 → 0.410 |
  | blur view B | 497 → 499 | 0 / 2 | 0.776 | 0.309 → 0.310 | 1.280 → 1.280 |

  Cells present in both runs moved by up to 0.6 px (5–55 per view); their
  mean error fell in 4 views and rose in 2 (0.226 → 0.252, 0.082 → 0.114).
  Counted on those tests: 123 rings re-adopted, 11 sweep refits; the
  target-matrix benchmark's plain cases never fire either. Open question:
  does an adopted ring's original fit beat a completion refit at the same
  cell (the inferred cause of the moved centres — trace it), and does the
  sweep's lost/gained reshuffle survive a per-marker GT comparison over a
  wider sweep of blur, tilt and ring size?

- `ALGO-031` · P2 · todo — **Origin dots as a second anchor on sparse coded
  targets.** A sparse coded board anchors only by decoded IDs, and fewer codes
  anchor in fewer images: no board frame in 18 % of images for C, 24 % for S2
  and 32 % for S3 (dotted plain boards: 0), concentrated at low resolution
  and high blur ([study](studies/sparse-coding-ablation.md), arm S). In an
  unanchored image the plain cells lose their labels too. Origin dots are the
  obvious second anchoring source but coded targets may not carry fiducials
  today (ADR-021, ADR-030 decision 4). Open: allow fiducials on sparse coded
  targets (validation, anchor stage taking dots when votes are insufficient),
  and measure the anchored fraction in the same sweep.

- `ALGO-032` · P3 · todo — **Unexplained 3–4 % plain-cell gap, sparse vs P1.**
  Under `projective-center` the plain cells of a sparse board have 3–4 % higher
  centre RMS than the same cells of the filled-footprint plain board P1
  (S2/P1 1.03 [1.03, 1.04], S3/P1 1.04 [1.03, 1.05]; 1.05–1.06 tilted), with
  identical ink. S and P1 differ in neighbours' code bands and in origin dots;
  the cause is untested. Open: separate the two (plain board with code-band
  neighbours vs dotted sparse), then decide whether detection should treat
  plain cells of a coded target differently.

- `ALGO-033` · P2 · todo — **Blur-gradient coefficient envelope understates
  the bias on filled-footprint cells (κ −1.3…−1.93 vs envelope −1.71).**
  The plain cells of a sparse coded target (ADR-030) are fitted with the
  coded marker's filled footprint, a plain marker with a wider stroke that
  was not part of the `BLUR_GRADIENT_COEFFICIENT` calibration. On a plain hex
  board of the footprint geometry (`center_error_model`,
  `CEM_KINDS=plain_hex,plain_hex_footprint CEM_PSFS=gauss,gauss_scatter`,
  outer radius 8.5/12/17 px, σ 0.8–3) the measured κ is −1.3 … −1.93, against
  −0.8 … −1.2 for the thin plain annulus of the same board. It exceeds the
  envelope's κ by up to 12 % in 9 of 17 cells (−1.93 vs −1.71 at 17 px,
  σ 2; −1.84 vs −1.65 at 12 px, σ 1.5; −1.86 vs −1.70 at 8.5 px, σ 1). The
  total error covariance still covers the error (χ²/dof of
  `center_error_cov()` ≤ 0.89, 97.7–100 % of markers within two total σ;
  thin annulus ≤ 0.65 and 99.5–100 %), but `center_systematic_px` alone
  understates the systematic part. Fix: widen the envelope or make it per
  marker kind (a cell's kind is known per marker since #146). Either changes
  `center_systematic_px` and confidence of existing targets, so the golden
  photometric snapshots must be re-blessed.

## API / Interface Tracking

- Rust API backlog direction: add file-oriented JSON/SVG/PNG target-generation API in `ringgrid` crate using direct board geometry args.
- Python API backlog direction: expose the same target-generation capability in `ringgrid-py` package surface (installed-package usable).
- `DetectConfig` backlog direction: internal Python caching/refactor only; no intentional public behavior changes.
- Codebook backlog direction: default profile unchanged; optional extension profile additive and opt-in.
- Proposal module direction: standalone `proposal/` module with no ringgrid-type dependencies in core API; `ProposalConfig` with unified `min_distance`; `find_ellipse_centers()` entry points; `ProposalResult` with `heatmap` field.

## Acceptance Scenarios (Attached to Tasks)

## Locked Defaults

- ID convention: keep existing `ALGO`/`INFRA` streams and add `DOCS-*` for docs-focused backlog work.
- Target-generation outputs in first milestone: JSON + SVG + PNG.
- API style for target generation: file-oriented for both Rust and Python.
- Codebook extension policy: stable base + optional extension, 16-bit only, target extension size = max feasible.
- Root README policy: user-quickstart-first with links to separate developer/performance docs.

## Historical Notes

## Done

| ID | Date | Type | Title | Notes |
|----|------|------|-------|-------|
| ALGO-027 | 2026-12-04 | algo | Plain-board anchoring under blur | Origin dots read as evidence: per-site disc fit on a local homography, normalized against equivalent empty sites (`z`), present/absent readings with stated error rates, posterior error ≤ 1e-3 with ≥ 2 present dots and every dot measured; sites clipped unlike their neighbours (glare) are not read; replaces the absolute contrast thresholds. Focus-gradient capture: 23 → 92 of 115 triad-in-view views anchored, 0 wrong; synthetic sweep 238 → 367 of 576 in view, 124 → 148 of 288 near the border, 0 wrong. The reported one-row mislabel was a pose that did not repeat between runs. Anchored plain completion now grows by rings (a board-order sweep mislabeled whole columns under strong perspective). [Study](studies/plain-anchor-dots.md). |
| ALGO-023 | 2026-12-04 | algo | Capture-wide focus-band blur-gradient correction — rejected | Superseded by the centre error model (ADR-029 amendment, [study](studies/center-error-model.md)): the blur-gradient bias is reported as an uncertainty (`center_systematic_px`, `κ(σ/R) σ ∇σ`), not corrected, since κ differs up to 2× between PSF forms and kinds. A per-image σ² field for ∇σ instead of the neighbour plane was measured on a focus-gradient capture: total χ²/dof worse above σ 3 px (5.4 / 15 against 4.9 / 11, coded) and held-out RMS 0.0751 / 0.0832 px against 0.0748 / 0.0830 (coded / plain); on synthetic linear gradients the neighbour plane already keeps the total at χ²/dof ≤ 1.8. Not adopted. |
| ALGO-022 (synthetic) | 2026-11-24 | algo/study | Exposure series and a saturation gate | `photometric_exposure_series` (gains 0.25–3, γ 1/0.8/1.25): no centre change below clipping; fits more than half masked with centre σ > 0.08 px are rejected (`InsufficientPixels`, projective centre kept): removes all 316 accepted centres > 0.5 px off (up to 2.2 px) for 136 of 131,117 good fits lost; ≥ 80 %-masked RMS 0.103 / 0.213 → 0.055 / 0.048 px (coded / plain). Real exposure series stays open. |
| ALGO-021 | 2026-11-24 | algo | Unbiased print-radii consensus and a second-order curved edge | The per-image radii were biased low by the aggregation (iteration cap, per-sample precision gate and inverse-variance weights all favoured thick-stroke fits where blur and stroke trade off): now an unweighted robust mean with a standard-error gate and a 4× iteration budget for free-radii fits. The edge model gains its second-order curvature term `Φ(z(1 − ε²/4) + ε/2)`. Thin ring r0 −1 … −2.7 % → within ±0.2 %, σ within ±0.2 %; coded hex centres improve (17 px blur 3: 0.0457 → 0.0375 px); r0 stays unidentifiable above σ ≈ 0.35 r0. See [study](studies/photometric-center.md#print-radii-and-the-curved-edge). |
| ALGO-020 | 2026-11-24 | algo/study | Moment-centre study estimator — rejected as an estimator | The projectively corrected ink centroid shows the same gradient-reversal bias as the photometric fit (−0.029 vs −0.028 px over 717 paired observations), drifts more under added blur on the sharp IPGS plate (0.022 vs 0.017 px RMS) and declines clipped or spilled patches. Kept as a `study` comparator (`PhotometricStudyOptions::moment_centers`); see [center metrology](studies/center-metrology.md). The exposure half moved to ALGO-022. |
| ALGO-017 | 2026-11-22 | algo/api | Blur as a stable photometric output | `DetectedMarker::blur`: σ (Gaussian edge width incl. pixel integration), anisotropy and their 3×3 covariance, honest for differences between markers of one image (per-image print-radii offset not included); reported for photometric centres with σ ≤ 0.25 × outer radius; replaces `PhotometricMetrics::blur_sigma_px`. |
| ALGO-018 | 2026-11-22 | algo | Fixed-gradient second photometric pass — rejected | Measured against subtracting the law `1.24·σ·∇σ` from the one-σ centre (no refit) on `blur_gradient_bias_matrix` (133 scatter-form cells, 4 seeds): residual bias 0.46 vs 0.50 of the one-σ fit's, neither removes 80 %; the refit costs 2.1–2.3× photometric time per refitted marker and up to 2.6× centre scatter in the worst cell; with the true gradient the refit leaves 0.16 and the law 0.29, so the neighbour-plane gradient estimate, not the model, is the limit; a calibration absorbs 92 % of the bias anyway. Code not kept. |
| ALGO-019 | 2026-11-22 | algo | A blur prior per marker — rejected | Closed with ALGO-018: a calibrated-focus gradient would lift the refit to ~84 % removal, at twice the fit cost, for a bias a calibration already absorbs. A caller who needs it can subtract the law `1.24·σ·∇σ` using its own focus model's ∇σ and the reported `DetectedMarker::blur.sigma_px`. |
