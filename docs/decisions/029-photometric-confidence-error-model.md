# ADR-029: Error Model and Confidence of a Photometric Centre

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-022](022-photometric-center-refinement.md) (the fit),
  [ADR-024](024-fail-closed-finalize.md) (confidence of edge-fitted centres,
  `min_confidence`)
- **Evidence:** [centre precision](../studies/center-precision.md#photometric-confidence),
  [centre error model](../studies/center-precision.md#centre-error-model)

## Context

A consumer weights photometric centres by what the detector reports, and cuts
imprecise ones with a confidence threshold. Both need the predicted error of a
centre, on sharp and on blurred markers, for every target kind. Measured:

1. **The fit's covariance alone is short on sharp real markers.** On a
   focus-gradient capture (six cameras, a displayed coded hex and a plain rect
   target) sharp centres scatter 2.5× (coded) / 1.6× (plain) more than the
   sandwich covariance states. Synthetic sharp centres are honest without
   help (χ²/dof 1.06–1.46, σ 0.6–4 px, R 8.5–33 px), so neither the sandwich
   nor pixel sampling of the model is short; the excess is ≈ 0.0017 R per
   axis on both kinds, under 6 % of it shared by one physical marker across
   six cameras (so not the print), cause not identified.
2. **A blur gradient biases the centre and the covariance cannot see it.** A
   fit with one PSF width lands toward the sharper side by `b = κ σ ∇σ`
   (blur σ, gradient `∇σ`), common to the whole marker. Under a focus gradient
   the error grows faster with blur than σ.
3. **Beyond σ ≈ 0.25 R** σ itself is misestimated (+18 … +41 % at 0.375 R)
   and κ is unmeasured; such centres are 0.3–0.7 px off at a stated 0.16 px.
4. **A confidence on a 0.1 px precision scale does not rank photometric
   centres.** Centre errors are small (median 0.013 px), so the factor sits at
   0.93–0.99 for nearly every centre and the confidence ranks the edge sampler
   and the ring size instead.

## Decision

1. **Floor.** `center_cov` adds `(center_floor_rel · R)²` to each diagonal
   element (`PhotometricConfig::center_floor_rel`, default 0.0015; `R` the
   outer radius in px): an empirical constant, scaled with the marker; set it
   to 0 for synthetic images or a precision target.
2. **Systematic output.** `DetectedMarker::center_systematic_px:
   Option<[f64; 2]>` is `b = κ(σ/R) σ ∇σ`, `σ` the fitted PSF width and `∇σ`
   the image gradient of the least-squares plane through the fitted blur of the
   marker and its 8 nearest accepted neighbours
   (`photometric_refine::attach_blur_gradient_bias`; none with fewer than 4
   accepted fits or a degenerate neighbourhood).
   `DetectedMarker::center_error_cov()` returns `center_cov + b bᵀ`.
3. **κ law.** A piecewise-linear envelope in `σ/R` through (0.025, −3.0),
   (0.075, −2.0), (0.15, −1.5), (0.19, −1.4), (0.25, −1.85), held beyond the
   ends — a conservative bound over coded and plain kinds, Gaussian and disc
   PSFs, scatter and gather forms, derived against the stage's own σ and
   neighbour plane. With it the total has χ²/dof ≤ 1.78 on all 206 synthetic
   gradient cells and covers the along-gradient error in all but two cells at
   the limit.
4. **Fail closed.** A fit with σ > 0.25 R is rejected
   (`PhotometricStatus::TooBlurred`) and the marker keeps its previous centre.
   A marker whose edge-fitted confidence is then below `min_confidence` is not
   reported (2 % of coded and 12 % of plain markers on the focus-gradient
   capture, all from its blurred band).
5. **Confidence.** An accepted photometric centre's support is its precision
   `1/(1 + σ_eff / 0.03 px)` with `σ_eff = √(tr(center_error_cov()) / 2)` (per
   axis). Confidence = evidence × outer fit × precision × border; edge
   sharpness, rim coverage and inner-edge agreement are not factors of a
   photometric centre's confidence (the fit models the PSF width, and the
   blur-dependent error is in `σ_eff`). Edge-fitted centres keep ADR-024's
   confidence. The fall-off `1/(1 + σ/s)` with `s = 0.03 px` spans the errors
   photometric centres have (0.01 px → 0.75, 0.03 → 0.5, 0.1 → 0.23) and
   reaches the default `min_confidence` (0.03) at a ~1 px predicted error,
   where the edge-fitted confidence drops centres too.

### Alternatives rejected

Measurements in the
[study](../studies/center-precision.md#centre-error-model).

- **Correct the centre by `b` instead of reporting it** — κ differs up to 2×
  between PSF forms and target kinds, so a correction is wrong by as much where
  it is applied, and a calibration absorbs most of the bias anyway
  ([ADR-022](022-photometric-center-refinement.md)).
- **Release centres beyond 0.25 R with an inflated covariance** — σ and κ are
  unmeasured there, so any inflation would be invented.
- **A capture-wide σ² field for `∇σ`** — no gain on synthetic linear
  gradients; on the real capture a worse total χ²/dof above σ 3 px (coded 5.4 /
  15 against 4.9 / 11) and held-out RMS 0.0751 / 0.0832 px against 0.0748 /
  0.0830 (coded / plain).
- **Fix the floor at the source** — it is not in the fit and not in the print.
- **Inflate the covariance by a fitted factor** — the fit gives 0.74 on
  synthetic data and a constant factor does not change ranking; fitting the
  real-data floor would tune the model to one display.
- **Fit κ and the bias coefficient together** — worse held-out ranking,
  dominated by a few large errors.
- **The squared fall-off `1/(1 + (σ/s)²)`** — ranks errors alike (held-out AUC
  for errors beyond 0.05 px 0.922 vs 0.917) but drops 5.3 % of the rtv3d
  photometric centres (heavily blurred, σ ≈ 0.1–0.2 px) at the default floor,
  the linear one 0.24 %.
- **Model the display / lens geometry in the confidence** — a property of the
  target and camera, not of a centre estimate.

## Consequences

- Weights from `center_error_cov()` are honest on sharp and blurred markers;
  held-out calibration on the focus-gradient capture with them is 0.0748 px
  coded / 0.0830 px plain, against 0.0737 / 0.0834 for a σ < 2 px cut (same
  marker set): honest without losing the gain of a cut.
- A confidence cut keeps blurred markers whose centres are as good as sharp
  ones instead of dropping every blurred marker.
- `confidence` of sharp markers is lowered by the floor (≈ −0.2 on synthetic
  goldens, ≈ −0.03 on the real ones).
- Near the validity limit (σ/R 0.2–0.25) the real blur-gradient bias is
  1.3–5× the bound (backlog ALGO-026); consumers can cut σ/R > 0.2.

## Affected Modules

- `detector/marker_build.rs` — `marker_confidence`, `center_error_cov`,
  `MarkerRecord::center_systematic_px`, `PhotometricStatus::TooBlurred`
- `detector/photometric_refine.rs` — `attach_blur_gradient_bias`,
  `blur_gradient_coefficient`, `judge`, the floor
- `detector/config/stages.rs` — `PhotometricConfig::center_floor_rel`
- `pipeline/result.rs` — `DetectedMarker::{confidence, center_cov,
  center_systematic_px, center_error_cov}`
- tests `center_error_model.rs`, `blur_gradient.rs`,
  `precision_audit.rs` (`RINGGRID_PRECISION_REFINE`)
