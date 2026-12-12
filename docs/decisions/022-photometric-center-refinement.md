# ADR-022: Photometric Center Refinement Under Defocus Blur

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-029](029-photometric-confidence-error-model.md) (confidence
  and error model of a photometric centre),
  [ADR-030](030-sparse-coded-targets.md#photometric-refinement) (per-cell model
  on sparse coded targets)
- **Evidence:** [centre precision](../studies/center-precision.md)

## Context

Edge-based centres degrade badly under defocus blur: on synthetic 33 px
markers the projective centre scatters by 0.45–0.74 px RMS at every blur level
from 0.8 to 3.0 px. The dominant mechanism is the code band: the blurred paper
sectors move each ray's edge point in or out depending on the neighbouring
sector's bit, a code- and blur-dependent offset that does not average out
across markers and that every edge-based estimator shares. Printed boards also
do not necessarily follow the nominal stroke width, so a model of the code band
must use the printed radii
([study](../studies/center-precision.md#why-edge-based-centres-fail-under-blur)).

## Decision

`CircleRefinementMethod::Photometric` (opt-in): after the normal pipeline,
every marker with a cell on the board (its lattice label, or its ID's cell; any
lattice) in a result with a board homography is re-fitted from its pixels with
a model of the blurred printed pattern (`ring/photometric_center.rs`, stage in
`detector/photometric_refine.rs`; full specification in the
[study](../studies/center-precision.md#the-fitted-model)):

- **One model for every target kind.** Ink coverage is derived from the
  target definition: the marker's annulus, a coded marker's code sectors, the
  neighbours' outer edges and the origin dots within reach, chosen per cell.
  A cell that carries an ID is the coded marker; every other cell (all cells of
  a plain target, the cells without a code of a sparse coded one) is the
  filled footprint of the coded marker's radii — a plain marker is the coded
  one without a code band. A marker whose ID is not its cell's is not fitted.
- **Local map.** The board homography, corrected per marker by a free
  translation `p` (the reported centre) and a free 2×2 matrix `C`.
- **Plain markers keep the homography's rotation.** A plain annulus looks the
  same rotated about its centre, so with `C` fully free Levenberg–Marquardt
  creeps along that flat valley and drags the centre. A plain marker's `C` is
  fitted in the three-dimensional complement of the rotation generator
  (`CBasis`); coded markers keep all four directions
  ([study](../studies/center-precision.md#plain-markers-keep-the-homographys-rotation)).
- **PSF and photometry.** A fitted Gaussian PSF with an anisotropy; affine
  paper level and contrast, with a cubic retry for glare halos;
  Levenberg–Marquardt with Huber weights, saturated pixels masked.
- **Edges.** Every edge is a Gaussian-blurred step with the circular edge's
  curvature to second order in `σ/R`
  ([study](../studies/center-precision.md#print-radii-and-the-curved-edge)).
- **Print radii per image.** Estimated from free-radii fits of ≤ 16 markers,
  on by default, as the unweighted mean after a robust outlier cut (precision
  weights favour thick-stroke fits where blur and stroke width trade off).
  Each edge is estimated from the markers that print it: the coded markers'
  consensus when there is one (the cells without a code take its footprint),
  else the hole edge from the cells without a code, the code band nominal.
  Priors and gates are fractions of the outer radius `r3`.
- **Gates.** Convergence, shift, σ, contrast, residual, and saturation (a patch
  more than half masked whose centre σ exceeds 0.08 px,
  [study](../studies/center-precision.md#saturation-gate)); a rejected fit
  keeps the previous centre.
- **Reported provenance.** Every marker reports `center_source`; with the
  method selected a marker the stage cannot place reports
  `no_board_position`, never a silent unrefined centre.
- **Covariance under correlated residuals.** Under noise correlated over
  ~1 px the inverse Fisher information reports 0.29–0.38× the Monte-Carlo
  centre scatter, so the centre covariance is a sandwich with a residual
  noise autocovariance `C(d) = w δ(d) + c exp(−|d|²/2ℓ²)`, fitted on the
  residual part antisymmetric about the fitted centre
  ([study](../studies/center-precision.md#covariance-under-correlated-residuals)).
- **Blur is a reported measurement.** Each photometric centre reports the blur
  the fit measured (`DetectedMarker::blur`: σ as the Gaussian edge width
  including pixel integration, the PSF anisotropy, and their 3×3 covariance
  from the same sandwich), for use as a focus observation. The covariance is
  stated for differences between markers of one image: with print radii
  estimated per image, all markers of an image share one further σ offset it
  does not contain. A fit with σ above a quarter of the outer radius is
  rejected ([ADR-029](029-photometric-confidence-error-model.md)).
- **Homography refit.** The result homography and its RANSAC statistics are
  refit from the refined centres (finalize's final-H step) after the stage.

### Alternatives rejected

- **Iterated ray sampling with a sub-pixel edge** — keeps the code-dependent
  edge shift ([study](../studies/center-precision.md#model-alternatives)).
- **Rendering + convolution** — an order of magnitude slower for a bias
  already below 0.03 px at blur 4 px.
- **Quadratic paper level by default** — costs precision on clean markers;
  used only through the cubic retry.
- **Default on** — ≈ 2.5–6 ms per fit in release at a 20 px outer radius,
  10–26 ms at 45 px ([performance](../performance.md#photometric-stage)).
- **Parallel models per target kind** — one derived pattern covers every kind.
- **Isotropic PSF only** — kept as the special case of the anisotropic one.
- **Tapered ACF or cross-product HAC covariance** — ill-conditioned; 0.74 of
  the scatter on correlated noise.
- **Plain rotation held by a larger iteration cap, a looser convergence test
  or a stiff rotation prior** — slower, or accepts centres still moving.
- **A blur gradient across each marker** (two more parameters) — removes about
  90 % of the synthetic bias, but the calibrated residual of six tilted-focus
  cameras does not move: the calibration takes up 92 % of the bias
  ([study](../studies/center-precision.md#blur-gradient-across-a-marker)).
- **A fixed-gradient second pass** — 0.46 of the one-σ bias left against 0.50
  for the law `1.24·σ·∇σ` alone, at 2.1–2.3× the time.
- **Fixed print radii pooled over training captures** — no centre gain over
  the per-image radii (identical gradient-reversal bias, equal or larger blur
  drift on sharp real controls), and per-image radii already remove the blur
  bias of a mis-printed stroke
  ([study](../studies/center-precision.md#paired-metrology-on-real-controls)).
- **The projectively corrected ink moment** — the same gradient-reversal bias
  as the fit (−0.029 vs −0.028 px), more blur drift on the sharp plate and
  fewer markers measurable; kept as a `study` comparator.

## Consequences

- **+** Centre error drops by an order of magnitude on the synthetic
  benchmark ([study](../studies/center-precision.md#synthetic-accuracy-under-blur));
  detection and decoding are unchanged (post-stage).
- **+** Per-marker centre covariance, fitted blur and fit status for
  downstream weighting; detector gross errors (a projective centre several px
  off) are repaired when the photometric fit lands within the shift gate with
  a good residual.
- **−** A few ms per fitted marker (two passes when print radii are
  estimated); the fits run in parallel with the `parallel` feature.
- **−** The covariance covers spatially correlated noise and centrally
  symmetric misfit, not a bias common to the marker. Asymmetric misfit — a
  coded marker's sector corners under a non-Gaussian PSF — makes it
  conservative (1.4–2.1× the scatter on coded markers under anisotropic or
  disc PSFs).
- **−** In the relative frame of a plain board without a resolved origin an
  undetected neighbour or a nearby origin dot is not modelled.

## Affected Modules

`ring/photometric_center.rs`, `ring/photometric_center/`,
`detector/photometric_refine.rs`, `detector/photometric_refine/`,
`detector/config/stages.rs`, `detector/{marker_build,center_correction}.rs`,
`pipeline/{photometric,result,run}.rs`; tests
`photometric_target_matrix.rs`, `blur_center_accuracy.rs`,
`support/blur_scene.rs`.
