# Photometric Center Refinement

Edge-based centers degrade under defocus blur. Each outer and inner edge point
is the peak of a radial intensity derivative; when the blur is comparable to
the ring and code-band widths, the blurred code sectors pull every edge point
toward or away from the center depending on whether the neighbouring sector is
paper or ink. The resulting center error depends on the marker's code and on
the blur, so it does not average out across markers. The projective center
inherits it from both ellipses.

`CircleRefinementMethod::Photometric` adds a final stage, on top of
projective-center correction, that fits each marker's pixels directly with a
model of the blurred printed pattern. It is opt-in because it costs a few
milliseconds per marker. It works
for every target kind the detector supports — coded and plain markers, hex and
rect lattices, with or without origin dots: the pattern is derived from the
target definition, so all of them go through the same model.

![A coded and a plain marker from a blurred synthetic view, enlarged, with the fitted ellipses and the projective and photometric centres against the true centre](../assets/marker-zoom.png)

*The coded and the plain marker of a synthetic 30° view (blur σ 1.3 px)
whose two centre estimates disagree most; the true centre comes from the
render.*

## Model

For every pixel `x` of a patch around the marker:

```text
I(x) = B(x) - A(x) * P(u(x); sigma)
```

- `u(x)` is the board-local point (millimetres from the marker center) that
  the pixel sees. The map from board to image is the board homography,
  corrected per marker by a free translation `p` and a free 2×2 matrix `C`:
  `y = h0 + C (x - p)`, `u = H_local^-1(y)`. The marker center is imaged
  exactly at `p`, which is the reported center — no ellipse center or conic
  pencil is involved, so the result is unbiased under perspective.
- `P` is the ink coverage of what the target prints around the marker: the
  marker's ink annulus (the two stroked rings and the code band of a coded
  marker, the filled annulus of a plain one — on a sparse coded target the
  model is chosen per cell: a cell with an ID is the coded marker, every
  other cell its filled footprint), minus the **paper code sectors**
  of a coded marker's decoded codeword, plus the outer edges of the
  neighbouring markers and any origin dots nearby. It is blurred by a Gaussian
  PSF of standard deviation `sigma` with a fitted anisotropy (two more
  parameters, kept near isotropic by a weak prior), since real lenses are often
  astigmatic. Each circular edge is a normal-CDF step of its signed
  image-space distance, blurred by the PSF's width across that edge, with the
  first-order correction for edge curvature (a blurred disc appears smaller by
  `sigma^2 / (2 R)`). Code sectors are the product of a blurred radial band
  and a blurred angular indicator.
- `B` (the paper level) and `A` (paper minus ink) are affine in the image,
  absorbing vignetting and illumination gradients. Markers whose fit leaves an
  excess residual — typically next to a glare halo — are refitted with a cubic
  paper level and keep whichever fit explains the pixels better.

The fit is Levenberg–Marquardt on the pixel residuals with Huber weights.
Saturated pixels (`saturation_level`, default 250) and their 8-neighbours are
excluded. A weak prior keeps `C` near identity, which only matters when blur
erases a coded marker's code band and its in-plane rotation becomes
unobservable. A plain marker looks the same rotated about its center, so its
`C` does not fit that rotation at all: the marker keeps the board homography's
rotation, which the whole board determines. Left free, that rotation would be
held by the prior alone, and on large, tilted plain markers the solver would
creep along it for tens to hundreds of iterations.

## Printed radii

Printed boards do not always match their nominal stroke width, and a code band
modelled at the wrong radius biases the center. With `estimate_print_radii`
(default on), a first pass fits the inner radii freely on up to 16 markers —
the hole and both code-band edges of a coded marker, the inner edge of a plain
annulus (the outer edge sets the scale) — and the mean of the converged fits,
after a robust outlier cut, is used for all final fits. Too few fits, too
imprecise a mean, or a blur too wide for the ring (σ above a quarter of the
outer radius on most markers) keep the nominal radii. The estimate is reported
in `DetectionDiagnostics::photometric_print_radii_mm`.

On a sparse coded target each edge is estimated from the markers that print
it. The coded markers give the consensus when they can, and the cells without
a code take its filled footprint (their hole and outer edge are the same
printed edges). When too few coded markers are in view for a consensus (fewer
than six converged fits), the hole edge — printed by every cell — is
estimated from the cells without a code and the code band keeps its nominal
edges. On sparse crops showing 3–5 codes and printed 0.1 mm off nominal, that
took the plain cells' centre RMS from 0.018–0.049 px to 0.012–0.026 px and the
coded cells' from 0.012–0.18 px to 0.014–0.045 px (ADR-030).

## Outputs

| Output | Where |
|---|---|
| Refined center | `DetectedMarker::center` |
| Which estimator produced the center | `DetectedMarker::center_source` (`outer_ellipse`, `projective_center`, `photometric`) |
| 2×2 center covariance (px²), statistical part | `DetectedMarker::center_cov` (photometric centers only) |
| Blur-gradient systematic (px) | `DetectedMarker::center_systematic_px` (see [Error model](#error-model)) |
| Total centre error covariance, to weight by | `DetectedMarker::center_error_cov()` |
| Blur: Gaussian edge width, PSF anisotropy and their covariance | `DetectedMarker::blur` (photometric centers only, see [Blur](#blur)) |
| Fitted contrast, residual, center shift, status | `MarkerDiagnostics::photometric` |
| Homography and RANSAC statistics, refit from the refined centers | `DetectionResult::homography`, `DetectionDiagnostics::ransac` |

## Covariance

The inverse Fisher information of a pixel fit assumes the residuals are
independent from pixel to pixel. Real images break that: demosaicing,
compression and sharpening correlate sensor noise over a few pixels, and a
pattern model that does not quite match the optics leaves structured
residuals. With noise correlated over about a pixel, the independent-pixel
covariance understates the center scatter about threefold.

The reported covariance is therefore a sandwich estimate
`A^-1 J^T C J A^-1` with `C` the autocovariance of the residual noise between
pixel pairs: a white part plus a Gaussian-correlated part whose amplitude and
correlation length are fitted per marker to the residual autocovariance at
lags up to 4 px (accounting for the share of the noise the fit itself
absorbs). The model is positive semidefinite by construction, a correlated part
is used only when it is statistically significant, and with white residuals
the estimate is the inverse Fisher information. The noise statistics are taken
from the part of the residual field that is antisymmetric about the fitted
center: a misfit that is symmetric about the center (a PSF shape or a response
curve the model does not have) cannot move the center and is not mistaken for
noise.

On synthetic scenes this covariance matches the centre error against truth
(χ²/dof 1.06–1.46 for every target kind, outer radius 8.5–33 px and blur up to
a fifth of the outer radius, sharp markers included). On real captures sharp
markers scatter more than that, by about 0.0017 × the outer radius per axis on
two displayed-target captures, a part that is neither in the fit nor in the
board's print. `center_cov` therefore includes a floor of
`center_floor_rel` × the outer radius (default 0.0015) added in quadrature;
set it to 0 for synthetic images or a precision target whose floor is known
to be lower.

A fit is rejected — and the marker keeps its previous center and
`center_source` — when it does not converge, moves more than
`max_center_shift_px` (default: half the outer radius), has an implausible blur
or contrast, measures a blur above a quarter of the outer radius (`too_blurred`:
the model's validity limit, where neither σ nor the blur-gradient bias is
known), or leaves a residual more than three times the image's typical fit
residual. The reason is reported in `MarkerDiagnostics::photometric.status`;
a marker that could not be placed on the board at all reports
`no_board_position`. With the method selected, every marker has a status.

## Blur

`DetectedMarker::blur` (`BlurEstimate`) is the marker's blur as the fit
measured it: a Gaussian PSF of covariance `σ² [[1 + a, b], [b, 1 − a]]` in
image pixels — `sigma_px` = σ, `anisotropy` = `[a, b]` (`|[a, b]| ≤ 0.9`) —
and `cov`, the 3×3 covariance of `(σ, a, b)`.

It is `None` unless the photometric fit produced the centre; a fit with σ
above 0.25 × the marker's outer radius in pixels is rejected.

**What σ measures.** The Gaussian edge width including the pixel's area
integration: for a Gaussian PSF of σ_psf, `√(σ_psf² + 1/12)`. Under a
non-Gaussian PSF it is the width of the best-matching Gaussian edge, not the
PSF's second moment. Measured on synthetic scenes (σ = 2 grey-level noise;
`photometric_target_matrix`, `blur_covariance_sweep`,
`photometric_blur_exposure`, `displayed_target`), fitted σ against
`√(σ_psf² + 1/12)`:

| Condition | Bias |
|---|---|
| Gaussian PSF 0.8 / 1.5 / 3 px, outer radius 17–33 px, correct print radii | −0.2 … +0.4 % (median over cells) |
| Gaussian PSF 0.8 / 1.5 px, outer radius 8 px | −0.1 / −1.3 % (cells −4.6 … +4 %) |
| Gaussian PSF 3 px, outer radius 8 px (σ ≈ 0.4 × radius; not reported) | +18 % (cells up to +41 %) |
| Gaussian PSF 0.4 / 0.5 / 0.6 / 0.7 / 0.8 px, outer radius 18 px | −25 / −13 / −4.5 / −1.5 / −0.4 % |
| Thin or small plain rings, print radii estimated per image | −2 … −6 % |
| Pixel-snapped binary display, pitch 0.4 / 0.8 camera px | +0.9 … +1.0 / +1.6 … +3.5 % |
| Grey-level display (area coverage), pitch 0.4 / 0.8 camera px | +1.1 … +1.8 / +1.9 … +7.0 % |
| Contrast 20–160 grey levels, exposure up to a partly saturated paper | within ±0.003 px |
| 60 % of the patch masked as saturated (coded) | −1.2 % |
| Anisotropic Gaussian, axis ratio 1.8 | +1.4 … +2.2 % (against the mean second moment) |
| Gaussian core σ 1.5 + 15 % halo of σ 6 | 1.55–1.58 px: the core (second moment 2.72) |
| Uniform defocus disc of radius 3 px | 1.80–1.85 px (second moment 1.5) |

The ordering of σ across markers and its differences are reliable wherever
it is reported; its absolute scale carries a target-dependent factor of a few
percent.

**What the covariance covers.** `cov` is the same correlation-aware sandwich
as `center_cov`, restricted to `(σ, a, b)`, given the image's print radii.
Reported standard deviation over Monte-Carlo scatter of each marker's σ
across noise seeds, with the scatter taken relative to the other markers of
the same image:

| Set | Cells | Understated (< 0.8) | Overstated (> 1.25) | Median |
|---|---|---|---|---|
| Target matrix, σ ≤ 0.25 × outer radius | 294 | 0 | 7 (blur 3, contrast 80; the centre over-states there too) | 1.005 |

With print radii estimated per image (`estimate_print_radii`, the default),
all markers of an image additionally share one σ offset that `cov` does not
contain, from the error of the image's radius estimate:

| Target | Shared σ offset (sd over images) |
|---|---|
| Coded | ≈ 0.001 px |
| Plain rings | 0.008–0.05 px (largest on thin strokes and at low contrast) |

A consumer fitting blur across images should carry one offset per image, or
compare within an image. With the print radii fixed for all images the
covariance is honest across images too: with the true radii no cell of the
matrix is understated; with radii pooled over images (median of the per-image
estimates) the cells that otherwise understate report 0.96–1.15. `cov` does
not cover the PSF-model bias in the first table.

## Scope

- Every marker with a cell on the board: its lattice label, or its decoded
  ID's cell. Unlabelled markers, and a marker whose ID is not its cell's, keep
  their center (`no_board_position`). On a sparse coded target every labelled
  cell is refined, coded and plain; a view its codes cannot anchor is not
  labelled, so nothing in it is refined.
- A board homography is required; finalize's grid labeling provides it for
  coded and plain targets alike (coded views it cannot label fall back to the
  decode-anchored global filter). When a plain
  board's origin is resolved (absolute frame) the model knows every printed
  marker and origin dot; in the relative frame of an unresolved board it
  knows the labelled markers only, so an undetected neighbour or an origin dot
  next to a marker is not modelled there.
- With a `PixelMapper`, the local board-to-image map is fitted through the
  mapper.
- The stage is the pipeline's last: it runs once per detection call, on the
  finished result — after every pass, scale tier and adaptive candidate — so
  adaptive detection does not pay for it per candidate.
- After refinement the result's homography and its RANSAC statistics are refit
  from the centers now in the result (refined and unrefined markers alike),
  with the same final-homography step finalize ends with: the refit is kept
  when it reprojects the centers better than the homography finalize fitted.
- An accepted fit sets the marker's `confidence` from its total centre error
  (`center_error_cov()`, see [Error model](#error-model)) in place of the edge
  fit's rim coverage, inner-edge agreement and edge sharpness, at 0.03 px per
  axis for one half (see
  [`DetectedMarker::confidence`](../output-types/detected-marker.md)), so a
  confidence cut keeps markers of similar precision across a defocused image
  rather than every sharp one and no blurred one.
- Geometric verification runs after this stage, on the refined centers,
  against the homography that best fits the photometric centers; finalize
  skips it for this configuration (see
  [Detection Quality & Rejection](../detection-quality.md)).

## Error model

The error of a photometric centre has two parts:

- **statistical**, `center_cov`: noise and model misfit seen by the fit,
  plus the floor above — independent from marker to marker;
- **systematic**, `center_systematic_px` (`b`): when the blur changes across
  a marker (a tilted board, a tilted-focus camera), the fit, which uses one
  PSF width per marker, places the centre towards the sharper side by about
  `b = κ · σ · ∇σ` px (`σ` the fitted blur, `∇σ` the gradient of a plane
  through the fitted blur of the marker and its 8 nearest accepted
  neighbours, px per px). It is correlated between neighbours.

`κ` depends on the blur relative to the marker (`σ / R`, `R` the outer
radius in pixels), the target kind and the PSF's shape (Gaussian or a
defocus disc; a blur that scatters or gathers light). The detector uses one
conservative envelope over all of them:

| σ / R | 0.025 | 0.075 | 0.15 | 0.19 | 0.25 |
|---|---:|---:|---:|---:|---:|
| κ | −3.0 | −2.0 | −1.5 | −1.4 | −1.85 |

(linear between the points, held beyond them). Measured coefficients run
from −0.15 (large coded markers, gathered blur) to −3.0 (small plain rings),
so `b` is an upper bound on the size of the bias, not a correction: it is an
uncertainty to add, `center_cov + b bᵀ`, which
`DetectedMarker::center_error_cov()` returns. Weight a calibration by it. On
synthetic scenes with a blur gradient (three target kinds, outer radius
8.5–33 px, Gaussian and disc PSFs) the total has χ²/dof ≤ 1.8 in every cell
against up to 9.5 for `center_cov` alone, and covers the along-gradient
error within two sigma for 91–100 % of the markers (73 % in one four-marker
cell at the validity limit). `b` is `None` when fewer than 4 neighbouring
fits determine the plane.

A calibration absorbs most of the bias anyway (92 % on six tilted-focus
cameras, ADR-022). On a real focus-gradient capture the total keeps the
statistical part honest (white χ²/dof 0.7–1.3 below σ 4 px on coded markers)
and the systematic one has the right sign; near the validity limit the real
bias was 1.3–5× larger than this bound — a limit of the PSF model.

## Accuracy

**Synthetic blur benchmark** (`crates/ringgrid/tests/blur_center_accuracy.rs`,
from [`docs/studies/center-precision.md`](https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/studies/center-precision.md#synthetic-accuracy-under-blur)):
720×540 frames of the default hex board printed with 0.84 mm strokes (a
1.15 mm code band), detected with `detect_adaptive`; ≈33 px markers, tilts
0/20/30°, an illumination gradient, a saturated glare blob and σ = 2
grey-level noise. Center RMS / p95 over decoded markers, px:

| blur σ | contrast | projective-center | photometric |
|---:|---:|---:|---:|
| 0.8 | 40 | 0.485 / 0.559 | 0.013 / 0.023 |
| 1.5 | 40 | 0.449 / 0.693 | 0.022 / 0.038 |
| 0.8 | 80 | 0.614 / 0.924 | 0.008 / 0.014 |
| 1.5 | 80 | 0.715 / 1.095 | 0.013 / 0.022 |
| 2.5 | 80 | 0.600 / 1.118 | 0.028 / 0.052 |
| 3.0 | 80 | 0.736 / 1.387 | 0.040 / 0.073 |

Decoded counts are identical for every method (the photometric stage runs
after detection). At 40 grey levels and blur ≥ 2.5, and at blur 4 for any
contrast, the decoder loses or mis-decodes most markers for every method.

**Every target kind** (`crates/ringgrid/tests/photometric_target_matrix.rs`):
seven kinds — coded hex/rect, plain hex/rect with and without origin dots, a
thin plain ring — at marker outer radius 8/17/33 px, blur 0.8/1.5/3, contrast
40/80 and tilt 0/20/30°. For 17–33 px markers the photometric RMS is
0.012–0.016 px (median over cells) and at most 0.045 px for every kind except
one detection-limited coded-rect cell; the projective center errs by
0.05–1.3 px.

**Real images** (ADR-022): a precision plain plate,
58 × 58 rings on a rect 2 mm lattice (outer radius 0.8 mm, inner 0.4 mm,
origin dots), 2 cameras × 28 views, 2048 × 1536, rings 80–120 px across,
fitted blur σ 0.8–6 px; `detect_adaptive`, 6356 reported markers. Every one of
them gets a photometric center, and the smooth-fit residual over every
accepted marker is 0.0163 px (6210 markers). The smooth-fit residual is, per
image, the leave-one-out residual of the photometric centers against a
degree-4 polynomial from board to image, pooled over the 43 images with ≥ 25
markers accepted both with a free and with a constrained ring rotation: a
consistency measure, not an error against ground truth.

**Cost.** About 6–15 ms per fit in release, two passes when print radii are
estimated — the reason the method is opt-in rather than the default.

The per-kind tables, Monte-Carlo covariance checks and the model-misfit study
are in the
[photometric centre study](https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/studies/center-precision.md)
behind
[ADR-022](https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/decisions/022-photometric-center-refinement.md).

## Configuration

```rust
use ringgrid::{CircleRefinementMethod, DetectConfig, Detector, TargetLayout};

let mut config = DetectConfig::from_target(TargetLayout::default_hex());
config.circle_refinement = CircleRefinementMethod::Photometric;
config.advanced.photometric.saturation_level = 250;
let detector = Detector::with_config(config);
# let _ = detector;
```

See [`PhotometricConfig`](../configuration/sub-configs.md#photometricconfig)
for every field.

**Source:** `crates/ringgrid/src/ring/photometric_center.rs`,
`crates/ringgrid/src/detector/photometric_refine.rs`
