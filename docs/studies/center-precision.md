# Centre precision

How precisely does ringgrid locate a marker centre, how honest is the error it
reports, and what does the marker geometry (coded, plain, sparse) cost? This is
the evidence behind [ADR-022](../decisions/022-photometric-center-refinement.md)
(photometric refinement), [ADR-029](../decisions/029-photometric-confidence-error-model.md)
(error model and confidence) and the precision half of
[ADR-030](../decisions/030-sparse-coded-targets.md) (sparse coded targets).

The estimand is the image of the physical marker centre in the input pixel
frame; integer coordinates are pixel centres, and a signed error is estimated
minus reference position. Code: `ring/photometric_center.rs` (the fit),
`detector/photometric_refine.rs` (the stage),
`DetectedMarker::{center_cov, center_systematic_px, center_error_cov, blur}`.

## Reproduce

All from the repository root, release builds. Tests marked `#[ignore]` run
with `-- --ignored --nocapture`.

```sh
# Synthetic accuracy under blur (blur_center_benchmark)
BLUR_BENCH_CONTRAST=80 cargo test --release -p ringgrid --test blur_center_accuracy \
  -- --ignored --nocapture --test-threads 1 blur_center_benchmark

# Every target kind, model misfit, scale (photometric_target_matrix,
# photometric_misfit_matrix, photometric_scale_matrix); the default run checks
# one medium cell per kind
cargo test --release -p ringgrid --test photometric_target_matrix -- --ignored --nocapture

# Exposure series and the saturation gate (≈ 80 s with MATRIX_THREADS=12)
cargo test --release -p ringgrid --test photometric_target_matrix \
  photometric_exposure_series -- --ignored --nocapture

# Blur-gradient bias and the confidence study
cargo test --release -p ringgrid --test blur_gradient -- --ignored --nocapture

# Centre error model matrix (≈ 20 min on 12 threads); CEM_FLOOR=0 for the fit alone
CEM_FLOOR=0 CEM_SIGMAS=0.6,0.8,1,1.5,2,2.5,3,4 CEM_CSV=/tmp/cem.csv \
  cargo test --release -p ringgrid --test center_error_model -- --ignored --nocapture

# Paired metrology: synthetic matrix (study feature) and real controls (private data)
export CENTER_MATRIX_OUT="$PWD/tools/out/center_metrology/synthetic_independent_final.jsonl"
cargo test --release -p ringgrid --features study --test center_metrology_matrix -- --ignored --nocapture
cargo build --release -p ringgrid --features cli,study --example metrology_frame
.venv/bin/python tools/metrology_real.py --jobs 6
.venv/bin/python tools/score_center_metrology.py "$CENTER_MATRIX_OUT" \
  tools/out/center_metrology/real/observations.jsonl \
  --out tools/out/center_metrology/paired.json

# Coded vs plain vs sparse markers (≈ 5 min on 12 cores)
cargo build --release -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_coding_ablation.py --out_dir tools/out/coding_ablation --n_images 10
# writes tools/out/coding_ablation/{results.json,tables.md}; tools/out/ is gitignored

# Photometric confidence on rtv3d (private data)
cargo run --release -p ringgrid-cli --example photometric_confidence_dump -- --out dump.jsonl <strips>
.venv/bin/python tools/rtv3d_confidence_report.py dump.jsonl --display
```

`CENTER_MATRIX_FULL=1` expands the paired synthetic sweep; `tools/metrology_real.py
--captures-per-split 0` uses every eligible capture. The real controls read the
private IPGS plate, a three-camera ring-grid dataset and the rtv3d strips under
`data/rtv3d_0` (gitignored). The ablation is deterministic (fixed seeds): every
number in [Coded vs plain markers](#coded-vs-plain-markers) reproduces exactly,
and `tables.md` holds the per-condition tables summarised here.

## Why edge-based centres fail under blur

On synthetic 33 px markers (σ = 2 noise, 40–80 grey levels of contrast, 0–30°
tilt, illumination gradient, glare blob) the projective centre scatters by
0.45–0.74 px RMS at every blur level from 0.8 to 3.0 px, and the outer-ellipse
centre is no better. The dominant mechanism is the code band: once the PSF is
comparable to the ring and code-band widths, the blurred paper sectors move
each ray's edge point (the argmax of a radial derivative) in or out depending
on the neighbouring sector's bit, so the ellipse centre gets a code- and
blur-dependent offset that does not average out across markers. The two-conic
projective centre inherits it from both ellipses. Smaller contributors: the
argmax on a 0.5 px grid without sub-sample interpolation, rays cast from the
integer proposal, and an algebraic ellipse fit.

Printed boards do not necessarily follow the nominal stroke width. A board
printed with 0.84 mm strokes (code band 1.15 mm) instead of the nominal
1.152 mm (code band 0.45 mm) decodes fine with the nominal layout, but any
model of the code band must use the printed radii.

## The fitted model

- **Local map**: the board homography (through the mapper when present),
  corrected per marker by a free translation `p` and a free 2×2 matrix `C`
  (three free directions for a plain marker, see
  [below](#plain-markers-keep-the-homographys-rotation)); the reported centre
  is `p`, the image of the ring centre.
- **Ink coverage** derived from the target definition: the marker's ink
  annulus `[r0, r3]` (coded: the two stroked rings and the code band; plain:
  the filled annulus), minus the paper sectors of a coded marker's codeword in
  `[r1, r2]`, plus ink discs for the neighbouring markers' outer edges and the
  origin dots, each within reach of the patch whatever the lattice (hex, rect
  including diagonals).
- **PSF**: a fitted Gaussian of σ with an anisotropy `[a, b]` (covariance
  `σ² [[1+a, b], [b, 1−a]]`, weak prior σ 0.5, |[a,b]| ≤ 0.9). Every edge is a
  normal-CDF step of its signed image-space distance, blurred by the PSF's
  width across that edge, with a second-order curvature correction
  ([print radii](#print-radii-and-the-curved-edge)); code sectors are separable
  radial × angular steps.
- **Photometry**: affine paper level and affine contrast; markers whose fit
  residual exceeds 1.5× the image median are retried with a cubic paper level,
  adopted only if it lowers the residual σ below 0.85× (glare halos).
- **Solver**: Levenberg–Marquardt with Huber weights, saturated pixels masked.
- **Covariance**: the sampling covariance of the regularized estimator,
  `A⁻¹ JᵀW^½ C W^½J A⁻¹` with `A = JᵀWJ + s²P` and `C` the residual noise
  autocovariance over pixel lags ([below](#covariance-under-correlated-residuals)).
- **Print radii** estimated per image from free-radii fits of ≤ 16 markers (the
  plain mean of the converged fits within 4 robust σ of their median, accepted
  when its standard error is ≤ 0.008 `r3` and most fits' σ is within the
  measured blur range), on by default: `r0..r2` for coded markers, `r0` for
  plain ones (`r3` is the scale reference); priors and gates are fractions of
  `r3`. Free-radii fits get four times the centre-fit iteration budget.
- **Gates**: convergence, shift ≤ half the outer radius, plausible σ and
  contrast, residual ≤ 3× the image median, σ ≤ 0.25 R, and a patch more than
  half saturated only with a centre σ ≤ 0.08 px
  ([saturation gate](#saturation-gate)); a rejected fit keeps the previous
  centre.
- **Board frame**: a marker's cell (its label; its ID's cell when it has no
  label) gives `cell_xy_mm`, every printed cell and origin dot modelled; an
  unanchored plain target uses the assignment-frame position of the label,
  only the labelled markers modelled (the frame does not know the board's
  extent or where the dots are).

## Synthetic accuracy under blur

`blur_center_accuracy.rs` (scenes in `tests/support/blur_scene.rs`): 720×540
frames of the default hex board printed with 0.84 mm strokes (a 1.15 mm code
band, as real prints can have), nominal detector config, `detect_adaptive`,
≈ 33 px markers, 6 frames per cell (tilts 0/20/30°), an illumination gradient,
a saturated glare blob and σ = 2 noise. Centre RMS / p95 over decoded markers
(px):

| blur σ | contrast | projective-center | photometric |
|---:|---:|---:|---:|
| 0.8 | 40 | 0.485 / 0.559 | 0.013 / 0.023 |
| 1.5 | 40 | 0.449 / 0.693 | 0.022 / 0.038 |
| 0.8 | 80 | 0.614 / 0.924 | 0.008 / 0.014 |
| 1.5 | 80 | 0.715 / 1.095 | 0.013 / 0.022 |
| 2.5 | 80 | 0.600 / 1.118 | 0.028 / 0.052 |
| 3.0 | 80 | 0.736 / 1.387 | 0.040 / 0.073 |

Decoded counts are identical for every method (the stage runs after
detection). At 40 grey levels and blur ≥ 2.5, and at blur 4 for any contrast,
the decoder loses or mis-decodes most markers for every method. The fitter
itself, seeded near the truth, stays below 0.03 px noise-free bias at blur 4.
Monte-Carlo, reported / empirical centre σ: single marker (120 noise seeds,
σ = 2, contrast 40) 0.99 at blur 1, 0.95 at blur 3; whole scenes (30 noise
seeds, `scene_covariance_monte_carlo`) 0.995 / 0.989 / 0.964 at blur
0.8 / 1.5 / 3.0, per-marker ratio p10–p90 0.87–1.16. Against ground truth the
error is 1.1–1.7× the reported σ (model bias, glare halos).

### Every target kind

`photometric_target_matrix.rs`. Kinds: coded hex (8 mm pitch, wide code band),
coded rect (14 mm, band 3.7–5.1 mm), plain hex with and without origin dots
(4.8/2.4 mm annulus), plain rect with and without dots (5.6/2.8 mm), plain rect
with a thin 1 mm annulus; each detected with its own target. 720×540, clean
illumination gradient, σ = 2 noise, no glare; 6 noise seeds per cell; marker
outer radius 8/17/33 px × blur 0.8/1.5/3 × contrast 40/80 × tilt 0/20/30°.
Medium and large markers (17 and 33 px), blur ≤ 3, cells where markers are
detected:

| kind | projective RMS | photometric RMS median / max | scatter ratio |
|---|---|---|---|
| coded hex | 0.07–0.87 | 0.012 / 0.045 | 0.91–1.61 |
| coded rect | 0.06–0.82 | 0.012 / 0.246 | 0.81–1.59 |
| plain hex, dots | 0.06–0.87 | 0.016 / 0.034 | 0.95–1.38 |
| plain hex, no dots | 0.06–1.29 | 0.016 / 0.042 | 0.95–1.24 |
| plain rect, dots | 0.05–0.88 | 0.015 / 0.024 | 0.94–1.55 |
| plain rect, no dots | 0.05–1.12 | 0.015 / 0.024 | 0.94–1.53 |
| plain rect, thin | 0.07–0.59 | 0.014 / 0.028 | 0.97–1.43 |

Cells outside the acceptance (RMS ≤ 0.05 px, scatter ratio 0.8–1.25):

- coded rect, 17 px, blur 3, contrast 80, 20°: RMS 0.246 — the decoder finds 48
  of 144 markers with one wrong ID; a few markers at the detection limit carry
  > 1 px errors.
- coded, blur 3 (17 and 33 px): scatter ratio 1.27–1.61; the model's own
  approximation of the blurred sector corners leaves an asymmetric residual
  (bias 0.008–0.039 px), which the covariance treats as noise — conservative
  against the scatter; against the truth the ratio is 0.68–1.45.
- plain, blur 3 and thin rings at 33 px with tilt: scatter ratio up to
  1.38–1.55 (conservative); independent of the board raster density (600 vs
  2400 dpi identical).
- Small markers (8 px): RMS 0.018–0.054 px at blur ≤ 1.5, 0.13–0.14 px for
  plain markers at blur 3 (the 2 px-wide annulus is blurred to a blob); the
  coded decoder loses most markers at blur ≥ 1.5. Scatter ratio 1.00–1.18.
- No photometric centres where detection fails: contrast 40 at blur 3 for
  coded and plain rect kinds, some large tilted partial plain-hex views (grid
  labelling), the thin ring at 8 px and contrast 40.

### Model misfit and the reported covariance

`photometric_misfit_matrix` (17 px, blur 1.5, contrast 80, 20°): reported σ
over Monte-Carlo scatter, white-noise (inverse Fisher) covariance → the
sandwich covariance; bias = RMS of the seed-mean error.

| scene effect | coded hex | coded rect | plain kinds (range) |
|---|---|---|---|
| none | 0.99 → 1.06 | 1.00 → 1.08 | 1.01–1.07 |
| anisotropic PSF, ratio 1.8 | 1.42 → 1.80 | 1.72 → 2.09 | 1.02–1.08 |
| Gaussian + 15 % halo | 1.00 → 1.09 | 1.02 → 1.19 | 1.02–1.17 |
| disc PSF | 1.11 → 1.44 | 1.14 → 1.47 | 1.02–1.09 |
| gamma 0.8 | 0.98 → 1.05 | 1.00 → 1.09 | 1.01–1.06 |
| noise correlated over 1 px | 0.34 → 0.99 | 0.35 → 1.02 | 0.99–1.04 (white: 0.33–0.38) |
| anisotropic + gamma + correlated noise | 0.72 → 1.19 | 0.84 → 1.30 | 1.00–1.02 |

Bias stays ≤ 0.015 px in every misfit cell; reported σ over error against the
truth is 0.86–1.68 (coded) and 0.95–1.07 (plain). Fitter-level Monte-Carlo
(`monte_carlo` unit tests, 120 seeds, coded and plain): white noise 0.94–1.05,
noise correlated over 1 px 0.95–0.97 (white-noise covariance 0.29–0.32).

### Covariance under correlated residuals

The inverse Fisher information assumes independent pixel residuals. With
sensor noise correlated over ~1 px (Gaussian-filtered white noise of σ 1 px, as
demosaicing produces) it reports 0.29–0.38× the Monte-Carlo centre scatter on
every target kind. The covariance is therefore a sandwich with a residual noise
autocovariance `C(d) = w δ(d) + c exp(−|d|²/2ℓ²)`:

- `(w, c)` by non-negative least squares on the residual lag statistics at
  lags |d|∞ ≤ 4 px, for `ℓ` on a grid 0.4–4.8 px. The fit absorbs part of the
  noise (`e = (I−H)ε`): exactly `w(p δ − h)` for the white part, and
  `c(g p − G h)` for the correlated part when `H` is smooth over `ℓ`, with
  `h(d) = Σ_x H_{x,x+d}` computed from a Cholesky factor of `A⁻¹`. Without this
  correction the estimate stays ~20 % low (the background and contrast terms
  absorb the low-frequency part of the noise).
- `c` is used only when it exceeds 3 standard errors; otherwise the
  non-negativity constraint turns sampling noise into a positive correlation
  that a long `ℓ` integrates into a large inflation (1.25–1.35 on white noise
  at blur 3).
- PSD by construction (nugget plus Gaussian kernel), so no lag taper; the
  window is 3ℓ (≤ 16 px, ≤ a third of the patch).
- The statistics come from the part of the residual field antisymmetric about
  the fitted centre (reflection through the nearest half-pixel). A misfit
  symmetric about the centre — a PSF shape or response curve the model lacks,
  on a centrally symmetric marker — cannot move the centre; the
  symmetric-residual version inflates plain markers' σ by 1.2–2× under such
  misfits while their scatter and error stay at the noise level.
- No prior term in the middle of the sandwich: where a direction the data
  barely constrain (the in-plane rotation of a plain ring under perspective)
  couples into `p`, the posterior `s²A⁻¹` reports up to 2× the scatter (thin
  plain rings, 33 px, 20° tilt) while the MAP estimate does not scatter by the
  prior's width.

Rejected: a non-parametric tapered ACF (Bartlett, adaptive bandwidth) with a
projection correction solved for the integrated covariance — ill-conditioned
once the window's hat share `Σ h/p` approaches 1 (κ swung to ±100 s²); the
classic cross-product HAC — 0.74 on correlated noise (residual orthogonality to
the score cancels it). The `study` feature (`PhotometricResidualMarker`)
reports `covariance_inflation = sqrt(tr C / tr C_white)` and the residual ACF
at lags 1–6 px per axis.

### Plain markers keep the homography's rotation

A plain annulus looks the same rotated about its centre. In the local map that
rotation is `C -> M R(t) M^-1 C`, `M` the map's Jacobian at the centre: it
changes the pixels only through the projective terms of the map and the
neighbours' ink at the patch edge. With all four entries of `C` free it is held
by the `C` prior (σ 0.15) alone — a long, curved, nearly flat valley.
Levenberg–Marquardt creeps along it: on large tilted rings the step is
dominated by `C` after the first few iterations and `C` turns (median 3.5° at a
30-iteration cap, up to 60° when run to convergence), dragging the centre.

A plain marker's `C` is therefore fitted in the three-dimensional complement of
the rotation generator `M Ω M⁻¹` at `C = I` (Frobenius-orthonormal basis,
`CBasis`). The identity is in that complement (the generator is traceless), the
prior is the same isotropic one restricted to it, and the marker keeps the
board homography's rotation, which the whole board determines to a fraction of
a degree. Coded markers keep all four directions (the code band fixes the
rotation).

Real plate (private): 58 × 58 plain rings on a rect 2 mm lattice (outer radius
0.8 mm, inner 0.4 mm, origin dots), 2 cameras × 28 views, 2048 × 1536, rings
80–120 px across, fitted blur σ 0.8–6 px; `detect_adaptive`, 6356 reported
markers. Free rotation against the constrained fit:

| | `C` fully free | rotation constrained |
|---|---|---|
| photometric centres | 2068 (32.5 %) | 6356 (100 %) |
| `not_converged` | 4285 | 0 |
| iterations (final fits), median / p90 | 30 (cap) / 30 | 9 / 12 |
| `|C − I|`, median (one image) | 0.088 | 0.002 |
| photometric stage per image (6 images, sequential) | 12.8 s | 5.1 s |
| smooth-fit residual, every accepted marker | 0.0238 px (1985) | 0.0163 px (6210) |

Smooth-fit residual: per image, a degree-4 polynomial from board to image
fitted to the photometric centres, leave-one-out residuals, pooled RMS over 43
images. Reported σ against that residual is 1.13–1.31× by blur bin (sharpest
worst), 1.20 pooled; the residual includes what a quartic cannot follow, so
this bounds the covariance's understatement.

Synthetic, fitter level (`plain_marker_converges_at_every_size`, 30° tilt,
20–111 px across): every fit converges in ≤ 8 iterations, within 4 reported σ
of the truth (free rotation: 111 px fits average 10–17 iterations, one in four
at blur 5 not converged, centre RMS 0.015–0.026 px against 0.007–0.010 px).
`photometric_scale_matrix` (every kind, outer radius 10–60 px, blur 0.8–5, tilt
0/30°, 2 seeds): 31 unconverged fits, all in one cell whose model misfits
(plain rect without dots, 20 px, blur 3, 30°: relative frame, undetected
neighbours blur into the patch; mean fit residual 1.8× the noise). Plain
photometric RMS at 33 px is 0.0107 / 0.0119 / 0.0093 px (rect with dots / hex
with dots / thin ring), and at 30° tilt 19–67 % lower than with a free
rotation at 33 and 45 px radius (plain hex 45 px blur 1.5: 0.0069 px;
thin ring 45 px blur 0.8: 0.0063 px). At 55 px (few markers per cell) the
harness's Monte-Carlo scatter ratio is 0.50–0.82 for every kind, coded hex
included: large markers are under-covered in this harness.

Alternatives rejected: a larger iteration cap (on a real image 46 of 75 fits
need more than 30 iterations, median 49, up to 283); a looser convergence test
(at the cap the centre is a median 0.13 and up to 1.8 of its reported σ from
where the fit converges); a stiff prior on the rotation only (a soft version of
the same constraint that keeps a stiff valley for the solver).

### Print radii and the curved edge

Where the blur is comparable to the ink stroke, blur and stroke width trade off
in a free-radii fit (corr(r0, σ) ≈ +0.97), a fit's radius uncertainty and its
convergence time grow with the radius it finds, and so an iteration cap, a
per-sample precision gate and inverse-variance weights each favour thin-stroke
fits (on a thin ring at 17 px, blur 1.5 they put r0 at 4.477 mm against 4.60;
the per-marker fits themselves average 4.601–4.606 mm). Hence the unweighted
robust mean, the 4× iteration budget and a consensus accepted on its own
standard error.

Where σ exceeds about 0.3 r0 a first-order curved edge `Φ(z + ε/2)`
(`z = d/σ`, `ε = σ/R`) biases the per-marker fit. The outside fraction of a
blurred disc is `E_τ[Φ(z + ετ²/2 + O(ε³))]` over the tangential offset
`τ ~ N(0, 1)`; expanding and averaging (`E τ² = 1`, `E τ⁴ = 3`) gives
`Φ(z) + φ(z)(ε/2 − 3zε²/8) + O(ε³)`, i.e. `Φ(z(1 − ε²/4) + ε/2)`: the edge also
widens by `1 + ε²/4`. Against the exact profile (Marcum Q) the largest
single-edge error at ε = 0.1 / 0.2 is 7.1e-4 / 3.4e-3 of the contrast for the
first order and 7.6e-5 / 7.7e-4 for the second. Fitted without noise to the
exact blurred annulus (unit test
`noiseless_free_radii_fit_recovers_the_hole_radius`), the free r0 error:

| σ / r0 | 0.1 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 |
|---|---|---|---|---|---|---|
| first order | +0.04 % | +0.03 % | −0.15 % | −0.31 % | −1.24 % | −3.15 % |
| second order | +0.04 % | +0.04 % | −0.11 % | −0.10 % | −0.61 % | −2.05 % |

(+0.04 % is the renderer's floor.) Beyond σ ≈ 0.35 r0 the hole is blurred as a
whole, its centre never reaches the paper level, and no local expansion holds:
the third order diverges (+13 % at 0.45) and even a 25-node quadrature of the
exact profile leaves r0 nearly unidentified. The curvature is held at `ε ≤ 1`.

Photometric target matrix (24 seeds), with the robust consensus and the
second-order edge: thin ring 17 px blur 1.5 r0 bias −0.03 … +0.16 %, σ bias
−0.1 … +0.2 %; plain hex 8 px blur 1.5 contrast 80 r0 +0.2 / −0.2 / −0.7 %
(0/20/30°), σ +0.2 … +0.6 %; coded hex 17 px blur 3 contrast 80 r0 −0.5 %, σ
+0.1 %, centre RMS 0.0375 px (first-order edge: 0.0457); coded hex 8 px blur
1.5: r0 −1.0 %, centre 0.0335 px; coded rect 8 px blur 1.5 at 30°: centre
0.0412 px; plain hex 8 px blur 1.5 contrast 40: a consensus in 15–18 of 24
exposures, σ bias +0.0 … +0.9 %. Wrong labels 0 everywhere. Fixing the radii
at their true values improves coded hex further but makes coded rect worse
(+9 … +11 %). A free-radii fit costs 4–9 % more per marker.

Remaining limits: r0 is not identifiable where the blur reaches the stroke
width (thin ring at blur 3: −0.7 … −1.0 %) or σ > 0.35 r0 (plain hex 8 px blur
1.5 at 20–30° tilt: −0.7 … −1.2 %); a 5.6/2.8 mm plain rect annulus at 8 px,
blur 1.5 keeps a −3 % σ bias even with the true radii (backlog ALGO-024).

### Model alternatives

- **Iterated ray sampling with an erf/parabolic sub-pixel edge and a geometric
  ellipse refinement** — not built: it fixes the grid quantization and the ray
  origin but not the dominant term, the code-dependent shift of the edge
  profile under blur.
- **Rendering + convolution instead of analytic steps** — about an order of
  magnitude slower; the analytic model's noise-free bias is below 0.03 px at
  blur 4 px, under the noise floor.
- **Quadratic paper level by default** — rescues glare-adjacent markers but
  costs precision on clean markers; used only through the cubic retry.
- **Isotropic PSF only** — the anisotropic PSF costs ≈ 2 ms per fit at small
  blur, none at blur 3, leaves isotropic scenes unchanged, and under a PSF of
  axis ratio 1.8 lowers the centre RMS by 10–13 % on coded and 2–8 % on plain
  markers (covariance over-report 1.42–1.72 → 1.07–1.13 on coded markers).
  Mixed at 8 px / blur 3 (±15 %), outside the accepted regime.

### Blur gradient across a marker

With a blur width that varies across the image (`tests/blur_gradient.rs`) the
centre is biased toward the sharper side by about gradient × blur width (factor
0.9–1.8 by target kind, independent of marker size). The intensity centroid of
a blurred marker does not move under a blur gradient, so this is an estimator
bias, not an optical shift.

- **A gradient term in the fit** (two more parameters) removes about 90 % of
  the synthetic bias, costs about 14 % per fit and, without a gradient, up to
  1.4–1.8× the centre error on plain rect markers whose blur is a fifth of
  their radius. Not adopted: calibrating six tilted-focus cameras on the raw
  centres, on centres corrected by `b = −1.24·σ·∇σ` and on a sign-flipped
  control (4921 observations in 110 views) shows 92 % of the bias energy taken
  up by the camera intrinsics and the per-view poses, and the pooled mean
  residual moves by 0.003 px (0.109 → 0.106). Under a defocus model
  `σ² = σ0² + κ²(1/z − π·x)²` the bias is, to first order, a lateral
  translation of each view plus a rescaling of `fy`, which a calibration
  estimates: the measured signature is `fy/fx` moving by +3.1 … +4.6e-4 (0.8–1.9
  σ, the same sign on all six cameras) and the tilt by at most 0.44 σ. Removing
  the bias changes the aspect ratio, which matters only where the aspect ratio
  or the blur itself is the measurement.
- **A fixed-gradient second pass** (the neighbour σ-plane gradient held fixed
  in the PSF): on 133 scatter-form cells of `blur_gradient_bias_matrix` it
  leaves 0.46 of the one-σ bias against 0.50 for subtracting the law without a
  refit (0.16 against 0.29 with the true gradient), at 2.1–2.3× the photometric
  time per refitted marker and up to 2.6× the centre scatter in the worst cell.
  The neighbour-plane gradient estimate, not the model, is the limit.

- **A blur prior per marker** (a calibrated-focus gradient): would lift the
  refit to ≈ 84 % removal, at twice the fit cost, for a bias a calibration
  already absorbs. A caller who needs it can subtract the law
  `1.24·σ·∇σ` with its own focus model's ∇σ and the reported
  `DetectedMarker::blur.sigma_px`.
- **The corrected ink moment as an estimator**: the same gradient-reversal
  bias as the photometric fit (−0.029 against −0.028 px over 717 paired
  observations), more drift under added blur on the sharp IPGS plate
  (0.022 against 0.017 px RMS), and it declines clipped or spilled patches.
  It stays a `study` comparator (`PhotometricStudyOptions::moment_centers`;
  [paired metrology](#paired-metrology-on-real-controls)).

The bias is reported instead ([centre error model](#centre-error-model)).

## Paired metrology on real controls

On a real capture with added blur the reference is the same estimator on the
original image; native rtv3d centres have no independent image-coordinate
truth.

- **Synthetic truth.** The renderer evaluates the printed ink pattern in board
  coordinates, projects it and blurs the irradiance before the sensor samples
  it. Paired counterfactuals vary camera sampling phase, display sampling
  phase, pixel integration, print width, anisotropy, and the sign of a
  source-position-dependent blur gradient.
- **Real controls.** IPGS supplies the in-focus precision plate (its three
  origin dots check the absolute labels); the rtv.t dataset an antialiased
  displayed target with archived detector correspondences. A centred discrete
  Gaussian adds a known blur to both. The six-camera rtv3d rig supplies native
  defocus and e-reader rasterization together.
- **Compared estimators.** Per-image radii (the default); fixed radii (the
  median of training-capture estimates for the same target, outer edge as scale
  reference); the corrected ink moment (signed ink after removing the fitted
  paper and contrast fields, corrected for the projected sharp annulus and code
  sectors).

Bounded run: 53,440 synthetic observation rows and 51,045 real rows; six
synthetic poses with two noise realizations per condition; 66 real camera views
from 18 captures, three held-out captures per real dataset.

On the zero-gradient synthetic control the photometric centre RMS is 0.0150 px
(p95 0.0260 px) on 720 of 960 expected observations; same-pose repeatability
0.0092 px horizontally, 0.0103 px vertically. The moment comparator has
0.0266 px RMS on the same observations. Median time per synthetic image: 176 ms
per-image fit, 148 ms pooled radii, 198 ms moment (including its prerequisite
fit).

| Synthetic estimator | Signed vertical gradient-reversal bias, px | 95 % pose-bootstrap interval, px |
|---|---:|---:|
| Per-image radii | −0.0278 | [−0.0289, −0.0269] |
| Training-pooled radii | −0.0281 | [−0.0292, −0.0271] |
| Corrected ink moment | −0.0288 | [−0.0306, −0.0272] |

717 matched opposite-gradient observations per method. The per-image
estimator's reported 95 % ellipse (covariance alone) covers truth for 91 % of
zero-gradient observations and 37 % under either gradient direction, while its
repeatability stays near 0.01 px per axis: the gap is systematic displacement,
which [`center_systematic_px`](#centre-error-model) reports.

Print geometry affects blur and centre differently. With the coded stroke
widened by 0.18 mm and zero gradient, nominal radii give 0.0290 px centre RMS
and +0.118 px mean blur error; per-image radii 0.0154 px and +0.017 px. On the
altered plain target estimating radii lowers the mean blur error from +0.365 px
to +0.008 px and moves the centre RMS by 0.0005 px.

**Sharp real controls** (added Gaussian σ = 1.5 px; each row compares two
estimators on the same markers, each paired to its own sharp-image
measurement):

| Target | Compared estimator | Paired markers | Per-image drift RMS, px | Compared drift RMS, px |
|---|---|---:|---:|---:|
| IPGS | Pooled radii | 859 | 0.0176 | 0.0176 |
| IPGS | Ink moment | 830 | 0.0173 | 0.0222 |
| rtv.t | Pooled radii | 579 | 0.0331 | 0.0383 |
| rtv.t | Ink moment | 139 | 0.0308 | 0.0316 |

All 12 IPGS views pass the independent origin-dot check
(`tools/metrology_real.py --verify-ipgs-origin`). The rtv.t sharp cohort has 858
archive anchors; the per-image run agrees on 771, misses 85, fails one fit and
disagrees on one ID.

**Native rtv3d.** On 18 held-out tiles per-image and pooled radii each supply
accepted centres on 1,322 of 1,357 projective anchors, with a common-centre RMS
displacement of 0.0031 px. Nominal radii supply 1,287 centres and differ from
per-image by 0.1785 px RMS; the moment comparator supplies 1,296 and differs by
0.1871 px RMS (0.3076 px in the top band). Display aliasing and physical
defocus are confounded there, so these numbers size the disagreement without
an absolute reference.

**Calibration with a patch fit** (calibration-rs, four synthetic views, three
shared pinhole parameters, one pose per view, a Gaussian width with an optional
slope; 36 spatially held-out markers): held-out geometric RMS 0.1804 px with
ringgrid-initialized centres against 0.0550 px (constant width) and 0.0573 px
(varying width) for a patch fit under an alternating blur gradient; 0.1789 /
0.0560 / 0.0559 px under constant blur. Focal length 530 px recovered as 529.84 /
528.71 / 528.57 px. This supports patch fitting as calibration research; it
gives no basis for a free blur slope or for a focal-accuracy claim.

## Exposure and saturation

Does exposure (gain, camera response, clipping) move photometric centres?
`photometric_exposure_series`: one noise-free radiance per cell (paper 150, ink
70 grey levels at the image centre, ±15 % left-to-right illumination gradient),
coded hex and plain hex with origin dots, outer radius 17 px, contrast 80,
Gaussian blur 1 and 2 px, tilt 0° and 30°; radiance scaled by gains 0.25–3,
exposed through a response with γ = 1, 0.8 or 1.25, σ = 2 noise and 8-bit
clipping; six noise seeds, the same noise field at every exposure of a seed.
Every exposure is compared with gain 1, γ = 1 on the same seed and markers
(paired change = per-seed mean over markers fitted in both; ± are standard
errors over seeds). `MATRIX_EXPOSURES`, `MATRIX_GAMMAS`, `MATRIX_BLURS`,
`MATRIX_TILTS`, `MATRIX_ILLUM_GRADIENT`, `MATRIX_SEEDS` and
`MATRIX_FIXED_RADII` select the controls below.

Masked = mean saturated fraction of each fit's patch; Δr = paired change of the
free print radii (positive Δr0, Δr2 with negative Δr1 mean thinner dark
strokes; Δr0 is the hole edge); Δσ = paired change of fitted σ; Δc = largest
paired mean centre change on either axis.

| Exposure | Masked | Radii consensus | Δr (px) | Δσ (px) | Δc (px) | Photometric / projective RMS (px) |
|---|---:|---|---|---:|---|---|
| γ 1, gain 0.25 | 0 | 48/48 | \|Δr\| ≤ 0.022 | −0.008 … +0.002 | ≤ 0.003 (≤ 1.6 SE) | 0.029–0.065 / 0.17–0.64 |
| γ 1, gain 0.5 | 0 | 48/48 | ≤ 0.016 | ≤ 0.003 | ≤ 0.0012 ± 0.0004 | 0.015–0.035 / 0.11–0.46 |
| γ 1, gain 1 | 0 | 48/48 | — | — | — | 0.009–0.020 / 0.07–0.39 |
| γ 1, gain 1.5 | 0.02–0.05 | 48/48 | ≤ 0.008 | ≤ 0.004 | ≤ 0.0003 | 0.007–0.016 / 0.06–0.35 |
| γ 1, gain 2 | 0.60–0.74 | coded 24/24, plain 17/24 | coded Δr0 +0.01…+0.10, Δr2 +0.01…+0.12; plain Δr0 +0.26, +0.11 (blur 1), +0.03, −0.30 (blur 2, unstable consensus) | −0.065 … +0.025 | coded blur 2: −0.0029 ± 0.0002, +0.0037 ± 0.0003; others ≤ 0.0006 | 0.011–0.029 / 0.05–0.20 |
| γ 1, gain 2.5 | 0.74–0.83 | coded 24/24, plain 0/24 | coded Δr2 +0.07…+0.36 | −0.052 … +0.032 | ≤ 0.0070 ± 0.0007 | 0.020–0.061 / 0.04–0.15 |
| γ 1, gain 3 | 0.70–0.90 | 10/48 | erratic | −0.15 … +0.25 | ≤ 0.04 ± 0.02 | blur 1: 0.060–0.097 / 0.08–0.17; blur 2: 0.06–0.09 / 0.09–0.11 (coded blur 2: none detected) |
| γ 0.8, gain 1 | 0 | 48/48 | coded Δr0 +0.06…+0.10, Δr2 +0.08…+0.11; plain Δr0 +0.07 (blur 1), +0.16 (blur 2) | coded −0.004 … −0.013; plain +0.003 … +0.018 | ≤ 0.0007 ± 0.0002 | 0.009–0.021 |
| γ 1.25, gain 1 | 0 | 48/48 | coded Δr0 −0.08…−0.12, Δr2 −0.10…−0.13; plain Δr0 −0.09 (blur 1), −0.19…−0.21 (blur 2) | coded +0.004 … +0.015; plain −0.006 … −0.024 | ≤ 0.0004 | 0.009–0.021 |

No exposure produces a wrong label. Findings:

1. **Radii** are unchanged by a linear gain below clipping (≤ 0.022 px over
   gains 0.25–1.5). Clipping thins the dark strokes (hole edge out by
   0.01–0.26 px at gain 2), not universally; past 75 % masked plain targets lose
   the consensus and fall back to nominal radii, coded radii drift by up to
   0.36 px. A non-unit response changes the radii consistently (γ 0.8 thins, γ
   1.25 thickens, by 0.06–0.21 px, in proportion to blur).
2. **Centres** do not move under gain or response without clipping (≤ 0.0007
   px; the per-image radii absorb the response — with nominal radii γ moves
   coded blur-2 centres by up to 0.0036 px). Once the paper clips, coded
   centres move 0.003–0.004 px at gain 2 (> 10 SE) and up to 0.007 px at gain
   2.5, toward the less saturated side, growing with the illumination
   asymmetry (paired x change −0.0003 / −0.0029 / −0.0050 px at 0 / ±15 /
   ±50 % gradient, coded blur 2, gain 2, 8 seeds); fixing the radii does not
   change it and the code pattern does not explain it at gain 2 (dipole
   correlation −0.17 … +0.11). Plain centres stay within 0.0015 ± 0.0004 px
   up to gain 2.5. Open: backlog ALGO-025.
3. **σ** is unbiased by gain below clipping (|Δσ| ≤ 0.008 px); the response
   biases it by up to ±0.024 px (±1.2 %) with per-image radii (−2.6 % / +3.7 %
   with nominal radii); clipping at gain 2 moves it −0.065 … +0.025 px; heavy
   clipping at gain 3 up to ±0.25 px.

Photometric centres by masked fraction, all exposures pooled, against the
projective centre of the same marker (0–30 % bins: RMS 0.011 px coded, 0.008 px
plain):

| Masked | Coded: n, RMS, max (px) | Coded: reported σ, 95 % coverage | Coded: projective RMS, share worse | Plain: n, RMS, max (px) | Plain: projective RMS, share worse |
|---|---|---|---|---|---|
| none | 48,927 · 0.029 · 0.26 | 0.029 · 0.92 | 0.294 · 0.01 | 34,864 · 0.024 · 0.17 | 0.222 · 0.01 |
| 0.3–0.5 | 2,131 · 0.020 · 0.10 | 0.025 · 0.92 | 0.228 · 0.01 | 438 · 0.008 · 0.02 | 0.171 · 0.00 |
| 0.5–0.7 | 5,434 · 0.021 · 0.11 | 0.024 · 0.89 | 0.135 · 0.03 | 5,685 · 0.013 · 0.09 | 0.133 · 0.02 |
| 0.7–0.8 | 5,535 · 0.027 · 0.26 | 0.025 · 0.83 | 0.094 · 0.09 | 9,103 · 0.027 · 0.49 | 0.084 · 0.13 |
| ≥ 0.8 (without the gate) | 9,452 · 0.103 · 1.65 | 0.083 · 0.85 | 0.094 · 0.22 | 6,577 · 0.213 · 2.20 | 0.134 · 0.16 |

### Saturation gate

An accepted photometric fit is rejected when more than half its patch is
masked as saturated **and** its centre σ `√(tr Σ / 2)` exceeds 0.08 px; its
status is `InsufficientPixels` and the marker keeps its projective centre
(`SATURATED_PATCH_FRACTION`, `SATURATED_MAX_CENTER_SIGMA_PX` in
`detector/photometric_refine.rs`). Candidate rules swept over the 131,117
accepted centres of the series without a gate ("Rejected" per masked bin
0.5–0.7 · 0.7–0.8 · ≥ 0.8; "Kept > 0.1 px" over all bins, patches more than
half masked in parentheses; "Good lost" = rejected fits within 0.05 px of the
truth):

| Rule | Rejected | Kept > 0.5 px | Kept > 0.1 px | RMS kept (px) | Good lost |
|---|---|---:|---|---:|---:|
| none | — | 316 | 2,690 (2,087) | 0.0602 | 0 |
| masked > 0.7 | 0 · 14,631 · 16,029 | 0 | 607 (4) | 0.0256 | 24,842 |
| masked > 0.8 | 0 · 0 · 16,002 | 0 | 691 (88) | 0.0257 | 10,794 |
| masked > 0.85 | 0 · 0 · 8,971 | 36 | 1,026 (423) | 0.0321 | 4,956 |
| unmasked pixels < 250 | 0 · 211 · 10,216 | 142 | 1,260 (657) | 0.0454 | 6,438 |
| unmasked pixels < 400 | 498 · 6,069 · 15,977 | 0 | 644 (41) | 0.0254 | 16,945 |
| σ > 0.05 (any patch) | 17 · 81 · 3,384, plus 1,402 unmasked | 0 | 665 (347) | 0.0267 | 1,241 |
| σ > 0.1 (any patch) | 3 · 1 · 1,329, plus 25 unmasked | 0 | 1,602 (1,006) | 0.0306 | 73 |
| masked > 0.5 & σ > 0.03 | 422 · 731 · 7,011 | 0 | 652 (49) | 0.0258 | 3,593 |
| masked > 0.5 & σ > 0.05 | 17 · 81 · 3,384 | 0 | 950 (347) | 0.0278 | 730 |
| masked > 0.5 & σ > 0.065 | 3 · 21 · 2,285 | 0 | 1,212 (609) | 0.0291 | 294 |
| **masked > 0.5 & σ > 0.08** | **3 · 4 · 1,721** | **0** | **1,411 (808)** | **0.0298** | **136** |

A masked-fraction cut alone removes the outliers only by discarding most good
saturated fits (68 % of the ≥ 0.8 bin is within 0.05 px); an absolute pixel
count depends on marker scale. The reported σ separates the bad fits because the
covariance stays roughly honest under saturation (85–93 % coverage), and
conditioning on a saturated patch keeps the gate away from honest noisy fits
(darkest exposures: photometric 0.029–0.084 px against 0.17–0.66 px projective).
The σ limit is where a saturated fit stops improving on the centre it replaces
(patches more than half masked):

| Reported σ (px) | n | Photometric RMS (px) | Projective RMS (px) | Photometric worse |
|---|---:|---:|---:|---:|
| < 0.02 | 23,863 | 0.020 | 0.105 | 0.07 |
| 0.02–0.03 | 3,681 | 0.038 | 0.113 | 0.18 |
| 0.03–0.04 | 1,661 | 0.049 | 0.124 | 0.17 |
| 0.04–0.05 | 740 | 0.067 | 0.123 | 0.28 |
| 0.05–0.065 | 503 | 0.082 | 0.115 | 0.29 |
| 0.065–0.08 | 205 | 0.085 | 0.119 | 0.36 |
| 0.08–0.1 | 116 | 0.123 | 0.116 | 0.48 |
| ≥ 0.1 | 162 | 0.259 | 0.133 | 0.68 |

With the gate: 129,389 accepted centres, none more than 0.5 px off (rejections
per bin coded 3 · 3 · 767, plain 0 · 1 · 954); the ≥ 0.8 bin has RMS 0.055 px
coded and 0.048 px plain, maximum 0.41 / 0.46 px (projective centres of the same
markers 0.092 / 0.135 px), and the photometric centre is the worse one in 20 % /
6 % of those fits; gain 3 at blur 1 photometric 0.060–0.097 px against
projective 0.084–0.165 px. A fit with at most half its patch masked cannot be
touched by the gate.

## Photometric confidence

The real-capture motivation (rtv3d, 102 tiles, aggregates only): measured with
an 8-neighbour homography leave-one-out (LOO) residual, the photometric centres
with the highest confidence looked like the worst ones (top band median LOO
0.38 px). Most of that residual is target and lens geometry, not centre error:

- Per marker ID the LOO offset (board mm) repeats across views (split-half
  correlation 0.94 / 0.88 for x / y, 0.86 / 0.78 between photometric and
  projective centres of the same rings); 94 % / 92 % of it is explained by the
  marker's board column / row alone — the e-reader draws each column and row of
  markers off its nominal position (display-pixel snapping). The codeword's
  dark-mass dipole explains 0.1 %.
- The rest is mostly smooth curvature an 8-neighbour homography does not absorb:
  a local quadratic warp over 18 neighbours leaves 0.04 px (photometric) where
  the homography leaves 0.15–0.17 px.
- Both effects are fixed in board millimetres, so in pixels they grow with the
  marker's size; the top band holds the largest rings (median outer radius
  29 px against 19).

Against a geometry-robust proxy — a cubic warp (10 terms per coordinate) over
the 20 nearest labelled neighbours, the marker left out, its prediction noise
propagated from the neighbours' covariances — the fit's covariance is 1.2–1.3×
optimistic in the middle and bottom bands (0.9–1.5× for fitted blur ≥ 1 px) and
2.3× for the sharpest markers (fitted blur < 1 px: an error floor of ~0.03 px
the fit does not model; see the [floor](#the-floor-on-sharp-centres)).

**Synthetic confidence study** (`blur_gradient_confidence`: 864 scenes, three
target kinds × outer radius 10 / 17 / 28 px × uniform blur 0.8–3.5 px or a focus
gradient from 0.6 px growing 0.004 / 0.008 px per row × tilt × contrast × 3
seeds; 45,543 accepted photometric centres against exact truth). The covariance
is honest under uniform blur (RMS error / σ = 1.01–1.08; 1.30 at true blur ≥ 3 px
held out), errors are small (median 0.013 px, p90 0.027 px), and under a focus
gradient the error grows faster with blur than σ (1.47–2.08 above 3 px) — the
blur-gradient bias. A sharpness-based confidence (edge-width factor, precision
on a 0.1 px scale) against the precision `1/(1 + σ_eff / 0.03 px)` of ADR-029:

| split | ρ(confidence, error) | AUC error > 0.05 px | AUC error > 0.1 px |
|---|---|---|---|
| held-out (radius 17 px, plain hex, seed 2; 31,884) | −0.393 → −0.556 | 0.821 → 0.917 | 0.940 → 0.979 |
| training (13,659) | −0.435 → −0.553 | 0.825 → 0.892 | 0.934 → 0.964 |

| true blur | n | error median | median confidence (sharpness → precision) | ρ within band | kept / share > 0.05 px at a 0.4 cut (sharpness → precision) |
|---|---|---|---|---|---|
| < 1 px | 14,160 | 0.010 px | 0.60 → 0.68 | −0.15 → −0.42 | 13,811 / 0.002 → 13,839 / 0.002 |
| 1–2 px | 20,952 | 0.016 px | 0.46 → 0.56 | −0.15 → −0.48 | 15,576 / 0.032 → 19,519 / 0.024 |
| 2–3 px | 8,554 | 0.022 px | 0.35 → 0.48 | −0.24 → −0.52 | 2,537 / 0.041 → 6,483 / 0.039 |
| ≥ 3 px | 1,877 | 0.032 px | 0.35 → 0.39 | −0.44 → −0.62 | 352 / 0.091 → 822 / 0.074 |

Predicted error against the true one, held out: RMS error / σ_eff = 1.05 / 1.01
/ 1.02 / 1.08 at true blur < 1 / 1–2 / 2–3 / ≥ 3 px (covariance alone: 1.07 /
1.07 / 1.15 / 1.45).

**rtv3d** (photometric adaptive, `min_confidence = 0`; `cubic` the
geometry-robust proxy on markers with 20 labelled neighbours within 40 mm,
`loo8` the 8-neighbour homography LOO):

| band | centres | confidence median / p10 | cubic: n, median | AUC cubic > 0.1 px | ρ(conf, cubic) | loo8 median | AUC loo8 > 0.5 px |
|---|---|---|---|---|---|---|---|
| top | 305 | 0.44 / 0.18 | 26, 0.076 px | 0.44 | +0.03 | 0.38 px | 0.43 |
| middle | 2,939 | 0.43 / 0.21 | 1,472, 0.046 px | 0.83 | −0.37 | 0.16 px | 0.52 |
| bottom | 2,632 | 0.34 / 0.11 | 1,356, 0.048 px | 0.84 | −0.38 | 0.20 px | 0.86 |
| all | 5,876 | 0.40 / 0.15 | 2,854, 0.047 px | 0.83 | −0.37 | 0.19 px | 0.67 |

Projective centres on the same captures score AUC 0.75 / 0.78 for a
quadratic-proxy residual beyond 0.3 / 0.5 px (median residual 0.22 px against
0.05 px photometric). The top band's 26 cubic-proxy residuals (median 0.076 px,
like the 0.071 px of middle-band rings of the same size) are ranked by no
image-based predictor; whether they are centre error or board geometry the
cubic warp leaves is not resolved by this data.

**Fall-off and scale.** Chosen on the training split (radius 10 / 28 px,
coded hex and plain rect, seeds 0–1) among `1/(1 + (σ/s)²)` and
`1/(1 + σ/s)` at `s` = 0.02–0.05 px. The two forms rank errors alike at
0.03 px (held-out AUC for errors beyond 0.05 px 0.922 / 0.917), but the
squared one drops 5.3 % of the rtv3d photometric centres (σ ≈ 0.1–0.2 px,
heavily blurred) at the default floor, the linear one 0.24 %. Inflating the
covariance by a fitted factor gives 0.74 on the training split (not
optimistic) and does not change ranking. Fitting κ and the bias coefficient
together (least squares on squared errors) gives κ 0.66 and coefficient 1.39
with worse held-out ranking (AUC beyond 0.05 px 0.912 against 0.932), driven
by a few large errors; the physical coefficient is kept.

On the precision harness (`RINGGRID_PRECISION_REFINE=photometric`,
`precision_full_sweep`) no accepted photometric centre falls below the default
`min_confidence`, so the confidence form changes no reported output there: of
202,302 visible rings 171,389 are reported, 146,367 correct; wrong IDs 81 (all
on scenes with a second board in view), wrong positions 0, wrong labels 5 (the
known `plainhex-few-spread-6`), centres beyond 1 px 7. Photometric confidence
feeds only the output contract's `min_confidence` cut and the final homography
refit over the kept markers (unweighted); adaptive candidate scoring and
pass-2 seeds run before the stage.

## Centre error model

Does a consumer that weights photometric centres by what the detector reports
get the right weights, on sharp and on blurred markers, for every kind? A
focus-gradient capture (six cameras, 20 views each, a displayed target with a
coded hex pattern, outer radius ≈ 16 px, and a plain rect pattern, ≈ 8 px;
private, aggregates only) measured per blur bin the white part of the centre
error (each marker minus the mean of its six nearest neighbours, the stated
covariances propagated) and the along-gradient error after a camera and poses
fitted on sharp markers. With the fit's covariance alone (no floor, no
systematic term):

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | > 4 | no blur estimate |
|---|---:|---:|---:|---:|---:|---:|---:|
| coded: white χ²/dof vs fit covariance | 6.7 | 3.9 | 1.5 | 1.0 | 1.3 | 3.5 | 1.5 |
| plain: white χ²/dof vs fit covariance | 2.5 | 1.6 | 0.8 | 0.9 | 0.7 | — | 1.7 |
| coded: error along `+∇σ` (px) | +0.010 | −0.001 | −0.030 | −0.052 | −0.117 | −0.40 | −0.69 |

Centres without a blur estimate (σ > 0.25 R) are 0.3–0.7 px off at a stated
0.16 px.

### The floor on sharp centres

- **Not in the fit.** `center_error_model.rs` (6 seeds, no floor) has the
  centre error against truth within χ²/dof 1.06–1.46 for every kind, radius
  8.5–33 px and Gaussian blur 0.6–4 px up to a fifth of the outer radius,
  including σ = 0.6 px where the edge is narrower than a pixel; the scatter
  about each marker's mean across seeds is 0.92–1.04.
- **Not the print.** Mapping the real white residual into board mm and
  averaging per physical marker, the part that repeats across the six cameras
  is ≤ 1.2–2.6 µm against 4.7–6.9 µm total (coded; plain 1.1–1.7 of 2.7–5.9 µm).
  About half of it repeats for the same marker within one camera (the target's
  surface, the view geometry), the rest is per observation.
- **Scales with the marker.** The per-axis excess is 0.029 px on coded
  (radius ≈ 16 px) and 0.014 px on plain (≈ 8 px) markers of the same images,
  ≈ 0.0017 of the outer radius on both; a displayed-target capture shows
  ~0.03 px at 19–29 px. Its cause is not identified; whether the fraction holds
  on a printed or precision target is not measured.

Hence `PhotometricConfig::center_floor_rel` (default 0.0015) in quadrature.

### κ: the blur-gradient coefficient

From the matrix's per-marker odd part `(e(+g) − e(−g)) / 2` (`g = 0.01`, same
noise seeds), regressed on `σ ∇σ` as the stage computes them (fitted σ,
gradient of the 8-neighbour plane), binned by `σ / R` (coded hex 12/17/33 px,
plain rect and hex 8.5/12/17 px pooled per kind; regression SE 0.03–0.24):

| σ / R | < 0.05 | 0.05–0.075 | 0.075–0.1 | 0.1–0.125 | 0.125–0.15 | 0.15–0.175 | 0.175–0.2 | 0.2–0.225 | 0.225–0.25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coded, Gaussian scatter | −2.76 | −1.67 | −1.24 | −1.16 | −1.17 | −1.28 | −1.35 | −1.65 | −1.71 |
| coded, disc scatter | −1.89 | −1.35 | −1.04 | −0.71 | −0.82 | −1.10 | −1.20 | −1.57 | −1.83 |
| coded, Gaussian gather | −0.75 | −0.60 | −0.41 | −0.51 | −0.58 | −0.69 | −0.79 | −1.17 | −1.33 |
| plain, Gaussian scatter | −3.04 | −2.10 | −1.72 | −1.62 | −1.48 | −1.30 | −1.11 | −1.05 | −0.86 |
| plain, disc scatter | −2.83 | −2.21 | −1.88 | −1.67 | −1.52 | −1.46 | −1.22 | −1.05 | −0.95 |
| plain, Gaussian gather | −0.79 | −0.61 | −0.50 | −0.61 | −0.66 | −0.59 | −0.49 | −0.55 | −0.50 |
| **law (envelope), bin range** | −3.0…−2.5 | −2.5…−2.0 | −2.0…−1.83 | −1.83…−1.67 | −1.67…−1.5 | −1.5…−1.44 | −1.40…−1.48 | −1.48…−1.66 | −1.66…−1.85 |

The envelope is a conservative bound, not a fit: coded markers of 33 px sit
below it (scatter forms −0.4 … −1.4 at 0.05–0.125), the gather form well below
(to −0.15). Against the stage's own σ and neighbour plane the coefficient is
larger at small σ/R than a per-cell estimate from the true blur (coded 17 px,
Gaussian scatter −0.85, −1.10, −1.40, −1.49, −1.52 at σ0 1, 1.5, 2, 2.5, 3; disc
scatter −1.01, −1.59, −2.37, −2.70 at σ0 1–2.5): the fitted σ includes pixel
integration and the 8-neighbour plane flattens near the sharp end of a band.
The filled footprint of a sparse target's plain cells measures κ −1.3 … −1.93,
up to 12 % beyond the envelope in 9 of 17 cells (ADR-030; backlog ALGO-033).

### The total on synthetic scenes

Total `center_cov + b bᵀ` (no floor) against the true centre, 206 gradient cells
(3 kinds × 3 radii × Gaussian scatter / gather and disc scatter × σ0 0.6–4,
`g = 0.01`):

| law | cells with χ²/dof > 2 | max χ²/dof | cells < 90 % covered along `∇σ` | min coverage |
|---|---:|---:|---:|---:|
| constant κ = −1.24, centres released beyond 0.25 R | 4 | 2.66 | 28 | 0.76 |
| κ(σ/R) envelope, fail-closed | 0 | 1.78 | 2 | 0.73 |

Without `b` the same cells reach χ²/dof 9.5 (plain 17 px, disc). The two cells
under 90 % sit at σ ≈ 0.21–0.25 R (coded 12 px Gaussian scatter σ0 4; plain
8.5 px disc σ0 3, four markers). Under uniform blur the covariance alone is
χ² 1.06–1.46 below 0.2 R and 1.6–2.25 on coded markers between 0.2 and 0.25 R;
disc PSFs make it conservative on coded markers (0.58–0.68 near the limit): the
sandwich over-counts the misfit of the sector corners. Fail closed beyond
0.25 R: σ itself is misestimated there (+18 … +41 % at 0.375 R) and κ is
unmeasured; on uniform blur those centres are still good (χ² 1.2–1.5), under a
gradient they are not.

### Real capture with the model

Same focus-gradient capture, default config (floor 0.0015, fail-closed), camera
and poses from sharp markers:

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | > 4 |
|---|---:|---:|---:|---:|---:|---:|
| coded: white χ²/dof vs `center_cov` | 1.07 | 0.91 | 0.70 | 0.66 | 1.29 | 2.80 |
| coded: χ²/dof vs total | 2.1 | 1.9 | 3.0 | 3.4 | 4.9 | 11 |
| coded: error along `b` / mean `‖b‖` (px) | 0.000 / 0.013 | 0.004 / 0.033 | 0.034 / 0.056 | 0.058 / 0.078 | 0.124 / 0.110 | 0.435 / 0.177 |
| plain: white χ²/dof vs `center_cov` | 0.84 | 0.72 | 0.98 | 1.88 | 5.2 | — |
| plain: χ²/dof vs total | 6.1 | 4.3 | 6.1 | 7.5 | 12 | — |
| plain: error along `b` / mean `‖b‖` (px) | −0.008 / 0.011 | 0.003 / 0.030 | 0.065 / 0.049 | 0.230 / 0.077 | 0.63 / 0.12 | — |

The white part is honest below σ 4 px on coded markers and below 2 px on plain
ones (the plain 2–4 px bins are likely inflated because fail-closed markers no
longer surround them, so the neighbour difference picks up the bias gradient;
not verified). The totals include smooth calibration misfit (the sharp bins'
2–6 against a white ~1). The predicted systematic has the right sign everywhere
and covers 0.6–1.1× the along-gradient error up to σ 4 px on coded markers; it
under-predicts 2.5× on coded markers above 4 px and 1.3–5× on plain markers
above 1.5 px — near the 0.25 R limit (σ/R ≈ 0.2–0.25), where the bound uses
κ ≈ −1.4 … −1.85 and this capture needs about −2.5 … −9 (backlog ALGO-026).

Held-out reprojection RMS (px) on sharp markers (σ < 1.5 px) of a camera fitted
on the other views (5-fold leave-views-out, pooled over six cameras):

| weights | coded | plain |
|---|---:|---:|
| all markers, unweighted | 0.0776 | 0.0848 |
| cut σ < 2 px | 0.0737 | 0.0834 |
| `center_cov` | 0.0756 | 0.0837 |
| `center_error_cov()` (total) | **0.0748** | **0.0830** |

Variants on the same data (coded / plain): without the floor 0.0746 / 0.0830; a
validity limit of 0.2 R 0.0742 / 0.0828 at the cost of a further 13 % / 21 % of
the photometric centres; `b` inflated 2× or 3× is worse (coded 0.0756 / 0.0765).
Weighting by the total is honest without losing the gain of a cut; it is not
better than a cut. The systematic is correlated across neighbouring markers,
which per-marker weights cannot exploit; the vector output leaves a consumer
free to model it (for example, one shared scale of `b` per image).

A capture-wide quadratic σ² field for `∇σ` instead of the 8-neighbour plane:
total χ²/dof 2.9 / 3.5 / 5.4 / 15 (coded σ 1.5–2 … > 4) against 3.0 / 3.4 / 4.9
/ 11, held-out 0.0751 / 0.0832 against 0.0748 / 0.0830; not adopted.

## Coded vs plain markers

Does a plain ring locate its centre better than a coded one, with nothing else
varied, and is a sparse board's cell as good as the same cell on a uniform
board? `tools/run_coding_ablation.py`, synthetic only.

**Arms.** One rect lattice (12 × 12 cells, pitch 14 mm), the default coded
geometry scaled to the pitch: R = 4.8, r = 3.2, ring width w = 1.152 mm,
h = w/2 (draw diameter 10.75 mm < pitch 14 mm).

| arm | coding | marker radii (outer / inner) | ink edges |
|---|---|---|---|
| C | `coded16`, w = 1.152 | R / r = 4.8 / 3.2 | r−h, r+h, R−h, R+h with the 16-sector code band between |
| P1 | `plain` | R+h / r−h = 5.376 / 2.624 | same hole and outer edge as C, gap inked in |
| P2 | `plain` | R / r = 4.8 / 3.2 | thin annulus |
| S2, S3 | `coded16`, `code_period` 2 / 3 (36 / 16 of 144 cells coded) | C's marker on coded cells, P1's footprint elsewhere | as C and P1 |

**Scene and scoring.** `tools/gen_synth_target.py` with the same RNG seed for
every arm of an image (homography, in-plane rotation, anisotropic-blur
orientation, illumination gradient and noise field identical), framing pinned
with `--board_span_mm`. Plain arms carry the origin-dot triad (dot radius
1.4 mm) and anchor absolutely in every run; C and S anchor by decoded IDs.
Centre error = detected centre − true image of the cell centre, detections
matched by position (`score_detect_target.match_by_center`, gate 8 px); a
marker is scored only if labelled correctly (coded cell: its ID; plain cell: its
lattice label and no ID). Sweep: nominal outer diameter 2R = 16, 24, 32, 48 px
(image side 392 / 589 / 785 / 1177 px; inked outer diameter of C and P1
1.12 × nominal), blur σ 0.5, 1, 2, 3 px (anisotropic Gaussian, axis ratio
random in [0.5, 2]), noise σ 0.01 of full scale, illumination gradient 0.15,
pose `--tilt_strength` 0.3 ("frontal": median local scale anisotropy 1.01) and
3.0 ("tilted": median 1.17, max ≈ 1.5); 10 images per condition and arm
(≈ 1440 markers). Centre methods `projective-center` and `photometric` on the
same image. Uncertainty: cluster bootstrap over images (1000 resamples); paired
ratios use only cells scored in all compared arms, with a 95 % percentile
interval (`*` = excludes 1); conditions with fewer than 300 (sparse: 100)
commonly scored markers get no ratio. Slice rows are geometric means of
per-condition ratios.

### Coded and plain arms

Geometric-mean RMS (px) over the 26 conditions where C, P1 and P2 all have at
least 300 commonly scored markers (ranks arms; not a physical quantity):

| slice | method | C | P1 | P2 |
|---|---|---|---|---|
| all (26) | projective-center | 0.152 | 0.144 | 0.130 |
| all (26) | photometric | 0.059 | 0.056 | 0.056 |
| frontal (13) | projective-center | 0.107 | 0.103 | 0.099 |
| frontal (13) | photometric | 0.052 | 0.050 | 0.051 |
| tilted (13) | projective-center | 0.214 | 0.202 | 0.172 |
| tilted (13) | photometric | 0.067 | 0.064 | 0.062 |
| D ≥ 24, blur ≤ 1 (12) | projective-center | 0.099 | 0.098 | 0.092 |
| D ≥ 24, blur ≤ 1 (12) | photometric | 0.060 | 0.063 | 0.061 |
| blur ≥ 2 (10) | projective-center | 0.289 | 0.265 | 0.228 |
| blur ≥ 2 (10) | photometric | 0.053 | 0.045 | 0.045 |

Photometric / projective RMS (same images): C 0.40, P1 0.43, P2 0.49.

Paired RMS ratios, `projective-center`:

| slice | C/P1 | C/P2 | P1/P2 | conditions (sig < 1 / sig > 1 for C/P1, C/P2) |
|---|---|---|---|---|
| all | 1.05 [1.04, 1.06]* | 1.16 [1.15, 1.17]* | 1.11 [1.10, 1.11]* | 26 (0/13, 3/21) |
| D=16 | 1.08 [1.06, 1.10]* | 1.16 [1.13, 1.18]* | 1.07 [1.05, 1.10]* | 4 (0/3, 0/3) |
| D=24 | 1.08 [1.06, 1.09]* | 1.21 [1.18, 1.24]* | 1.12 [1.11, 1.14]* | 6 (0/5, 0/6) |
| D=32 | 1.04 [1.03, 1.05]* | 1.17 [1.16, 1.19]* | 1.13 [1.12, 1.15]* | 8 (0/3, 1/6) |
| D=48 | 1.04 [1.02, 1.05]* | 1.12 [1.10, 1.14]* | 1.08 [1.07, 1.10]* | 8 (0/2, 2/6) |
| blur=0.5 | 1.02 [1.01, 1.03]* | 1.08 [1.07, 1.10]* | 1.06 [1.05, 1.08]* | 8 (0/3, 1/5) |
| blur=1.0 | 1.04 [1.03, 1.05]* | 1.12 [1.11, 1.14]* | 1.08 [1.07, 1.09]* | 8 (0/3, 2/6) |
| blur=2.0 | 1.07 [1.06, 1.09]* | 1.24 [1.22, 1.27]* | 1.16 [1.14, 1.17]* | 6 (0/4, 0/6) |
| blur=3.0 | 1.11 [1.08, 1.14]* | 1.30 [1.26, 1.35]* | 1.17 [1.15, 1.20]* | 4 (0/3, 0/4) |
| pose=frontal | 1.04 [1.03, 1.05]* | 1.08 [1.07, 1.10]* | 1.04 [1.03, 1.05]* | 13 (0/6, 3/8) |
| pose=tilted | 1.06 [1.05, 1.07]* | 1.25 [1.23, 1.27]* | 1.17 [1.16, 1.19]* | 13 (0/7, 0/13) |

Paired RMS ratios, `photometric`:

| slice | C/P1 | C/P2 | P1/P2 | conditions (sig < 1 / sig > 1 for C/P1, C/P2) |
|---|---|---|---|---|
| all | 1.05 [1.04, 1.06]* | 1.06 [1.05, 1.07]* | 1.01 [1.00, 1.02]* | 26 (7/12, 8/14) |
| D=16 | 1.10 [1.06, 1.14]* | 1.00 [0.95, 1.04] | 0.91 [0.89, 0.93]* | 4 (0/3, 2/2) |
| D=24 | 1.05 [1.04, 1.06]* | 1.06 [1.04, 1.08]* | 1.01 [0.99, 1.03] | 6 (2/3, 1/4) |
| D=32 | 1.06 [1.05, 1.07]* | 1.17 [1.15, 1.18]* | 1.10 [1.08, 1.11]* | 8 (3/4, 1/5) |
| D=48 | 1.00 [0.99, 1.01] | 0.98 [0.97, 1.00]* | 0.98 [0.96, 0.99]* | 8 (2/2, 4/3) |
| blur=0.5 | 1.01 [0.99, 1.04] | 1.06 [1.03, 1.09]* | 1.04 [1.03, 1.06]* | 8 (2/2, 2/5) |
| blur=1.0 | 0.95 [0.95, 0.96]* | 0.92 [0.91, 0.94]* | 0.97 [0.96, 0.98]* | 8 (5/2, 5/1) |
| blur=2.0 | 1.11 [1.09, 1.12]* | 1.12 [1.10, 1.14]* | 1.01 [1.00, 1.03] | 6 (0/4, 1/4) |
| blur=3.0 | 1.24 [1.22, 1.27]* | 1.26 [1.23, 1.30]* | 1.01 [0.99, 1.04] | 4 (0/4, 0/4) |
| pose=frontal | 1.04 [1.04, 1.05]* | 1.02 [1.01, 1.03]* | 0.98 [0.97, 0.99]* | 13 (3/7, 5/5) |
| pose=tilted | 1.05 [1.04, 1.06]* | 1.09 [1.07, 1.11]* | 1.04 [1.03, 1.05]* | 13 (4/5, 3/9) |

Findings:

1. No wrong label and no false positive in any arm, method or condition; a
   coded marker gets the correct ID or none.
2. Under `projective-center` the thin plain arm P2 beats the coded arm:
   C/P2 = 1.16 [1.15, 1.17], significantly worse in 21 of 26 conditions,
   better in 3 (frontal, D = 32–48, blur ≤ 1). The gap grows with blur (1.08 at
   blur 0.5, 1.30 at blur 3) and tilt (1.25 tilted vs 1.08 frontal).
3. The filled plain arm P1 is close to C (C/P1 = 1.05, never significantly
   better) and worse than P2 (P1/P2 = 1.11). C vs P1 isolates the code band
   (same outer and hole edges); P2 vs P1 conflates ring size with the filling.
4. Under `photometric` the differences are small and of mixed sign: C/P1 1.05,
   C/P2 1.06 overall, C significantly better than P2 in 8 conditions and worse
   in 14; best at blur 1.0 (C/P2 0.92), worst at blur ≥ 2 (1.12–1.26); at D = 48
   the arms are within 2 %.
5. Photometric refinement lowers RMS by 2.0–2.5× in every arm: the method
   matters far more than the marker kind. Its RMS is non-monotone in blur
   (≈ 0.04 px at blur 1, 0.06 px at blur 0.5, up to 0.07–0.10 px at blur 2–3 for
   D ≥ 24); at blur 0.5 it is about equal to projective in most conditions.
6. Mean bias is small against the RMS in frontal conditions (0.001–0.03 px);
   tilted conditions reach 0.02–0.07 px, similar across arms.

"Plain is more precise" holds for the default projective path and a thin plain
ring, by 10–25 % in RMS; it is not a general property of plain rings, and under
`photometric` the coded penalty is a few percent of mixed sign.

### Sparse boards

Sparse cells against the same cells of the uniform board (coded cells vs C,
plain cells vs P1), geometric mean over conditions where the sparse board is
resolved and ≥ 100 cells are common:

| arm | slice | coded, S/C (projective) | plain, S/P1 (projective) | coded, S/C (photometric) | plain, S/P1 (photometric) | conditions coded, plain (proj; phot) |
|---|---|---|---|---|---|---|
| S2 | all | 1.01 [0.99, 1.02] | 1.03 [1.03, 1.04]* | 1.00 [0.99, 1.00] | 1.01 [1.00, 1.01]* | 26, 26; 26, 26 |
| S2 | frontal | 1.00 [0.98, 1.01] | 1.02 [1.01, 1.03]* | 1.00 [0.99, 1.00] | 1.01 [1.00, 1.01]* | 13, 13; 13, 13 |
| S2 | tilted | 1.02 [1.00, 1.05] | 1.05 [1.04, 1.06]* | 1.00 [0.98, 1.01] | 1.00 [1.00, 1.01]* | 13, 13; 13, 13 |
| S3 | all | 1.00 [0.99, 1.01] | 1.04 [1.03, 1.05]* | 1.01 [0.99, 1.02] | 1.01 [1.00, 1.01]* | 17, 26; 19, 26 |
| S3 | frontal | 1.01 [0.99, 1.02] | 1.02 [1.01, 1.03]* | 1.01 [1.00, 1.02] | 1.01 [1.00, 1.01]* | 11, 13; 11, 13 |
| S3 | tilted | 0.99 [0.96, 1.01] | 1.06 [1.05, 1.07]* | 1.00 [0.98, 1.03] | 1.00 [1.00, 1.01]* | 6, 13; 8, 13 |

Representative absolute RMS (px), frontal, blur 1 (coded / plain cells):

| D | method | C | P1 | S2 | S3 |
|---|---|---|---|---|---|
| 32 | projective | 0.065 | 0.066 | 0.066 / 0.064 | 0.061 / 0.065 |
| 48 | projective | 0.065 | 0.065 | 0.063 / 0.066 | 0.069 / 0.065 |
| 32 | photometric | 0.039 | 0.046 | 0.039 / 0.046 | 0.037 / 0.046 |
| 48 | photometric | 0.032 | 0.035 | 0.032 / 0.035 | 0.033 / 0.035 |

Recall and anchoring (`projective-center`, all 32 conditions, 320 images per
arm):

| arm | images with no board frame | recall (matched / visible) | matched, unlabelled | wrong | false pos |
|---|---|---|---|---|---|
| C | 58 | 0.847 | 5148 | 0 | 0 |
| P1 | 0 | 0.888 | 0 | 0 | 0 |
| P2 | 0 | 0.884 | 0 | 0 | 0 |
| S2 | 77 | 0.845 | 7168 | 0 | 0 |
| S3 | 101 | 0.827 | 9338 | 0 | 0 |

Findings:

1. A sparse board's coded cells locate their centre as well as a fully coded
   board's, under both methods (S/C 0.99–1.02, no interval excludes 1 overall).
2. Under `projective-center` its plain cells are 3–4 % worse than P1's (1.05–1.06
   tilted, up to 1.10–1.16 in single blurred/tilted conditions), with identical
   ink; the cause is not tested (S and P1 also differ in neighbouring code bands
   and origin dots; backlog ALGO-032). Under `photometric` the gap is 0–1 %
   (S/P1 1.00–1.01): the per-cell model fits each plain cell as well as on the
   uniform plain board.
3. No wrong ID, no wrong cell, no ID on a plain cell and no false positive in any
   condition; an unanchored image reports no board frame and no labels.
4. Anchoring is the cost of sparsity: no board frame in 18 % of images for C,
   24 % for S2, 32 % for S3, all at low resolution and high blur (D = 16 at blur
   ≥ 2 for every coded arm; S3 also at D = 24–32 with blur 2–3 and tilted D = 16,
   blur 0.5–1). There the coded arm's markers are unlabelled in 80–100 % of
   matches (a decode-resolution limit, not a centring result) and a sparse
   board's plain cells lose their labels too, while the dotted plain boards
   anchor in every image. See [anchoring](anchoring.md#sparse-coded-targets).

## Limits

- **Synthetic scenes** use Gaussian (and in places disc) PSFs, ideal ink,
  additive noise of fixed σ, a pure power-law response and a hard clip at 255
  with no blooming. The photometric model was designed against such scenes, so
  its synthetic error is optimistic for real images.
- **The ablation's renderer is point-sampled** (a pixel is ink or paper from its
  centre) before blurring; aliasing at blur 0.5 likely contributes to the flat
  photometric RMS there. Ten images per condition make the per-condition tilted
  SE large (up to 0.02 px at 0.4–0.5 px RMS). One noise level, one lattice, one
  pitch/size ratio, sequential base-profile IDs, no saturation, no distortion.
  Unlabelled coded markers are excluded from C's RMS (its RMS at low resolution
  is on the easiest images). The `tilted` pose (median anisotropy 1.17) is
  milder than a real 45–60° view.
- **The exposure series** covers one marker scale (17 px), a linear
  illumination gradient and no real exposure series (backlog ALGO-022).
- **Real controls** are few: three held-out captures per dataset, a single
  sharp exposure per view (real same-pose noise repeatability is unmeasured),
  and rtv3d has no independent geometry (display-pixel snapping floors every
  proxy).
- **The confidence study** was measured with the constant blur-gradient
  coefficient (−1.24) and no floor; the envelope and the floor change the
  confidence values (sharp markers ≈ −0.2 on synthetic goldens, ≈ −0.03 on real
  ones) and were not re-run through these ranking tables.
- **Near the validity limit** (σ/R 0.2–0.25) the real blur-gradient bias is
  1.3–5× the bound and the synthetic covariance on coded markers is 1.6–2.25×
  short; modelling it needs a capture with a known focus field or an aberrated
  PSF in the renderer (backlog ALGO-026).
- **The floor** (0.0015 R) is an empirical constant from one displayed-target
  capture; its cause is unknown.
