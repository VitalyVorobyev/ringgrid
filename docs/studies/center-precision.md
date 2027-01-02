# Centre precision

How precisely does ringgrid locate a marker centre, how honest is the error it reports, and what does
the marker kind (coded, plain, sparse) cost? Evidence for
[ADR-022](../decisions/022-photometric-center-refinement.md) (the photometric fit),
[ADR-029](../decisions/029-photometric-confidence-error-model.md) (error model, confidence) and the
precision half of [ADR-030](../decisions/030-sparse-coded-targets.md). The default conic centre has its
own studies: [joint rims](joint-rims.md) and [centre validation](center-validation.md).

The quantity is the image of the physical centre, in input pixels; integer coordinates are pixel
centres. Error is estimate minus reference. `R` is the marker's outer radius and σ the Gaussian blur
width, both in pixels.

## What to expect

Centre RMS in px on synthetic scenes, over correctly labelled markers:

| Scene | `ProjectiveCenter` (default) | `Photometric` |
|---|---|---|
| ≈ 33 px across, contrast 80, glare blob, σ 0.8 / 1.5 / 2.5 / 3 | 0.019 / 0.036 / 0.101 / 0.165 | 0.008 / 0.012 / 0.026 / 0.039 |
| same, contrast 40, σ 0.8 / 1.5 | 0.036 / 0.079 | 0.014 / 0.022 |
| 32 px across, no glare, σ 1–3, no lens distortion | 0.028 | 0.028, accepted fits alone 0.015 |
| same with lens distortion, camera supplied | 0.028 | 0.022, accepted fits alone 0.015 |
| same with lens distortion, self-estimated | 0.027 | 0.036, accepted fits alone 0.020 |
| same with lens distortion, no lens model | 0.027 | 0.067: biased by the distortion |
| R 17–33, any marker kind, σ ≤ 3, no glare | — | median 0.012–0.016 per kind |
| R 8, σ ≤ 1.5 | — | 0.018–0.054 |

On real images only repeatability and proxies are available: 0.0176 px RMS drift under added blur on a
sharp precision plate, a median 0.047 px against a geometry-robust proxy on rtv3d.

**When the default fails.** Saturated glare (one illumination gradient cannot describe it), heavy blur,
and no board homography, where the centre stays at the conic seed.

**When photometric fails.** A failed fit is rejected and the marker keeps its conic seed.

- σ > 0.25 R: rejected (`TooBlurred`). σ itself is wrong there (+18 … +41 % at 0.375 R), and real
  centres were 0.3–0.7 px off at a stated 0.16 px.
- σ/R 0.2–0.25: accepted, but under a real blur gradient the bias is 1.3–5× the reported systematic,
  and on coded markers χ² against the covariance is 1.6–2.25. Cut σ/R > 0.2 if that matters.
- More than half the patch saturated and a centre σ above 0.08 px: rejected (`InsufficientPixels`).
- Lens distortion without a lens model: accepted and biased, 0.056 px already at σ 1. With one, the
  centres follow the lens (see [the bend of a known lens](#the-bend-of-a-known-lens)).

## Findings

1. Photometric is 2.4–4.2 times more accurate than the default under glare. On clean scenes with a lens
   model its accepted fits are better and its few rejected ones worse ([joint rims](joint-rims.md)).
2. Its covariance matches Monte-Carlo scatter (0.94–1.05× for white noise, 0.95–0.97× for noise
   correlated over 1 px), but it cannot see a bias common to the whole marker.
3. Two effects escape the fit's covariance: a scatter of about 0.0017 R per axis on sharp real markers,
   and a blur-gradient bias `b = κ σ ∇σ`. The first is the floor in `cov`, the second is
   `systematic_px`. Use `center_error_cov()` for weights.
4. Print radii must be estimated per image; nominal radii bias σ by up to +0.365 px.
5. Exposure and camera response do not move centres until the paper clips (≤ 0.0007 px).
6. A known lens must bend the model within the marker. With a local homography alone, a fifth of the
   distortion's pull stayed in the centre, invisible in the reprojection error of a calibration.
7. The marker kind matters little: a coded ring's RMS is 1.10× that of the same ring with the gap
   filled for the default, 1.05× for photometric. Sparse cells equal the uniform board's.

## The photometric fit

`blur_center_benchmark` renders the default hex board with 0.84 mm strokes instead of the nominal 1.152
mm, as real prints can have, and detects it with the nominal target. At contrast 80 and σ 3 the default
returns 972 and photometric 995 of 1,001 visible markers; at σ 4, 776 and 809. At σ 4 the 21 markers
whose fit was rejected have 0.857 px RMS against 0.069 px for the 788 accepted ones.

In the target matrix (`photometric_target_matrix`) one cell at R 17–33 exceeds 0.05 px, and it is a
decode failure: coded rect at R 17, σ 3, 20° has 0.246 px RMS, with 48 of 144 markers found and one
wrong ID.

### Print radii and the curved edge

Where blur is comparable to the ink stroke, blur and stroke width trade off (corr(r0, σ) ≈ +0.97, r0
the hole radius). Rules that follow:

- **No precision weights, per-sample gates or tight iteration cap in the radii consensus.** Each
  favours thick-stroke fits: together they put a 4.60 mm hole at 4.477 mm while the individual fits
  average 4.601–4.606 mm. Hence an unweighted robust mean, a 4× iteration budget and a gate on the
  consensus' own standard error.
- **The blurred circular edge needs the second-order curvature term.** With the first order, r0 is off
  by −1.24 % at σ = 0.35 r0; with the second, −0.61 %. Third order diverges (+13 % at 0.45).
- **r0 is not identifiable beyond σ ≈ 0.35 r0**: the hole blurs as a whole, and even an exact profile
  leaves it open. Remaining bias there is −0.7 … −1.2 %. A 5.6 / 2.8 mm plain rect annulus at R 8, σ
  1.5 keeps a −3 % σ bias even with the true radii (backlog ALGO-024).

With the stroke widened by 0.18 mm, nominal radii give 0.0290 px centre RMS and +0.118 px σ error on a
coded target, per-image radii 0.0154 and +0.017 px. On the altered plain target per-image radii cut the
σ error from +0.365 to +0.008 px and move the centre RMS by only 0.0005 px.

### Plain markers keep the homography's rotation

A plain annulus looks the same rotated about its centre, so a free 2×2 local map has a nearly flat
valley: the solver creeps along it and drags the centre. A plain marker's map is therefore fitted
without the rotation direction. On a private plate (58 × 58 plain rings, 56 views, rings 80–120 px
across):

| | map fully free | rotation constrained |
|---|---|---|
| photometric centres of 6356 markers | 2068 (32.5 %) | 6356 (100 %) |
| iterations, median / p90 | 30 (cap) / 30 | 9 / 12 |
| smooth-fit residual | 0.0238 px | 0.0163 px |

The residual is 1.20× the reported σ, which bounds how far the covariance understates. A larger
iteration cap (some fits need up to 283), a looser convergence test (stops up to 1.8 reported σ away)
and a stiff rotation prior (keeps the valley) were all worse.

### The bend of a known lens

A homography fitted to the marker's neighbourhood holds the value and the slope of the lens there, and
its quadratic part becomes a centre shift towards the image centre. The fit therefore adds the lens's
second- and third-order terms, computed once per marker, without a free parameter. Ray-traced images of
a 31 × 28 coded board (rings of 20 px radius, σ 0.8, f = 1200 px, noise 1.5), four sequences of 16 views
per lens, the lens calibrated from the photometric centres of a first run without one; medians in px:

| k1 | local map | mean radial error | centre RMS | reprojection RMS | ray error RMS |
|---|---|---:|---:|---:|---:|
| −0.10 | homography | −0.0037 | 0.0058 | 0.0039 | 0.0099 |
| −0.10 | with the bend | +0.0001 | 0.0039 | 0.0039 | 0.0006 |
| −0.35 | homography | −0.0135 | 0.0162 | 0.0041 | 0.0425 |
| −0.35 | with the bend | +0.0001 | 0.0039 | 0.0039 | 0.0008 |

- The default has 0.0011 and 0.0019 px of ray error on the same rings. Without a lens model the
  photometric centres keep the whole pull: −0.019 and −0.064 px.
- The reprojection RMS hardly shows the error; the rays of the calibrated camera do.
- The error grew with the squared ring size (−0.004, −0.019 and −0.076 px at R 10, 20 and 40 under k1
  −0.35). With the bend it is below 0.001 px at all three.
- **Trap: a scene made by resampling a pinhole image through the lens has a radial offset of its own**,
  +0.004 px in the golden coded scene, where the pinhole image itself has none. Its cause is not known.
  Judge effects of this size on images whose pixels integrate rays through the lens.

### Covariance under correlated residuals

The inverse Fisher information assumes independent pixels. With noise correlated over about 1 px, as
demosaicing produces, it reports 0.29–0.38× the true scatter. The sandwich covariance with a fitted
noise autocovariance fixes that. Three traps when touching it:

- Correct the residual statistics for the part of the noise the fit absorbs; without that σ is about 20
  % low.
- Use the correlated term only when it exceeds 3 standard errors; otherwise white noise at σ 3 is
  inflated 1.25–1.35×.
- Take the statistics from the residual part antisymmetric about the centre. Symmetric misfit cannot
  move the centre, yet would inflate plain markers' σ by 1.2–2×.

It is conservative under asymmetric misfit: 1.4–2.1× the scatter on coded markers with an anisotropic
(ratio 1.8) or disc PSF. Bias stays ≤ 0.015 px under every misfit tried (halo, disc, gamma 0.8,
anisotropy, correlated noise).

## Centre error model

A private focus-gradient capture (six cameras, 20 views each, displayed coded hex with R ≈ 16 and plain
rect with R ≈ 8) measures what the fit's covariance misses. "White" is each marker against the mean of
its six nearest neighbours; "along `b`" is the error along the predicted systematic, with camera and
poses fitted on sharp markers.

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | > 4 |
|---|---:|---:|---:|---:|---:|---:|
| coded: white χ²/dof, covariance alone | 6.7 | 3.9 | 1.5 | 1.0 | 1.3 | 3.5 |
| coded: white χ²/dof, with the floor | 1.07 | 0.91 | 0.70 | 0.66 | 1.29 | 2.80 |
| plain: white χ²/dof, with the floor | 0.84 | 0.72 | 0.98 | 1.88 | 5.2 | — |
| coded: error along `b` / mean ‖b‖ (px) | 0.000 / 0.013 | 0.004 / 0.033 | 0.034 / 0.056 | 0.058 / 0.078 | 0.124 / 0.110 | 0.435 / 0.177 |
| plain: error along `b` / mean ‖b‖ (px) | −0.008 / 0.011 | 0.003 / 0.030 | 0.065 / 0.049 | 0.230 / 0.077 | 0.63 / 0.12 | — |

The predicted systematic has the right sign. On coded markers it covers 0.6–1.1× the error up to σ 4 px
and under-predicts 2.5× above that; it under-predicts 1.3–5× on plain markers above σ 1.5 px (backlog ALGO-026).

### The floor on sharp centres

The excess scatter on sharp markers is 0.029 px per axis at R ≈ 16 and 0.014 px at R ≈ 8, about 0.0017
R on both; hence `center_floor_rel` = 0.0015. It is not in the fit (synthetic χ²/dof is 1.06–1.46 for
every kind, R 8.5–33, σ 0.6–4 up to a fifth of R) and not in the print (≤ 1.2–2.6 µm of 4.7–6.9 µm
repeats across cameras). The cause is unknown and it was measured on displayed targets only. Set it to
0 for synthetic images or a precision target.

### κ: the blur-gradient coefficient

Where blur varies across the image, the fit lands toward the sharper side by `b = κ σ ∇σ`. This is an
estimator bias: under light-conserving defocus the marker's intensity centroid does not move. κ is
negative and depends on σ/R, the marker kind and the PSF form (`blur_gradient_bias_matrix`,
`center_error_model_matrix`):

| σ / R | < 0.05 | 0.075–0.1 | 0.125–0.15 | 0.175–0.2 | 0.225–0.25 |
|---|---:|---:|---:|---:|---:|
| coded, light-conserving (scatter) blur | −2.76 | −1.24 | −1.17 | −1.35 | −1.71 |
| plain, scatter blur | −3.04 | −1.72 | −1.48 | −1.11 | −0.86 |
| coded, gather blur | −0.75 | −0.41 | −0.58 | −0.79 | −1.33 |
| plain, gather blur | −0.79 | −0.50 | −0.66 | −0.49 | −0.50 |
| **law in the code** | −3.0…−2.5 | −2.0…−1.83 | −1.67…−1.5 | −1.40…−1.48 | −1.66…−1.85 |

The law is a conservative envelope, not a fit, because κ differs by 2× and more between PSF forms and
kinds; that is also why `b` is reported and never applied. With it the total covariance has χ²/dof ≤
1.78 on all 206 synthetic gradient cells (up to 9.5 without `b`) and covers the along-gradient error in
all but two cells at the limit. The filled plain cells of a sparse target measure −1.3 … −1.93, up to
12 % beyond the envelope (backlog ALGO-033).

### Does a calibration need it?

Held-out reprojection RMS on sharp markers of the same capture (coded / plain, px): unweighted 0.0776 /
0.0848, cut at σ < 2 px 0.0737 / 0.0834, `cov` 0.0756 / 0.0837, `center_error_cov()` 0.0748 / 0.0830.
The total is honest weighting without losing the gain of a cut; it does not beat a cut. A calibration
absorbs most of the bias anyway: 92 % of its energy goes into the intrinsics and poses, mainly as an
`fy/fx` change of +3.1 … +4.6e-4. It matters where the aspect ratio or the blur is itself the
measurement.

## Exposure and saturation

`photometric_exposure_series` exposes one radiance at gains 0.25–3 and response γ 0.8, 1 and 1.25 (R
17, σ 1 and 2, coded and plain hex).

- **Below clipping** nothing moves: centres ≤ 0.0007 px at the nominal gain for any γ, radii ≤ 0.022
  px, σ ≤ 0.008 px. A non-unit γ shifts the fitted radii by 0.06–0.21 px and σ by up to ±1.2 %; the
  per-image radii absorb it.
- **Once the paper clips** (gain 2–2.5) coded centres move 0.003–0.007 px toward the less saturated
  side, growing with the illumination asymmetry; fixed radii do not help. Plain centres stay within
  0.0015 px (backlog ALGO-025). σ moves by up to −0.065 px, and plain targets lose the radii consensus
  past 75 % masked.
- **Gain 3** is unreliable: radii are erratic, σ is off by up to ±0.25 px.
- No exposure produced a wrong label.

### Saturation gate

A fit is rejected when more than half its patch is saturated **and** its centre σ exceeds 0.08 px.
Without a gate 316 of 131,117 accepted centres were more than 0.5 px off, up to 2.20 px.

| Rule | Kept > 0.5 px | Kept > 0.1 px | Good fits lost |
|---|---:|---:|---:|
| none | 316 | 2,690 | 0 |
| masked > 0.8 | 0 | 691 | 10,794 |
| unmasked pixels < 400 | 0 | 644 | 16,945 |
| σ > 0.05, any patch | 0 | 665 | 1,241 |
| masked > 0.5 and σ > 0.05 | 0 | 950 | 730 |
| **masked > 0.5 and σ > 0.08** | **0** | **1,411** | **136** |

The masked fraction alone throws away good fits; the reported σ separates the bad ones because it stays
roughly honest under saturation (83–92 % coverage of the 95 % ellipse up to 80 % masked). The limit is
where the fit stopped beating the conic centre: 0.085 against 0.119 px at σ 0.065–0.08, 0.123 against
0.116 at 0.08–0.1.

## Photometric confidence

Confidence uses the precision `1/(1 + σ_eff / 0.03 px)` (ADR-029).

- On 45,543 synthetic centres (`blur_gradient_confidence`; median error 0.013 px, p90 0.027 px) it
  finds errors above 0.05 px with AUC 0.917 on held-out scenes; an edge-sharpness confidence scores
  0.821. The predicted error is right to 1.01–1.08× in every blur band; errors are 1.45× the covariance
  alone at σ ≥ 3.
- On rtv3d (5,876 centres) it ranks the cubic proxy's errors above 0.1 px with AUC 0.83 (0.44 in the
  top band, which has only 26 usable markers).
- **Trap: the 8-neighbour homography leave-one-out residual is not a centre error on rtv3d.** It makes
  the most confident centres look worst (top band median 0.38 px). It measures the e-reader's snapping
  of marker rows and columns to display pixels, which explains 94 % / 92 % of the per-marker offset in
  x / y, and lens curvature; both grow with ring size. Use a cubic warp over 20 neighbours instead.
- In the precision sweep no photometric centre falls below the default `min_confidence`, so the form
  changes no output there.

## Paired metrology on real controls

The reference on a real image with added blur (σ 1.5 px) is the same estimator on the original.

- IPGS precision plate: drift 0.0176 px RMS over 859 markers, the same with radii pooled over training
  captures. All 12 views pass the independent origin-dot check. Displayed rtv.t target: 0.0331 px, and
  0.0383 px with pooled radii.
- rtv3d: per-image and pooled radii agree to 0.0031 px RMS; nominal radii differ by 0.1785 px. There is
  no absolute reference.
- Synthetic control: 0.0150 px RMS without a gradient, repeatability about 0.01 px per axis. Reversing
  a blur gradient shifts the centre by 0.028 px, and the covariance alone then covers the truth for 37
  % of markers instead of 91 %.

## Coded vs plain markers

`tools/run_coding_ablation.py`: one 12 × 12 rect lattice, identical pose, blur and noise per image. C
is coded, P1 the same footprint with the gap inked, P2 a thin ring at the nominal radii. Diameter 16–48
px, σ 0.5–3, frontal and tilted. Geometric-mean RMS (px) over the 26 conditions with at least 300
common markers:

| method | C | P1 | P2 | C/P1 | C/P2 |
|---|---|---|---|---|---|
| `ProjectiveCenter` | 0.055 | 0.050 | 0.048 | 1.10 [1.08, 1.12] | 1.15 [1.13, 1.17] |
| `Photometric` | 0.055 | 0.052 | 0.054 | 1.05 [1.04, 1.06] | 1.02 [1.01, 1.03] |

The coded penalty grows with blur (C/P1 1.22 default, 1.18 photometric at σ 3) and vanishes for
photometric at 48 px (0.99). For diameters ≥ 24 px and σ ≤ 1 photometric is not better than the default
here (0.054 against 0.051).

### Sparse boards

Same cells, sparse (`code_period` 2 and 3) against uniform: overall ratios are 0.97–1.00 for coded
cells and 1.00 for plain cells, with both methods. The cost is anchoring: of 320 images 58 are
unresolved for C, 77 for period 2, 101 for period 3, 0 for P1 and 1 for P2. No arm produced a wrong
label or a false positive. See [anchoring](anchoring.md).

## Tried and rejected

None of these is in the tree. ADR-022 and ADR-029 list the options rejected without further
measurements here. The ink moment (`moment_centers`) and pooled radii remain as `study` comparators;
the moment has the same gradient bias as the fit and drifts more under added blur (0.022 against 0.017
px).

| Tried | Why not | Retry when |
|---|---|---|
| A gradient term in the fit | Removes about 90 % of the synthetic bias, but the calibration residual moves by 0.003 px; +14 % time; up to 1.4–1.8× the error on plain rect without a gradient | blur or aspect ratio is the measurement |
| A second pass with the neighbour-plane gradient held fixed | Leaves 0.46 of the bias against 0.50 for subtracting the law, at 2.1–2.3× the time | a better `∇σ` is available (0.16 with the true one) |
| Subtracting `b` from the centre | κ varies too much with the PSF form and marker kind | the caller has a calibrated focus model |
| A capture-wide σ² field for `∇σ` | Held-out 0.0751 / 0.0832 against 0.0748 / 0.0830; worse above σ 3 | a known focus field |
| Releasing centres beyond 0.25 R | Good under uniform blur (χ² 1.2–1.5), not under a gradient; κ is unmeasured there | κ measured there |
| Inflating `b` 2× or 3× in the weights | Coded held-out 0.0756 / 0.0765, against 0.0748 | — |
| Isotropic PSF only | Anisotropy costs ≈ 2 ms per fit at small blur and cuts RMS 10–13 % (coded) under a ratio of 1.8 | — |
| Fitting the covariance factor and κ together | Worse held-out AUC (0.912 against 0.932), driven by a few outliers | — |
| Fitting blurred patches inside the calibration (synthetic, four views) | Held-out 0.0550 px against 0.1804 px under a gradient, but no support for a free blur slope or a focal-length claim | as calibration research |

## Limits and open gaps

- **Not every number is from the current estimators.** Only the glare benchmark, the coding ablation
  and the two conic studies were run on them. The other photometric results used a code-sector model
  without the correlated-blur term, which affects coded markers under blur. The conic centres in the
  saturation study had neither rim balancing nor the joint fit, so the 0.08 px break-even is probably
  too lenient today: re-run the exposure series before tuning the gate.
- The confidence rankings used a constant κ of −1.24 and no floor.
- Synthetic scenes use Gaussian or disc PSFs, ideal ink, fixed noise and a hard clip without blooming,
  and the fit was designed against them. Real precision is worse.
- The ablation renders point samples before blurring, so aliasing inflates RMS at σ 0.5. Its "tilted"
  pose is milder than a real 45–60° view, and unlabelled markers are not scored.
- Large rings (R 55, few per image) are under-covered in the matrix: scatter ratio 0.50–0.82.
- No real exposure series (backlog ALGO-022), and real same-pose repeatability is unmeasured.

## Reproduce

From the repository root. `CEM_*`, `MATRIX_*` and `GRADIENT_*` variables restrict the sweeps; each
test's header lists them.

```sh
# Glare and blur benchmark (first rows of the first table); reported against empirical covariance
BLUR_BENCH_CONTRAST=80 cargo test --release -p ringgrid --test blur_center_accuracy \
  -- --ignored --nocapture --test-threads 1 blur_center_benchmark
cargo test --release -p ringgrid --test blur_center_accuracy \
  -- --ignored --nocapture scene_covariance_monte_carlo

# Every kind; model misfit; scale; exposure and the gate sweep (≈ 80 s with MATRIX_THREADS=12)
for t in photometric_target_matrix photometric_misfit_matrix photometric_scale_matrix \
         photometric_exposure_series; do
  cargo test --release -p ringgrid --test photometric_target_matrix $t -- --ignored --nocapture
done

# Edge model, plain rotation and covariance at fitter level
cargo test --release -p ringgrid --lib photometric_center

# Blur-gradient bias and the confidence study
cargo test --release -p ringgrid --features study --test blur_gradient -- --ignored --nocapture

# Centre error model and κ (≈ 20 min on 12 threads); CEM_FLOOR=0 for the fit alone
CEM_FLOOR=0 CEM_SIGMAS=0.6,0.8,1,1.5,2,2.5,3,4 CEM_CSV=/tmp/cem.csv \
  cargo test --release -p ringgrid --test center_error_model -- --ignored --nocapture

# Paired metrology: synthetic (CENTER_MATRIX_FULL=1 for the full sweep) and real (private data)
export CENTER_MATRIX_OUT="$PWD/tools/out/center_metrology/synthetic_independent_final.jsonl"
cargo test --release -p ringgrid --features study --test center_metrology_matrix -- --ignored --nocapture
cargo build --release -p ringgrid --features cli,study --example metrology_frame
.venv/bin/python tools/metrology_real.py --jobs 6
.venv/bin/python tools/metrology_real.py --verify-ipgs-origin
.venv/bin/python tools/score_center_metrology.py "$CENTER_MATRIX_OUT" \
  tools/out/center_metrology/real/observations.jsonl --out tools/out/center_metrology/paired.json

# Coded, plain and sparse markers (≈ 5 min on 12 cores); writes results.json and tables.md
cargo build --release -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_coding_ablation.py --out_dir tools/out/coding_ablation --n_images 10

# Confidence: precision sweep, then rtv3d (private data)
RINGGRID_PRECISION_REFINE=photometric cargo test --release -p ringgrid --test precision_audit \
  precision_full_sweep -- --ignored --nocapture
cargo run --release -p ringgrid-cli --example photometric_confidence_dump -- --out dump.jsonl <strips>
.venv/bin/python tools/rtv3d_confidence_report.py dump.jsonl --display
```

The plain-ring plate and the focus-gradient capture are private, and their calibration scripts are not
in the repository.
