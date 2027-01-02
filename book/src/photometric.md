# Photometric Centre Refinement

Edge-based centres degrade under defocus and glare. Every edge point is the peak of a
radial intensity derivative; once the blur is comparable to the ring and code
band widths, the blurred code sectors pull each edge point in or out depending
on whether the neighbouring sector is paper or ink. The resulting error
depends on the marker's code and the blur, so it does not average out over
the board. The default [joint rim fit](math.md#projective-centre-recovery)
removes most of this error; what remains is largest under heavy blur and
glare.

Both centre estimators start from the conic estimate. The default method
jointly fits the two rims once the board pose is available.
`CircleRefinementMethod::Photometric` uses a separate final stage that fits each
marker's pixels with a model of its blurred print. It is opt-in because it
costs milliseconds per marker. It covers every target kind: the model is
derived from the target, so coded, sparse and plain markers on either lattice
all go through it.

![A coded and a plain marker from a blurred synthetic 30° view (blur σ 1.3 px), enlarged, with the fitted ellipses and the projective and photometric centres against the true centre](assets/marker-zoom.png)

*The coded and the plain marker of a synthetic 30° view (blur σ 1.3 px)
whose two centre estimates disagree most; the true centre comes from the
render.*

## Using it

```bash
ringgrid detect --image photo.png --target target_spec.json --out result.json --refine photometric
```

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:photometric}}
```

In Python, `cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC`.

## When it is worth it

The default joint rim fit is already accurate, and it is much faster. On a
coded board without glare, rings 32 px across, blur σ 1–3 px, tilts up to 45°,
both methods were scored on the same rings (centre RMS / 95th percentile, px):

| Lens | Default | Photometric |
|---|---:|---:|
| no distortion | 0.028 / 0.048 | 0.028 / 0.026 |
| distorted, camera model given | 0.028 / 0.044 | 0.022 / 0.025 |
| distorted, self-undistort | 0.027 / 0.046 | 0.036 / 0.032 |
| distorted, no lens model | 0.027 / 0.046 | 0.067 / 0.095 |

- **Use the default** for most work, and always when the lens distorts and
  you give no lens model: the photometric model then cannot follow the
  distortion across a marker.
- **Use photometric** with glare or low contrast (its errors are 2.4–4.2 times
  smaller in the [benchmark below](#accuracy)), when most centres must be as
  close as possible (the 95th percentile above), or when you need a covariance
  per centre. Give it a camera model or enable self-undistort if the lens
  distorts.
- A few rings in a thousand fail the photometric fit and keep a less accurate
  centre, up to about 1 px off. Without them its RMS in the first three rows is
  0.015–0.020 px. Check `center_source`, and drop or down-weight markers that
  are not `photometric`.

## Model

For every pixel `x` of a patch around the marker:

```text
I(x) = B(x) − A(x) · P(u(x); σ)
```

- `u(x)` is the board point (mm from the marker centre) the pixel sees,
  through the board homography corrected per marker by a free translation
  `p` and a 2 × 2 matrix. The marker centre is imaged exactly at `p`, the
  reported centre: no ellipse centre is involved, so perspective causes no
  bias. With a camera model or self-undistort, `u` also follows the bend of
  the lens across the marker (its second- and third-order terms).
- `P` is the ink the target prints around the marker: its rings and code band
  with the code sectors of its codeword (coded), or its filled annulus
  (plain; on a sparse target, per cell), plus the edges of the neighbouring
  markers and any origin dots nearby. It is blurred by a Gaussian PSF of width
  `σ` with a fitted anisotropy (lenses are often astigmatic). Where a sector
  meets a circular edge, a first-order correction accounts for correlated
  blur across the two boundaries.
- `B` (paper) and `A` (paper − ink) are affine across the patch, absorbing
  vignetting and illumination gradients; a marker left with excess residual,
  typically next to glare, is refitted with a cubic paper level.

The fit is Levenberg–Marquardt with Huber weights. Pixels at or above
`saturation_level` (250) and their neighbours are left out.

**Printed radii.** Printed boards often differ from the nominal stroke width,
and a code band modelled at the wrong radius biases the centre. With
`estimate_print_radii` (default on) a first pass fits the edge radii on up to
16 markers and their consensus is used for every final fit, so the stage runs
two passes. On a sparse target with too few coded markers in view, the hole
edge is estimated from the plain cells and the code band keeps its nominal
edges. The estimate is reported in
`DetectionDiagnostics::photometric_print_radii_mm`.

## Outputs

An accepted fit sets `center_source` to `photometric`:

```json
"center_source": {
  "kind": "photometric",
  "cov": [[0.0011205591767507693, 1.6544783727797714e-06],
          [1.6544783727797714e-06, 0.0011238044383674614]],
  "systematic_px": [0.0012012847549042955, 0.0016831762229559215],
  "blur": {
    "sigma_px": 0.8622912684495995,
    "anisotropy": [-0.041993530316499765, 0.09159439546794489],
    "cov": [[7.902084610473719e-05, -2.5482954176173084e-07, 1.479753241971701e-05],
            [-2.5482954176173084e-07, 0.0005035734918181301, 7.914149898612875e-06],
            [1.479753241971701e-05, 7.914149898612875e-06, 0.0005678842138516292]]
  }
}
```

(marker 59 of `ringgrid detect --image testdata/target_3_split_00.png
--target testdata/board_ringgrid.json --refine photometric`.)

| Field | Meaning |
|---|---|
| `cov` | 2 × 2 statistical covariance of the centre, px² |
| `systematic_px` | predicted systematic displacement `b` from a blur gradient, px (`null` with fewer than 4 neighbouring fits) |
| `blur.sigma_px` | Gaussian edge width σ, including the pixel's area: `√(σ_psf² + 1/12)` for a Gaussian PSF |
| `blur.anisotropy` | `[a, b]` of the PSF covariance `σ² [[1 + a, b], [b, 1 − a]]` |
| `blur.cov` | 3 × 3 covariance of `(σ, a, b)` |

In Rust, `DetectedMarker::photometric()` returns this record and
`DetectedMarker::center_error_cov()` the total error covariance to weight a
calibration by. The homography and its RANSAC statistics are refit from the
refined centres, and the geometric verification runs on them.

## Error model

- **Statistical (`cov`).** A sandwich covariance that accounts for
  pixel-to-pixel correlation of the residuals (demosaicing, compression,
  model misfit), which would otherwise understate the scatter about threefold.
  On synthetic scenes it matches the error against truth: χ²/dof 1.06–1.46
  for every target kind, outer radius 8.5–33 px, blur up to a fifth of the
  radius. On real captures sharp markers scatter more, about 0.0017 × the
  outer radius per axis, so a floor of `center_floor_rel` × outer radius
  (default 0.0015) is added in quadrature. Set it to 0 for synthetic images.
- **Systematic (`systematic_px`, `b`).** When the blur changes across a
  marker (a tilted board or tilted-focus camera), the fit, which uses one PSF
  width per marker, lands towards the sharper side by about `b = κ · σ · ∇σ`,
  with `∇σ` the blur gradient from the marker's neighbours. One conservative
  envelope for `κ` covers target kinds and PSF shapes:

  | σ / R | 0.025 | 0.075 | 0.15 | 0.19 | 0.25 |
  |---|---:|---:|---:|---:|---:|
  | κ | −3.0 | −2.0 | −1.5 | −1.4 | −1.85 |

  (`R` the outer radius in px; linear between the points.) `b` bounds the
  bias's size; it is an uncertainty to add, not a correction to apply.

The total, `center_error_cov() = cov + b bᵀ`, is what to weight by: on
synthetic scenes with a blur gradient it gives χ²/dof ≤ 1.8 in every cell,
where `cov` alone reaches 9.5.

**Confidence.** An accepted fit sets the marker's `confidence` from its total
error in place of the edge-fit factors: the factor is `1 / (1 + s / 0.03 px)`
with `s` the per-axis standard deviation, so it is one half at 0.03 px. A
`min_confidence` cut then keeps markers of similar precision across a
defocused image.

**Rejection.** A fit is rejected — the marker keeps its previous centre — when
it does not converge (`not_converged`), moves more than
`max_correction_shift_px` (default half the outer radius; `shift_too_large`),
has an implausible blur or contrast (`implausible`), measures σ above a
quarter of the outer radius (`too_blurred`, the model's validity limit), or
leaves a residual more than three times the image's typical one
(`poor_fit`). Too few usable pixels (`insufficient_pixels`), a degenerate
system (`degenerate`), and a marker with no cell on the board
(`no_board_position`) are also reported. The status is in
`MarkerDiagnostics::photometric` ([diagnostics](output.md#diagnostics)).

## Accuracy

**Synthetic blur benchmark.** 720 × 540 views of the default hex board
printed with 0.84 mm strokes, markers about 33 px across, tilts 0/20/30°, an
illumination gradient, a saturated glare blob, noise σ 2 grey levels,
adaptive detection. Centre RMS / p95 over decoded markers, px:

| Blur σ | Contrast | Projective centre | Photometric |
|---:|---:|---:|---:|
| 0.8 | 40 | 0.036 / 0.059 | 0.014 / 0.024 |
| 1.5 | 40 | 0.079 / 0.106 | 0.022 / 0.040 |
| 0.8 | 80 | 0.019 / 0.031 | 0.008 / 0.015 |
| 1.5 | 80 | 0.036 / 0.055 | 0.012 / 0.022 |
| 2.5 | 80 | 0.101 / 0.207 | 0.026 / 0.047 |
| 3.0 | 80 | 0.165 / 0.304 | 0.039 / 0.065 |

The methods can retain different markers. At contrast 80 and blur 3,
projective detection retained 972 of 1,001 visible markers and photometric
detection retained 995. At blur 4 these counts fell to 776 and 809.

**Every target kind.** Coded hex and rect, plain hex and rect with and
without dots and a thin plain ring, at outer radius 8/17/33 px, blur
0.8/1.5/3, contrast 40/80, tilt 0/20/30°: for 17–33 px markers the
photometric RMS is 0.012–0.016 px (median over cells) and at most 0.045 px
(one detection-limited coded rect cell excepted). Sparse coded cells are as precise as on a fully coded
board, and a sparse board's plain cells as on a plain board.

**Real images.** A precision plain plate (58 × 58 rings, rect 2 mm pitch,
origin dots), 2 cameras × 28 views at 2048 × 1536, rings 80–120 px across,
fitted blur σ 0.8–6 px: all 6356 reported markers got a photometric centre,
and the leave-one-out residual against a smooth degree-4 board-to-image
polynomial is 0.0163 px over the 6210 accepted ones (a consistency measure,
not an error against ground truth).

## Cost

Per marker fit, release build:

| Marker | Blur σ 1 | Blur σ 3 |
|---|---|---|
| coded, 20 px | 3.7–4.4 ms | 5.4–5.9 ms |
| plain, 20 px | 2.4–2.6 ms | 3.2–3.4 ms |
| coded, 45 px | 14.8–15.1 ms | 15.6–25.6 ms |
| plain, 45 px | 10.2–10.4 ms | 14.8–16.1 ms |

With print radii estimated, the stage fits twice. The fits are independent,
so with the `parallel` feature the stage runs 5–8 × faster on a multi-core
machine ([Parallelism](configuration.md#parallelism)). The stage runs once per
detection call, after every scale tier and adaptive candidate.
