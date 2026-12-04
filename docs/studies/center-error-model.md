# Centre error model: statistical floor, blur-gradient systematic, validity limit

Does a consumer that weights photometric centres by what the detector reports
get the right weights, on sharp and on blurred markers, for every target kind?
Decisions: [ADR-029](../decisions/029-photometric-confidence-error-model.md)
(amendment 2026-12-04). Code: `detector/photometric_refine.rs`,
`DetectedMarker::{center_cov, center_systematic_px, center_error_cov}`.

## Starting point

A real-data study on a focus-gradient capture (six cameras, 20 views each, a
displayed target carrying a coded hex pattern, outer radius ≈ 16 px, and a
plain rect pattern, ≈ 8 px; aggregates only) measured, per blur bin, the
white part of the centre error (each marker minus the mean of its six nearest
neighbours, the stated covariances propagated) and the along-gradient error
after a camera and poses fitted on sharp markers:

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | > 4 | no blur |
|---|---:|---:|---:|---:|---:|---:|---:|
| coded: white χ²/dof vs `center_cov` | 6.7 | 3.9 | 1.5 | 1.0 | 1.3 | 3.5 | 1.5 |
| plain: white χ²/dof vs `center_cov` | 2.5 | 1.6 | 0.8 | 0.9 | 0.7 | — | 1.7 |
| coded: error along `+∇σ` (px) | +0.010 | −0.001 | −0.030 | −0.052 | −0.117 | −0.40 | −0.69 |

Sharp centres scattered 2.5× (coded) / 1.6× (plain) more than stated; the
blur-gradient bias (`b = κ σ ∇σ`) was not in any output; centres released
without a blur estimate (fitted σ above a quarter of the outer radius) were
the worst, 0.3–0.7 px off with a stated σ of 0.16 px.

## The floor on sharp centres

**It is not in the fit.** The matrix below (`tests/center_error_model.rs`,
6 seeds, no floor) has the centre error against truth within χ²/dof 1.06–1.46
for every kind, radius 8.5–33 px and Gaussian blur 0.6–4 px up to a fifth of
the outer radius, including σ = 0.6 px where the edge is narrower than a
pixel: neither the sandwich covariance (candidate i) nor pixel sampling of
the model (ii) is short on sharp markers. The scatter about each marker's
mean across seeds (white) is 0.92–1.04.

**It is not the print.** Mapping the real white residual into board mm and
averaging per physical marker: the part that repeats across the six cameras
is ≤ 1.2–2.6 µm against 4.7–6.9 µm total (coded; plain 1.1–1.7 of
2.7–5.9 µm), so a marker placement error of the target is at most a few
percent of the variance (iii). About half of it repeats for the same marker
within one camera (marker-fixed per camera: the target's surface, the view
geometry), the rest is per observation.

**It scales with the marker.** The per-axis excess is 0.029 px on coded
(radius ≈ 16 px) and 0.014 px on plain (≈ 8 px) markers of the same images,
≈ 0.0017 of the outer radius on both; an earlier displayed-target capture
showed ~0.03 px at 19–29 px (photometric study). Both kinds are seen at
the same magnification here, so the excess is proportional to the marker's
size, not a fixed length on the board; its cause is not identified (iv).
Whether the fraction holds on a printed or precision target is not measured.

It is reported as an empirical floor: `PhotometricConfig::center_floor_rel`
(default 0.0015), added in quadrature to `center_cov`. It matters on sharp
markers only; on blurred ones the fit's own covariance dominates. It can be
set to 0 for synthetic images or a precision target; the synthetic checks
below run with 0.

## κ: the blur-gradient coefficient

Re-derived from the matrix's per-marker odd part `(e(+g) − e(−g)) / 2`
(`g = 0.01`, same noise seeds), regressed on `σ ∇σ` as the stage computes
them (the fitted σ and the gradient of the 8-neighbour plane), binned by
`σ / R` (coded hex 12/17/33 px, plain rect and hex 8.5/12/17 px pooled per
kind; ± is the regression SE, 0.03–0.24):

| σ / R | < 0.05 | 0.05–0.075 | 0.075–0.1 | 0.1–0.125 | 0.125–0.15 | 0.15–0.175 | 0.175–0.2 | 0.2–0.225 | 0.225–0.25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coded, Gaussian scatter | −2.76 | −1.67 | −1.24 | −1.16 | −1.17 | −1.28 | −1.35 | −1.65 | −1.71 |
| coded, disc scatter | −1.89 | −1.35 | −1.04 | −0.71 | −0.82 | −1.10 | −1.20 | −1.57 | −1.83 |
| coded, Gaussian gather | −0.75 | −0.60 | −0.41 | −0.51 | −0.58 | −0.69 | −0.79 | −1.17 | −1.33 |
| plain, Gaussian scatter | −3.04 | −2.10 | −1.72 | −1.62 | −1.48 | −1.30 | −1.11 | −1.05 | −0.86 |
| plain, disc scatter | −2.83 | −2.21 | −1.88 | −1.67 | −1.52 | −1.46 | −1.22 | −1.05 | −0.95 |
| plain, Gaussian gather | −0.79 | −0.61 | −0.50 | −0.61 | −0.66 | −0.59 | −0.49 | −0.55 | −0.50 |
| **law (envelope), bin range** | −3.0…−2.5 | −2.5…−2.0 | −2.0…−1.83 | −1.83…−1.67 | −1.67…−1.5 | −1.5…−1.44 | −1.40…−1.48 | −1.48…−1.66 | −1.66…−1.85 |

The law is the piecewise-linear envelope through `(σ/R, κ)` = (0.025, −3.0),
(0.075, −2.0), (0.15, −1.5), (0.19, −1.4), (0.25, −1.85), held beyond the
ends. Coded markers of 33 px sit below it (scatter forms −0.4 … −1.4 at
0.05–0.125), the gather form well below (to −0.15); it is a conservative bound, not a fit.

Against the per-cell values of the earlier scratch study (coded 17 px,
Gaussian scatter −0.85, −1.13, −1.42, −1.5, −1.6 at σ0 1, 1.5, 2, 2.5, 3),
normalized as there (`odd / (g σ0)`, per-marker mean): −0.85, −1.10, −1.40,
−1.49, −1.52 — reproduced within 0.08. Disc scatter, same cells: −1.01,
−1.59, −2.37, −2.70 (σ0 1–2.5). Against the stage's own σ and neighbour
plane, the coefficient is larger at small σ/R than either: the fitted σ
includes pixel integration and the 8-neighbour plane flattens near the sharp
end of a band.

## The total on synthetic scenes

Total `center_cov + b bᵀ` (no floor) against the true centre, 206 gradient
cells (3 kinds × 3 radii × Gaussian scatter / gather and disc scatter × σ0
0.6–4, `g = 0.01`):

| law | cells with χ²/dof > 2 | max χ²/dof | cells < 90 % covered along `∇σ` | min coverage |
|---|---:|---:|---:|---:|
| constant κ = −1.24 (and centres released beyond the limit) | 4 | 2.66 | 28 | 0.76 |
| κ(σ/R) envelope, fail-closed | 0 | 1.78 | 2 | 0.73 |

Without `b` the same cells reach χ²/dof 9.5 (plain 17 px, disc). The two
cells under 90 % sit at σ ≈ 0.21–0.25 R (coded 12 px Gaussian scatter σ0 4;
plain 8.5 px disc σ0 3, four markers). Under uniform blur the covariance
alone is χ² 1.06–1.46 below 0.2 R, and 1.6–2.25 on coded markers between
0.2 and 0.25 R; disc PSFs make it conservative on coded markers (0.58–0.68
near the limit, 0.09–0.6 white): the sandwich over-counts the misfit of the
sector corners (ADR-022).

No released photometric centre has a fitted σ above a quarter of the outer
radius (the gate below): 0 in every cell, against 860 of 864 hits in the
plain 8.5 px σ 2.5 cell before.

## Fail closed beyond a quarter of the radius

A fit whose σ exceeds 0.25 R is now rejected (`PhotometricStatus::TooBlurred`)
and the marker keeps its previous (projective) centre, like every other
gate of ADR-022. Releasing such centres with an inflated covariance was the
alternative; it was rejected because σ itself is misestimated there (+18 …
+41 % at 0.375 R) and κ is unmeasured, so any inflation would be invented.
On uniform synthetic blur those centres are still good (χ² 1.2–1.5); under a
gradient they are not, and the edge-fitted centre is what the pipeline
reports without the photometric stage. A marker whose edge-fitted confidence
is below `min_confidence` is then not reported: on the focus-gradient
capture 2 % of the coded and 12 % of the plain markers (the heavily blurred
band), drawn from the markers that had a photometric centre without a blur
estimate before (main: 2136 coded, 17424 plain).

## Real capture, after

Same capture, the branch's detections (default config: floor 0.0015,
fail-closed), camera and poses from sharp markers:

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–3 | 3–4 | > 4 |
|---|---:|---:|---:|---:|---:|---:|
| coded: white χ²/dof vs `center_cov` (before) | 1.07 (6.7) | 0.91 (3.9) | 0.70 (1.5) | 0.66 (1.0) | 1.29 (1.3) | 2.80 (3.5) |
| coded: χ²/dof vs total (before: vs `center_cov`) | 2.1 (17) | 1.9 (9.5) | 3.0 (10) | 3.4 (9.5) | 4.9 (14) | 11 (45) |
| coded: error along `b` / mean `‖b‖` (px) | 0.000 / 0.013 | 0.004 / 0.033 | 0.034 / 0.056 | 0.058 / 0.078 | 0.124 / 0.110 | 0.435 / 0.177 |
| plain: white χ²/dof vs `center_cov` (before) | 0.84 (2.5) | 0.72 (1.6) | 0.98 (0.8) | 1.88 (0.9) | 5.2 (0.7) | — |
| plain: χ²/dof vs total (before) | 6.1 (21) | 4.3 (12) | 6.1 (15) | 7.5 (24) | 12 (37) | — |
| plain: error along `b` / mean `‖b‖` (px) | −0.008 / 0.011 | 0.003 / 0.030 | 0.065 / 0.049 | 0.230 / 0.077 | 0.63 / 0.12 | — |

The white part is honest below σ 4 px on coded markers and below 2 px on
plain ones. The plain 2–4 px bins rose, likely because the fail-closed
markers no longer surround them (not verified): their six nearest
neighbours now lie on the sharper side, and the neighbour difference picks
up the bias gradient. The totals
include smooth calibration misfit (the sharp bins' 2–6 against a white ~1).
The predicted systematic has the right sign everywhere and covers 0.6–1.1×
the along-gradient error up to σ 4 px on coded markers; it under-predicts
it 2.5× on coded markers above 4 px and 1.3–5× on plain markers above 1.5 px
— both near the 0.25 R limit (σ/R ≈ 0.2–0.25), where the bound uses
κ ≈ −1.4 … −1.85 and this capture needs about −2.5 … −9. That part of the model
is not reproduced synthetically and is left open (below).

### Weighted calibration

Held-out reprojection RMS (px) on sharp markers (σ < 1.5 px) of a camera
fitted on the other views (5-fold leave-views-out, pooled over six cameras):

| weights | coded, before | coded, after | plain, before | plain, after |
|---|---:|---:|---:|---:|
| all markers, unweighted | 0.0831 | 0.0776 | 0.1092 | 0.0848 |
| cut σ < 2 px | 0.0735 | 0.0737 | 0.0824 | 0.0834 |
| `center_cov` | 0.0746 | 0.0756 | 0.0842 | 0.0837 |
| `center_error_cov()` (total) | — | **0.0748** | — | **0.0830** |

"After" drops the fail-closed markers, so the unweighted fit gains most.
Weights from the total are 0.0011 px behind the cut on coded markers and
0.0004 px ahead of it on plain ones (same marker set); against the previous
`center_cov` weights they are 0.0002 px behind (coded) and 0.0012 px ahead
(plain). These differences are at the level by which the change of marker
set alone moves the same cut (plain 0.0824 → 0.0834): the weighting is now
honest without losing the gain of the old weights, not better than a cut.
Variants on the same data (coded / plain): without the floor 0.0746 /
0.0830; a tighter validity limit of 0.2 R 0.0742 / 0.0828, at the cost of a
further 13 % / 21 % of the photometric centres; inflating `b` 2× or 3× is
worse (coded 0.0756 / 0.0765). The systematic is correlated across neighbouring
markers, which per-marker weights cannot exploit; the vector form leaves a
consumer free to model it (for example, one shared scale of `b` per image).

### Capture-wide focus field for ∇σ

A per-image quadratic σ² field fitted to all markers, with the same κ law,
instead of the 8-neighbour plane: total χ²/dof 2.9 / 3.5 / 5.4 / 15 (coded
σ 1.5–2 … > 4) against 3.0 / 3.4 / 4.9 / 11, held-out 0.0751 / 0.0832
against 0.0748 / 0.0830. On the synthetic linear gradients the neighbour
plane already meets the bounds above. Not adopted; the neighbour plane
stays.

### Correction rejected

Correcting the centre by `b` instead of reporting it: the coefficient
differs by up to 2× between PSF forms (scatter against gather, Gaussian
against disc) and target kinds, so a correction with one law is wrong by as
much where it is applied, and a camera calibration absorbs most of the bias
anyway (ALGO-018/019). It stays an uncertainty.

## Open

- Near the validity limit (σ/R 0.2–0.25) real captures show a 2.5–5×
  larger blur-gradient bias than the synthetic PSFs; the synthetic
  covariance on coded markers there is also 1.6–2.25× short. A capture with
  a known focus field (or a non-Gaussian, aberrated PSF in the renderer) is
  needed to model it.

## Reproduce

```sh
# synthetic matrix (≈ 20 min on 12 threads); CEM_FLOOR=0 for the fit alone
CEM_FLOOR=0 CEM_SIGMAS=0.6,0.8,1,1.5,2,2.5,3,4 CEM_CSV=/tmp/cem.csv \
  cargo test --release -p ringgrid --test center_error_model -- --ignored --nocapture
```

`CEM_CSV` holds the per-marker κ samples (`odd / (pred / κ_law)` against the
stage's own `σ ∇σ`). The real-capture evaluation is private.
