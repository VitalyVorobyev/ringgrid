# Negative results

Ideas that were measured and not adopted, with the evidence, so they are not
re-tried blind. Each section states the question, the numbers, what they rule
out and what stays open.

## Reproduce

```sh
# Capture-wide focus field: synthetic variants of the paired centre-metrology test
CENTER_MATRIX_DIRECTIONAL_TRAIN=1 cargo test --release -p ringgrid --features study \
  --test center_metrology_matrix -- --ignored --nocapture
CENTER_MATRIX_FOCUS_BAND=1 cargo test --release -p ringgrid --features study \
  --test center_metrology_matrix -- --ignored --nocapture
.venv/bin/python tools/camera_focus_field.py \
  --band tools/out/center_metrology/synthetic_focus_band.jsonl \
  --real tools/out/rtv3d_eval/detections
# writes tools/out/center_metrology/focus_field/results.json

# Displayed target: photometric centre error under display rasterisation
cargo test --release -p ringgrid --features study --test displayed_target \
  displayed_target_centre_error -- --ignored --nocapture --exact

# Scale windows: ring diameters each scale mode detects (synthetic + real image)
cargo test --release -p ringgrid --test scale_prior_range -- --ignored --nocapture
```

The tilted-sensor PSF study ran on a private focus-gradient capture with study
patches (an Edgeworth skew in the edge model with free, fixed and
per-image-field modes; a per-marker dump of the fit's affine fields, stacked
residual maps and linearized probe templates) measured against
calibration-rs's held-out per-camera calibration; the patches are not in the
tree. The displayed-target design tables (display resolution, grey depth,
alignment, blur, geometry, band × blur) came from an extended harness that is
not in the tree either; only `displayed_target_centre_error` and the
screen-target tests are. Those findings are stated with that limitation.
The three proposal-stage prototypes of "Resolving small rings in a wide
proposal pass" changed `proposal/mod.rs` only and are not in the tree; the
tests that judged them are (`plain_large_ring_recall`, `sparse_target_e2e`,
`scale_tier_presets`), and runtime is `ringgrid-dev bench --adaptive` on
`testdata/target_3_split_00.png`.

## Odd PSF and illumination coupling on a tilted-sensor capture

Can a richer blur model in the photometric fit remove a blur-coupled centre
shift seen on real tilted-sensor images? **No model term is adopted.** The
images carry a measurable odd (skewed) PSF component, but fitting it moves
centres in a way that a calibration cancels only partly and not with one
coefficient across cameras and target kinds; the ramp × blur coupling is real
but an order of magnitude too small.

### The shift to explain

A tilted-sensor capture: six cameras with Scheimpflug sensors, 20 views each,
a displayed target on an e-ink panel carrying a coded hex pattern (outer
radius ≈ 16 px) and, in a second capture, a plain rect pattern (≈ 8 px);
blur varies strongly across each image (a focus band). The judge is a
per-camera calibration (Scheimpflug camera, five folds, held-out views with
the pose re-solved) on the detector's photometric centres. Its held-out
residual (observed − projected, view-demeaned) along image v, by fitted σ:

| fitted σ (px) | < 1 | 1–1.5 | 1.5–2 | 2–2.5 | 2.5–3 | 3–4 | > 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| coded, above / below the focus line (mpx) | +68 / +102 | +12 / +92 | −27 / +33 | −54 / +8 | −66 / −15 | −30 / −47 | −1 / −165 |
| plain, above / below (mpx) | +61 / +92 | −38 / +44 | −84 / −72 | −59 / −107 | −23 / −219 | — / −315 | — |

Held-out RMS 0.165 px (coded) / 0.143 px (plain); within-view slope of the
v residual on σ −10 … −86 mpx/px (coded) and −18 … −303 mpx/px (plain) per
camera. "Above/below" splits each view at the line of best focus (a V-shaped
fit of σ along v). The shift has a part that keeps its sign through focus
(it grows with blur magnitude) and a part that flips (the two sides differ by
60–80 mpx at moderate blur on coded markers, and by up to 200 mpx at the
blurred end). A
descriptive term `k σ` along v explains 14 % (coded) / 30 % (plain) of the
view-demeaned residual, cross-validated over views; that is the size of the
effect a model must reproduce.

### What the marker images show

Per-pixel fit residuals of ≈ 15,000 coded and ≈ 31,000 plain accepted fits,
normalized by the fitted contrast and stacked in the image frame in units
of the outer radius R:

- **An odd pattern along v, consistent across markers.** The odd-in-v part
  of the stacked residual has an RMS of 3.1–6.4 ‰ of the contrast, against
  1.2–4.3 ‰ for the odd-in-u part. Its `sin θ` (v-dipole) component on plain
  markers is +5 … +32 ‰ inside the hole (r < 0.3 R, growing with σ),
  alternating ±3 … ±9 ‰ across the ink annulus and +1 … +7 ‰ at the outer
  edge; on coded markers it is weaker and its hole term changes sign with σ.
  A centre shift cannot leave this (the fit's own shift direction is
  orthogonal to the residual by construction): it is a profile asymmetry.
- **The odd component is a PSF skew that follows signed defocus.** With an
  Edgeworth edge (PSF skewness `s · n` across an edge of image normal `n`,
  two parameters) fitted per marker, the skew points along v and flips sign
  at the line of best focus: median `s_v` −0.25 … −0.72 above it and +0.39 …
  +0.63 below it for σ ≥ 2 px (|`s_u`| ≤ 0.1), +0.3 … +0.4 on sharp markers
  (σ < 1 px) on both sides. This is the signature of a geometric defocus PSF cut by a
  tilted sensor (the spot is asymmetric along the tilt direction, and the
  asymmetry inverts through focus), not of the display or the pixel.
- **The paper and contrast levels brighten toward +v** in every camera:
  median `∇ln A` +1.5 … +3.4 ‰ per px, `∇ln B` +1.1 … +2.4 ‰ per px (the
  fit's own affine fields). The fitted `∇ln A` rises with σ (coded 1.9 →
  6.9 ‰/px from σ 0.8 to 3.2 px), so part of it is the affine contrast
  absorbing the odd misfit.
- No row-parity (even/odd row) residual (< 0.3 ‰ of the contrast), no
  saturation (99.9th percentile of the masked fraction 0.7 % / 1.4 %; paper
  64–116 grey levels).

### Candidates and the calibration residual

Each candidate predicts a per-marker centre change; the calibration residual
`e` (view-demeaned, both axes) is regressed on it with one coefficient `k`
(a correct term gives `k ≈ −1`). R² cross-validated by leaving out views
(5 folds) and cameras (6 folds):

| candidate | kind | `k` | CV R² views | CV R² cameras | `k` per camera |
|---|---|---:|---:|---:|---|
| descriptive `σ` along v (reference) | coded | — | 0.144 | 0.132 | −0.01 … −0.09 px/px |
| | plain | — | 0.295 | 0.248 | −0.02 … −0.30 px/px |
| ramp × blur, `Σ ∇ln A` (per marker) | coded / plain | −0.04 / +0.07 | 0.000 / −0.001 | 0.000 / −0.004 | sign changes |
| ramp × blur, `∇ln A` smoothed per view | coded / plain | −0.06 / −0.10 | 0.000 / −0.001 | −0.001 / −0.001 | sign changes |
| paper ramp `σ² ∇ln B` | coded / plain | +0.69 / −0.23 | 0.014 / 0.000 | 0.014 / −0.001 | +0.25 … +1.06 / sign changes |
| blur-gradient bound `b = κ σ ∇σ` | coded / plain | +0.22 / +0.20 | 0.011 / 0.003 | 0.011 / 0.003 | |
| `∇σ` alone | coded / plain | — | 0.000 / 0.001 | −0.001 / 0.001 | |
| linearized coma / trefoil probes (finite-difference templates) | coded / plain | — | ≤ 0.001 / ≤ 0.06 | ≤ 0.000 / ≤ 0.055 | |
| row-parity probe, response-nonlinearity probe | coded / plain | — | ≤ 0.002 / ≤ 0.025 | ≤ 0.000 / ≤ 0.026 | |
| anisotropy, saturation × σ | both | — | ≤ 0.000 | ≤ 0.000 | |
| **skew fitted per marker** | coded | −0.16 | 0.058 | 0.057 | −0.13 … −0.20 |
| | plain | −0.36 | 0.165 | 0.146 | −0.16 … −0.80 |
| **skew from a per-image affine field** (free fits σ ≥ 1.5 px, robust, skew clamped to 0.9) | coded | −0.11 | 0.020 | 0.019 | −0.05 … −0.19 |
| | plain | −0.44 | 0.149 | 0.107 | −0.12 … −1.06 |

Only the skew explains a useful share, and only for the plain kind; its `k`
is −0.1 … −0.4, not −1, and varies 9× between cameras. Contrast, paper level
and the residual scale times σ reach the descriptive R² only because they
are proxies for σ.

**Ramp × blur coupling.** An illumination ramp on the target, ahead of the
blur, makes the true image `B − A P − (Σ ∇A) · ∇P`; the model omits the last
term, which to first order is a pattern shift, so the fit moves the centre
by `−Σ ∇ln A` (toward the dimmer side, ∝ σ², the same in pixels for every
ring size, no sign change through focus — every property of the
sign-keeping part). Reproduced synthetically to 0.003 px (a ramp of 0.6 %
per px: −0.008 / −0.026 / −0.058 px at σ 1 / 2 / 3 against the prediction
−0.0065 / −0.0245 / −0.055; no shift with the ramp after the blur). On the
capture the measured ramp predicts −1 … −31 mpx on coded and −1 … −9 mpx on
plain markers over the σ range, against a swing of ≈ 170 mpx (coded) and
≈ 190 mpx (plain): 4–18 %, and no per-marker relation. The
calibration agrees: correcting the centres by `+Σ ∇ln A` (field smoothed per
view) moves the held-out RMS from 0.165 / 0.143 to 0.168 / 0.145 px and the
slope by 3–6 %.

### Skew model, calibrated

The full calibration on centres from each variant (same images, same
detection otherwise):

| variant | coded held-out RMS (px) | plain held-out RMS (px) | coded v slope per camera (mpx/px) | plain v slope per camera (mpx/px) |
|---|---:|---:|---|---|
| current model | 0.1647 | 0.1432 | −55 −10 −70 −53 −86 −59 | −201 −18 −121 −124 −303 −220 |
| skew fitted per marker | 0.1977 | 0.1398 | −25 +3 −45 −23 −57 −38 | −137 +3 −59 −68 −191 −88 |
| skew from a per-image field | 0.1778 | 0.1291 | −35 −20 −61 −45 −41 −23 | −112 −30 −84 −69 −158 −103 |
| ramp × blur correction | 0.1680 | 0.1445 | −52 −10 −69 −50 −82 −58 | −196 −19 −117 −119 −298 −218 |

The skew halves the slope, and on plain markers improves the held-out RMS
by 10 % (most of it on the sharp markers: σ < 1 px 0.116 → 0.088 px, as the
blurred ones bend the camera model less). It does not cancel the
shift: the side-split residual after the field variant is still +40 / +52
mpx (σ < 1) to −84 / −42 mpx (σ 2.5–3) on plain markers, and on coded
markers it adds error above σ 3 px (0.185 → 0.215 px at σ 3–4) and the
total gets worse (0.165 → 0.178 px). Per marker the free skew costs a
centre-change RMS of 0.24 / 0.15 px (coded / plain) and up to 1.9× the
centre σ (p90). The centre convention is part of the problem: with a skewed
PSF the fit's centre becomes the PSF's mean, which on a tilted sensor is not
the chief ray either (the offset is linear in signed defocus, which a
calibration absorbs as tilt). Untested reading: what is left for
the skew to fix is only the difference between the two sides of focus.

#### Synthetic check of the skew term

A single noise-free marker (80 px patch, 17 px outer radius), Gaussian PSF
or a "comet" PSF (a quarter of the energy in a 0.7σ Gaussian displaced by
1.2σ along v), fitted with and without the skew; error against the PSF's
mean:

| PSF | σ (px) | coded, symmetric fit | coded, skew fit | plain, symmetric | plain, skew |
|---|---:|---:|---:|---:|---:|
| Gaussian | 1 / 2 / 3 | ≤ 0.003 | ≤ 0.007 | ≤ 0.011 | ≤ 0.003 |
| comet (±v) | 1 | 0.024 / 0.026 | 0.006 / 0.004 | 0.017 / 0.016 | 0.004 / 0.006 |
| comet (±v) | 2 | 0.072 / 0.070 | 0.010 / 0.016 | 0.051 / 0.051 | 0.014 / 0.011 |
| comet (±v) | 3 | 0.113 / 0.118 | 0.030 / 0.042 | 0.112 / 0.119 | 0.033 / 0.022 |

The term works where its premise holds (59–86 % of a skew-induced shift
removed, symmetric PSFs unchanged within 0.01 px), at a centre-σ inflation
of 1.2–1.7× (coded) and 1.3–2.4× (plain). The comet's symmetric-fit shift is
linear in σ and the same for both ring sizes, so an odd PSF alone could
produce a shift of the observed form; on the capture it is not the whole
story. The size range 6–60 px and the full blur matrix were not run, since
nothing was adopted.

### What the images rule out

- The ramp × blur coupling as the main cause (≤ 20 % of the swing; the
  ramp exists, +v, in every camera).
- A per-marker odd PSF term as a correction: real signal, but noise and a
  camera-dependent gain; a per-image field helps the plain kind only.
- Row-parity readout effects, response nonlinearity, saturation, PSF
  anisotropy, and the blur-gradient bias (`b`, `∇σ`) as explanations (CV R²
  ≤ 0.026 each).

### Open

- The sign-keeping part of the shift (a within-view slope of −20 … −160
  mpx per px of σ per camera even after the skew term) is unexplained. Its properties (grows with blur
  magnitude, same in pixels for both ring sizes, fixed direction along the
  sensor tilt) fit a σ² coupling with a fixed vector field, but the only
  such field measured in the images, the illumination ramp, is 5–10× too
  small.
- A defocus PSF model of the tilted sensor itself (a pupil cut obliquely,
  whose centroid offset and skew follow signed defocus, with the line of best
  focus estimated per image) is the structured next step; it needs a capture
  with a known focus field or an independent PSF measurement (a point or
  knife-edge target) to validate the shape before it can be a centre model.

## A capture-wide focus field for the blur gradient

Can marker blur elsewhere in a capture predict the blur gradient at a ring
well enough to correct its centre? A camera-specific band orientation is
evaluated against the 8-neighbour plane the stage uses
([centre error model](center-precision.md#centre-error-model)). **Not
adopted**: the field predicts blur better and corrects synthetic two-sided
bands better, but the blur-gradient bias is reported rather than corrected
(κ differs up to 2× between PSF forms and kinds), real rtv3d centres have no
independent reference to show a gain, and a
capture-wide σ² field did not improve the held-out calibration of the
focus-gradient capture (0.0751 / 0.0832 px against 0.0748 / 0.0830, coded /
plain). Centre corrections are applied only in the study and keep the
original IDs.

### Real captures

The input is the adaptive photometric output on all 17 strips in the existing rtv3d benchmark. Nine alternating strips, ordered by numeric strip ID, train the orientation independently for each camera. The other eight supply 48 test tiles across six cameras. Each tile is divided into a 4×4 array of spatial blocks and scored over four interleaved holdouts. Every tested marker's σ and all other measurements in its block are excluded from the fit that predicts its σ and gradient. Only markers with a released blur estimate participate.

The field projects image coordinates onto the learned normal. A capture can have constant blur, a single slope, or two opposite slopes meeting at a focus minimum. A BIC penalty selects among these using only available support. Searching the training angles at 2° spacing gives each training view equal weight after normalizing by its blur variance. The reference local estimator fits a plane to the nine nearest available markers with the detector's spread check. The two additional controls fix the normal to image vertical or estimate it from the available portion of each test tile.

| Camera | Learned normal, degrees from image +x toward +y | Held-out markers | Field σ RMSE, px | Neighbor σ RMSE, px |
|---|---:|---:|---:|---:|
| 0 | 92 | 708 | 0.311 | 0.497 |
| 1 | 88 | 660 | 0.367 | 0.556 |
| 2 | 94 | 653 | 0.347 | 0.561 |
| 3 | 92 | 675 | 0.286 | 0.502 |
| 4 | 90 | 636 | 0.351 | 0.544 |
| 5 | 82 | 598 | 0.316 | 0.505 |

Across 3,930 markers, the field predicted fitted σ with an RMSE of **0.330 px**, compared with **0.528 px** for neighbors and **1.364 px** for a tile mean. It beat the neighbor estimator on 46 of 48 tiles. The vertical control gave **0.370 px**, and learning the angle afresh per tile gave **0.323 px**. The capture-wide profile accounts for most of the gain. The resulting proposed center shifts had camera-wise medians of 0.039–0.049 px and p95 values of 0.095–0.156 px. These scores evaluate predictions of the detector's measured blur, which can include e-reader display rasterization. Absolute rtv3d center error and optical PSF are unknown.

### Geometric test

In the synthetic test the estimator sees only accepted center positions and fitted blur widths. The independently rendered center and gradient are used for scoring. The correction adds 1.24 σ ∇σ in image pixels. The oracle uses the renderer's width and derivative. Whole-pose bootstrap intervals keep noise realizations and markers from the same pose together.

| Held-out condition | Verified / expected | Uncorrected center RMS, px | Neighbor correction, px | Field correction, px | Oracle, px |
|---|---:|---:|---:|---:|---:|
| Constant isotropic | 720 / 960 | 0.01502 | 0.01502 | 0.01502 | 0.01502 |
| Constant anisotropic | 720 / 960 | 0.01905 | 0.01901 | 0.01904 | 0.01905 |
| Positive linear gradient | 719 / 960 | 0.03141 | 0.01819 | 0.01819 | 0.01817 |
| Negative linear gradient | 718 / 960 | 0.03240 | 0.01922 | 0.01916 | 0.01911 |
| Moving two-sided band | 239 / 240 | 0.07303 | 0.05679 | **0.04261** | 0.02839 |

For the moving band, a separate three-pose training set recovered the rendered 82° normal. Six held-out poses varied focus position and slope, with two noise realizations each. The field recovered **68% of the available oracle RMS gain**. Mean signed error along the direction of increasing blur went from −0.0541 px uncorrected to −0.0406 px with neighbors and −0.0231 px with the field. Its p95 center error fell from 0.1475 to 0.0893 px. The paired 95% interval for its RMS improvement over neighbors was **0.0095–0.0185 px**. With all released marker widths available for the correction, the field and the nine-point neighbor plane gave **0.03874** and **0.04842 px** RMS respectively. This full-density comparison includes the query marker's own σ, matching how the production neighbor gradient uses it.

On monotonic linear gradients both estimators already obtain almost all of the oracle gain. The two-sided case is more discriminating because a neighborhood can straddle the minimum. It covers one coded target, one band shape, and six held-out poses. The synthetic results support testing a capture-wide correction against independent real geometry before adopting it. The real-data ablation gives little reason to require prior per-camera training for a first trial.

## Displayed targets

The rtv3d target is shown on an e-reader display (166 dpi, 0.1530 mm per
display pixel), not printed. How much of the decode failure and centre error
comes from the display (pixel grid, grey quantisation), and how should a
target be shown? Simulation: the ideal board rasterised onto a display grid
(`tests/support/blur_scene.rs`, `DisplaySpec`; `binary` = white where the
pattern at the pixel centre is white, `greyN` = 8×8 area coverage rounded to N
levels), imaged as constant squares through a homography, Gaussian PSF,
contrast 80, ±15 % illumination gradient, noise σ 2, 8-bit.

### Centre error (in tree)

`displayed_target_centre_error`: a wider-band coded hex variant (band 1.15 mm)
at 34 camera px per marker diameter, display pitches 0.4 and 0.6 camera px
(bracketing the device's 0.48), blur 0.8, tilt 0°:

| raster | projective RMS | photometric RMS | per-marker repeatable |
|---|---|---|---|
| print | 0.117 px | 0.007 px | 0.003 px |
| grey16, 0.4 / 0.6 cam px per display px | 0.121 / 0.124 px | 0.007 / 0.007 px | 0.002 / 0.002 px |
| binary, 0.4 / 0.6 cam px per display px | 0.120 / 0.131 px | 0.010 / 0.019 px | 0.008 / 0.018 px (2.5 / 5.7 µm) |

With 16 grey levels the display adds nothing; a binary display adds 0.008–0.018
camera px (2.5–5.7 µm) of per-marker error, 1–3× the photometric noise and
invisible next to the projective centre's own 0.12 px.

### Findings from the design tables (harness not in tree)

- **The display is not what breaks decoding.** At the device pitch,
  rasterisation changes the decode and wrong-decode rates by ≤ 2 pp with grey
  output and ≤ 4 pp with binary output at every camera scale and blur tested.
  It matters only below about 45 display px per marker (a code band under
  about 1.9 display px), and only for binary output.
- **Blur against code-band width is.** The default band is 0.448 mm, 0.8–1.3
  camera px at the small end of the rtv3d range (20–56 px per marker); a blur σ
  of about 1.5–2 camera px removes most of its contrast. On print, unreadable
  bands rise from 7–12 % at blur 0.8 to 84–98 % at blur 3.
- **A fixed-size scale prior loses tilted markers.** At 20° tilt the far-side
  markers are 0.8–0.95 of nominal size; a `[d, d]` prior misses about a third
  of them at the proposal stage. A ±30 % prior finds them.
- **Centre error from the display.** Binary: 4–7 µm marker-to-marker at the
  device pitch, below 2 µm only at 140–200 display px per marker. 4 or more grey
  levels (or ordered dither at ≥ 4 levels): ≤ 2.6 µm. 16 or more levels: equal
  to print (0.5–1.3 µm) from 30 display px per marker up.
- **Rule.** Area-coverage grey output at ≥ 4 levels needs about 30 display px
  per drawn marker diameter (band ≥ 1.2 display px); binary output needs ≥ 45
  for decoding and 140–200 for centres. With binary output an axis-aligned rect
  lattice whose pitch is a whole number of display pixels moves most of the
  bias into a harmless common translation; a 1° rotation undoes that. Snapping
  marker centres to display pixels costs 63 µm against the layout.
- **Geometry.** At blur ≤ 1 camera px the default geometry is fine. At blur
  1.5–2 px a wider band (outer edge 39 px, 5 px strokes, 10 px band, inner
  edge 19 px at 166 dpi; `outer_radius_mm` 5.5849, `inner_radius_mm` 3.2898,
  `ring_width_mm` 0.7651) decodes more (camera 20 / blur 1.5: 77 % against 60 %)
  but its thin strokes stop being found at blur 3 and its projective centres
  are worse.

### Rendering for a display

`ringgrid gen-screen` rasterises a target in a screen's native pixels with
8×8 coverage sampling (`target_generation/screen.rs`), which is the `grey`
case above. `render_target_png` is binary and point-sampled: every output
pixel tests its integer index (`dx = x − cx`), so the drawn pattern is centred
+0.5 px in x and y under the area convention (pixel *i* covers [*i*, *i* + 1))
— a board translation, harmless to calibration — and a PNG shown at the
display's own dpi is the `binary` case.

## Resolving small rings in a wide proposal pass

A proposal pass votes at every radius of its range into one map and blurs it
by 0.5 × the median voting radius. The detector derives a pass's radii as
0.15–0.45 of the marker spacing, so a prior's median radius, and the blur,
follow its upper diameter bound. Rings much smaller than that bound merge into
their neighbours' vote peaks. A scale prior or tier therefore finds rings from
about half its upper bound to that bound, whatever its lower bound.

### The window, measured

IDs on `testdata/target_3_split_00.png` (45 px rings on a 58 px pitch)
rescaled to each ring diameter:

| mode | 16 | 18 | 20 | 22 | 26 | 30 | 36 | 40 | 45 | 50 | 56 | 64 | 72 | 80 | 90 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default `[14, 66]` | 0 | 0 | 0 | 0 | 0 | 0 | 71 | 99 | 101 | 109 | 82 | 0 | 0 | 0 | 0 | 0 |
| tiers `[14, 42]` + `[36, 100]` | 0 | 0 | 0 | 54 | 87 | 104 | 111 | 101 | 0 | 56 | 61 | 80 | 74 | 69 | 64 | 30 |
| `two_tier_standard` (`[12, 36]` + `[24, 72]`) | 0 | 31 | 66 | 80 | 103 | 101 | 92 | 69 | 90 | 100 | 91 | 85 | 19 | 0 | 0 | 0 |
| `four_tier_wide` | 94 | 103 | 108 | 101 | 0 | 0 | 89 | 100 | 101 | 102 | 94 | 0 | 51 | 35 | 50 | 47 |
| adaptive | 94 | 110 | 113 | 111 | 108 | 114 | 110 | 115 | 102 | 114 | 98 | 83 | 84 | 69 | 64 | 49 |
| `[10, 30]` | 54 | 72 | 89 | 97 | 102 | 59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `[12, 36]` | 0 | 31 | 66 | 80 | 103 | 101 | 68 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `[14, 42]` | 0 | 0 | 0 | 54 | 87 | 104 | 111 | 101 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `[16, 48]` | 0 | 0 | 0 | 0 | 68 | 95 | 105 | 107 | 106 | 52 | 0 | 0 | 0 | 0 | 0 | 0 |
| `[20, 60]` | 0 | 0 | 0 | 0 | 0 | 41 | 89 | 100 | 101 | 106 | 92 | 0 | 0 | 0 | 0 | 0 |
| `[24, 72]` | 0 | 0 | 0 | 0 | 0 | 0 | 19 | 71 | 87 | 98 | 96 | 85 | 19 | 0 | 0 | 0 |
| `[28, 84]` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 67 | 79 | 85 | 82 | 76 | 54 | 0 | 0 |
| `[36, 100]` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 45 | 67 | 83 | 74 | 69 | 64 | 30 |

Recall of the visible coded cells of the default hex board, synthetic
1280×960 views at 20° tilt (two seeds each), by ring diameter; no mode reports
a wrong ID:

| mode | blur σ | 14 | 16 | 18 | 20 | 22 | 26 | 32 | 40 | 48 | 56 | 60 | 66 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| default `[14, 66]` | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.23 | 1.00 | 0.99 | 1.00 | 0.86 | 0.44 | 0.00 |
| | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.97 | 1.00 | 1.00 | 0.92 | 0.46 | 0.00 |
| tiers `[14, 42]` + `[36, 100]` | 1 | 0.00 | 0.00 | 0.00 | 0.87 | 0.97 | 1.00 | 1.00 | 0.82 | 0.79 | 0.94 | 0.98 | 1.00 |
| | 2 | 0.00 | 0.00 | 0.00 | 0.74 | 0.85 | 0.91 | 0.98 | 0.85 | 0.98 | 0.98 | 0.98 | 0.99 |
| `two_tier_standard` | 1 | 0.00 | 0.45 | 0.80 | 0.93 | 0.98 | 1.00 | 1.00 | 0.96 | 1.00 | 1.00 | 1.00 | 0.95 |
| | 2 | 0.00 | 0.00 | 0.39 | 0.87 | 0.88 | 0.93 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 0.96 |
| `four_tier_wide` | 1 | 0.63 | 0.73 | 0.85 | 0.95 | 0.99 | 0.70 | 1.00 | 1.00 | 1.00 | 0.88 | 0.79 | 0.74 |
| | 2 | 0.00 | 0.00 | 0.83 | 0.86 | 0.84 | 0.45 | 0.96 | 1.00 | 1.00 | 0.97 | 0.96 | 0.88 |
| adaptive | 1 | 0.63 | 0.73 | 0.87 | 0.97 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| | 2 | 0.00 | 0.00 | 0.83 | 0.93 | 0.95 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| exact diameter | 1 | 0.49 | 0.67 | 0.78 | 0.91 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| | 2 | 0.00 | 0.00 | 0.00 | 0.74 | 0.78 | 0.82 | 0.96 | 0.99 | 1.00 | 0.98 | 0.99 | 0.97 |

- **The default prior works on 32–56 px rings** (recall ≥ 0.86 on synthetic
  views, ≥ 71 IDs on the real image from 36 to 56 px) and finds nothing on
  rings of 22 px or less, or of 66 px, although both ends lie inside it.
- **A single tier's window is about 2:1**: `[b/3, b]` finds rings from about
  `0.5 b` to `b`. Two tiers cover about 3:1 without a hole:
  `two_tier_standard` is `[12, 36]` + `[24, 72]`, rings of about 20–66 px.
  The former `[14, 42]` + `[36, 100]` left 40–50 px uncovered on the real
  image (0 IDs at 45 px; 0.79–0.85 recall at 40–48 px on synthetic views).
  Adaptive detection keeps that pair as a candidate: the current preset in its
  place loses 245 of 8300 rtv3d IDs.
- **`four_tier_wide` has holes** at 26–30 px and 64 px on the real image, and
  at 26 px on synthetic views (0.70 / 0.45); its tiers' windows do not meet.

### Three proposal-stage fixes, rejected

| approach | two-tier `[14, 42]` + `[36, 100]` on the real image | `plain_large_ring_recall::focus_gradient` | `sparse_target_e2e`, rect k2 at blur 2.5 | adaptive runtime on the real image |
|---|---:|---|---|---:|
| one blur per pass (current) | 4 markers | 80 of 79 expected | anchored | 54–57 ms |
| blur capped at `min_distance / k` | 94 at k = 5, 85 at k = 4, 4 at k = 3 | 67 and 78 of 79 at k = 5 and 4 (fails); passes at k = 3 and 2 | anchored | 90–93 ms at k = 5 |
| radii split into bands of ≤ 3:1, each blurred by 0.5 × its own median, maps summed | 95 | 81 | not anchored (0 markers) | not measured |
| bands of ≤ 3:1, each with its own map, blur and peak extraction, proposals pooled | 98 | 80 | not anchored | 157–168 ms |

No cap value passes both: one wide enough for the large rings leaves the
two-tier hole open. At k ≥ 6 the cap also binds on fixed-diameter priors and
moves the synthetic benchmarks. The banded approaches keep
fixed-diameter priors (a 3:1 span) as they are. "Pooled" applied
`min_vote_frac` to the strongest band of the pass; suppressing pooled
proposals across bands within 0.1–1.0 × `min_distance` did not anchor the
sparse scene either.

The mechanism, measured on each failing scene:

- **Large rings need the wide blur.** On `focus_gradient` (110 px rings
  blurred up to σ 6 px, 45° tilt), votes at radii well below a ring's own
  radius form ridges around its centre that only a blur of the ring's scale
  merges. Under the cap the default prior gave 577 proposals with none within
  3 px of a centre, against 132 proposals and all 79 rings uncapped.
- **A band of small radii resolves what is not a ring.** On the sparse rect
  board (26.6 px rings on a 26.9 px pitch, prior `[13.3, 42.5]` px), the gap
  between four touching rings is radially symmetric at a few px. The pass's
  smallest band (radii 2–7 px) proposed 361 such gaps, where one blur over
  every radius proposes none; their scores match the real centres', so no
  vote threshold separates them. 121 of them fitted as ring-sized markers at
  half-pitch offsets, and the grid labeller labelled no ring, so the view
  did not anchor. Nothing wrong was reported.
- **Cost.** Every band blurs and extracts its own map (proposal stage 30 →
  110–118 ms over the adaptive candidates), and the extra peaks are fitted
  (fit/decode summed over candidates 74 → 491–552 ms).

A pass that resolves small rings in a wide range also resolves small
non-ring structure, and a pass that resolves large blurred rings needs the
wide blur. Scale separation belongs where a pass is narrow by construction:
detection-level tiers whose windows meet (`ALGO-042`).

## Limits

- **Tilted-sensor PSF:** one private capture (one display, six cameras); the
  synthetic skew check covers one marker size (17 px) and a two-component
  "comet" PSF, not the 6–60 px range or a real defocus PSF.
- **Focus field:** one coded target, one band shape, six held-out synthetic
  poses; real scores evaluate predictions of the detector's measured blur,
  which includes display rasterisation; absolute rtv3d centre error and the
  optical PSF are unknown.
- **Displayed targets:** e-ink pixel gaps, reflectance non-uniformity,
  front-light and glass, ghosting, the panel's grey response and whether the
  reader resamples or dithers the PNG are not modelled; the camera is an ideal
  pinhole with a Gaussian PSF; tilts 0° and 20° only. The decode findings
  predate the phase-aligned exact decoder and grid-first anchoring, so their
  wrong-ID rates are not current; the blur-against-band-width mechanism is a
  property of the pattern.
- **Scale windows:** one real image (rescaled, so its blur scales with it) and
  one synthetic board at one tilt; the window's edges move with blur and
  pitch.
