# Odd PSF and illumination coupling on a tilted-sensor capture (negative result)

Can a richer blur model in the photometric fit remove a blur-coupled centre
shift seen on real tilted-sensor images? Outcome: **no model term was
adopted.** The images carry a measurable odd (skewed) PSF component, but
fitting it moves centres in a way that a calibration cancels only partly and
not with one coefficient across cameras and target kinds; the ramp × blur
coupling is real but an order of magnitude too small. Code: none shipped (the
study patches were not kept).

## The shift to explain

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

## What the marker images show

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

## Candidates and the calibration residual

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

## Skew model, calibrated

The full calibration on centres from each variant (same images, same
detection otherwise):

| variant | coded held-out RMS (px) | plain held-out RMS (px) | coded v slope per camera (mpx/px) | plain v slope per camera (mpx/px) |
|---|---:|---:|---|---|
| current model | 0.1647 | 0.1432 | −55 −10 −70 −53 −86 −59 | −201 −18 −121 −124 −303 −220 |
| skew fitted per marker | 0.1977 | 0.1398 | −25 +3 −45 −23 −57 −38 | −137 +3 −59 −68 −191 −88 |
| skew from a per-image field | 0.1778 | 0.1291 | −35 −20 −61 −45 −41 −23 | −112 −30 −84 −69 −158 −103 |
| ramp × blur correction | 0.1680 | 0.1445 | −52 −10 −69 −50 −82 −58 | −196 −19 −117 −119 −298 −218 |

The skew halves the slope, and on plain markers improves the held-out RMS
by 10 % (most of it on the sharp markers: σ < 1 px 0.116 → 0.088 px, the
camera model no longer bent by the blurred ones). It does not cancel the
shift: the side-split residual after the field variant is still +40 / +52
mpx (σ < 1) to −84 / −42 mpx (σ 2.5–3) on plain markers, and on coded
markers it adds error above σ 3 px (0.185 → 0.215 px at σ 3–4) and the
total gets worse (0.165 → 0.178 px). Per marker the free skew costs a
centre-change RMS of 0.24 / 0.15 px (coded / plain) and up to 1.9× the
centre σ (p90). The centre convention is part of the problem: with a skewed
PSF the fit's centre becomes the PSF's mean, which on a tilted sensor is not
the chief ray either (the offset is linear in signed defocus, which a
calibration absorbs as tilt). Our reading, not verified: what is left for
the skew to fix is only the difference between the two sides of focus.

### Synthetic check of the skew term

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

## What the images rule out

- The ramp × blur coupling as the main cause (≤ 20 % of the swing; the
  ramp exists, +v, in every camera).
- A per-marker odd PSF term as a correction: real signal, but noise and a
  camera-dependent gain; a per-image field helps the plain kind only.
- Row-parity readout effects, response nonlinearity, saturation, PSF
  anisotropy, and the blur-gradient bias (`b`, `∇σ`) as explanations (CV R²
  ≤ 0.026 each).

## Open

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

## Reproduce

The real-capture evaluation is private. The study patches (an Edgeworth skew
in the edge model with free, fixed and per-image-field modes behind a study
switch; a per-marker dump of the fit's affine fields, stacked residual maps
and linearized probe templates) were measured against calibration-rs's
held-out per-camera calibration and are not kept in the tree.
