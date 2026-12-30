# Negative results

Ideas that were measured and not adopted. Read the table before trying one of them; the sections
hold what a person repeating the experiment must know.

| idea | verdict | what killed it | when to retry |
|---|---|---|---|
| Skew term in the photometric fit, per marker | rejected | coded held-out RMS 0.1647 → 0.1977 px; its gain differs between cameras | with an independent PSF measurement (point or knife-edge target) or a capture with a known focus field |
| Skew from a per-image affine field | rejected | plain improves (0.1432 → 0.1291 px), coded gets worse (0.1647 → 0.1778 px) | same |
| Correcting centres for illumination ramp × blur | rejected | explains 4–18 % of the shift; coded held-out RMS 0.165 → 0.168 px | if a ramp 5–10× stronger is measured |
| Row parity, response nonlinearity, saturation, PSF anisotropy or blur gradient as the cause of the shift | ruled out | cross-validated R² ≤ 0.026 each | — |
| Capture-wide focus field to correct centres | not adopted | no gain on a real calibration: 0.0751 / 0.0832 px against 0.0748 / 0.0830 | with independent real geometry |
| Blaming the display raster for decode failures | ruled out | changes decode rates by ≤ 2 pp with grey output, ≤ 4 pp with binary | below about 45 display px per marker with binary output |
| Wider code band against blur | not adopted | decodes more at blur 1.5, but its thin strokes are lost at blur 3 | when blur is known to stay at 1.5–2 px |
| Capping the proposal blur | rejected | no cap passes both the small-ring and the large-ring scene | see `ALGO-042` for the direction to take instead |
| Proposal radii in bands, maps summed or pooled | rejected | the sparse rect board no longer anchors; pooled bands cost 157–168 ms against 54–57 ms | same |
| `two_tier_standard` as the adaptive candidate | rejected | loses 245 of 8300 rtv3d IDs | when the adaptive candidate set changes |

Rejected ideas on board placement are in [anchoring](anchoring.md), and one on rings at the image
border is in [real data](real-data.md).

## Odd PSF and illumination coupling on a tilted-sensor capture

Can a richer blur model remove a centre shift that depends on blur? No model term is adopted: the
images do carry a skewed PSF, but fitting it does not cancel the shift.

**The shift.** On a private capture (six Scheimpflug cameras, 20 views each, a displayed coded hex
target of about 16 px outer radius and a plain rect one of about 8 px), photometric centres were
judged by a held-out calibration per camera. The residual along the tilt direction (image v) follows
the fitted σ with a slope of −10 … −86 mpx per px of σ on coded markers and −18 … −303 on plain
ones, different for every camera. One part keeps its sign through focus, another flips. A
descriptive `k σ` term explains 14 % (coded) and 30 % (plain) of the residual; a model has to
reproduce that.

**The skew is real.** Fitted per marker, it points along v and flips sign at the line of best focus:
median −0.25 … −0.72 above it and +0.39 … +0.63 below it for σ ≥ 2 px. That is the signature of a
defocus PSF cut by a tilted sensor. On synthetic skewed PSFs the term removes 59–86 % of the induced
shift and leaves symmetric PSFs unchanged within 0.01 px, but it inflates the centre σ by 1.2–2.4×.

**Why it fails on the capture.** A correct term would regress on the calibration residual with a
gain of −1. The skew's gain is −0.1 … −0.4 and varies 9× between cameras.

| variant | coded held-out RMS (px) | plain held-out RMS (px) |
|---|---:|---:|
| current model | 0.1647 | 0.1432 |
| skew fitted per marker | 0.1977 | 0.1398 |
| skew from a per-image field | 0.1778 | 0.1291 |
| ramp × blur correction | 0.1680 | 0.1445 |

The skew halves the slope but does not remove it. With a skewed PSF the fit's centre becomes the
PSF's mean, which on a tilted sensor is not the chief ray either.

**Ramp × blur.** An illumination ramp ahead of the blur moves the fitted centre by `−Σ ∇ln A` (Σ:
blur covariance, A: contrast), toward the dimmer side. This is confirmed synthetically to 0.003 px
and has every property of the part that keeps its sign, but the measured ramp is too weak and has no
relation to the residual marker by marker.

**Trap.** Contrast, paper level and the fit residual, each multiplied by σ, reach the R² of the
descriptive term only because they are proxies for σ.

**Open** (`ALGO-029`). The part that keeps its sign is unexplained. The structured next step is a
defocus PSF model of the tilted sensor (an obliquely cut pupil whose centroid offset and skew follow
signed defocus).

## A capture-wide focus field for the blur gradient

Can the blur elsewhere in a capture predict the blur gradient at a ring well enough to correct its
centre? The field learns one band direction per camera and fits a blur profile along it; the
reference is the plane through neighbouring markers that the photometric stage uses.

- **It predicts blur better.** On 48 held-out rtv3d tiles (3,930 markers) the RMSE of σ is 0.330 px
  against 0.528 px for the neighbours, and it wins on 46 tiles. Learning the direction afresh on
  each tile does as well (0.323 px), so training per camera is not needed.
- **It corrects a synthetic two-sided focus band better:** centre RMS 0.04261 px against 0.05679 px
  for the neighbours, 0.07303 px uncorrected and 0.02839 px with the true gradient. A neighbourhood
  can straddle the focus minimum; the field does not. On one-sided gradients both reach almost all
  of the possible gain.
- **It is not adopted.** A σ² field did not improve the held-out calibration of the focus-gradient
  capture, rtv3d has no independent reference, and the bias coefficient κ differs up to 2× between
  PSF forms and marker kinds. The bias is therefore reported (`center_systematic_px`), not
  corrected.

## Displayed targets

The rtv3d target is shown on an e-reader (166 dpi, 0.1530 mm per display pixel). How much error
comes from the display, and how should a target be shown? Synthetic: the board rasterised onto a
display grid (`DisplaySpec` in `crates/ringgrid/tests/support/blur_scene.rs`), then imaged.

`displayed_target_centre_error`, coded hex, 34 camera px per marker, blur 0.8 px, no tilt, display
pitch 0.4 / 0.6 camera px (the device has 0.48):

| raster | projective RMS | photometric RMS | repeatable part per marker |
|---|---|---|---|
| print | 0.117 px | 0.007 px | 0.003 px |
| 16 grey levels | 0.121 / 0.124 px | 0.007 / 0.007 px | 0.002 / 0.002 px |
| binary | 0.120 / 0.131 px | 0.010 / 0.019 px | 0.008 / 0.018 px |

- **Show grey, not binary.** Area coverage with at least 4 grey levels needs about 30 display px per
  marker diameter. Binary output needs at least 45 for decoding and 140–200 for centres.
  `ringgrid gen-screen` renders area coverage; `render_target_png` is binary and point-sampled.
- **If the output must be binary,** use an axis-aligned rect lattice whose pitch is a whole number
  of display pixels: most of the bias becomes a common translation. A 1° rotation undoes that.
- **Do not snap marker centres to display pixels.** It costs 63 µm against the layout.
- **Blur against the code-band width breaks decoding, not the display.** The default band is
  0.448 mm, 0.8–1.3 camera px at the small end of the rtv3d range, and a blur σ of about 1.5–2 camera px
  removes most of its contrast. On print, unreadable bands rise from 7–12 % at blur 0.8 to 84–98 %
  at blur 3.
- **A wider band helps only at blur 1.5–2 px.** Tested at 166 dpi: outer edge 39 px, strokes 5 px,
  band 10 px, inner edge 19 px. It decodes 77 % against 60 % at 20 camera px per marker and blur
  1.5, but its thin strokes are not found at blur 3 and its projective centres are worse. At blur ≤
  1 px the default geometry is fine.
- **A fixed-size scale prior loses tilted markers.** At 20° tilt a `[d, d]` prior misses about a
  third of the far-side markers; a ±30 % prior finds them.
- `render_target_png` tests each pixel at its integer index, so the pattern sits +0.5 px off in x
  and y if pixel *i* covers [*i*, *i* + 1). It is a board translation, harmless to a calibration.

## Resolving small rings in a wide proposal pass

A pass votes at every radius of its range into one map and blurs it by 0.5 × the median voting
radius. Rings much smaller than the prior's upper bound merge into their neighbours' peaks. **A
scale prior or tier finds rings from about half its upper bound to that bound, whatever its lower
bound.**

IDs on `testdata/target_3_split_00.png` (45 px rings, 58 px pitch) rescaled to each ring diameter:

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

Synthetic views (default hex, 20° tilt, blur 1 and 2 px) agree, with no wrong ID in any mode:

- The default prior works on 32–56 px rings (recall ≥ 0.86) and finds nothing at 22 px or less, or
  at 66 px, although both ends lie inside it.
- `two_tier_standard` covers about 20–66 px. `four_tier_wide` has holes where its tiers' windows do
  not meet: at 26–30 px and 64 px on the real image, at 26 px on synthetic views.
- Adaptive detection has no hole from 18 px up. It keeps the pair `[14, 42]` + `[36, 100]` as a
  candidate, because `two_tier_standard` in its place loses IDs on rtv3d.

**Three fixes in the proposal stage, all rejected** (not in the tree). Columns: markers the
`[14, 42]` + `[36, 100]` tiers find on the real image at its own scale; rings found of 79 in
`focus_gradient` (`tests/plain_large_ring_recall.rs`); a rect k = 2 board of
`tests/sparse_target_e2e.rs` at blur 2.5; adaptive runtime on the real image, comparable only within this table.

| approach | two-tier hole, 45 px rings | large blurred rings | sparse board | runtime |
|---|---:|---|---|---:|
| one blur per pass (current) | 4 | all | anchored | 54–57 ms |
| blur capped at `min_distance / k` | 94 at k = 5, 4 at k = 3 | 67 at k = 5 and 78 at k = 4 (fail); pass at k = 3 | anchored | 90–93 ms |
| bands of ≤ 3:1, own blur, maps summed | 95 | pass | not anchored | not measured |
| bands of ≤ 3:1, own map and peaks, pooled | 98 | pass | not anchored | 157–168 ms |

What each failure shows:

- **Large blurred rings need the wide blur.** Votes at radii well below a 110 px ring's own form
  ridges around its centre that only a blur of the ring's scale merges. Under the cap, the default
  prior gave 577 proposals with none within 3 px of a centre.
- **A band of small radii also resolves what is not a ring.** The gap between four touching rings is
  radially symmetric at a few px. The smallest band proposed 361 such gaps, with scores like those
  of real centres, so no vote threshold separates them. 121 of them fitted as markers at half-pitch
  offsets, and the labeller then found no grid. Suppressing proposals across bands within
  0.1–1.0 × `min_distance` did not help.

Scale separation therefore belongs in passes that are narrow by construction: detection-level tiers
whose windows meet (`ALGO-042`).

## Reproduce

```sh
# Scale windows (minutes)
cargo test --release -p ringgrid --test scale_prior_range -- --ignored --nocapture

# Displayed target: centre error under display rasterisation
cargo test --release -p ringgrid --features study --test displayed_target \
  displayed_target_centre_error -- --ignored --nocapture --exact

# Focus field: rtv3d detections, synthetic test, training and focus-band data, then the comparison
.venv/bin/python tools/run_rtv3d_eval.py --strategies adaptive_photometric
CENTER_MATRIX_OUT="$PWD/tools/out/center_metrology/synthetic_independent_final.jsonl" \
  cargo test --release -p ringgrid --features study --test center_metrology_matrix \
  -- --ignored --nocapture
CENTER_MATRIX_DIRECTIONAL_TRAIN=1 cargo test --release -p ringgrid --features study \
  --test center_metrology_matrix -- --ignored --nocapture
CENTER_MATRIX_FOCUS_BAND=1 cargo test --release -p ringgrid --features study \
  --test center_metrology_matrix -- --ignored --nocapture
.venv/bin/python tools/camera_focus_field.py \
  --band tools/out/center_metrology/synthetic_focus_band.jsonl \
  --real tools/out/rtv3d_eval/detections
# writes tools/out/center_metrology/focus_field/results.json
```

Not in the tree, so not reproducible: the skew and ramp study patches and their capture, the harness
behind the displayed-target findings other than the table, and the proposal-stage prototypes. The
prototypes were judged by the tests `plain_large_ring_recall.rs`, `sparse_target_e2e.rs` and
`scale_tier_presets.rs`, and by `ringgrid-dev bench --adaptive` on the real image.

## Limits

- **Tilted-sensor PSF:** one capture; the synthetic check used one marker size (17 px) and a
  two-component PSF, not a real defocus PSF.
- **Focus field:** one coded target, one band shape, six held-out synthetic poses. The real scores
  predict the detector's own blur measurement, which includes display rasterisation.
- **Displayed targets:** the panel (pixel gaps, front light, ghosting, grey response, resampling) is
  not modelled; tilts 0° and 20° only. The decode rates predate the current decoder and grid-first
  anchoring; the blur mechanism is a property of the pattern.
- **Scale windows:** one real image, whose blur scales with it, and one synthetic board at one tilt.
  The window's edges move with blur and pitch.
