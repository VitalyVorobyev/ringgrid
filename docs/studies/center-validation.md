# Centre validation under lens distortion

The quantity of interest is the image of the printed centre, in input pixels.
The [coding ablation](center-precision.md#coded-vs-plain-markers) varies
diameter and layout. This experiment holds nominal diameter at 32 px,
integrates over each pixel, and varies blur, tilt and camera information on
the same images. All tables report pixels unless noted.

This study isolates the conic seed and the separate photometric estimator.
All projective rows here stop at the seed, with the post-grid update
disabled. See [joint fitting of both rims](joint-rims.md) for the default
detector's measured accuracy, recall and runtime.

## Where the error enters

- The conic solver recovers exact projected centres to within 0.0001 px in
  135 synthetic cases spanning five tilts through 60°, three image positions,
  three radii and three radius ratios, with independent signed rescaling.
  Singular zero conics fail explicitly. This bounds numerical error for these
  examples only. It does not bound the sensitivity to measured contours.
- On the common correctly labelled raw detections, the outer ellipse alone
  has pooled RMS 0.324. The unbalanced projective result has 0.288 and
  balancing brings this to 0.119. With the supplied camera the corresponding
  numbers are 0.313, 0.281 and 0.124 after mapping the outer centre back to
  the image. This comparison weights individual rings equally.
- Even for circular, nearly concentric contours, a small centre offset can
  be amplified. To first order in perspective, ellipse centres have the form
  `c + a r²`. Solving for the intercept gives
  `(c_inner − k² c_outer)/(1 − k²)` for radius ratio `k`. As k approaches one,
  differential measurement error becomes expensive. A midpoint reduces that
  amplification but retains a perspective term.
- The detector estimates two translations from opposite intensities on the
  paper side of each rim. It keeps the fitted axes and orientation, requires
  both fits, and applies the usual conic and shift gates. Each translation
  uses two iterations, 32 pairs and four samples per pair, at most 512
  intensity samples per marker. The width and aspect weights are empirical.
  An exploratory opposite-pair fit without sufficient regularization increased
  calibrated RMS at blur 3 from 0.468 to 0.558 on the three development
  images starting at seed 7051. The retained fit scored 0.262 there.
- The photometric fit approximates the joint blur of a sector boundary and
  a circular edge. For a bivariate Gaussian, the derivative of the joint
  CDF at zero correlation is the product of the two marginal densities in
  standardized coordinates. The first-order correction in physical units is
  the cross covariance times the radial and angular slopes. It vanishes
  for independent directions. The fit reuses the angular sum and radial
  slopes and differentiates the correction. This is a local approximation
  at curved edges. See the finite-difference and Monte Carlo tests in
  `ring/photometric_center.rs`.

## Held-out images

Twelve independent pose seeds starting at 45317, three each at 0°, 15°,
30° and 45°, each rendered with anisotropic Gaussian blur 1, 2 and 3,
noise σ 0.01 and illumination gradient 0.15. A 7×7 coded board occupies a
480×480 sensor with focal length 450 and centred principal point. Brown
coefficients are −0.15, 0.05, 0.001, −0.001, 0 in k1,k2,p1,p2,k3 order.
Each pixel averages 3×3 undistorted subpixel rays intersected with the plane.
Truth uses forward projection of the physical centre and forward distortion.
The ellipse metadata fitter in `gen_synth.py` had a sign error and poor
conditioning at large offsets. Its independent regression test uses centre
(1668,943) and axes (17,7). Neither accuracy experiment scores that metadata.

The baseline uses the unbalanced conic estimator and separable blur model.
The isolated photometric comparison changes only the blur model. Both
executables reach the same final fit stage before the output filter, with
identical projective seeds, labels, camera and geometry. The combined
comparison changes both estimators. All results include surviving fallbacks.

Match one-to-one within 8 px and retain common correct IDs. Average MSE
equally over the three blur levels before taking the square root. The
uncalibrated result weights raw and self-estimated modes equally. Intervals
are percentile intervals for candidate minus baseline, resampling whole pose
seeds 5,000 times with seed 42 across all paired conditions. Six images per
mode had no common labels. One draw lacked a resolved blur stratum and was
excluded. Coverage counts all images. The p95 and bias pool paired rings.

| Estimator | Camera | RMS before → after | 95% interval for Δ | p95 before → after | Common | Correct before → after |
|---|---|---:|---:|---:|---:|---:|
| Projective | supplied | .3142 → .1387 | [−.1890, −.1631] | .521 → .259 | 1063 | 1105 → 1105 |
| | raw | .3158 → .1329 | [−.2001, −.1707] | .546 → .237 | 1084 | 1121 → 1119 |
| | self | .3242 → .1356 | [−.2132, −.1731] | .557 → .243 | 1074 | 1124 → 1111 |
| | uncalibrated | .3201 → .1342 | [−.2047, −.1732] | .554 → .240 | 2158 | 2245 → 2230 |
| Photometric alone | supplied | .0276 → .0224 | [−.0087, −.0028] | .040 → .033 | 1140 | 1140 → 1140 |
| | raw | .0596 → .0567 | [−.0048, −.0015] | .098 → .096 | 1148 | 1149 → 1150 |
| | self | .0314 → .0263 | [−.0103, −.0023] | .062 → .044 | 1164 | 1164 → 1164 |
| | uncalibrated | .0476 → .0442 | [−.0059, −.0018] | .090 → .087 | 2312 | 2313 → 2314 |
| Combined photometric | supplied | .0267 → .0203 | [−.0129, −.0024] | .038 → .031 | 1095 | 1140 → 1142 |
| | raw | .0590 → .0558 | [−.0061, −.0013] | .096 → .092 | 1107 | 1149 → 1136 |
| | self | .0310 → .0273 | [−.0099, +.0009] | .060 → .058 | 1117 | 1164 → 1151 |
| | uncalibrated | .0471 → .0439 | [−.0055, −.0016] | .089 → .085 | 2224 | 2313 → 2287 |

The two independent comparisons meet the improvement criterion for both
camera scenarios. With the balanced starting points held fixed, the blur
change also lowers supplied RMS from .0251 to .0206 and uncalibrated RMS
from .0490 to .0448. Paired populations vary between rows. Subtracting
rows would confound estimator changes with which labels survived.

### Comparing the two output modes on identical markers

Intersect the candidate projective and candidate photometric outputs using
the same matcher and weighting. The projective rows stop at the seed; for the
default detector see [joint fitting](joint-rims.md#against-the-photometric-fit).
This asks how much accuracy the additional
fit buys on rings that both modes return with the correct ID. The last
column is the paired 95% interval for photometric minus projective RMS.

| Camera | Common | Projective | Photometric | 95% interval for Δ |
|---|---:|---:|---:|---:|
| Supplied | 1100 | .1402 | .0189 | [−.1730, −.0822] |
| Raw | 1112 | .1337 | .0560 | [−.1173, −.0434] |
| Self | 1106 | .1361 | .0274 | [−.1468, −.0743] |
| Uncalibrated | 2218 | .1349 | .0441 | [−.1302, −.0552] |

These are synthetic same-ring comparisons. A comparison with chessboard
corners would need matched image formation, feature scale, coverage, pose
and error definitions.

### Difficult cases and coverage

Pooled RMS within each slice. Peripheral means more than 130 px from the
principal point. The last two columns overlap the blur columns.

| Estimator | Camera | Blur 1 | Blur 2 | Blur 3 | 45° | Peripheral |
|---|---|---:|---:|---:|---:|---:|
| Projective | supplied | .183 → .081 | .306 → .135 | .411 → .181 | .419 → .216 | .273 → .125 |
| | raw | .196 → .085 | .315 → .123 | .402 → .175 | .429 → .201 | .298 → .119 |
| | self | .183 → .080 | .317 → .121 | .426 → .184 | .431 → .209 | .294 → .117 |
| Combined photometric | supplied | .014 → .014 | .021 → .017 | .039 → .028 | .026 → .024 | .024 → .020 |
| | raw | .056 → .056 | .058 → .056 | .063 → .055 | .065 → .060 | .073 → .071 |
| | self | .018 → .018 | .028 → .026 | .042 → .035 | .051 → .049 | .033 → .030 |

- The combined self-only interval includes zero. At blur 1 photometric
  RMS increased by at most .0001 in these modes. Under supplied calibration
  mean signed projective error changed from (+.039, −.005) to (+.022, −.004).
  Combined photometric bias changed from (−.0037, −.0001) to (−.0022, +.0007).
- Each mode has 1,764 visible opportunities. No incorrect IDs or unmatched
  predictions occurred. Uncalibrated correct counts fell by 15 projective and
  26 combined photometric out of 3,528. In image 11 at blur 2 and 45° the
  raw runs found 24 initial markers, 16 grid inliers and 16 votes each.
  Grid completion added 15 versus 5. The paired accuracy gain survives on the
  same IDs, but completion is sensitive to small changes in fitted geometry.
- The isolated photometric comparison had no labelled fallbacks. Combined
  labelled fallbacks rose from zero to 1 supplied, 2 raw and 4 self. Among
  pairs with both fits accepted, pooled RMS changed from .0227 to .0180
  supplied, .0580 to .0560 raw and .0278 to .0252 self. The fraction with
  `errorᵀ cov⁻¹ error ≤ 5.991` changed from 99.3% to 100%, 79.0% to 80.1%
  and 97.2% to 97.5% respectively. The noise covariance alone misses raw
  optical bias and is conservative on these calibrated renders.
- At 5×5 and 7×7 sampling the calibrated projective results were .320 → .131
  and .309 → .139. Combined calibrated photometric results were .0214 → .0183
  and .0439 → .0191. Five baseline fallbacks at 7×7 make RMS sensitive to
  rasterization. Accepted-only pooled RMS there was .0198 → .0159. The
  direction holds across sampling densities. Absolute RMS has not converged
  to millipixel precision. All three renders share the same poses.

## Runtime and real captures

Release build on a 12-core Apple M4 Pro, single fixed-scale pass on
`testdata/target_3_split_00.png` (720×540), 12 interleaved pairs in alternating
order. Each process runs one warmup and one timed detection. Wall time is
in-process. CPU is child user plus system time divided by two, including
amortized startup, decoding and reporting. Stage columns give wall medians
for proposal, fit and decode, finalization and photometry. All times in ms.

| Method | Threads | Version | Markers | Wall median / p95 | CPU median / p95 | Stage medians | Wall / marker |
|---|---:|---|---:|---:|---:|---|---:|
| Projective | 1 | baseline | 110 | 39.8 / 43.8 | 51.0 / 53.8 | 16.0 / 14.1 / 9.9 / 0 | .362 |
| | 1 | candidate | 102 | 39.5 / 42.4 | 50.2 / 54.6 | 15.9 / 14.0 / 9.6 / 0 | .388 |
| | 8 | baseline | 110 | 31.3 / 31.9 | 53.1 / 56.0 | 7.5 / 14.0 / 9.6 / 0 | .285 |
| | 8 | candidate | 102 | 30.7 / 31.7 | 52.7 / 54.7 | 7.3 / 14.0 / 9.4 / 0 | .301 |
| Photometric | 1 | baseline | 106 | 1224 / 1235 | 1230 / 1240 | 15.8 / 13.9 / 9.4 / 1185 | 11.55 |
| | 1 | candidate | 110 | 1326 / 1334 | 1332 / 1347 | 16.0 / 14.1 / 9.6 / 1286 | 12.05 |
| | 8 | baseline | 106 | 253 / 260 | 1621 / 1658 | 8.4 / 15.2 / 10.3 / 219 | 2.390 |
| | 8 | candidate | 110 | 278 / 286 | 1765 / 1844 | 8.3 / 15.5 / 10.5 / 242 | 2.524 |

The projective pass has similar wall time with fewer outputs on this frame.
The photometric stage dominates cost. With eight workers, end-to-end wall
time rose 9.6% and time per returned marker rose 5.6%. Counts differ even
on identical images, so the timing includes changes in later detection work.
One frame and 12 pairs give limited evidence about latency tails.

On [102 private tiles](real-data.md), adaptive decoded counts changed from
8,300 to 8,238 projective and 8,775 to 8,804 photometric. For repeatability
use both strips 10 and 11, all six cameras, the same target, and rerun
both CLIs on each tile after Pillow `ImageFilter.GaussianBlur(1.0)`. Intersect
IDs across the four runs per method, requiring every centre to lie within
8 px of the baseline unblurred position. For 398 projective matches, median
motion changed from .265 to .185, p95 from 1.491 to 1.449 and RMS from .664
to .633. For 448 photometric matches, median went from .0253 to .0238,
p95 from .0559 to .0598 and RMS from .0336 to .0339. This small sample
shows no clear photometric repeatability gain. Absolute error is unknown.

## Reproduce

Use two source trees. Set `BASE` to the unmodified workspace containing
the conic-only detector and separable photometric fit. Run from the
candidate root. The temporary source copies isolate each change. Keep the
same toolchain, lockfile, release flags and target definitions in all runs.

```sh
set -eu
d="$PWD/tools/out/centre-check"
mkdir -p "$d"
photo=crates/ringgrid/src/ring/photometric_center.rs
for variant in base only projective both; do
    src="$d/$variant-src"
    mkdir "$src"
    case "$variant" in
        base|only) root="$BASE" ;;
        *) root="$PWD" ;;
    esac
    (cd "$root" && git ls-files -z --cached --others --exclude-standard | tar -cf - --null -T -) | (cd "$src" && tar -xf -)
    # Isolate the pre-grid estimate in the two balanced builds.
    if [ "$root" = "$PWD" ]; then
        sed -i.bak '/super::joint_center::refine(gray, config, mapper, &mut result);/d' "$src/crates/ringgrid/src/pipeline/photometric.rs"
    fi
    if [ "$variant" = only ]; then cp "$photo" "$src/$photo"; fi
    if [ "$variant" = projective ]; then cp "$BASE/$photo" "$src/$photo"; fi
    (cd "$src" && cargo build --release -p ringgrid-cli --bin ringgrid-dev)
    cp "$src/target/release/ringgrid-dev" "$d/$variant"
done
py=.venv/bin/python
for samples in 3 5 7; do
    scenes="$d/grid$samples"
    "$py" tools/gen_center_validation.py "$scenes" --samples "$samples"
    "$py" tools/compare_center_accuracy.py "$scenes/1" "$scenes/2" "$scenes/3" \
        --baseline "$d/base" --candidate "$d/both" --out "$d/all$samples"
done
for pair in "base only" "projective both"; do
    set -- $pair
    "$py" tools/compare_center_accuracy.py "$d/grid3/1" "$d/grid3/2" "$d/grid3/3" \
        --baseline "$d/$1" --candidate "$d/$2" --methods photometric --out "$d/fit-$1"
done
"$py" tools/bench_center_methods.py "$d/base" "$d/both"
cargo test -p ringgrid --lib exact_conics_across_image_positions_and_tilts
cargo test -p ringgrid --lib coded_blur_and_radius_derivatives_match_finite_differences
"$py" -m pytest tools/tests/test_center_validation.py tools/tests/test_synthetic_ellipse.py -q
```

Add `--accepted-only` and use a fresh output directory to exclude fallbacks.
Each comparison saves per-image detector JSON and a summary. For each
camera, select paired errors by `tilt_deg` or distance of the true image
centre from (240,240) for the diagnostic slices. The bootstrap inference
applies to the prespecified camera aggregates. Small differences in
subgroups are descriptive. No tuning used the held-out seeds.
