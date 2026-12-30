# Centre validation under lens distortion

What do two parts of the centre estimators buy on a distorted camera: balancing the two ring edges
before the conic solve (`ring/rim_balance.rs`), and the correlated-blur term at code-sector corners in
the photometric fit?

The projective results here stop at the conic seed. The default detector then fits both rims jointly,
which is far more accurate: see [joint rims](joint-rims.md) for its numbers. Precision by marker kind,
size and exposure is in [centre precision](center-precision.md).

## Answer

- Rim balancing cuts the seed's RMS by more than half at every blur level and in every camera mode:
  0.314 → 0.139 px with the camera supplied, 0.320 → 0.134 px without.
- The sector-corner term cuts photometric RMS from 0.0276 to 0.0224 px with the camera supplied and
  from 0.0476 to 0.0442 px without.
- On identical rings the photometric fit beats the balanced seed: 0.0189 against 0.1402 px with the
  camera supplied. Without any lens model it stays at 0.0560 px, because distortion biases it.
- The price is coverage: over 3,528 uncalibrated opportunities, 15 fewer correct projective and 26
  fewer combined photometric markers. No wrong ID and no unmatched prediction in any mode.

| Estimator | Camera | RMS before → after (px) | 95 % interval of Δ | Correct IDs |
|---|---|---:|---:|---:|
| Seed | supplied | .3142 → .1387 | [−.1890, −.1631] | 1105 → 1105 |
| Seed | raw and self-undistort | .3201 → .1342 | [−.2047, −.1732] | 2245 → 2230 |
| Photometric, sector term only | supplied | .0276 → .0224 | [−.0087, −.0028] | 1140 → 1140 |
| Photometric, sector term only | raw and self-undistort | .0476 → .0442 | [−.0059, −.0018] | 2313 → 2314 |
| Photometric, both changes | supplied | .0267 → .0203 | [−.0129, −.0024] | 1140 → 1142 |
| Photometric, both changes | raw and self-undistort | .0471 → .0439 | [−.0055, −.0016] | 2313 → 2287 |

Each row uses its own set of common markers, so rows cannot be subtracted from each other.

## Setup and scoring

Twelve poses (0°, 15°, 30°, 45°), each at blur σ 1, 2 and 3 with an anisotropic Gaussian; a 7 × 7 coded
board, 32 px markers, 480 × 480 sensor, focal length 450, k1 = −0.15. Every pixel integrates 3 × 3 rays
through the lens, and the truth is the forward projection of the physical centre. Markers are matched
within 8 px, only IDs correct on both sides are compared, the mean squared error is averaged equally
over blur levels, and the bootstrap resamples whole poses.

## Where the error enters

- **Not in the conic solver.** It recovers exact projected centres to 0.0001 px in 135 cases up to 60°.
  The error is in the measured contours.
- **Extrapolation amplifies contour error.** Ellipse centres shift with perspective as `c + a r²`, so
  the physical centre is `(c₁ − k² c₂)/(1 − k²)` for inner centre c₁, outer centre c₂ and radius ratio
  k: expensive as k nears 1. Blending toward the midpoint of the two centres stabilizes it but keeps a
  perspective bias, which the joint fit removes.
- **Trap: balancing needs regularization.** An opposite-pair fit without enough of it raised the
  calibrated RMS at σ 3 from 0.468 to 0.558 px on development images; the regularized one scored 0.262.
- **Completion is sensitive to small geometry changes.** In one raw image at σ 2 and 45°, both builds
  had 24 initial markers and 16 grid inliers, yet completion added 15 in one and 5 in the other.
  Compare accuracy on common IDs and report coverage next to it.
- The photometric noise covariance misses the lens bias: 80.1 % of the raw errors are inside the 95 %
  ellipse, against 100 % with the camera supplied.

## Runtime and real captures

- On `testdata/target_3_split_00.png` with 8 workers the two changes raised photometric wall time by
  9.6 % (253 → 278 ms) on slightly different marker sets. Projective time did not change (31.3 → 30.7
  ms). Current timings are in [performance](../performance.md).
- On the 102 private rtv3d tiles, decoded IDs went from 8,300 to 8,238 with the seed and from 8,775 to
  8,804 with photometric.
- Repeatability under an added blur of 1 px on 12 tiles: seed RMS motion .664 → .633 px over 398
  markers, photometric .0336 → .0339 px over 448. No photometric gain is visible there, and the
  absolute error is unknown.

## Limits

- One lens profile, one board, one marker size, synthetic Gaussian blur.
- The result keeps its direction at 5 × 5 and 7 × 7 rays per pixel, but the absolute RMS has not
  converged to the millipixel.
- For photometric with self-undistort alone, the interval of the combined change includes zero.

## Reproduce

The two changes are the difference between releases 0.20.0 and 0.20.1, and neither release has the
joint fit. Swapping the photometric source file isolates the sector term.

```sh
set -eu
d="$PWD/tools/out/centre-check"
photo=crates/ringgrid/src/ring/photometric_center.rs
py=.venv/bin/python
for v in base:v0.20.0 only:v0.20.0 projective:v0.20.1 both:v0.20.1; do
    src="$d/${v%%:*}-src"
    mkdir -p "$src"
    git archive "${v#*:}" | tar -xf - -C "$src"
done
cp "$d/both-src/$photo" "$d/only-src/$photo"        # sector term, unbalanced seed
cp "$d/base-src/$photo" "$d/projective-src/$photo"  # balanced seed, no sector term
for v in base only projective both; do
    (cd "$d/$v-src" && cargo build --release -p ringgrid-cli --bin ringgrid-dev)
    cp "$d/$v-src/target/release/ringgrid-dev" "$d/$v"
done
for samples in 3 5 7; do
    s="$d/grid$samples"
    "$py" tools/gen_center_validation.py "$s" --samples "$samples"
    "$py" tools/compare_center_accuracy.py "$s/1" "$s/2" "$s/3" \
        --baseline "$d/base" --candidate "$d/both" --out "$d/all$samples"
done
for pair in "base only" "projective both"; do
    set -- $pair
    "$py" tools/compare_center_accuracy.py "$d/grid3/1" "$d/grid3/2" "$d/grid3/3" \
        --baseline "$d/$1" --candidate "$d/$2" --methods photometric --out "$d/fit-$1"
done
"$py" tools/compare_center_accuracy.py "$d/grid3/1" "$d/grid3/2" "$d/grid3/3" \
    --across-methods --candidate "$d/both" --out "$d/methods"
"$py" tools/bench_center_methods.py "$d/base" "$d/both"
cargo test -p ringgrid --lib exact_conics_across_image_positions_and_tilts
"$py" -m pytest tools/tests/test_center_validation.py tools/tests/test_synthetic_ellipse.py -q
```

`--accepted-only` excludes markers whose photometric fit was rejected; give it a fresh output
directory.
