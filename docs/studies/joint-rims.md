# Does a shared physical centre remove perspective bias?

On the 32 px distorted benchmark, the mean signed error at 45° with
calibration is −0.180 px for the balanced conic seed and +0.001 px for
the joint fit. The RMS over all blur levels is 0.027 px. Results depend
on print, illumination and the set of identifiable rings.

## Why the two conics still leave error

[Exact conics](center-validation.md#where-the-error-enters) recover the
projected centre. Measured ellipse fits can violate the concentric-circle
model. Blur, code sectors and sampling affect the two edges differently.
The seed estimator balances each contour separately, then blends the
projective centre toward the midpoint of the two ellipse centres. That
stabilizes recovery from noisy edges. Under perspective both ellipse
centres shift in the same direction, so the midpoint reintroduces bias.

A control keeps the balanced ellipses and sets the midpoint weight to
zero. These are development results with supplied calibration, seed 45317,
three poses per tilt and 3×3 pixel integration. Each row uses only IDs
correct in all three outputs, pooled over blur. Signed errors are measured
along positive board y after undoing roll.

| Tilt | Common | Balanced seed RMS | Zero blend RMS | Joint RMS | Signed mean, seed / zero blend / joint |
|---|---:|---:|---:|---:|---:|
| 0° | 340 | .0250 | .0552 | .0184 | −.0008 / −.0166 / +.0004 |
| 45° | 117 | .1924 | .0440 | .0214 | −.1739 / +.0023 / −.0035 |

Removing the blend before labelling also reduces correct IDs from 1,105 to
1,061. The joint fit runs after label selection and the output filter.

## Estimator and coordinate frames

The fit shares a centre and a local illumination gradient. It holds the two
measured shapes fixed. Each rim has 48 opposite sample pairs on the paper
side. For axis matrix A, measured ellipse centre e and the board vanishing
line l = H⁻ᵀ(0,0,1)ᵀ, the ellipse centre lies at the physical centre plus
A Aᵀ l.xy / (l · [e,1]). The two offsets differ even for perfect rings.
The fit uses the offsets to sample each contour around one unknown point.
It never substitutes the projected grid position for an observation.

| Quantity | Frame |
|---|---|
| H | Board millimetres to image pixels or the mapper's working pixels |
| Ellipses, offsets, trial centre and residual warp | Pixel frame of H |
| Intensity | Original image, integer pixel centres, bilinear interpolation after mapping |
| Public centre and scored error | Original image pixels, including lens distortion |

For a smooth residual warp, opposite displacements share their quadratic
term. A regularized cubic fit to the board residuals supplies that term.
Sparse or poorly spread support disables this correction. A local
illumination ramp contributes the pair separation dotted with its
gradient. The two opposite edge polarities help separate this from
translation. Eliminate the gradient by a Schur complement and shrink its
influence below a 0.1 px equivalent brightness change.

Each iteration requires 24 usable pairs on each rim. The solver limits
steps, requires a final unconstrained step below 0.05 px in at most five
iterations and checks the accumulated displacement. Failed fits and
failed coordinate conversions retain the seed. Only successful positions
are applied, then H and its residual statistics are refitted.
The separate photometric estimator still starts from the balanced seed.

## Paired validation

Seed 373437, 12 independently drawn poses per tilt (0°, 15°, 30°, 45°),
each at three blur levels. A second rendering uses the same poses with
zero lens coefficients. The 7×7 coded board has nominal diameter 32 px,
480×480 sensor, focal length 450 px and centred principal point. Brown
coefficients (k1, k2, p1, p2, k3) are (−.15, .05, .001, −.001, 0).
Each pixel integrates 5×5 rays. Gaussian blur has random orientation and
axis ratio 0.5–2. The illumination gradient is .15 and noise σ is .01 of
full scale. Truth is the forward projection of the physical centre.

Match by position within 8 px and score common correct IDs. RMS is the
square root of the mean of the three per-blur mean squared 2D errors.
The 95% intervals are paired differences from 5,000 resamples of whole
poses across blur. Percentiles pool rings. Counts are identical in both
builds. Each row has 7,056 visible opportunities in 144 images. No wrong
IDs or unmatched predictions occurred. Raw uses no lens model. Self
requests self-undistortion without supplied calibration.

| Lens | Camera | Seed → joint RMS | Δ RMS 95% interval | Joint p95 | Correct IDs | Images without pairs |
|---|---|---:|---:|---:|---:|---:|
| Distorted | Raw | .1410 → .0268 | [−.1381, −.0917] | .0451 | 4541 | 28 |
| Distorted | Supplied | .1321 → .0274 | [−.1260, −.0842] | .0438 | 4466 | 28 |
| Distorted | Self | .1339 → .0269 | [−.1298, −.0855] | .0457 | 4457 | 29 |
| Pinhole | Raw | .1390 → .0281 | [−.1320, −.0904] | .0479 | 4757 | 22 |
| Pinhole | Supplied | .1369 → .0289 | [−.1338, −.0849] | .0428 | 4641 | 25 |
| Pinhole | Self | .1390 → .0281 | [−.1320, −.0904] | .0479 | 4757 | 22 |

| Distorted | σ 1 RMS | σ 2 RMS | σ 3 RMS | Correct IDs at σ 1 / 2 / 3, each of 2352 |
|---|---:|---:|---:|---:|
| Raw | .0873 → .0108 | .1258 → .0216 | .1902 → .0397 | 1995 / 1796 / 750 |
| Supplied | .0831 → .0101 | .1261 → .0197 | .1719 → .0420 | 1924 / 1767 / 775 |
| Self | .0834 → .0103 | .1262 → .0222 | .1758 → .0396 | 1926 / 1792 / 739 |

At 45° on distorted images, raw RMS falls from .2070 to .0315 on 690
rings and supplied-camera RMS from .2025 to .0299 on 587. Signed means
change from −.1771 to −.0006 and −.1795 to +.0010 respectively. At 0°
supplied-camera RMS changes from .0223 to .0194. Tilt rows pool matches.
In the supplied-camera sample, 20 rings exceed .1 px and the maximum
is .208 px. The corresponding raw counts and maximum are 15 and .146 px.

## Against the photometric fit

Same images and matcher, one build, on the rings both methods return with the
correct ID. RMS averages the three blur levels as above, the interval is
photometric minus joint. The median covers accepted photometric fits only.

| Lens | Camera | Common | Joint RMS | Photometric RMS | Δ RMS 95% interval | p95 joint / photometric | Median joint / photometric |
|---|---|---:|---:|---:|---:|---:|---:|
| Distorted | Raw | 4527 | .0268 | .0706 | [+.0283, +.0629] | .0451 / .0946 | .0124 / .0484 |
| Distorted | Supplied | 4465 | .0274 | .0254 | [−.0100, +.0087] | .0438 / .0274 | .0123 / .0118 |
| Distorted | Self | 4429 | .0266 | .0224 | [−.0077, −.0005] | .0447 / .0341 | .0125 / .0120 |
| Pinhole | Raw | 4757 | .0281 | .0289 | [−.0122, +.0139] | .0479 / .0262 | .0127 / .0074 |
| Pinhole | Supplied | 4635 | .0266 | .0216 | [−.0127, +.0055] | .0427 / .0241 | .0124 / .0072 |

- **Rejected photometric fits dominate its RMS.** With a supplied camera on the
  distorted set, 14 of 4,465 rings keep the balanced seed, at .242 px RMS
  against .118 px for the joint fit on the same rings. Accepted fits alone
  score .0171 against .0260. The photometric mode does not run the joint fit
  (backlog `ALGO-045`).
- **Without a lens model the photometric fit is biased by the distortion.** Its
  RMS is .056 px already at σ 1, where the joint fit has .011.
- Photometric detection returns more correct IDs (4,600 against 4,466 with a
  supplied camera). No method returned a wrong ID.
- These scenes have no glare. With a saturated glare blob the photometric fit is
  2.5–4.4 times more accurate ([limits](#limits)).

## Runtime and real captures

Apple M4 Pro, release build, fixed scale, 102 detections on
`testdata/target_3_split_00.png`, 30 alternating pairs. Each process warms
up once. Wall time is detector time, CPU includes amortized process startup
and image decoding. Measurements are milliseconds per frame.

| Workers | Seed median / p95 | Joint median / p95 | CPU median seed → joint |
|---:|---:|---:|---:|
| 1 | 39.49 / 40.32 | 39.97 / 40.43 | 49.66 → 50.06 |
| 8 | 31.08 / 31.69 | 31.18 / 31.80 | 54.03 → 54.72 |

On the private 102-tile evaluation both adaptive runs decoded 8,238 IDs.
For the 12 tiles from strips 10 and 11, apply Pillow GaussianBlur(1.0)
to each original and run adaptive detection on both. Intersect IDs across
the four outputs per tile and require all positions within 8 px of the
unblurred seed. On 417 matches the RMS displacement falls from .665 to
.124 px, median .194 to .042 and p95 1.579 to .302. This measures
repeatability under added blur. Absolute truth is unavailable.

## Limits

- Correct-ID recall at σ 3 on the distorted board is only 32–33%.
  Unlabelled rings do not contribute to accuracy. The centre stage
  cannot recover missing labels.
- On the [layout sweep](center-precision.md#coded-and-plain-arms) across
  diameters 16–48 px, geometric mean coded RMS falls from .085 to .055
  overall and .119 to .059 under tilt. This renderer and aggregation
  differ from the 5×5 integration experiment.
- On the wide-code, saturated-glare benchmark at contrast 80, RMS at
  σ .8 / 1.5 / 2.5 / 3 changes from .069 / .095 / .220 / .409 to
  .020 / .037 / .099 / .168. Omitting the illumination term gives
  .118 / .219 / .266 / .235. A single gradient cannot describe
  saturated reflections or the blurred sector pattern.
- The warp assumes smooth local distortion on a planar board. This
  test covers one lens profile and a pinhole control. Neither establishes
  accuracy for arbitrary lenses, targets or spatially varying blur.

## Reproduce

Use the same toolchain for both binaries. Build the seed control from
a temporary copy with only the final joint call disabled. For the zero
blend control, additionally replace the blend expression in
`ring/rim_balance.rs` with `let blend = 0.0;` in that copy. For the
development comparison omit the generator options after the output path.

```sh
set -eu
d="$PWD/tools/out/rim-check"
mkdir -p "$d/seed"
git ls-files -z --cached --others --exclude-standard | tar -cf - --null -T - | (cd "$d/seed" && tar -xf -)
sed -i.bak '/super::joint_center::refine(gray, config, mapper, &mut result);/d' "$d/seed/crates/ringgrid/src/pipeline/photometric.rs"
(cd "$d/seed" && cargo build --release -p ringgrid-cli --bin ringgrid-dev)
cargo build --release -p ringgrid-cli --bin ringgrid-dev
base="$d/seed/target/release/ringgrid-dev"
fit="$PWD/target/release/ringgrid-dev"
py=.venv/bin/python
"$py" tools/gen_center_validation.py "$d/lens" --seed 373437 --samples 5 --repeats 12
"$py" tools/gen_center_validation.py "$d/pinhole" --seed 373437 --samples 5 --repeats 12 --no-distortion
for set in lens pinhole; do
    "$py" tools/compare_center_accuracy.py "$d/$set/1" "$d/$set/2" "$d/$set/3" \
        --baseline "$base" --candidate "$fit" --methods projective-center --out "$d/$set-result"
    "$py" tools/compare_center_accuracy.py "$d/$set/1" "$d/$set/2" "$d/$set/3" \
        --across-methods --candidate "$fit" --out "$d/$set-methods"
done
"$py" tools/bench_center_methods.py "$base" "$fit" --pairs 30 --methods projective-center
BLUR_BENCH_CONTRAST=80 cargo test --release -p ringgrid --test blur_center_accuracy -- --ignored --nocapture --test-threads 1 blur_center_benchmark
"$py" tools/run_coding_ablation.py --n_images 10 --jobs 4 --out_dir "$d/arms"
```
