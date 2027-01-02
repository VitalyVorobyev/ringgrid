# Joint fit of both rims

Does fitting one physical centre to both ring edges remove the perspective bias of the conic centre?

## Answer

Yes. This is the last step of the default `ProjectiveCenter` mode (`pipeline/joint_center.rs`,
`ring/joint.rs`). On a distorted camera with 32 px markers and blur σ 1–3, against the balanced conic
seed on the same rings:

- RMS falls from 0.1323 to 0.0277 px with the camera supplied and from 0.1379 to 0.0273 px without a
  lens model. IDs and counts are identical.
- The mean signed error at 45° falls from −0.180 to +0.001 px.
- On a frame with 102 markers and one worker the median wall time goes from 39.49 to 39.97 ms.

| Lens | Camera | Seed → joint RMS (px) | 95 % interval of Δ | Joint p95 | Correct IDs |
|---|---|---:|---:|---:|---:|
| Distorted | raw | .1379 → .0273 | [−.1318, −.0903] | .0456 | 4551 |
| Distorted | supplied | .1323 → .0277 | [−.1255, −.0845] | .0438 | 4492 |
| Distorted | self-undistort | .1314 → .0278 | [−.1247, −.0834] | .0467 | 4497 |
| Pinhole | raw | .1333 → .0283 | [−.1247, −.0862] | .0479 | 4763 |

By blur on the distorted set without a lens model, σ 1 / 2 / 3: .0108 / .0218 / .0405 px. The set has
12 poses per tilt (0°, 15°, 30°, 45°), each at three blur levels, with 5 × 5 rays integrated per pixel;
intervals resample whole poses. No wrong ID in any mode.

## Why the seed is biased

Exact conics give the exact centre; measured ones do not fit a pair of concentric circles. The seed
therefore blends the conic centre toward the midpoint of the two ellipse centres, and under perspective
both ellipse centres shift the same way, so the midpoint brings the bias back.

Dropping the blend is not the fix. It removes the bias at 45° (signed mean −.1739 → +.0023 px) but
raises the RMS at 0° from .0250 to .0552 px, and it loses labels when applied before labelling (1,105 →
1,061 correct IDs). The joint fit has .0184 px at 0° and .0214 px at 45°, and runs after labels and the
output filter, so it cannot change them.

The board homography supplies only the perspective offset of each rim from the physical centre, never a
position: a marker's projected grid position is not used as an observation. A failed fit keeps the
seed.

## Against the photometric fit

Same images, on rings that both methods return with the correct ID:

| Lens | Camera | Joint RMS | Photometric RMS | 95 % interval of Δ | Median joint / photometric |
|---|---|---:|---:|---:|---:|
| Distorted | raw | .0273 | .0665 | [+.0277, +.0540] | .0125 / .0484 |
| Distorted | supplied | .0277 | .0223 | [−.0125, +.0033] | .0124 / .0073 |
| Distorted | self-undistort | .0274 | .0362 | [−.0098, +.0312] | .0126 / .0075 |
| Pinhole | raw | .0283 | .0283 | [−.0123, +.0132] | .0128 / .0074 |

- **Rejected photometric fits dominate its RMS.** With the camera supplied, 15 of 4,492 rings keep the
  seed, at .210 px against .115 px for the joint fit on the same rings. Accepted fits alone score .0148
  against .0263. With self-undistort three rings of one view (σ 3, 45°) are .67–.96 px off; accepted
  fits alone score .0196 against .0266. The `Photometric` mode does not run the joint fit (backlog ALGO-045).
- **Without a lens model, distortion biases the photometric fit**: .056 px already at σ 1, where the
  joint fit has .011.
- **With saturated glare photometric is 2.4–4.2 times more accurate.** These scenes have none.

## Real captures

On 12 private rtv3d tiles, an added blur of 1 px moves the centres by .124 px RMS (median .042) with
the joint fit and .665 px (median .194) with the seed, over 417 markers. This is repeatability; the
truth is unknown. The number of decoded IDs on all 102 tiles does not change.

## Limits

- At σ 3 only 32–33 % of the visible markers on the distorted board get an ID. Accuracy covers labelled
  rings only.
- With a supplied camera 23 rings exceed .1 px, and the worst is off by .207 px.
- A single illumination gradient cannot describe saturated glare: on the glare benchmark the RMS is
  still .101 px at σ 2.5 and .165 px at σ 3. The gradient term is needed all the same: when it was added,
  the RMS fell from .118 / .219 / .266 / .235 to .020 / .037 / .099 / .168 at σ .8 / 1.5 / 2.5 / 3.
- The correction for the residual lens warp assumes a smooth local distortion on a flat board, and one
  lens profile was tested.

## Reproduce

The seed control is a copy of the tree without the joint call. For the zero-blend control also set `let
blend = 0.0;` in the copy's `ring/rim_balance.rs`, and generate the images without `--seed`,
`--samples` and `--repeats`.

```sh
set -eu
d="$PWD/tools/out/rim-check"
mkdir -p "$d/seed"
git ls-files -z --cached --others --exclude-standard | tar -cf - --null -T - | (cd "$d/seed" && tar -xf -)
sed -i.bak '/super::joint_center::refine(gray, config, mapper, &mut result);/d' \
    "$d/seed/crates/ringgrid/src/pipeline/photometric.rs"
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
BLUR_BENCH_CONTRAST=80 cargo test --release -p ringgrid --test blur_center_accuracy \
    -- --ignored --nocapture --test-threads 1 blur_center_benchmark
```
