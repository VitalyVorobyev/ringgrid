# Performance and evaluation

How to measure ringgrid's speed and accuracy, what each detection path costs
today, where the time goes, and which levers are tried, rejected or open. The
[live performance dashboard](https://vitalyvorobyev.github.io/ringgrid/performance/)
(built by `tools/gen_pages_perf.py` from `ringgrid-dev bench` reports) covers a
real capture, a sparse and a dense coded hex board and a plain rect target,
with detection overlays.

## How to measure

**Criterion benches** (`crates/ringgrid/benches/`):

| bench | what it times |
|---|---|
| `hotpaths` | proposal on synthetic 1280×1024 / 1920×1080 frames (`proposal_*`), radial profile, outer / inner estimate with and without a mapper, inner fit, ellipse fit |
| `detect_fixture` | `propose_target_3_split_00`, `detect_target_3_split_00`, the photometric single pass and `detect_adaptive` (projective, photometric) on `testdata/target_3_split_00.png` |
| `photometric_fit` (`--features study`) | one photometric fit, seed to covariance, on 18 synthetic scenes; measures thread CPU time, so it holds under load |

```sh
cargo bench -p ringgrid --bench hotpaths proposal_ -- --warm-up-time 2 --measurement-time 5 --sample-size 30
cargo bench -p ringgrid --bench detect_fixture propose_ -- --warm-up-time 2 --measurement-time 5 --sample-size 30
cargo bench -p ringgrid --features study --bench photometric_fit
```

Criterion benches build without the `parallel` feature unless it is passed
(`--features parallel`).

**`StageTimings`** (`DetectionDiagnostics::timings`, from
`detect_with_diagnostics`): `proposal_ms`, `fit_decode_ms`, `finalize_ms`,
`photometric_ms` and `total_ms`. In a single pass the stages run one after
another and sum to about `total_ms`. In multi-scale and adaptive runs the
first three are work summed over every tier and candidate, which run in
parallel with the `parallel` feature, so they can exceed `total_ms` (wall
clock); `photometric_ms` is the one final stage.

**`ringgrid-dev bench`** runs warm-up plus timed repeats and writes a JSON
report (median per stage):

```sh
cargo build --release -p ringgrid-cli --bin ringgrid-dev
target/release/ringgrid-dev bench --image testdata/target_3_split_00.png --out /tmp/bench.json \
  [--adaptive] [--refine none|projective-center|photometric] \
  [--repeats 9] [--warmup 2] [--marker-diameter D] [--target T.json]
RAYON_NUM_THREADS=1 target/release/ringgrid-dev bench ...   # one thread
```

`--image` repeats for several images. The report carries `entry_point`
(`detect` or `detect_adaptive`), `threads_available` and a `stage_timing` note
on how to read the stage fields. Measure on a quiet machine: at load average
~30 on 12 cores the single pass read 142 ms instead of 44 ms (radsym 0.4). Interleave the
arms being compared and report the median of per-round ratios.

## Current costs

`testdata/target_3_split_00.png` (720×540, 110 markers), release build with the
`parallel` feature (as `ringgrid-dev` and the published CLI build it), radsym
0.5, 12-core Apple M4 Pro, `ringgrid-dev bench` median of 9 repeats over 5
interleaved rounds at load 5–8 (one thread: 3 rounds at load 6–17); CPU is
process CPU time per call:

| path | wall time | CPU | one thread | where the time goes |
|---|---:|---:|---:|---|
| `detect` (single pass) | 30.0 ms | 47 ms | 39.3 ms | proposal 7 ms (16 ms on one thread; the vote runs on every core), fit/decode ~14 ms and finalize ~10 ms sequential |
| `detect`, photometric | ≈ 0.3–0.45 s stage | | 1.28–1.33 s stage | the photometric fits (median 15 full model passes each) |
| `detect_adaptive` | 46–61 ms (median 60) | 277 ms | 228 ms | 12 candidates = 15 scale tiers + the probe pass; one thread: proposal 132 ms (two shared votes + 16 peak extractions), fit/decode 59 ms, finalize 42 ms |
| `detect_adaptive`, hint 32 px | 57 ms | 296 ms | | as above, the probe candidate from the hint |
| `detect_adaptive`, photometric | 229 ms | 1970 ms | 1447 ms | photometric ~75 % |

Six rtv3d tiles (sum of per-tile medians, median of 3 rounds): adaptive
0.34 s, adaptive + photometric 1.35 s. The full rtv3d eval (102 tiles, per CLI process
incl. start-up and I/O) is in [real data](studies/real-data.md#results-102-tiles).

Proposal stage, criterion (radsym 0.5 with `unsafe-opt`, Apple M4 Pro at load
5–10, median [95 % CI]):

| bench | image | sequential | `--features parallel` |
|---|---|---:|---:|
| `proposal_1280x1024` | synthetic, 15 radii | 22.987 ms [22.946, 23.028] | 21.840 ms [21.654, 22.019] |
| `proposal_1920x1080` | synthetic, 15 radii, larger rings | 35.675 ms [35.581, 35.767] | 35.229 ms [34.608, 35.843] |
| `propose_target_3_split_00` | fixture, 720×540, 39 radii | 15.225 ms [15.202, 15.248] | 7.052 ms [7.026, 7.076] |

Area grows 1.58× from the first to the second synthetic frame and the
sequential time 1.55×: per-pixel work dominates. The parallel vote halves the
fixture's proposal stage but barely moves the synthetic frames; where their
time goes has not been profiled.

### Photometric stage

One fit is a Levenberg–Marquardt solve over the marker's patch: each full model
pass evaluates the pattern and its Jacobian at every patch pixel and adds the
pixel's rank-1 term to the normal equations. Per fit (criterion
`photometric_fit`, criterion minima on an Apple M4 Pro at load 20–35; thread
CPU time; the regression test
`regression::fit_outputs_match_the_recorded_reference` pins the outputs of the
same scenes):

| outer radius | blur 1 px | blur 3 px | cubic paper level |
|---|---|---|---|
| 20 px, coded | 3.7–4.4 ms | 5.4–5.9 ms | 4.4 ms |
| 20 px, plain | 2.4–2.6 ms | 3.2–3.4 ms | — |
| 45 px, coded | 14.8–15.1 ms | 15.6–25.6 ms | 21.4 ms |
| 45 px, plain | 10.2–10.4 ms | 14.8–16.1 ms | — |

A fit splits (the ignored `fit_stage_split` probe) into the initial blur search
(12–27 %), the LM solve (52–70 %) and the uncertainty (12–26 %, of which the
noise lag statistics are ~10 % of the fit). On the fixture the stage runs a
median of 15 full passes per fit (mean 16.4) after four value-only passes of
the blur search; the fits run in parallel with the `parallel` feature (the
stage is 5–8× faster than on one thread). Free-radii fits cost 4–9 % more per
marker.

## Bottlenecks and levers

**Where the time is.** A single pass is balanced between proposal and
fit/decode; its proposal vote runs on every core with `parallel`, its
fit/decode and finalize sequentially. Adaptive detection's 15 tiers and the
probe pass want 1052 radius votes whose union is 141: one shared call
(`rsd_response_fused_bands`) votes each of the 141 once, then every pass runs
its own peak extraction (NMS ≈ 3.5 ms per pass, in parallel); the probe
candidate's tiers, known only after the probe, are a second call. All passes
over one image share its gradient (0.34 ms); no two tiers request the same
proposal configuration, so whole passes are not shared. With photometric
refinement the fits dominate.

**The proposal stage** is a thin adapter over radsym
(`proposal/mod.rs::ImageGradient`): `scharr_gradient` (directly from
the `u8` buffer, no float copy) → relative-to-absolute gradient threshold →
`rsd_response_fused` (one pass over pixels above the threshold, each voting at
every radius in both gradient directions into one accumulator, then one
Gaussian blur with σ = `smoothing_factor` × median radius; with radsym's
`rayon` feature, on under `parallel`, fixed source-row partitions vote in
parallel and are summed in a fixed order, so the map does not depend on the
thread count) — or, for passes known together at one downscale factor and
gradient threshold, `rsd_response_fused_bands` (each distinct radius voted
once into per-segment planes, each pass's map the sum of its segments plus
its own blur; equal to the pass's own fused map up to `f32` summation order,
≤ 2e-6 of the peak) →
`extract_proposals` (local-peak NMS, radius ≤ min(`min_distance`, 10)) →
`suppress_proposals_by_distance` (greedy to the full `min_distance` and the
`max_candidates` budget). Its dominant term is
`O(strong_gradient_pixels × radii_count)`. It needs no template or trained
model, is polarity-robust, board-agnostic, deterministic and usable before
any decode; its weaknesses are cost growing with the radius span, a dense
accumulator with poor locality, a global max-gradient threshold that a few
very strong edges can dominate, and a raw score that ranks but is not
calibrated.

**Tried and rejected:**

| lever | result |
|---|---|
| radsym `thin_gradient` edge thinning | net ~14 % proposal regression on the fused path: the single shared blur already removed the pixel-count bottleneck thinning targeted |
| `ProposalConfig::radius_step = 2` as default | −29 % proposal time, −2.9 % rtv3d recall; stays opt-in |
| per-proposal scale hints | blocked upstream: the fused accumulator keeps no per-cell argmax radius; adding one doubles memory and write bandwidth and cannot be blurred |
| a coarse-to-fine pyramid | not justified: `ScaleTiers` already split wide spans into narrow passes and `ProposalDownscale` (factor 1–4, `Auto` from the scale prior) gives a coarse proposal / fine fit split |
| FRST (`frst_response_fused`) | an accuracy option, not a speed lever: ~13× slower than the pre-fusion baseline |
| pruning adaptive candidates | −3.5 % IDs |
| caching whole proposal passes | no two of 1573 tier passes are identical |
| voting the probe candidate's tiers one pass at a time | `detect_adaptive` with a 32 px hint 66 ms instead of 55 ms: the per-pass votes contend with the running candidates; one shared vote does less work |
| value-first LM trials | a value-only pass costs 0.42–0.67 of a full pass, more than the ~0.3 share of rejected trials |
| a pixel-level flat pre-cull in the fit | only 1–5 % of patch pixels are flat |
| other rank-1 update variants | 3–7 % gain |
| interleaved covariance sums | change the covariance by rounding |
| photometric refinement on by default | its cost (seconds per image sequentially) |

**Open levers** (backlog):

- **Parallel single-pass fit/decode** (PERF-007): ~45 % of a single pass runs
  sequentially over independent proposals; profile first, then fan out with
  the order-preserving map the adaptive path uses. Needs `PixelMapper: Sync`.
- **Finalize has never been profiled** (PERF-009): ~30 % of a single pass.

## Accuracy evaluation

`tools/score_detect.py` reports three geometric metrics:

- `center_error`: true-positive error between `marker.center` and the
  ground-truth centre in the selected frame;
- `homography_self_error`: between `project(H_est, board_xy_mm)` and the
  predicted marker centre (self-consistency; can be lower than `center_error`);
- `homography_error_vs_gt`: between the estimated homography and the
  ground-truth projection.

Lower is better for all three. Score every variant in distorted image space
(`--center-gt-key image --homography-gt-key image`) and let the scorer read the
detector's frame metadata (`--pred-center-frame auto --pred-homography-frame
auto`).

Distortion-correction modes: none (single pass in image coordinates), an
external camera (`CameraModel` as `PixelMapper`, two passes) and
self-undistort (a one-parameter division model estimated from the detected
markers); camera model and self-undistort are mutually exclusive.

```sh
# External camera
.venv/bin/python tools/run_synth_eval.py --n 3 --blur_px 0.8 \
  --out_dir tools/out/distortion_eval --marker_diameter 32.0 \
  --cam-fx 900 --cam-fy 900 --cam-cx 640 --cam-cy 480 \
  --cam-k1 -0.15 --cam-k2 0.05 --cam-p1 0.001 --cam-p2 -0.001 --cam-k3 0.0 \
  --pass_camera_to_detector
# Self-undistort: the same with --self_undistort instead of --pass_camera_to_detector
# Three corrections side by side
.venv/bin/python tools/run_reference_benchmark.py --out_dir tools/out/distortion_benchmark \
  --n_images 3 --blur_px 0.8 --noise_sigma 0.0 --marker_diameter 32.0 \
  --cam-fx 900 --cam-fy 900 --cam-cx 640 --cam-cy 480 \
  --cam-k1 -0.15 --cam-k2 0.05 --cam-p1 0.001 --cam-p2 -0.001 --cam-k3 0.0 \
  --corrections none external self_undistort --modes projective_center
```

`run_reference_benchmark.py` builds with `cargo run` by default
(`--use-prebuilt-binary` to time an existing binary). The current accuracy
floors of the regression suite (reference, distortion, blur 2, target matrix,
rtv3d) are in `tools/ci/regression_baseline.json`; centre precision is in
[centre precision](studies/center-precision.md).

## Limits

- One fixture image and one machine for the per-path table; wall times move
  with load and core count.
- The photometric per-fit table was measured under load (thread CPU time, so
  comparable, but minima).
