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
| `detect_scenes` | whole detection calls on rendered scenes: a 4096×3000 board (proposal, single pass, adaptive) and a 720×540 board through a lens (camera mapper, self-undistort) |
| `photometric_fit` (`--features study`) | one photometric fit, seed to covariance, on 18 synthetic scenes; measures thread CPU time, so it holds under load |

```sh
cargo bench -p ringgrid --bench hotpaths proposal_ -- --warm-up-time 2 --measurement-time 5 --sample-size 30
cargo bench -p ringgrid --bench detect_fixture propose_ -- --warm-up-time 2 --measurement-time 5 --sample-size 30
cargo bench -p ringgrid --features parallel --bench detect_scenes
cargo bench -p ringgrid --features study --bench photometric_fit
```

Criterion benches build without the `parallel` feature unless it is passed
(`--features parallel`).

**`StageTimings`** (`DetectionDiagnostics::timings`, from
`detect_with_diagnostics`): `proposal_ms`, `fit_decode_ms`, `finalize_ms`,
`photometric_ms` and `total_ms`. The first three are summed over every pass,
tier and candidate; tiers and candidates run in parallel with the `parallel`
feature, so the sum can exceed `total_ms`, the wall clock of the call. In a
single pass the stages run one after another and sum to about `total_ms`.
`photometric_ms` is the one final stage.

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

Release build with the `parallel` feature (as `ringgrid-dev` and the published
CLI build it), radsym 0.9, 12-core Apple M4 Pro at load 5–9. Wall time per call.

`testdata/target_3_split_00.png` (720×540, 104 to 113 markers), `ringgrid-dev
bench`, median of 3 interleaved rounds:

| path | 12 threads | one thread | where the time goes (12 threads) |
|---|---:|---:|---|
| `detect` (single pass) | 12.8 ms | 32.8 ms | proposal 2.0 ms, fit/decode 1.9 ms, finalize 8.8 ms |
| `detect`, photometric | 181 ms | 1.34 s | the photometric fits (168 ms; median 15 full model passes each) |
| adaptive | 30 ms | 156 ms | 12 candidates = 15 scale tiers + the probe pass; summed: proposal 17 ms, fit/decode 39 ms, finalize 43 ms |
| adaptive, hint 32 px | 31 ms | | as above, the probe candidate from the hint |
| adaptive, photometric | 208 ms | 1.56 s | photometric ~85 % |

Rendered scenes, criterion `detect_scenes`:

| path | image | time |
|---|---|---:|
| proposal | 4096×3000, 730 rings | 62 ms |
| `detect` | the same | 129 ms |
| adaptive | the same | 1.36 s |
| `detect` with a camera model | 720×540, 174 rings | 32 ms |
| `detect` with self-undistort | the same | 30 ms |

An adaptive call on the 12-megapixel image peaks at about 2.0 GB of memory (see
the response budget [below](#bottlenecks-and-levers)). The full rtv3d eval (102
tiles, per CLI process incl. start-up and I/O) is in
[real data](studies/real-data.md#results-102-tiles).

Proposal stage, criterion median:

| bench | image | sequential | `--features parallel` |
|---|---|---:|---:|
| `proposal_1280x1024` | synthetic, 15 radii | 8.8 ms | 2.3 ms |
| `proposal_1920x1080` | synthetic, 15 radii, larger rings | 13.5 ms | 3.1 ms |
| `propose_target_3_split_00` | fixture, 720×540, 39 radii | 9.5 ms | 2.1 ms |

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

**Where the time is.** Proposal and fit/decode run on every core, so finalize is
two thirds of a single pass on the fixture; it runs mostly on one thread. By
sampling one-thread runs, completion is 79 % of finalize on the fixture (the
anchor 6 %) and 67 % on the 4096×3000 scene (the anchor 8 %), where finalize is
8 % of the pass.

Adaptive detection's 15 tiers and the probe pass want 1052 radius votes whose
union is 141: one shared call (`rsd_response_fused_bands`) votes each of the 141
once, then every pass runs its own peak extraction, in parallel; the probe
candidate's tiers, known only after the probe, are a second call. All passes
over one image share its gradient; no two tiers request the same proposal
configuration, so whole passes are not shared. On a large image the shared vote
dominates. With photometric refinement the fits dominate.

**Memory against speed.** The shared vote keeps one response map per pass.
`RESPONSE_BUDGET_BYTES` (`proposal/mod.rs`) bounds the maps alive at once;
passes beyond it wait for the next group, which votes shared radii again.
Adaptive detection of the 4096×3000 scene:

| budget | time | peak memory |
|---|---:|---:|
| 256 MB | 1.49 s | 1.80 GB |
| **512 MB** | 1.36 s | 1.97 GB |
| 1 GiB | 1.20 s | 2.22 GB |

**The proposal stage** is a thin adapter over radsym
(`proposal/mod.rs::ImageGradient`): `scharr_gradient` (directly from
the `u8` buffer, no float copy) → relative-to-absolute gradient threshold →
`rsd_response_fused` (one pass over pixels above the threshold, each voting at
every radius in both gradient directions into one accumulator, then one
Gaussian blur with σ = `smoothing_factor` × median radius; the source pixels
are visited in 32×128 tiles so that the votes of neighbouring pixels stay in
cache, and with radsym's `rayon` feature, on under `parallel`, the tiles vote in
parallel in a fixed partition, so the map does not depend on the thread count)
— or, for passes known together at one downscale factor and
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
| pruning adaptive candidates | −3.5 % IDs |
| caching whole proposal passes | no two of 1573 tier passes are identical |
| voting the probe candidate's tiers one pass at a time | `detect_adaptive` with a 32 px hint 66 ms instead of 55 ms: the per-pass votes contend with the running candidates; one shared vote does less work |
| other tile shapes for the vote | no measurable gain |
| value-first LM trials | a value-only pass costs 0.42–0.67 of a full pass, more than the ~0.3 share of rejected trials |
| a pixel-level flat pre-cull in the fit | only 1–5 % of patch pixels are flat |
| other rank-1 update variants | 3–7 % gain |
| interleaved covariance sums | change the covariance by rounding |
| photometric refinement on by default | its cost (seconds per image sequentially) |

**Open levers** (backlog):

- **Finalize on more threads** (PERF-011): two thirds of a single pass.
- **Memory of adaptive detection on large images** (PERF-010).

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
