# Configuration & Tuning

All detection behaviour is in one `DetectConfig`, built from the target.
`Detector::new(target)` uses the defaults; `Detector::with_config(config)`
takes a modified one.

## Shape

```text
DetectConfig
├── scale               ScaleMode: fixed (default) | adaptive | tiers
├── circle_refinement   none | projective_center (default) | photometric
├── min_confidence      0.03
├── self_undistort      None (default) | Some(SelfUndistortConfig)
└── advanced            per-stage tuning (ringgrid::config)
    ├── proposal, proposal_downscale, seed_proposals, edge_sample
    ├── outer_estimation, outer_fit, decode, marker_spec, inner_fit
    ├── projective_center, photometric, completion, id_correction
    ├── inner_as_outer_recovery, ransac_homography
    └── dedup_radius, max_aspect_ratio, use_global_filter, geometric_verify
```

The target and the scale are private fields: read them with `target()` and
`scale()`, change them with `with_target` / `with_scale` (builders) or
`set_scale`, because several stage parameters are derived from them. The full
field list, with every default and description, is the JSON Schema
[`schemas/detect_config.json`](https://github.com/VitalyVorobyev/ringgrid/blob/main/schemas/detect_config.json),
also shipped in the npm package.

## Scale

Most of what goes wrong in detection is a wrong idea of the marker size. Pick
the mode by what you know about it:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_config.rs:scale_modes}}
```

| Mode | When | Cost |
|---|---|---|
| `Fixed(prior)` (default 14–66 px outer diameter) | the size is known to within about 2× | one pass |
| `Adaptive { hint_diameter_px }` | the size is unknown or varies a lot across the image | several passes and a selection; a hint makes the main candidate a bracket around it |
| `Tiers { tiers }` | you know the size bands (presets `four_tier_wide` 8–220 px, `two_tier_standard` about 20–66 px) | one pass per tier, merged |

A pass reliably finds rings from about half its upper diameter bound to a
little below that bound: the default 14–66 px prior detects rings of about
30–56 px (synthetic views, blur 1–2 px: recall ≥ 0.86 from 32 to 56 px, 0 at
22 px and below and at 66 px; never a wrong ID). For a known size use
`ScaleMode::fixed_diameter_px(d)`; for anything else, `Adaptive`. The CLI
runs `Adaptive` unless `--marker-diameter` is given; `--marker-diameter d`
means `Fixed` at exactly `d` px, so pass it only when you know the size well.

Lens handling (an external mapper or self-undistort) works with `Fixed`
only; combining it with `Adaptive` or `Tiers` is a typed
`DetectError::UnsupportedMode`, never silently ignored.

In JSON the scale is tagged by `mode`:

```json
{ "scale": { "mode": "fixed", "diameter_min_px": 14.0, "diameter_max_px": 66.0 } }
{ "scale": { "mode": "adaptive", "hint_diameter_px": 32.0 } }
{ "scale": { "mode": "tiers", "tiers": [ { "prior": { "diameter_min_px": 8.0, "diameter_max_px": 24.0 } } ] } }
```

## Changing settings

Set fields before building the detector:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_config.rs:knobs}}
```

or change a built detector's config in place:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_config.rs:update_config}}
```

or merge a partial JSON document, the form the CLI's `--config` (JSON or
TOML), the WebAssembly and C APIs take:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_config.rs:overlay}}
```

Every section rejects unknown keys, so a misspelt key is an error rather than
a silently ignored setting. A key you leave out keeps the default of the
section it belongs to.

### Invalid values

`DetectConfig::validate` checks every value and names the first one detection
cannot use:

```text
`scale.diameter_min_px` (60) must not exceed `scale.diameter_max_px` (20)
```

Every detection and proposal call runs the same check and returns
`DetectError::InvalidConfig`; nothing is clamped or replaced. The rules:

- no number is NaN; fractions lie in 0–1; sizes, distances and thresholds are
  not negative; an infinite threshold switches its gate off;
- marker diameters and the adaptive hint lie in 4–4096 px, and the lower
  bound does not exceed the upper one; a tier list has 1 to 64 tiers;
- counts that drive work have generous limits, such as 4096 rays or samples
  and 100 000 RANSAC iterations.

The JSON Schema carries the same ranges.

In Python the stage sections are top-level properties and immutable; assign a
changed one:

```python
from dataclasses import replace

cfg = ringgrid.DetectConfig(target)
cfg.scale = ringgrid.AdaptiveScale(hint_diameter_px=40.0)
cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
cfg.decode = replace(cfg.decode, min_decode_contrast=0.01)
detector = ringgrid.Detector(cfg)
```

An unusable value raises `ValueError` when it is assigned, and a misspelt
setting `AttributeError`.

### Derived parameters

Some parameters follow from the target and the scale and are written only by
the detector: `proposal.r_min`, `r_max`, `min_distance`; `edge_sample.r_min`,
`r_max`; `outer_estimation.search_halfwidth_px`;
`marker_spec.r_inner_expected`; `decode.code_band_ratio`. They appear in
serialised configs (marked read-only in the schema), but a value for them in
a config document is ignored and re-derived, and in Rust they are not
writable. Every way into a detector — `with_config`, and `update_config`
after its closure — re-derives them, so a replaced section can never carry
stale values.

## Key knobs

| Setting | Default | Effect |
|---|---|---|
| `scale` | `Fixed` 14–66 px | marker size search ([above](#scale)) |
| `circle_refinement` | `projective_center` | `photometric` for glare, low contrast or a covariance per centre, at milliseconds per marker ([when it is worth it](photometric.md#when-it-is-worth-it)); `none` keeps ellipse centres |
| `min_confidence` | 0.03 | drops markers whose centre is less trustworthy ([below](#recall-against-centre-quality)) |
| `self_undistort` | `None` | estimate lens distortion from the image ([Detection Modes](detection-modes.md#self-undistort)) |
| `advanced.completion.enable` | `true` | fit missed cells at homography-predicted positions |
| `advanced.decode.min_decode_contrast` | 0.03 | lowest code-band contrast decoded (0–1 units) |
| `advanced.proposal_downscale` | `off` | `auto` (factor `clamp(⌊d_min / 14⌋, 1, 4)`) or a factor: propose on a smaller image, for large markers in large images |
| `advanced.ransac_homography` | 2000 iterations, 5 px, 6 inliers | the board homography's RANSAC |
| `advanced.geometric_verify` | `true` | the final lattice-consistency check |
| `advanced.use_global_filter` | `true` | `false` skips everything after projective centring: no labels, no homography |

### Recall against centre quality

Every marker's `confidence` predicts how far its centre can be trusted (blur,
rim coverage, inner-edge agreement, edge sharpness, image border, or the
photometric fit's predicted error). `min_confidence` drops markers below it
on the finished result: raise it (0.05–0.08) for fewer, better centres, lower
it (0–0.02) for more markers. On the test image the default reports 114
markers, `{"min_confidence": 0.05}` 108.

## Tuning by symptom

Each overlay below is a `--config` file (or `with_json_overlay` document);
each was run on `testdata/target_3_split_00.png` against
`testdata/board_ringgrid.json`. Start from the defaults and change one thing
at a time; check [diagnostics](output.md#diagnostics) to see which stage
rejects a marker.

**Blurred or defocused images.** Blur flattens the inner edge, so the inner
estimate's angular-consistency gate rejects it and the marker loses its inner
ellipse.

```json
{ "advanced": {
    "marker_spec": { "min_theta_consistency": 0.18 },
    "inner_fit": { "min_points": 12, "ransac": { "inlier_threshold": 2.0 } } } }
```

(defaults: 0.25, 20 points, 1.5 px). For the best centres under
heavy blur use `--refine photometric`. Coded targets stop decoding when the blur is
comparable to the code band; a plain target with origin dots still detects.

**Low contrast.** Decoding rejects bands below `min_decode_contrast`; more
radial rings and angular samples average out noise.

```json
{ "advanced": { "decode": { "min_decode_contrast": 0.01, "n_radial_rings": 5, "samples_per_sector": 12 } } }
```

(defaults 0.03, 3, 8). A lower contrast floor decodes more noise too; misreads
are outvoted by the lattice, but check the result.

**High noise.** Widen the ellipse RANSAC tolerances:

```json
{ "advanced": {
    "outer_fit": { "ransac": { "inlier_threshold": 2.5, "min_inliers": 5 } },
    "inner_fit": { "ransac": { "inlier_threshold": 2.5 } } } }
```

(defaults: outer 1.5 px and 6 inliers, inner 1.5 px.)

**Occlusion and markers at the image border.** Fits need edge points around
most of the rim; allow larger gaps and let completion work closer to the
border:

```json
{ "advanced": {
    "outer_fit": { "max_angular_gap_rad": 2.0 },
    "completion": { "min_arc_coverage": 0.25, "image_margin_px": 5.0 } } }
```

(defaults: π/2, 0.35, 10 px.) It does not help every image: on the
test image it reports 109 markers instead of 114. Nearer to the border than
completion normally works, it tries only complete rings of coded targets, and
keeps those that the decoded markers around them confirm.

**Markers missed in dark corners.** The proposal vote ignores gradients
below `proposal.grad_threshold` (0.05 of the image's strongest); lower it,
e.g. `{"advanced": {"proposal": {"grad_threshold": 0.03}}}`. Smooth
illumination gradients need nothing: the vote uses local gradients only.

**Markers of very different sizes in one image** (strong perspective, a
board receding in depth): use `Adaptive`, or `Tiers` with bands covering the
range.

**Lens distortion.** With a known camera model pass it as a mapper; without
one, enable self-undistort with a fixed scale:

```json
{ "scale": { "mode": "fixed", "diameter_min_px": 14.0, "diameter_max_px": 66.0 }, "self_undistort": {} }
```

See [Detection Modes](detection-modes.md).

**Too many or too few markers trusted.** `min_confidence`, above.

| Diagnostic symptom | Settings |
|---|---|
| `inner_fit_reason: estimate_not_ok` | lower `marker_spec.min_theta_consistency` |
| many `inner_fit_status: failed` | widen `inner_fit.ransac.inlier_threshold`; keep `inner_as_outer_recovery` on |
| outer radius much smaller than the neighbours' | `inner_as_outer_recovery` (on by default) re-fits it |
| missed markers in blurred regions | lower `completion.min_fit_confidence` (0.45) |
| low confidence everywhere | blur (check `outer_edge_width_px`) or rim gaps (`max_angular_gap_outer`) |

## Parallelism

With the `parallel` cargo feature, independent work runs on rayon's global
thread pool: the proposal vote, the fit and decoding of each proposal, the
centre corrections, the scale tiers and adaptive candidates, and the
photometric fits. The pool size comes from `RAYON_NUM_THREADS` (all cores
by default); there is no config setting. Results are bit-identical to the
sequential build and do not depend on the thread count.

The feature is off in the library by default (a library does not start a
thread pool unasked) and on in the `ringgrid` CLI (`--features cli`), the
Python package and the C library; the WebAssembly build is single-threaded.

```bash
cargo add ringgrid --features parallel
```

On the 720 × 540 test image (12-core machine), a single pass takes about
13 ms, adaptive detection 30 ms, and the photometric stage 0.17 s against
1.3 s on one thread. A 12-megapixel image takes about 0.13 s in a single pass
and 1.4 s in adaptive mode, which then needs about 2 GB of memory.
