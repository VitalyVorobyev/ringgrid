# Detection Modes

Scale modes (fixed, adaptive, tiers) are covered in
[Configuration](configuration.md#scale). This page covers lens distortion —
a known camera model, a custom mapper, or a distortion estimated from the
image — and the proposal stage on its own.

## Lens distortion

Ring edges are sampled and fitted in a *working frame*. Without a mapper the
working frame is the image. With a `PixelMapper`, detection runs twice: a
first pass in the image finds the markers, and a second pass, seeded with
their centres, samples edges and fits ellipses in the undistorted working
frame, where rings are true ellipses and the board is a homography.

- `DetectedMarker::center` is always in image pixels.
- `DetectedMarker::center_mapped` is the centre in the working frame.
- `homography` maps the board to the working frame; `homography_frame` says
  `"working"`.

Lens handling needs the `Fixed` scale mode; with `Adaptive` or `Tiers`, and
with a mapper and self-undistort together, `detect*` returns
`DetectError::UnsupportedMode` / `ConflictingLensModels`.

### Known camera model

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:camera}}
```

`CameraModel` is the pinhole intrinsics plus Brown–Conrady radial-tangential
distortion (`k1`, `k2`, `k3`, `p1`, `p2`). Python takes
`detector.detect_with_mapper(image, ringgrid.CameraModel(...))`. The C and
WebAssembly APIs take the lens model as JSON, which Rust reads into a
`LensModel`:

```json
{ "kind": "camera",
  "intrinsics": { "fx": 900.0, "fy": 900.0, "cx": 640.0, "cy": 480.0 },
  "distortion": { "k1": -0.15, "k2": 0.05 } }
{ "kind": "division", "lambda": -2.9e-7, "cx": 360.0, "cy": 270.0 }
```

Omitted distortion coefficients are zero; an unknown one (`k4`) is an error.
The CLI takes no lens model.

### Custom mapper

Any type implementing `PixelMapper` (which must be `Send + Sync`) can define
the working frame — a fisheye model, a lookup table, a model from another
calibration tool:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:custom_mapper}}
```

Return `None` for points the model cannot map. The two methods must be
inverses of each other: the second pass samples in the working frame and maps
the results back.

The built-in models do the same. A strong barrel polynomial has a largest
image radius beyond which no undistorted point exists, and a division model
covers `|λ|·r² < 1`; outside, `CameraModel` and `DivisionModel` return `None`,
and rings there are not detected in the second pass.

### Self-undistort

Without a camera model, the detector can estimate a one-parameter division
model from the image itself:

```text
x_u = c + (x_d − c) / (1 + λ r²),    r = |x_d − c|,  c = image centre
```

(`λ < 0` for barrel distortion, `λ > 0` for pincushion.)

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:self_undistort}}
```

1. A first pass detects markers in the image.
2. λ is found by golden-section search over the part of `lambda_range`
   (default ±8 × 10⁻⁷) whose models map every ring point found in the first
   pass. The objective is the homography's reprojection error when at
   least `validation_min_markers` (24) markers fit a board homography, and
   otherwise how well each marker's undistorted inner and outer edge points
   fit ellipses.
3. λ is accepted only if it improves the objective by at least
   `improvement_threshold` (1 %) and `min_abs_improvement`, is not negligible
   (`min_lambda_abs`) and not at the edge of the search range, and passes the
   homography validation when there are enough markers.
4. If accepted, detection re-runs with the division model as the mapper.

`result.self_undistort` reports the model, both objective values, the marker
count and `applied`. On the test image (`book_modes` example):

```console
$ cargo run --release --example book_modes -- testdata/board_ringgrid.json testdata/target_3_split_00.png
...
lambda -3.031e-7, applied true, objective 1.8217 -> 0.6046
...
```

From the CLI or a config file: `{"scale": {"mode": "fixed", ...},
"self_undistort": {}}` ([Configuration](configuration.md#tuning-by-symptom)).
A known camera model is more accurate when you have one: it covers tangential
and higher-order terms.

## Proposals on their own

The proposal stage can be run without the rest of the pipeline, to see where
the detector looks:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:proposals}}
```

- `Detector::propose` / `propose_with_heatmap` use the detector's own scale
  and return scored centres (and the vote heatmap, an `f32` image of the
  input's size). They run one pass, so the scale mode must be `Fixed`; with
  another they return `DetectError::UnsupportedMode`.
- `ringgrid::proposal::find_ellipse_centers` and
  `find_ellipse_centers_with_heatmap` take a `ProposalConfig::new(r_min,
  r_max, min_distance)` and work on any image; `propose_with_marker_scale`
  derives the radii from a `MarkerScalePrior`.

In Python, `detector.propose_with_heatmap(image).plot(image=image)` draws the heatmap
with the proposals (`pip install ringgrid[viz]`).

If markers are missing from the result, check the proposals first: a marker
with no proposal never reaches the fit. Too few proposals usually mean a
wrong scale or a too-high `proposal.grad_threshold`.
