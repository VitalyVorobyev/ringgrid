# DetectedMarker

`DetectedMarker` represents a single detected ring marker in the image. It is
the slim, stable primary output: decoded ID (when available), pixel-space
center, board coordinates, and the fitted ellipse parameters.

Algorithm internals — fit metrics, decode metrics, raw edge points, and the
producing pipeline stage — are **not** fields of `DetectedMarker`. They live in
the opt-in [`MarkerDiagnostics`](fit-metrics.md#markerdiagnostics) channel,
obtained via `Detector::detect_with_diagnostics`. Each `MarkerDiagnostics` is
positionally aligned 1:1 with the corresponding `DetectedMarker`.

`DetectedMarker` is `#[non_exhaustive]`: construct it via `Default` and mutate
fields, rather than with a struct literal.

**Source:** `crates/ringgrid/src/pipeline/result.rs`

## Fields

| Field | Type | Description |
|-------|------|-------------|
| `id` | `Option<usize>` | Codebook index in the active profile. `None` if decoding was rejected due to insufficient confidence or Hamming distance, or (always) for plain (uncoded) targets. |
| `grid_coord` | `Option<[i32; 2]>` | Lattice cell coordinate `[u, v]` assigned to this marker, when grid assignment succeeded. **Both lattices are centered on cell `(0, 0)`** — hex uses axial coordinates, and rect runs `-(n-1)/2 ..= n-1-(n-1)/2` per axis (a 24-wide board is `-11..=12`). Coded targets: the board-frame cell of the decoded `id`. Plain targets: the frame is given by [`DetectionResult::board_frame`](detection-result.md) -- board-frame cell when `Absolute`, canonical relative-frame coordinate when `RelativeCanonical`. See [Origin Fiducials](../targets/origin-fiducials.md). |
| `confidence` | `f32` | How far the centre can be trusted, in `[0, 1]`: decode score (`1 − dist/6`, or arc coverage × RANSAC inlier ratio when undecoded) × outer RANSAC inlier ratio × `1/(1 + rms/2)` × centre support × border `min(1, d/2)` (`d` = distance to the image border in outer radii). For an edge-fitted centre (`center_source` outer ellipse or projective centre) the centre support is rim coverage `exp(−gap/(π/4))` × inner-edge ray agreement × sharpness `1/(1 + (w/3 px)²)` (`w` = outer edge width, `FitMetrics::outer_edge_width_px`); for an accepted photometric centre it is its precision `1/(1 + σ/0.03 px)` from its total centre error `σ = √(tr center_error_cov() / 2)` (the covariance plus the blur-gradient systematic `center_systematic_px`). Same formula for every `source`. `DetectConfig::min_confidence` (default 0.03) drops markers below it. |
| `center` | `[f64; 2]` | Marker center in raw image pixel coordinates `[x, y]`. |
| `center_mapped` | `Option<[f64; 2]>` | Marker center in working-frame coordinates. Present only when a `PixelMapper` is active. |
| `board_xy_mm` | `Option<[f64; 2]>` | Board-space marker location in millimeters. Coded targets: present when `id` decodes to a valid `TargetLayout` cell. Plain targets: present only when [`DetectionResult::board_frame`](detection-result.md) is `Absolute` (origin resolved via fiducials); absent when `RelativeCanonical`. See [Origin Fiducials](../targets/origin-fiducials.md). |
| `ellipse_outer` | `Option<Ellipse>` | Fitted outer ring ellipse parameters. |
| `ellipse_inner` | `Option<Ellipse>` | Fitted inner ring ellipse parameters. Present when inner fitting succeeded. |
| `center_source` | `CenterSource` | Estimator that produced `center`: `outer_ellipse` (no correction applied or every correction rejected), `projective_center`, or `photometric`. |
| `center_cov` | `Option<[[f64; 2]; 2]>` | Covariance of `center` in image px² (row-major), when the estimator provides one — currently photometric centers. It accounts for spatially correlated residuals (correlated sensor noise, model misfit), plus a floor of `center_floor_rel` × the outer radius (default 0.0015) in quadrature for what a sharp marker's fit cannot see; not the blur-gradient bias, which is `center_systematic_px`; see [Photometric Center Refinement](../detection-pipeline/photometric-center.md#covariance). |
| `center_systematic_px` | `Option<[f64; 2]>` | The systematic part of the photometric centre's error (image px): the bias a blur gradient across the marker causes, `κ · σ_blur · ∇σ_blur`, pointing to the sharper side (`σ_blur` the fitted blur, `∇σ_blur` the gradient of a plane through the blur of the marker and its 8 nearest accepted neighbours, `κ` from −3 at σ_blur = 0.025 R to −1.4 at 0.19 R, a bound over Gaussian and disc PSFs). An uncertainty to add, not a correction: the total is `center_cov + b bᵀ`, `DetectedMarker::center_error_cov()`; weight by it. `None` without a photometric centre or without 4 neighbouring fits. See [Photometric Center Refinement](../detection-pipeline/photometric-center.md#error-model). |
| `blur` | `Option<BlurEstimate>` | The blur the photometric fit measured: `sigma_px`, the Gaussian edge width including pixel integration (≈ `√(σ_psf² + 1/12)` for a Gaussian PSF); `anisotropy` `[a, b]` (PSF covariance `σ² [[1 + a, b], [b, 1 − a]]`); `cov`, the 3×3 covariance of `(σ, a, b)`, honest for differences between markers of one image — with print radii estimated per image (the default) all markers of an image share one further σ offset (≈ 0.001 px coded, 0.008–0.05 px plain) that `cov` does not contain. Absolute scale within ±0.5 % for a Gaussian-like PSF, outer radius ≥ 17 px, σ 0.7–3 px and correct print radii; a few percent otherwise. `None` unless the photometric fit produced `center`; a fit with σ > 0.25 × the outer radius in pixels is rejected and the marker keeps its previous centre. See [Photometric Center Refinement](../detection-pipeline/photometric-center.md#blur). |

## Relocated diagnostics fields

The following fields were on `DetectedMarker` before v0.6 and now live on the
paired [`MarkerDiagnostics`](fit-metrics.md#markerdiagnostics) entry:

- `fit` — fit quality metrics. See [FitMetrics](fit-metrics.md).
- `decode` — decode quality metrics. See [DecodeMetrics](fit-metrics.md#decodemetrics).
- `source` — pipeline path that produced the marker.
- `edge_points_outer`, `edge_points_inner` — raw sub-pixel edge inlier points.

Access them by zipping `result.detected_markers` with `diagnostics.markers`:

```rust
let (result, diagnostics) = detector.detect_with_diagnostics(&image);
for (m, d) in result.detected_markers.iter().zip(&diagnostics.markers) {
    println!("{:?} source={:?} pts={}", m.id, d.source, d.fit.n_points_outer);
}
```

## DetectionSource

`MarkerDiagnostics.source` tells you how the marker entered the final result:

- `fit_decoded` -- the normal proposal -> fit -> decode path
- `completion` -- the homography-guided completion stage filled a missing board marker
- `seeded_pass` -- the marker was re-fitted during mapper-based pass-2 detection

## Center coordinate frames

The `center` field is **always** in raw image pixel coordinates, regardless of whether a `PixelMapper` is active. This ensures that downstream consumers can always overlay detections on the original image without coordinate conversion.

When a mapper is active (e.g., radial distortion correction), `center_mapped` provides the corresponding position in the working frame (undistorted pixel space). The working-frame center is used internally for homography fitting and completion, but the image-space center remains the canonical output.

## Ellipse coordinate frame

The `ellipse_outer` and `ellipse_inner` fields use the `Ellipse` type with five parameters:

| Parameter | Description |
|-----------|-------------|
| `cx`, `cy` | Ellipse center |
| `a` | Semi-major axis length |
| `b` | Semi-minor axis length |
| `angle` | Rotation angle in radians |

When no mapper is active, the ellipse coordinates are in image space. When a mapper is active, ellipses are in the **working frame** (undistorted pixel space), because edge sampling and fitting operate in that frame. This means that `ellipse_outer.cx` may differ from `center[0]` when a mapper is active.

## Markers without decoded IDs

Markers with `id: None` were detected (ellipse fitted successfully) but failed the codebook matching or structural verification stage. Possible reasons include:

- Hamming distance to the nearest codeword exceeded the threshold.
- Decode confidence fell below the minimum.
- ID contradicted board-local structural consistency in `id_correction`.
- Insufficient contrast in the code band.

These markers still have valid `center` and `ellipse_outer` fields, and their
paired `MarkerDiagnostics` entry keeps the `fit` metrics. They can be useful for
distortion estimation or as candidate positions, but they do not contribute to
the homography fit.

## ID / grid / board consistency contract

Final emitted markers enforce strict identity/coordinate consistency, but the
rule differs by target coding (see
[the compositional target model](../targets/target-model.md)):

**Coded targets** -- `id`-anchored, decoded IDs map directly to a physical
board cell:

- if `id` is `Some(i)`, then `grid_coord` and `board_xy_mm` are both present
  and equal the active `TargetLayout`'s cell coordinate and millimeter
  position for `i`
- if `id` is `None`, then `grid_coord` and `board_xy_mm` are both omitted
- if a decoded ID is not found in the active target layout, it is cleared
  before output (`id = None`, `grid_coord = None`, `board_xy_mm = None`)

**Plain targets** -- markers carry no identity, so `id` is always `None`;
`grid_coord` is the only per-marker key:

- `grid_coord` is present whenever grid assignment succeeded
- `board_xy_mm` presence tracks [`DetectionResult::board_frame`](detection-result.md):
  present (absolute board millimeters) when the origin resolved
  (`board_frame == Absolute`); **absent** when it did not
  (`board_frame == RelativeCanonical`) -- a wrong millimeter position is worse
  than none

See [Origin Fiducials](../targets/origin-fiducials.md) for the full origin
resolution algorithm and the `board_frame` truth table.

## Serialization

`DetectedMarker` derives `serde::Serialize` and `serde::Deserialize`. All `Option` fields use `#[serde(skip_serializing_if = "Option::is_none")]`, so absent fields are omitted from JSON output. The relocated fit/decode/source/edge-point fields serialize on the paired [`MarkerDiagnostics`](fit-metrics.md#markerdiagnostics) value instead.

## Example JSON

A fully decoded marker:

```json
{
  "id": 127,
  "grid_coord": [12, 5],
  "board_xy_mm": [40.0, 24.0],
  "confidence": 0.92,
  "center": [800.5, 600.2],
  "ellipse_outer": {
    "cx": 800.5, "cy": 600.2, "a": 16.3, "b": 15.9, "angle": 0.05
  },
  "ellipse_inner": {
    "cx": 800.4, "cy": 600.1, "a": 10.7, "b": 10.4, "angle": 0.06
  }
}
```

A marker that was detected but not decoded:

```json
{
  "confidence": 0.3,
  "center": [200.1, 150.8],
  "ellipse_outer": {
    "cx": 200.1, "cy": 150.8, "a": 14.2, "b": 12.1, "angle": 0.78
  }
}
```

The corresponding fit and decode metrics for these markers live in
`diagnostics.markers` — see
[FitMetrics, DecodeMetrics & MarkerDiagnostics](fit-metrics.md).
