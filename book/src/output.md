# Output Reference

`Detector::detect` returns a `DetectionResult`; its JSON form is what
`ringgrid detect` writes, what the WebAssembly package returns and what the C
API returns as a string. `detect_with_diagnostics` returns per-marker
internals beside it.

## Example

`ringgrid detect --image testdata/target_3_split_00.png --target
testdata/board_ringgrid.json --out result.json` (114 markers; the first shown,
arrays put on one line):

```json
{
  "detected_markers": [
    {
      "id": 59,
      "grid_coord": [0, -3],
      "confidence": 0.45136762,
      "center": [462.42459147152925, 341.93571118218273],
      "board_xy_mm": [69.28203582763672, 48.0],
      "ellipse_outer": { "cx": 462.27083996889024, "cy": 341.93035585422894,
                         "a": 23.01276449172983, "b": 22.13696649934701,
                         "angle": 0.16539306941307896 },
      "ellipse_inner": { "cx": 462.36314613736704, "cy": 341.8775899417541,
                         "a": 10.759421650425047, "b": 10.37595063534042,
                         "angle": 0.014759086863202153 },
      "center_source": { "kind": "projective_center" }
    }
  ],
  "homography_frame": "image",
  "image_size": [720, 540],
  "homography": [[-4.392498393812122, 0.20320838676335065, 777.7508261765007],
                 [0.14144834291754846, -3.8810827289983982, 534.3574488621572],
                 [-3.687120492339862e-06, 0.0010318619674641945, 1.0]],
  "board_frame": { "kind": "absolute", "complete": false }
}
```

Fields that are `None` are left out of the JSON: `center_mapped` without a
mapper, `self_undistort` unless it ran, `id` on cells without one,
`board_xy_mm` in a relative frame.

## `DetectionResult`

| Field | Type | Meaning |
|---|---|---|
| `detected_markers` | list of `DetectedMarker` | the markers |
| `homography` | 3 × 3, optional | board (mm) → `homography_frame` pixels, row-major; absent when no homography was accepted |
| `homography_frame` | `"image"` \| `"working"` | `working` when a mapper or self-undistort produced the result |
| `image_size` | `[width, height]` | the input's size |
| `board_frame` | `BoardFrame`, optional | `{kind, complete}`; `None` when nothing was labelled |
| `self_undistort` | optional | the estimated division model, when self-undistort ran ([Detection Modes](detection-modes.md#self-undistort)) |

`board_frame.kind` is `absolute` (labels and millimetres on the physical
board) or `relative_canonical` (a plain target whose origin was not resolved:
labels in a relative frame, no millimetres). `board_frame.complete` is `true`
when every cell of the board was identified. See
[Board frames](anchoring.md#board-frames).

## `DetectedMarker`

| Field | Type | Meaning |
|---|---|---|
| `id` | integer, optional | the codeword ID of the marker's cell; `None` on cells without one (plain targets, plain cells of sparse targets) |
| `grid_coord` | `[u, v]`, optional | the marker's lattice cell (`GridCoord`); hex: axial `(q, r)`, rect: `(col, row)` |
| `board_xy_mm` | `[x, y]`, optional | the cell's centre on the board, mm; set for every identified marker in the absolute frame |
| `center` | `[x, y]` | the marker centre, **always image pixels** |
| `center_mapped` | `[x, y]`, optional | the centre in the working frame, with a mapper |
| `confidence` | 0–1 | how far the centre can be trusted ([Configuration](configuration.md#recall-against-centre-quality)) |
| `ellipse_outer`, `ellipse_inner` | `Ellipse`, optional | `{cx, cy, a, b, angle}`: centre, semi-axes (px), rotation (rad), in the working frame |
| `center_source` | tagged by `kind` | `outer_ellipse` (no inner ellipse or no accepted correction), `projective_center`, or `photometric` with its error model ([Photometric](photometric.md#outputs)) |

Key on `grid_coord` (or `board_xy_mm`), not on `id`: every identified marker
has a cell, only coded cells have an ID. `TargetLayout::cell_xy_mm(coord)`,
`id_of(coord)` and `coord_of_id(id)` convert between them.

`DetectedMarker::center_error_cov()` is the 2 × 2 centre error covariance
when the centre is photometric (statistical plus blur-gradient part);
`DetectedMarker::photometric()` returns the photometric record.

### For calibration

Use markers that have `board_xy_mm`; pair it (z = 0) with `center`:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_detect.rs:correspondences}}
```

With a plain target without dots, use only views with
`board_frame.complete == true`, and resolve the board's rotation in the
calibration.

## Coordinate frames

| Quantity | Frame |
|---|---|
| `center` | image pixels, always |
| `center_mapped`, `ellipse_outer`, `ellipse_inner` | working frame (the image when no mapper is used) |
| `homography` | board mm → `homography_frame` |
| `board_xy_mm` | board mm, origin at the first generated cell (the leftmost of the top row), x right, y down |
| `grid_coord` | lattice cells, `(0, 0)` at the board's centre cell |

To project a board point into the image when a mapper was used, apply the
homography and then the mapper's `working_to_image_pixel`.

## Diagnostics

`detect_with_diagnostics(&image, mapper)` returns `(DetectionResult,
DetectionDiagnostics)`, with `diagnostics.markers[i]` describing
`result.detected_markers[i]`:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_modes.rs:diagnostics}}
```

```text
Some(79): FitDecoded, 48 outer edge points, own decode Some(79)
Some(58): FitDecoded, 48 outer edge points, own decode Some(58)
...
homography: 97/101 inliers, mean 1.62 px
```

The types live in `ringgrid::diagnostics` and are not part of the result's
stable contract:

| Field | Meaning |
|---|---|
| `markers[i].source` | `fit_decoded`, `completion` or `seeded_pass` |
| `markers[i].fit` (`FitMetrics`) | edge-point counts, RANSAC inlier ratios, RMS residuals, largest angular gaps, `inner_fit_status` (`ok`, `rejected`, `failed`) and `inner_fit_reason`, `neighbor_radius_ratio`, `outer_edge_width_px` |
| `markers[i].decode` (`DecodeMetrics`) | the ring's own decode: `observed_word`, `best_id`, continuous `rotation` in sectors; `None` when it did not decode |
| `markers[i].edge_points_outer` / `_inner` | the edge points the ellipse fits were given, outliers included, in the frame of the ellipses |
| `markers[i].photometric` (`PhotometricMetrics`) | `status`, pixel count, masked fraction, contrast, residual, centre shift |
| `ransac` (`RansacStats`) | the board homography's candidates, inliers, threshold, mean and p95 error |
| `timings` (`StageTimings`) | proposal, fit/decode, finalize, photometric and total ms; the stage fields are summed over all passes, tiers and candidates, `total_ms` is the wall clock of the call |
| `photometric_print_radii_mm` | the print radii the photometric stage estimated |

A ring's own decode can differ from its `id`: the ID comes from its cell. On a
cell without an ID the ring has none even if `decode` matched a codeword.
`ringgrid detect` writes the result only; diagnostics come from the library
and bindings (Python `detect_with_diagnostics`, C
`ringgrid_detect_with_diagnostics`, WebAssembly `detect_with_diagnostics`).
