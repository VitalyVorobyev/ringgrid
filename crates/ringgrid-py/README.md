# ringgrid (Python)

Python bindings for [ringgrid](https://github.com/VitalyVorobyev/ringgrid), a
pure-Rust detector for dense ring calibration targets on hex or rectangular
lattices: coded, sparse coded and plain rings, subpixel centres, an optional
photometric centre refinement, and target generation (SVG, PNG, DXF, screen
PNG).

## Install

```bash
pip install ringgrid
pip install "ringgrid[viz]"   # adds the matplotlib plotting helpers in ringgrid.viz
```

## Quick start

```python
import ringgrid

target = ringgrid.TargetLayout.from_json("target_spec.json")  # or a constructor below
detector = ringgrid.Detector.from_target(target)
result = detector.detect("photo.png")

for m in result.detected_markers:
    # id on coded cells; grid_coord and board_xy_mm on every labelled cell
    print(m.id, m.grid_coord, m.board_xy_mm, m.center)
```

`detect` takes a file path or a `uint8` NumPy array of shape `(H, W)`
(grayscale) or `(H, W, 3|4)` (RGB / RGBA, converted to grayscale); anything
else raises `TypeError`. Colour is converted the same way for files and arrays.

## Targets

```python
import ringgrid

coded = ringgrid.TargetLayout.coded_hex(
    pitch_mm=8.0, rows=15, long_row_cols=14,
    outer_radius_mm=4.8, inner_radius_mm=3.2, ring_width_mm=1.152,
)
# Sparse coded: only every k-th cell along both lattice axes carries a code,
# the rest are plain rings, so large boards stay within the codebook.
sparse = ringgrid.TargetLayout.coded_rect(14.0, 40, 40, 4.8, 3.2, 1.152, code_period=2)
sparse_hex = coded.with_code_period(3)
# Plain: dots=True places an origin-dot triad (absolute board frame); without
# dots the board is labelled up to lattice symmetry and must be seen whole.
plain = ringgrid.TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=True)
# Presets: TargetLayout.default_hex(), TargetLayout.rect_24x24()
```

`TargetLayout(name, lattice, marker, coding, fiducials)` is the full
constructor (`HexGeometry` / `RectGeometry`, `RingGeometry`, `Coded16` /
`Plain`, `OriginFiducials`). Invalid geometry raises `ValueError`.
`from_json` reads `ringgrid.target.v6` text or a file; `to_spec_json()` and
`to_dict()` / `from_dict()` write and read it back.

### Rendering

```python
from pathlib import Path

Path("target_spec.json").write_text(coded.to_spec_json())
coded.write_svg("target_print.svg", margin_mm=5.0)
coded.write_png("target_print.png", dpi=600.0, margin_mm=5.0)
coded.write_dxf("target_print.dxf")   # board-frame millimetres, for laser / CNC

# All four in memory, with page options
art = coded.render_artifacts({"page": {"size": {"kind": "a4"}}, "png_dpi": 300})
# art.json_text, art.svg_text, art.png_bytes, art.dxf_text
```

To show a target on a display instead of printing it, fit it to the screen;
the PNG is rendered at native resolution in 8-bit grayscale:

```python
screen = ringgrid.TargetLayout.default_hex().render_fitted_screen_target({
    "width_px": 825, "height_px": 1200,
    "pixel_pitch_mm": 25.4 / 150,      # physical size of one display pixel
    "marker_diameter_mm": 10.752,      # drawn outer diameter
})
Path("target_screen.png").write_bytes(screen.png_bytes)   # display 1:1
Path("target_spec.json").write_text(screen.json_text)     # detect against this
```

## Configuration

`DetectConfig(target)` derives every scale- and geometry-dependent parameter
from the target. Its `scale` picks how marker sizes are searched:

| `cfg.scale` | When |
|---|---|
| `FixedScale(MarkerScalePrior(14.0, 66.0))` (default) | marker diameter range known; one pass, fastest |
| `FixedScale(MarkerScalePrior.from_nominal_diameter_px(32.0))` | diameter roughly known |
| `AdaptiveScale()` / `AdaptiveScale(hint_diameter_px=32.0)` | unknown or mixed sizes; probes the image and runs the tiers that fit |
| `TiersScale(ScaleTiers.four_tier_wide())` | an explicit, reproducible tier set |

```python
from dataclasses import replace

cfg = ringgrid.DetectConfig(target)
cfg.scale = ringgrid.AdaptiveScale()
cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC

# Sections are immutable: assign a changed one.
cfg.completion = replace(cfg.completion, enable=False)

detector = ringgrid.Detector(cfg)
print(cfg.to_dict())   # the resolved config the Rust detector runs
```

An assignment is checked at once: a value out of range, an unknown attribute
and a parameter that is derived from the target or the scale (such as
`cfg.proposal.r_min`) raise. `ValueError` names the field and its bounds.

A lens model (`detect_with_mapper(image, ringgrid.CameraModel(...))`), lens
self-undistort (`cfg.self_undistort = ringgrid.SelfUndistortConfig()`) and
`propose` need `FixedScale`; other combinations raise `ValueError`. Every field of the
config, its units and bounds are in the
[user guide](https://vitalyvorobyev.github.io/ringgrid/book/) and the
[JSON Schema](https://github.com/VitalyVorobyev/ringgrid/blob/main/schemas/detect_config.json)
that `cfg.to_dict()` follows.

## Results

`DetectionResult` holds `detected_markers`, `homography` (board mm to image),
`image_size`, `homography_frame`, `self_undistort` and `board_frame`
(`kind`: `"absolute"` or `"relative_canonical"`; `complete`: every cell found;
gate on it for a plain board without dots). Each `DetectedMarker` has `center`,
`grid_coord` (a `GridCoord(u, v)` named tuple), `id`, `board_xy_mm`,
`confidence`, `ellipse_outer` / `ellipse_inner` and `center_source`. A
photometric centre carries its covariance and blur estimate:

```python
for m in result.detected_markers:
    if m.photometric is not None:
        print(m.center, m.photometric.cov, m.photometric.blur.sigma_px)
```

`result.to_json(path)` and `DetectionResult.from_json(path)` round-trip the
JSON the Rust library and the CLI write.

## Diagnostics

```python
detector = ringgrid.Detector.from_target(target)
result, diagnostics = detector.detect_with_diagnostics("photo.png")
# diagnostics.markers aligns 1:1 with result.detected_markers:
# fit and decode metrics, edge points; diagnostics.ransac: homography RANSAC;
# diagnostics.timings: milliseconds per stage

proposals = detector.propose_with_heatmap("photo.png")  # candidate centres + vote heatmap
```

With the `viz` extra, `result.plot(image="photo.png", out="overlay.png")` and
`proposals.plot(image="photo.png", out="proposals.png")` draw overlays. For a
`detect_with_mapper` result pass `mapper=` to `plot` as well: its ellipses are
fitted in the undistorted frame and are drawn only when the lens is known.

## Threads

Detection, proposals and target rendering release the GIL, so one `Detector`
can serve several Python threads. The wheel is built with the `parallel`
feature: a single detection also uses a Rayon thread pool, sized by the
`RAYON_NUM_THREADS` environment variable (default one thread per core; set it
before the first detection).

## More

- [User guide](https://vitalyvorobyev.github.io/ringgrid/book/): targets, the pipeline, configuration, output format.
- [Examples](https://github.com/VitalyVorobyev/ringgrid/tree/main/crates/ringgrid-py/examples): basic detection, camera model, scale modes, plotting.
- [Upgrade notes](https://github.com/VitalyVorobyev/ringgrid/tree/main/docs/migrations).
