# Interfaces

One engine, five ways in. All of them take the same target JSON
(`ringgrid.target.v6`), the same config JSON overlays and return the same
result JSON.

| Interface | Install | Threads |
|---|---|---|
| Rust library | `cargo add ringgrid` | sequential; `--features parallel` for rayon |
| CLI | `cargo install ringgrid --features cli` | parallel |
| Python | `pip install ringgrid` | parallel, releases the GIL |
| C / C++ | CMake package or vcpkg port from `crates/ringgrid-c` | parallel |
| WebAssembly | `npm install @vitavision/ringgrid` | single-threaded |

Rust feature flags: `fs` (default; file reading and writing helpers),
`parallel` ([Parallelism](configuration.md#parallelism)), `cli` (the
`ringgrid` binary; implies `parallel`), `schemars` (JSON Schema derives).

## CLI

The help output below is from `ringgrid <command> --help`.

```text
Usage: ringgrid <COMMAND>

Commands:
  gen         Generate target artifacts (JSON spec + SVG/PNG/DXF) from a recipe
  gen-screen  Fit a target to a display and render a native grayscale PNG for 1:1 viewing
  detect      Detect markers in a single image
  batch       Detect markers across every image in a directory
  example     Write or list the built-in example recipes
```

### `ringgrid example`

```text
Usage: ringgrid example [OPTIONS]
      --list         List available example recipes and exit
      --name <NAME>  Name of the example to emit (see `--list`)
      --out <OUT>    Write the example to this file (stdout if omitted)
```

The recipes are listed in [Generate & Print](generate-and-print.md#recipes).

### `ringgrid gen`

```text
Usage: ringgrid gen [OPTIONS] <RECIPE>
  <RECIPE>                 Recipe file (`.toml` or `.json`). See `ringgrid example`
      --out <OUT>          Output directory (created if absent) [default: out]
      --basename <NAME>    Basename for printable artifacts (svg/png/dxf) [default: target_print]
      --name <NAME>        Override the target name
      --pitch-mm <MM>      Override the lattice pitch (mm)
      --dpi <DPI>          Override the PNG resolution (dpi)
      --margin-mm <MM>     Override the print margin (mm)
      --formats <FORMATS>  Override the emitted formats (comma-separated: json,svg,png,dxf)
```

### `ringgrid gen-screen`

```text
Usage: ringgrid gen-screen [OPTIONS] --width-px <W> --height-px <H>
       --pixel-pitch-mm <MM> --marker-diameter-mm <MM> <TEMPLATE>
  <TEMPLATE>                 Template target spec or recipe (its size is ignored)
      --out <OUT>            Output directory for target_screen.png, target_spec.json
                             and screen.json [default: out]
      --width-px <W>         Native screen width in pixels, in the displayed orientation
      --height-px <H>        Native screen height in pixels, in the displayed orientation
      --pixel-pitch-mm <MM>  Physical size of one display pixel in mm
      --marker-diameter-mm <MM>  Drawn outer marker diameter in mm, including the outer stroke
      --margin-px <PX>       Minimum white margin on each edge, in display pixels [default: 8]
```

See [Screen Targets](screen-targets.md).

### `ringgrid detect`

```text
Usage: ringgrid detect [OPTIONS] --image <IMAGE> --target <TARGET>
      --image <IMAGE>        Input image
      --target <TARGET>      Target spec (`target_spec.json`) or recipe (`.toml`/`.json`)
      --out <OUT>            Output JSON path (stdout if omitted)
      --marker-diameter <D>  Approximate marker diameter (px) for focused single-pass detection
                             (adaptive scale search when omitted; a `scale` in `--config` wins)
      --config <CONFIG>      Detection-config overlay (`.json`/`.toml`)
      --refine <REFINE>      Center refinement (overrides `--config`; default from the config)
                             [possible values: none, projective-center, photometric]
```

`detect` writes the bare `DetectionResult` JSON ([Output Reference](output.md))
and prints a one-line summary to stderr:

```console
$ ringgrid detect --image testdata/target_3_split_00.png --target testdata/board_ringgrid.json --out result.json
detected 117 markers (117 decoded), board INCOMPLETE -> result.json
```

### `ringgrid batch`

```text
Usage: ringgrid batch [OPTIONS] --images <IMAGES> --target <TARGET> --out-dir <OUT_DIR>
      --images <IMAGES>      Directory of input images
      --target <TARGET>      Target spec or recipe
      --out-dir <OUT_DIR>    Directory for per-image `<stem>.json` results (created if absent)
      --summary <SUMMARY>    Aggregate summary path (defaults to `<out_dir>/summary.json`)
      --marker-diameter <D>, --config <CONFIG>, --refine <REFINE>   as for `detect`
```

```console
$ ringgrid batch --images imgs --target testdata/board_ringgrid.json --out-dir batch
batch: 1 images, 1 detected, 0 complete -> batch/summary.json
```

An image that cannot be read does not stop the batch: the others are
processed, the summary records the failure, and the command exits with an
error. Two images with the same stem (`a.png` and `a.jpg`), or one named like
the summary, would write the same file; that is an error before any image is
processed.

`summary.json` has one item per image (`board_complete` is that image's
`board_frame.complete`):

```json
{
  "items": [
    { "board_complete": false, "decoded": 117,
      "image": "imgs/target_3_split_00.png", "markers": 117, "ok": true,
      "output": "batch/target_3_split_00.json" }
  ],
  "n_complete": 0,
  "n_images": 1,
  "n_ok": 1
}
```

## Python

```bash
pip install ringgrid          # numpy is the only dependency
pip install "ringgrid[viz]"   # adds matplotlib for the .plot() helpers
```

```python
import ringgrid

target = ringgrid.TargetLayout.from_json("target_spec.json")   # or .default_hex(), .coded_rect(...)
cfg = ringgrid.DetectConfig(target)
cfg.scale = ringgrid.AdaptiveScale()                            # FixedScale(prior) | AdaptiveScale | TiersScale
cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC
detector = ringgrid.Detector(cfg)                               # or Detector.from_target(target)

result = detector.detect("photo.png")                           # a path or a uint8 array: gray, RGB or RGBA
result, diagnostics = detector.detect_with_diagnostics("photo.png")
result.to_json("result.json")
result.plot(image="photo.png")                                  # with ringgrid[viz]
```

- Targets: `TargetLayout.coded_hex`, `coded_rect` (with `code_period=`),
  `plain_hex`, `plain_rect` (with `dots=`), `with_code_period`;
  `write_svg`, `write_png`, `write_dxf`, `render_artifacts`, `page_size_mm`,
  `render_fitted_screen_target`, `to_spec_json`.
- Detection: `detect`, `detect_with_mapper(image, CameraModel | DivisionModel)`,
  `detect_with_diagnostics(image, mapper=None)`, and with a `FixedScale`
  `propose` and `propose_with_heatmap`. Detection releases the GIL, so
  threads can detect concurrently.
- Config: the stage sections are immutable top-level properties; assign a
  changed one, made with `dataclasses.replace`
  ([Configuration](configuration.md#changing-settings)).
- Plots: `result.plot(image=...)` draws the markers. For a result of
  `detect_with_mapper`, pass the lens model as `mapper=` to have the ellipses
  drawn.
- Results are typed objects mirroring the JSON (`DetectedMarker.grid_coord`
  is a `GridCoord(u, v)` named tuple).

## C and C++

`crates/ringgrid-c` builds a shared and a static library with a C header
(`ringgrid.h`) and a header-only C++ wrapper (`ringgrid.hpp`). Targets,
config overlays, lens models and results cross the boundary as JSON strings,
images as a view of your pixels.

```bash
cmake -S crates/ringgrid-c -B build -DCMAKE_INSTALL_PREFIX=/your/prefix
cmake --build build
cmake --install build
# or, with vcpkg:
vcpkg install ringgrid --overlay-ports=crates/ringgrid-c/vcpkg
```

```cmake
find_package(ringgrid CONFIG REQUIRED)
target_link_libraries(app PRIVATE ringgrid::ringgrid)
```

```cpp
#include "ringgrid.hpp"

ringgrid::Detector detector(target_json);                    // throws ringgrid::Error
std::string result = detector.detect({pixels, width, height});       // 8-bit gray
std::string color = detector.detect(
    {rgb, width, height, ringgrid::PixelFormat::Rgb, bytes_per_row});  // padded rows
ringgrid::Detector adaptive = ringgrid::Detector::with_config(
    target_json, R"({"scale": {"mode": "adaptive"}})");
std::string both = adaptive.detect_with_diagnostics({pixels, width, height});
// {"result": ..., "diagnostics": ...}
```

The C API (`RINGGRID_ABI_VERSION` 3):

- Detector: `ringgrid_detector_new`, `ringgrid_detector_with_config`,
  `ringgrid_detector_update_config`, `ringgrid_detector_config_json`,
  `ringgrid_detector_free`.
- Detection: `ringgrid_detect`, `ringgrid_detect_with_mapper`,
  `ringgrid_detect_with_diagnostics`, `ringgrid_propose_with_heatmap` and the
  `ringgrid_heatmap_*` accessors. Each takes a `RinggridImage`: data, width,
  height, bytes per row (0 for packed rows) and pixel format (gray, RGB or
  RGBA).
- Errors: a call that can fail returns a `RinggridStatus`;
  `ringgrid_last_error_message` then says what was wrong, and
  `ringgrid_status_str` names the status. An unusable config value is reported
  when the detector is created or updated.
- Data: `ringgrid_default_target_json`, `ringgrid_rect_24x24_target_json`,
  `ringgrid_default_config_json`, the scale tier presets, `ringgrid_version`,
  `ringgrid_abi_version`. Returned strings are owned by the caller and freed
  with `ringgrid_string_free`, except the two error strings.

Lens models are described in
[Detection Modes](detection-modes.md#known-camera-model).

## WebAssembly

```bash
npm install @vitavision/ringgrid
```

```js
import init, { RinggridDetector, default_target_json } from "@vitavision/ringgrid";

await init();
const detector = RinggridDetector.with_config(
  default_target_json(),
  JSON.stringify({ scale: { mode: "adaptive" } }),   // partial config
);
const imageData = ctx.getImageData(0, 0, width, height);
const result = JSON.parse(detector.detect_rgba(imageData.data, width, height));
```

- Detector: `new RinggridDetector(target_json)`,
  `RinggridDetector.with_config(target_json, config_json)`, `update_config`,
  `config_json`, `detect` (grayscale) / `detect_rgba`,
  `detect_with_mapper` / `_rgba` with a
  [lens model](detection-modes.md#known-camera-model),
  `detect_with_diagnostics` / `_rgba` (`{"result", "diagnostics"}`, with an
  optional lens model),
  `propose_with_heatmap` / `_rgba` with `heatmap_f32`, `heatmap_width`,
  `heatmap_height`.
- Targets: `default_target_json`, `rect_24x24_target_json`,
  `coded_hex_target_json`, `coded_rect_target_json`
  (with an optional code period), `plain_hex_target_json`,
  `plain_rect_target_json`, `canonical_target_spec_json`,
  `target_fiducial_dots_mm`, `render_target_bundle` (all four formats),
  `target_page_size_mm`, `render_fitted_screen_target`.
- Config: `default_config_json(target_json)`,
  `scale_tiers_four_tier_wide_json`, `scale_tiers_two_tier_standard_json`.

Every failure throws an `Error` whose `message` names the problem. The build
has no file system and no threads. The
JSON Schemas for configs, targets and render options ship in the package's
`schemas/` directory.

## Demo

The [Interactive Demo](demo.md) page links to a hosted lab that runs the
WebAssembly build in the browser.
