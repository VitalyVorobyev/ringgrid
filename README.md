[![CI](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/ci.yml)
[![Publish Rust crates (crates.io)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/publish-crates.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/publish-crates.yml)
[![Publish Docs](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/publish-docs.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/publish-docs.yml)
[![Release Python Package to PyPI](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/release-pypi.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/release-pypi.yml)
[![Security Audit](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/audit.yml)

# ringgrid

`ringgrid` is a pure-Rust detector for dense ring calibration targets on hex or
rectangular lattices. It fits marker ellipses with subpixel precision, optionally
decodes 16-sector ID codes, estimates the board-to-image homography, and returns
a small structured result — no OpenCV bindings, all image processing in Rust.

## At a Glance

- Subpixel ring-marker detection via direct ellipse fitting and projective center correction, with optional [photometric center refinement](#photometric-center-refinement) that fits each marker's blurred printed pattern
- Two ways to identify markers: **coded** 16-sector rings (decode to stable IDs) or **plain** rings anchored by origin dots or a complete-board layout
- Hex or rectangular lattices, from one compositional `TargetLayout`
- Optional camera-distortion handling and self-undistort estimation
- Printable targets (SVG/PNG/DXF) and [screen targets](https://vitalyvorobyev.github.io/ringgrid/book/target-generation.html#screen-targets): a grid fitted to a display and rendered as a native-resolution grayscale PNG
- One library, many surfaces: a Rust crate, a Python package, C/C++ bindings, a WebAssembly package, and a CLI

## Visual Overview

`ringgrid` detects two target families from one `TargetLayout` model — **coded**
boards (16-sector rings decode to stable IDs, on every cell or on a sparse
sublattice of them) and **plain** boards (uncoded rings, grid-labeled and
anchored by origin dots). Below, a sparse coded hex board seen at a 30° tilt
with its detection: every fitted outer ellipse, the decoded ID of each coded
cell, and a dot on each plain cell the grid labeling placed.

![A sparse coded hex board in perspective with its detection overlay](book/src/assets/hero.png)

The four kinds of printed target, at one scale:

![Coded hex, sparse coded rect, plain hex and plain rect targets](book/src/assets/targets.png)

A coded and a plain marker of the view above, enlarged, with both centre
estimates against the true centre of the render:

![An enlarged coded and plain marker with fitted ellipses and the projective and photometric centres](book/src/assets/marker-zoom.png)

## Install

```bash
cargo add ringgrid                       # Rust library
cargo install ringgrid --features cli    # `ringgrid` CLI (target gen + detection)
pip install ringgrid                     # Python package
npm install @vitavision/ringgrid         # JavaScript / WebAssembly
vcpkg install ringgrid                   # C / C++ (or CMake from source)
```

The library has a clean dependency graph by default; the CLI is behind the
`cli` feature so it never bloats library builds. There is also an in-browser
[WASM demo](https://vitalyvorobyev.github.io/ringgrid/demo/) — no install needed.

## Quick Start (Rust)

Point a `Detector` at a target and hand it a grayscale image:

```rust,no_run
use ringgrid::{Detector, TargetLayout};
use std::path::Path;

// Load a target spec (produced by `ringgrid gen`, see below), or build one
// in code with TargetLayout::coded_hex(...) / ::rect_24x24() / ::new(...).
let target = TargetLayout::from_json_file(Path::new("target_spec.json")).unwrap();
let image = image::open("photo.png").unwrap().to_luma8();

let detector = Detector::new(target);
let result = detector.detect(&image).unwrap();

for m in &result.detected_markers {
    match m.id {
        Some(id) => println!("marker {id} at ({:.1}, {:.1})", m.center[0], m.center[1]),
        None => println!("cell {:?} at ({:.1}, {:.1})", m.grid_coord, m.center[0], m.center[1]),
    }
}
```

`DetectConfig::scale` picks the scale strategy every call runs:
`ScaleMode::fixed_diameter_px(px)` when the marker diameter is roughly known,
`ScaleMode::Adaptive { hint_diameter_px: None }` for scenes with a wide
marker-size range.

### Detection config

`DetectConfig` holds the durable choices; construct it from a target and tune
fields as needed:

```rust,no_run
# use ringgrid::{DetectConfig, Detector, ScaleMode, TargetLayout};
# use ringgrid::config::SelfUndistortConfig;
let mut config = DetectConfig::from_target(TargetLayout::rect_24x24())
    .with_scale(ScaleMode::fixed_diameter_px(32.0)); // scale strategy
config.self_undistort = Some(SelfUndistortConfig::default()); // estimate & correct lens distortion
let detector = Detector::with_config(config);
```

The most-used knobs are `scale`, `circle_refinement` and `self_undistort`;
per-stage tuning lives under `config.advanced`.
See the [Configuration guide](https://vitalyvorobyev.github.io/ringgrid/book/configuration/detect-config.html).

### Detection result

`detect` returns a slim [`DetectionResult`]:

| Field | Meaning |
|---|---|
| `detected_markers` | each with `center` (image px), `grid_coord` (a `GridCoord`, accepted by `TargetLayout::cell_xy_mm` / `id_of`), optional decoded `id`, optional `board_xy_mm`, inner/outer `ellipse_*`, and `center_source` (the estimator; a photometric one carries its covariance and measured blur, `m.photometric()`) |
| `homography` | board-to-image 3×3, when enough markers anchor it |
| `board_frame` | when a board was labeled: `kind` — `Absolute` (origin resolved via codes or dots) or `RelativeCanonical` (labeled up to lattice symmetry) — and `complete`, the success signal for plain, no-dots targets |
| `image_size`, `homography_frame`, `self_undistort` | frame metadata + optional distortion model |

Per-marker fit/decode metrics and RANSAC stats are an opt-in channel — call
`detector.detect_with_diagnostics(&image, None)`. The result serializes to JSON via
`serde`; the exact shape is in the [Detection Output Format](https://vitalyvorobyev.github.io/ringgrid/book/output-format.html).

## Photometric center refinement

The default center estimate, `ProjectiveCenter`, comes from the fitted inner and
outer ellipses. Under defocus blur, the blurred code sectors push each edge
point in or out depending on the neighbouring bit, and the resulting center
error does not average out across markers.
`CircleRefinementMethod::Photometric` adds a final stage that fits each
marker's pixels with a model of the blurred printed pattern (Gaussian PSF,
affine illumination, a local board-to-image map) and reports the center the fit
implies, together with a 2×2 center covariance.

Synthetic benchmark ([`docs/studies/center-precision.md`](docs/studies/center-precision.md#synthetic-accuracy-under-blur)):
720×540 frames of the default hex board printed with 0.84 mm strokes, ≈33 px
markers, tilts 0/20/30°, an illumination gradient, a glare blob and σ = 2
grey-level noise. Center RMS / p95 over decoded markers, px:

| blur σ | contrast | projective center | photometric |
|---:|---:|---:|---:|
| 0.8 | 40 | 0.485 / 0.559 | 0.013 / 0.023 |
| 1.5 | 40 | 0.449 / 0.693 | 0.022 / 0.038 |
| 0.8 | 80 | 0.614 / 0.924 | 0.008 / 0.014 |
| 1.5 | 80 | 0.715 / 1.095 | 0.013 / 0.022 |
| 2.5 | 80 | 0.600 / 1.118 | 0.028 / 0.052 |
| 3.0 | 80 | 0.736 / 1.387 | 0.040 / 0.073 |

Decoded counts are identical for every method; the stage only moves centers.

Real images ([ADR-022](docs/decisions/022-photometric-center-refinement.md);
[measurements](docs/studies/center-precision.md#plain-markers-keep-the-homographys-rotation)): a precision plain plate, 58 × 58 rings on a 2 mm rect
lattice, 2 cameras × 28 views at 2048 × 1536, rings 80–120 px across, fitted
blur σ 0.8–6 px. All 6356 reported markers got a photometric center, and the
smooth-fit residual over every accepted marker (6210) is 0.0163 px. The
smooth-fit residual is the leave-one-out residual against a per-image degree-4
board-to-image polynomial: a consistency measure, not an error against ground
truth.

**Cost.** About 6–15 ms per marker fit in release (two passes when print radii
are estimated), which is why it is opt-in and `ProjectiveCenter` stays the
default. The fits are independent: the `ringgrid` crate's `parallel` feature
(on in the CLI and the Python and C bindings) runs them on rayon's thread pool
(`RAYON_NUM_THREADS` sets its size), with results identical to the sequential
build.

**When to use it.** When the centers feed a calibration and their accuracy
matters more than detection time, and whenever the optics blur the markers:
defocus, a shallow depth of field, tilted focus. It needs a board homography;
markers without a board position keep their previous center.

```rust,no_run
use ringgrid::{CircleRefinementMethod, DetectConfig, Detector, TargetLayout};

let mut config = DetectConfig::from_target(TargetLayout::default_hex());
config.circle_refinement = CircleRefinementMethod::Photometric;
let detector = Detector::with_config(config);
```

- CLI: `ringgrid detect … --refine photometric`
- Python: `cfg.circle_refinement = ringgrid.CircleRefinementMethod.PHOTOMETRIC`
- JavaScript: `detector.update_config(JSON.stringify({ circle_refinement: "Photometric" }))`

The model, the covariance and the outputs are described in the
[Photometric Center Refinement](https://vitalyvorobyev.github.io/ringgrid/book/detection-pipeline/photometric-center.html)
chapter.

## Generate a target

Author a small recipe once (TOML or JSON) and render printable artifacts +
the canonical `target_spec.json` with the CLI:

```bash
ringgrid example --name rect_plain_dots > my_target.toml  # start from a built-in
ringgrid gen my_target.toml --out ./out                   # writes SVG, PNG, DXF, JSON
```

```toml
# my_target.toml — plain rings on a square lattice, anchored by origin dots
name = "lab_rect"
coding = { kind = "plain" }  # or { kind = "coded" }
fiducials = "auto"     # none | auto | explicit dot table

[lattice]
kind = "rect"          # rect | hex
rows = 24
cols = 24
pitch_mm = 14.0

[marker]
outer_radius_mm = 5.6
inner_radius_mm = 2.8

[render]
dpi = 600
formats = ["json", "svg", "png", "dxf"]
```

`gen` reports the board's physical size and whether it fits a paper size, so you
find out before the print run that the defaults above make a 333 mm square board.
Any recipe field can be overridden on the command line (`--pitch-mm`, `--dpi`, …),
and `ringgrid example --list` shows the built-in recipes — one per valid target
combination, ready to copy and adapt.

Prefer code? The same target is one call, then the writers:

```rust,no_run
use ringgrid::{OriginDots, TargetLayout};
use std::path::Path;

let target = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)?
    .with_name("lab_rect")?;
target.write_json_file(Path::new("./out/target_spec.json"))?;
target.write_target_svg(Path::new("./out/target_print.svg"), &Default::default())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Then [print and verify it](https://vitalyvorobyev.github.io/ringgrid/book/targets/print-and-verify.html)
— printing at anything other than 100 % scale is the quiet way to get wrong
millimeters out of a correct detector.

## The target matrix

Markers must be identifiable. That comes from **codes**, from **origin dots**, or
from detecting the **complete board**. All six combinations below are supported;
only *coded + dots* is excluded, because codes already resolve identity and
orientation, making dots redundant.

| Lattice | Coding | Origin dots | How the board is anchored | One call | Recipe |
|---|---|---|---|---|---|
| hex  | coded | — | decoded IDs → absolute frame | `TargetLayout::coded_hex(pitch, rows, long_row_cols, outer_r, inner_r, ring_w)` | `hex_coded` |
| rect | coded | — | decoded IDs → absolute frame | `TargetLayout::coded_rect(pitch, rows, cols, outer_r, inner_r, ring_w)` | `rect_coded` |
| hex  | plain | ✓ | origin dots → absolute frame | `TargetLayout::plain_hex(pitch, rows, long_row_cols, outer_r, inner_r, OriginDots::Auto)` | `hex_plain_dots` |
| hex  | plain | — | complete board → relative frame (`board_frame.complete`) | `TargetLayout::plain_hex(…, OriginDots::None)` | `hex_plain_nodots` |
| rect | plain | ✓ | origin dots → absolute frame | `TargetLayout::plain_rect(pitch, rows, cols, outer_r, inner_r, OriginDots::Auto)` | `rect_plain_dots` |
| rect | plain | — | complete board → relative frame (`board_frame.complete`) | `TargetLayout::plain_rect(…, OriginDots::None)` | `rect_plain_nodots` |

Every constructor derives a deterministic geometry-based name; add your own with
`.with_name("lab_bench")`. `TargetLayout::default_hex()` and
`TargetLayout::rect_24x24()` are frozen presets of rows 1 and 5. Python mirrors
all four constructors (`TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=True)`).

For plain, no-dots targets there is no way to fix the origin, so a run is
"successful" only when the **whole board** is detected — gate on
`result.board_frame.is_some_and(|f| f.complete)`. Origin dots are placed
automatically (`fiducials = "auto"`) so the pattern always resolves orientation.

## Interfaces

- **Rust** — the core library. See [`crates/ringgrid/README.md`](crates/ringgrid/README.md) and the [API reference](https://vitalyvorobyev.github.io/ringgrid/ringgrid/).
- **Python** — `pip install ringgrid`. See [`crates/ringgrid-py/README.md`](crates/ringgrid-py/README.md).
- **C / C++** — `vcpkg install ringgrid` (or CMake from source); a stable C ABI + header-only C++ wrapper. See [`crates/ringgrid-c/README.md`](crates/ringgrid-c/README.md).
- **CLI** — `cargo install ringgrid --features cli`; `ringgrid gen | gen-screen | detect | batch | example`. See the [CLI Guide](https://vitalyvorobyev.github.io/ringgrid/book/cli-guide.html).
- **WASM / npm** — `npm install @vitavision/ringgrid`; in-browser detection. Try the [live demo](https://vitalyvorobyev.github.io/ringgrid/demo/).

## Documentation

The full user guide — marker design, pipeline stages, math, configuration, and
target generation — is the [mdBook](https://vitalyvorobyev.github.io/ringgrid/book/).

Working on ringgrid itself (building from source, synthetic evaluation, generated
assets, benchmarks)? See [`docs/development.md`](docs/development.md). Pre-1.0
upgrade notes live in [`docs/migrations/`](docs/migrations/).

## Diligence Statement

This project is developed with AI coding assistants (`Codex` and `Claude Code`) as
implementation tools. Not every code path is manually line-reviewed by a human
before merge. The project author validates algorithmic behavior and numerical
results and enforces quality gates before release.
