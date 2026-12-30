[![CI](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ringgrid.svg)](https://crates.io/crates/ringgrid)
[![PyPI](https://img.shields.io/pypi/v/ringgrid.svg)](https://pypi.org/project/ringgrid/)
[![npm](https://img.shields.io/npm/v/@vitavision/ringgrid.svg)](https://www.npmjs.com/package/@vitavision/ringgrid)
[![Docs](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/publish-docs.yml/badge.svg)](https://vitalyvorobyev.github.io/ringgrid/book/)
[![Security Audit](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/ringgrid/actions/workflows/audit.yml)

# ringgrid

`ringgrid` detects dense ring calibration targets: hex or rectangular lattices
of rings that are coded (16-sector IDs on every cell), sparse coded (IDs on
every k-th cell, plain rings between) or plain (anchored by origin dots or by
the complete board). It reports each marker's subpixel centre, lattice cell and
board position plus the board-to-image homography, and can refine each centre
with a photometric fit of the blurred printed pattern. It is pure Rust, with no
OpenCV, and ships as a Rust crate, a CLI, and Python, WebAssembly and C/C++
bindings.

![A sparse coded hex board in perspective with its detection overlay](book/src/assets/hero.png)

## Install

```bash
cargo add ringgrid                       # Rust library
cargo install ringgrid --features cli    # `ringgrid` CLI: generate targets, detect
pip install ringgrid                     # Python
npm install @vitavision/ringgrid         # JavaScript / WebAssembly
```

C and C++: a C ABI with a header-only C++ wrapper, built with CMake from source
or through the vcpkg overlay port in this repository; see
[`crates/ringgrid-c`](crates/ringgrid-c/README.md). The
[browser demo](https://vitavision.dev/labs/ringgrid/) needs no install.

## Quick start

Rust: load or build a target, make a `Detector`, detect.

```rust,no_run
use ringgrid::{Detector, TargetLayout};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The JSON spec `ringgrid gen` writes, or build one in code:
    // TargetLayout::coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152)?
    let target = TargetLayout::from_json_file(Path::new("board/target_spec.json"))?;
    let detector = Detector::new(target);

    let image = image::open("photo.png")?.to_luma8();
    let result = detector.detect(&image)?;
    for m in &result.detected_markers {
        // `id` on coded cells; `grid_coord` and `board_xy_mm` on every labelled cell.
        println!("{:?} {:?} at {:?}", m.id, m.grid_coord, m.center);
    }
    Ok(())
}
```

`Detector::new` runs one pass configured for markers 14–66 px across, which
detects rings of about 30–56 px reliably.
`DetectConfig::scale` selects a fixed size range
(`ScaleMode::fixed_diameter_px(32.0)`), an adaptive search for an unknown size
(`ScaleMode::Adaptive { hint_diameter_px: None }`) or explicit tiers.

CLI: write a target, print it, detect it.

```bash
ringgrid example --name hex_coded --out board.toml
ringgrid gen board.toml --out board      # target_spec.json + SVG, PNG, DXF
ringgrid detect --image photo.png --target board/target_spec.json --out det.json
```

Python:

```python
import ringgrid

target = ringgrid.TargetLayout.from_json("board/target_spec.json")
result = ringgrid.Detector.from_target(target).detect("photo.png")
for m in result.detected_markers:
    print(m.id, m.grid_coord, m.center)
```

## Targets

A marker is identified by its code, by origin dots, or by the board being seen
whole. Every lattice and coding combines, except codes with dots: codes already
fix the origin.

| Target | Rust constructor | Anchored by | Board frame | `ringgrid example` |
|---|---|---|---|---|
| coded hex / rect | `TargetLayout::coded_hex(..)`, `coded_rect(..)` | decoded IDs | absolute | `hex_coded`, `rect_coded` |
| sparse coded, period k | `coded_hex(..)?.with_code_period(k)`, `TargetLayout::coded(..)` | IDs of the coded cells; plain cells between them are labelled from the lattice | absolute | `hex_coded_k2`, `hex_coded_k3`, `rect_coded_k2`, `rect_coded_k3`, `rect_coded_k3_large` |
| plain with origin dots | `plain_hex(.., OriginDots::Auto)`, `plain_rect(..)` | the origin-dot triad | absolute | `hex_plain_dots`, `rect_plain_dots` |
| plain, no dots | `plain_hex(.., OriginDots::None)`, `plain_rect(..)` | the complete board | relative (up to lattice symmetry) | `hex_plain_nodots`, `rect_plain_nodots` |

The codebook holds 893 codewords (2180 with the extended profile). A sparse
target codes only every k-th cell along both lattice axes, so its capacity
grows with k²: a 40 × 40 rect board codes 400 cells at k = 2. A view of a
sparse board anchors once it shows about 3k × 3k cells (8–9 coded cells).
For a plain board without dots, gate on
`result.board_frame.is_some_and(|f| f.complete)`.

![Coded hex, sparse coded rect, plain hex and plain rect targets](book/src/assets/targets.png)

## Centre accuracy

The default estimator (`ProjectiveCenter`) starts from the fitted inner and
outer ellipses. Once the board pose is available, it fits one physical centre
to the brightness profiles of both rims. Each rim has its own perspective
offset. If the fit lacks support, the detector keeps the initial estimate.
`CircleRefinementMethod::Photometric`
fits each marker's pixels with a model of the blurred print (Gaussian PSF,
affine illumination, a local board-to-image map) and reports the centre with a
2 × 2 covariance (`m.photometric()`). Centre RMS / p95 in px over decoded
markers for each method, on synthetic 720 × 540 frames of the default hex
board (0.84 mm strokes, ≈ 33 px markers, tilts 0–30°, an illumination
gradient, a glare blob, contrast 80 grey levels, noise σ = 2).

| blur σ (px) | projective centre | photometric |
|---:|---:|---:|
| 0.8 | 0.020 / 0.031 | 0.008 / 0.015 |
| 1.5 | 0.037 / 0.055 | 0.013 / 0.022 |
| 3.0 | 0.168 / 0.323 | 0.038 / 0.067 |

Without glare the two methods have a similar RMS, and under lens distortion that
is not modelled the default is the more accurate one: see
[when photometric is worth it](https://vitalyvorobyev.github.io/ringgrid/book/photometric.html#when-it-is-worth-it).

![An enlarged coded and plain marker with fitted ellipses and the projective and photometric centres](book/src/assets/marker-zoom.png)

## Performance

On a 720 × 540 frame of the coded hex target, a fixed-scale pass took
31 ms with projective centres and 278 ms with photometric refinement
(median of 12 warmed runs, Apple M4 Pro, eight workers, release build).
The passes returned 102 and 110 markers respectively. The `parallel` cargo feature runs
proposal voting, scale tiers and photometric fits on rayon's thread pool
(`RAYON_NUM_THREADS` sets its size) with results identical to the sequential
build; it is on in the CLI, Python and C builds and off in the library default
and WebAssembly.

## Interfaces

- **Rust**: [`crates/ringgrid`](crates/ringgrid/README.md), the library.
- **CLI**: `ringgrid gen | gen-screen | detect | batch | example`, in the `ringgrid` crate behind the `cli` feature; run `ringgrid <command> --help`.
- **Python**: [`crates/ringgrid-py`](crates/ringgrid-py/README.md), NumPy in, typed results out.
- **JavaScript / WebAssembly**: [`crates/ringgrid-wasm`](crates/ringgrid-wasm/README.md), detection and target rendering in the browser.
- **C / C++**: [`crates/ringgrid-c`](crates/ringgrid-c/README.md), a stable C ABI, a C++17 wrapper, CMake and vcpkg packaging.

## Documentation

- [User guide](https://vitalyvorobyev.github.io/ringgrid/book/): marker design, target generation, the detection pipeline, configuration, output format.
- [API reference](https://vitalyvorobyev.github.io/ringgrid/ringgrid/) (rustdoc).
- Upgrading between releases: [`docs/migrations/`](docs/migrations/) and the [changelog](CHANGELOG.md).
- Working on ringgrid itself: [`docs/development.md`](docs/development.md).

## Diligence Statement

This project is developed with AI coding assistants (`Codex` and `Claude Code`) as
implementation tools. Not every code path is manually line-reviewed by a human
before merge. The project author validates algorithmic behavior and numerical
results and enforces quality gates before release.
