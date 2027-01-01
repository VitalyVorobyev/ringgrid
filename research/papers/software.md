# RingGrid for reproducible calibration observations across native and WebAssembly applications

*Software manuscript, draft 0.1*

## Summary

[RingGrid](https://github.com/VitalyVorobyev/ringgrid) detects ring targets on rectangular and hexagonal lattices. It supports plain rings, fully coded patterns and sparse layouts where only some cells carry an identity. A Rust core serves a command-line application, Python, WebAssembly with TypeScript declarations and a C interface with a C++ wrapper. We describe the observable contract between acquisition and calibration software and a preliminary cross-runtime test.

## Statement of need

A capture application may decide in a browser whether a partial view covers the edge of the sensor. An offline calibration program must subsequently recover the same board positions from the saved frame. Agreement in marker count can hide an origin error, a change in crop coordinates or a different interpretation of a missing code. The scientific need is to preserve the association between physical locations and image measurements, including the cases where that association cannot be made.

[Simittag](https://github.com/alfaoz/simittag) also spans multiple programming environments. [CCTag](https://github.com/alicevision/CCTag) provides a relevant circular-marker detector and [MMVII](https://github.com/micmac-V2/MMVII-UseCaseDataSet) illustrates a broader photogrammetric workflow. The comparison we propose concerns a specific task. Can two applications exchange a partially observed board, identify unresolved placements and reproduce the same calibration input? A platform checklist alone cannot answer it.

## Design and usage

The target definition ties physical dimensions to a lattice and an optional ID at each cell. The detector first proposes ring candidates using radial symmetry, then fits and decodes local features, establishes lattice and board coordinates and refines centres. Scale search can generate several competing results. The expensive photometric stage runs once on the final result. Keeping this decision inside the core gives the bindings a common processing order.

Consider a crop of a sparsely coded board. A ring can be visible and accurately centred without carrying a code. Once other codes establish the origin, the cell may contribute a physical coordinate. If the origin remains unresolved, a caller requiring absolute coordinates should withhold the view. A useful archive therefore preserves the target definition, scale settings, input pixel array, any crop transform and lens model, board-frame status and per-point coordinates. This is a recommended workflow. The detector alone cannot recover a discarded crop transform.

## Preliminary verification

We generated a 7 × 6 coded board, fixed the diameter range and passed the same grayscale pixels to three entry points. The CLI read a lossless PNG. Python and Node received the byte array. We compared output counts, ID sets and Euclidean centre differences against Python. The test also checks that Python IDs fall within a quarter diameter of their expected positions. The script uses a tolerance of 0.01 px across runtimes.

| Diameter, px | Tilt | Blur σ, px | Matching IDs | Maximum CLI difference, px | Maximum Wasm difference, px |
|---:|---:|---:|---:|---:|---:|
| 32 | 0° | 0.8 | 42 | 0 | 5.69 × 10⁻¹⁴ |
| 32 | 35° | 0.8 | 41 | 0 | 8.04 × 10⁻¹⁴ |
| 20 | 0° | 1.6 | 38 | 0 | 0 |
| 20 | 35° | 1.6 | 34 | 0 | 0 |

All 155 observations agreed within tolerance. The same IDs recur across frames. The CLI was built locally in release mode and the Python and Wasm builds were available locally as version 0.21.0. [Python harness](../math-review/parity.py), [TypeScript harness](../math-review/parity.mts), [results](../math-review/results/parity.txt). This small test does not establish full serialization equivalence, browser performance or accuracy on real targets.

## Reproducibility and remaining validation

Run `bash research/math-review/extended.sh --parity` from the repository root with the [documented prerequisites](../math-review/extended.md). For an archival release, rebuild all interfaces from one identified revision, record compiler and package versions and repeat from clean published installations. Publish redistributable fixtures with expected board status, cell coordinates, IDs, accepted and rejected outputs and numerical tolerances. Include empty images, unrelated boards, ambiguous crops, sparse layouts, raw pixels versus browser canvas conversions and lens distortion. Compare ordered lists as well as ID maps to expose duplicated or absent IDs.

Measure browser cold start, steady-state latency, memory and image conversion separately. Add C and C++ clients, a second processor architecture and a complete capture-to-calibration example. Document independent use, support channels, licensing, contributor roles and an archived software version before submission. The methodological manuscript owns claims about accuracy gains. The evidence needed here is whether independent users can reproduce and interpret the observations.

