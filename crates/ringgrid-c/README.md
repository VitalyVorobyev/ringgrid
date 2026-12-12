# ringgrid-c

C ABI for [ringgrid](https://github.com/VitalyVorobyev/ringgrid) — a pure-Rust
detector for dense ring calibration targets. A flat, stable C surface plus a
header-only C++ convenience wrapper, distributed via CMake and vcpkg.

## Design

A flat C ABI following the JSON-at-the-boundary convention of the Python and
WASM bindings: targets, configs, and results cross as JSON strings, and pixel
buffers as raw pointers. The surface is isomorphic to the WASM binding — one
long-lived detector handle, reused across images.

- **Handle:** create a `RinggridDetector*` from a target JSON (optionally with a
  config) and release it with `ringgrid_detector_free`.
- **One detection model:** the detection strategy is configuration, as in the
  Rust `DetectConfig`: `scale` selects `fixed`, `adaptive` or `tiers`, and
  `self_undistort` turns on lens self-calibration. The detect functions differ
  only in their inputs (a pixel mapper) and outputs (diagnostics).
- **Errors:** every fallible call returns a `RinggridStatus`
  (`RINGGRID_STATUS_OK == 0`) and writes its payload to an out-parameter.
  `ringgrid_status_str` describes a code. Panics are caught at the boundary and
  reported as `RINGGRID_STATUS_ERR_PANIC` (never unwound across FFI).
- **Ownership:** every `char*` written to a `char**` out-parameter is heap-owned
  by the caller — free it with `ringgrid_string_free`. `ringgrid_status_str`
  returns a static string (never free it). `ringgrid_heatmap_data` returns a
  pointer borrowed from the handle (never free it; invalidated by the next
  `propose`/`free`).
- **ABI guard:** `ringgrid_abi_version()` should match the header's
  `RINGGRID_ABI_VERSION`; the C++ wrapper checks this automatically.

The C ABI in `include/ringgrid.h` is the source of truth. `include/ringgrid.hpp`
is a thin, header-only C++17 RAII layer over it (move-only `ringgrid::Detector`,
`std::string` results, exceptions).

**Why a C ABI rather than a C++-first binding (such as the `cxx` crate):** a
flat `extern "C"` surface is the most stable and most widely consumable
contract, it is the easiest to keep semver-safe, and it packages cleanly for
CMake `find_package`, pkg-config, vcpkg and Conan alike. JSON at the boundary
keeps one serialization contract across the Python, WASM and C bindings, so
the C surface needs no mirrored struct layouts. The library builds as both a
`cdylib` and a `staticlib`.

## Surface

Lifecycle/config: `ringgrid_detector_new` / `_with_config` / `_config_json` /
`_update_config` / `_free`.

Detection (each with an `_rgba` variant), mirroring the Rust `Detector`:
`ringgrid_detect`, `ringgrid_detect_with_mapper` (a `MapperSpec` JSON) and
`ringgrid_detect_with_diagnostics` (its `mapper_json` is NULL or a
`MapperSpec`; the output is `{"result": ..., "diagnostics": ...}`).

Proposals: `ringgrid_propose_with_heatmap`, `ringgrid_heatmap_data` /
`_heatmap_width` / `_heatmap_height`.

Introspection: `ringgrid_version`, `ringgrid_abi_version`,
`ringgrid_default_target_json`, `ringgrid_rect_24x24_target_json`,
`ringgrid_default_config_json`, `ringgrid_scale_tiers_{four_tier_wide,two_tier_standard}_json`.

### Choosing the scale strategy

Pass a (possibly partial) `DetectConfig` JSON to `ringgrid_detector_with_config`,
or apply it to a live handle with `ringgrid_detector_update_config`; omitted
fields keep their defaults for the target:

```json
{ "scale": { "mode": "fixed", "diameter_min_px": 20.0, "diameter_max_px": 60.0 } }
{ "scale": { "mode": "adaptive", "hint_diameter_px": null } }
{ "scale": { "mode": "adaptive", "hint_diameter_px": 32.0 } }
{ "scale": { "mode": "tiers", "tiers": [
  { "prior": { "diameter_min_px": 14.0, "diameter_max_px": 42.0 } },
  { "prior": { "diameter_min_px": 36.0, "diameter_max_px": 100.0 } }
] } }
```

The `ringgrid_scale_tiers_*_json` presets return the `tiers` array in exactly
that form. A pixel mapper or `self_undistort` needs the `fixed` mode; any other
combination returns `RINGGRID_STATUS_ERR_DETECT`. `schemas/detect_config.json`
describes every field.

### Target JSON

**Targets are consumed, not authored, through this ABI.** Every detector
constructor takes target JSON (`ringgrid.target.v6`), and the two preset
accessors above cover the common cases; there is deliberately no C entry point
for composing a custom target. Author targets with the `ringgrid` CLI
(`ringgrid gen <recipe.toml>`) or the Rust/Python `TargetLayout` constructors,
then ship the emitted `target_spec.json` alongside your application and pass
its contents here.

A coded target's `coding` object may carry `code_period` (`k`, default `1`):
only cells whose lattice coordinates are both multiples of `k` from the first
cell carry a code, the rest are plain rings. Large boards stay within the
codebook this way (a 40×40 rect board codes 400 cells at `k = 2`):

```json
"coding": { "kind": "coded16", "ring_width_mm": 1.152, "code_period": 2 }
```

### Result JSON

`ringgrid_detect` writes a `DetectionResult` (0.20 shape; homography and
ellipses omitted):

```json
{
  "homography_frame": "image",
  "image_size": [720, 540],
  "board_frame": { "kind": "absolute", "complete": false },
  "detected_markers": [
    {
      "id": 56,
      "grid_coord": [-3, -3],
      "confidence": 0.46359202,
      "center": [633.761320148059, 334.343746998266],
      "board_xy_mm": [27.712814331054688, 48.0],
      "center_source": { "kind": "projective_center" }
    }
  ]
}
```

`board_frame` is absent when no marker was labeled. With
`"circle_refinement": "Photometric"`, `center_source` is
`{"kind": "photometric", "cov": [[..]], "systematic_px": [..], "blur": {..}}`.

### Threads

The library is built with the `parallel` feature: one detection uses a Rayon
thread pool sized by the `RAYON_NUM_THREADS` environment variable (default: one
thread per core; set it before the first detection).

## Using it

### vcpkg (overlay port)

Until ringgrid is in the upstream vcpkg registry, install from a local checkout
by pointing the port at this repository with `RINGGRID_SOURCE_DIR` (no published
tag or archive hash required):

```bash
RINGGRID_SOURCE_DIR="$(git rev-parse --show-toplevel)" \
  vcpkg install ringgrid --overlay-ports=crates/ringgrid-c/vcpkg
```

Then, in `CMakeLists.txt`:

```cmake
find_package(ringgrid CONFIG REQUIRED)
target_link_libraries(app PRIVATE ringgrid::ringgrid)
```

Building the port requires a Rust toolchain (`cargo`) on `PATH`. Without
`RINGGRID_SOURCE_DIR`, the port instead fetches the released source tarball for
tag `v<version>` from GitHub, verified against the `SHA512` committed in
`vcpkg/portfile.cmake` (kept current for the released version; regenerated on
each version bump). The overlay port is verified in CI (which sets
`RINGGRID_SOURCE_DIR`); upstream vcpkg-registry submission is tracked separately.

### CMake, from source

```bash
cmake -S crates/ringgrid-c -B build -DCMAKE_INSTALL_PREFIX=/your/prefix
cmake --build build
cmake --install build
# then: find_package(ringgrid CONFIG REQUIRED); link ringgrid::ringgrid
```

`RINGGRID_BUILD_SHARED=ON` selects the shared library (default is static; vcpkg
maps `VCPKG_LIBRARY_LINKAGE`). A `pkg-config` file (`ringgrid.pc`) is installed
for non-CMake consumers.

### C example

```c
#include "ringgrid.h"

char *target = NULL;
ringgrid_default_target_json(&target);
RinggridDetector *det = NULL;
ringgrid_detector_new(target, &det);
ringgrid_string_free(target);

char *result = NULL;
if (ringgrid_detect(det, pixels, width, height, &result) == RINGGRID_STATUS_OK) {
    /* result is a DetectionResult JSON string */
    ringgrid_string_free(result);
}
ringgrid_detector_free(det);
```

### C++ example

```cpp
#include "ringgrid.hpp"

ringgrid::Detector det(ringgrid::default_target_json());
std::string result = det.detect(pixels, width, height);  // throws ringgrid::Error on failure

// Adaptive scale search, chosen through the config:
auto adaptive = ringgrid::Detector::with_config(ringgrid::default_target_json(),
                                                R"({"scale": {"mode": "adaptive"}})");
std::string combined = adaptive.detect_with_diagnostics(pixels, width, height);
```

See `examples/smoke.c` and `examples/example.cpp` for complete programs.

## Regenerating the header

`include/ringgrid.h` is generated by cbindgen and committed; CI regenerates it
and fails on any diff.

```bash
cbindgen --config crates/ringgrid-c/cbindgen.toml \
         --output crates/ringgrid-c/include/ringgrid.h crates/ringgrid-c
```
