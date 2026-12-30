# ringgrid-c

C ABI for [ringgrid](https://github.com/VitalyVorobyev/ringgrid) — a pure-Rust
detector for dense ring calibration targets. A flat, stable C surface plus a
header-only C++ convenience wrapper, distributed via CMake and vcpkg.

## Design

A flat C ABI over the Rust `Detector`. Targets, configs, lens models and
results cross as JSON strings, in the same form as in the Python and WASM
bindings; images are passed as a pointer to the caller's pixels.

- **Handle:** create a `RinggridDetector*` from a target JSON (optionally with a
  config), reuse it across images, and release it with `ringgrid_detector_free`.
- **Images:** every function that takes an image takes a `const RinggridImage *`:
  the pixel pointer, the size, the row stride in bytes (0 when rows are packed)
  and the pixel format (`RINGGRID_PIXEL_FORMAT_GRAY`, `_RGB` or `_RGBA`). The
  library reads the pixels only during the call.
- **One detection model:** the detection strategy is configuration, as in the
  Rust `DetectConfig`: `scale` selects `fixed`, `adaptive` or `tiers`, and
  `self_undistort` turns on lens self-calibration. The detect functions differ
  only in their inputs (a lens model) and outputs (diagnostics).
- **Errors:** every fallible call returns a `RinggridStatus`
  (`RINGGRID_STATUS_OK == 0`) and writes its payload to an out-parameter, which
  a failing call leaves untouched. After a failure,
  `ringgrid_last_error_message` says what went wrong in that call: the argument,
  the key, the value. The message is kept per thread. `ringgrid_status_str`
  describes the status code itself. A config value outside its range is reported
  by the call that sets the config, as `RINGGRID_STATUS_ERR_BAD_CONFIG`. Panics
  are caught at the boundary and reported as `RINGGRID_STATUS_ERR_PANIC`.
- **Ownership:** every `char*` written to a `char**` out-parameter is heap-owned
  by the caller — free it with `ringgrid_string_free`. The library owns the
  rest, so never free it: `ringgrid_status_str` returns a static string,
  `ringgrid_last_error_message` one that is valid until the next failing call on
  the thread, and `ringgrid_heatmap_data` a pointer borrowed from the handle,
  valid until the next `ringgrid_propose_with_heatmap` or
  `ringgrid_detector_free`.
- **ABI guard:** `ringgrid_abi_version()` should match the header's
  `RINGGRID_ABI_VERSION`; the C++ wrapper checks this automatically.

The C ABI in `include/ringgrid.h` is the source of truth. `include/ringgrid.hpp`
is a thin, header-only C++17 RAII layer over it: a move-only
`ringgrid::Detector`, a `ringgrid::ImageView`, `std::string` results, and a
`ringgrid::Error` exception whose `what()` is the error message.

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

Detection, mirroring the Rust `Detector`: `ringgrid_detect`,
`ringgrid_detect_with_mapper` (through a [lens model](#lens-model-json)) and
`ringgrid_detect_with_diagnostics` (its `lens_json` is NULL or a lens model; the
output is `{"result": ..., "diagnostics": ...}`).

Proposals: `ringgrid_propose_with_heatmap`, `ringgrid_heatmap_data` /
`_heatmap_width` / `_heatmap_height`.

Errors and memory: `ringgrid_last_error_message`, `ringgrid_status_str`,
`ringgrid_string_free`.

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
that form. A lens model or `self_undistort` needs the `fixed` mode, and so does
`ringgrid_propose_with_heatmap`; any other combination returns `RINGGRID_STATUS_ERR_DETECT`. `schemas/detect_config.json`
describes every field.

### Lens model JSON

`ringgrid_detect_with_mapper` and `ringgrid_detect_with_diagnostics` take a
pinhole camera with radial-tangential distortion (omitted distortion
coefficients are 0) or a division model:

```json
{ "kind": "camera",
  "intrinsics": { "fx": 900.0, "fy": 900.0, "cx": 640.0, "cy": 480.0 },
  "distortion": { "k1": -0.15, "k2": 0.05, "p1": 0.0, "p2": 0.0, "k3": 0.0 } }
{ "kind": "division", "lambda": -1e-7, "cx": 640.0, "cy": 480.0 }
```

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

`ringgrid_detect` writes a `DetectionResult` (homography and ellipses
omitted):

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
`"circle_refinement": "photometric"`, `center_source` is
`{"kind": "photometric", "cov": [[..]], "systematic_px": [..], "blur": {..}}`.

### Threads

The library is built with the `parallel` feature: one detection uses a Rayon
thread pool sized by the `RAYON_NUM_THREADS` environment variable (default: one
thread per core; set it before the first detection).

## Using it

### vcpkg (overlay port)

ringgrid is not in the vcpkg registry; install it with the overlay port in
this repository, pointing the port at a checkout with `RINGGRID_SOURCE_DIR`:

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
`RINGGRID_SOURCE_DIR`, the port fetches the source tarball of the release tag
`v<version>` from GitHub and verifies it against the `SHA512` in
`vcpkg/portfile.cmake`.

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

The installed prefix can be moved: the CMake package and the `pkg-config` file
locate the library relative to themselves, and the shared library is named
`@rpath/libringgrid_c.dylib` on macOS and `libringgrid_c.so` on Linux. CMake
sets the run path of the programs it links; others need the library's directory
on their run path.

### C example

```c
#include <stdint.h>
#include <stdio.h>

#include "ringgrid.h"

int print_markers(const uint8_t *pixels, uint32_t width, uint32_t height) {
    char *target = NULL;
    char *result = NULL;
    RinggridDetector *det = NULL;
    RinggridImage image = {
        .data = pixels, .width = width, .height = height,
        .format = RINGGRID_PIXEL_FORMAT_GRAY, /* .row_stride = 0: packed rows */
    };

    RinggridStatus st = ringgrid_default_target_json(&target);
    if (st == RINGGRID_STATUS_OK) {
        st = ringgrid_detector_new(target, &det);
    }
    if (st == RINGGRID_STATUS_OK) {
        st = ringgrid_detect(det, &image, &result);
    }
    if (st == RINGGRID_STATUS_OK) {
        puts(result); /* a DetectionResult JSON string */
    } else {
        fprintf(stderr, "ringgrid: %s\n", ringgrid_last_error_message());
    }
    ringgrid_string_free(result); /* NULL is a no-op */
    ringgrid_string_free(target);
    ringgrid_detector_free(det);
    return st == RINGGRID_STATUS_OK ? 0 : 1;
}
```

### C++ example

```cpp
#include <cstddef>
#include <cstdint>
#include <iostream>

#include "ringgrid.hpp"

void print_markers(const std::uint8_t* rgb, std::uint32_t width, std::uint32_t height,
                   std::size_t row_stride) {
    try {
        const ringgrid::ImageView image(rgb, width, height, ringgrid::PixelFormat::Rgb,
                                        row_stride);
        const ringgrid::Detector detector(ringgrid::default_target_json());
        std::cout << detector.detect(image) << "\n";

        // Adaptive scale search, chosen through the config:
        const auto adaptive = ringgrid::Detector::with_config(
            ringgrid::default_target_json(), R"({"scale": {"mode": "adaptive"}})");
        std::cout << adaptive.detect_with_diagnostics(image) << "\n";
    } catch (const ringgrid::Error& e) {
        std::cerr << "ringgrid: " << e.what() << "\n";
    }
}
```

Packed grayscale pixels need no more than `detector.detect({pixels, width, height})`.

See `examples/smoke.c` and `examples/example.cpp` for complete programs.
