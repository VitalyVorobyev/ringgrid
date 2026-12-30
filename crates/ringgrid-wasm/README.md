# ringgrid-wasm

WebAssembly bindings for [ringgrid](https://github.com/VitalyVorobyev/ringgrid) — a pure-Rust detector for dense ring calibration targets on hex or rectangular lattices (coded 16-sector, sparse coded or plain rings).

## Install

The published package is [`@vitavision/ringgrid`](https://www.npmjs.com/package/@vitavision/ringgrid):

```bash
npm install @vitavision/ringgrid
```

```js
import init, { RinggridDetector, default_target_json } from "@vitavision/ringgrid";

await init();                                   // load the wasm module
const detector = new RinggridDetector(default_target_json());
const json = detector.detect_rgba(imageData.data, imageData.width, imageData.height);
const result = JSON.parse(json);                // a DetectionResult
```

## Demo

The [ringgrid lab on vitavision.dev](https://vitavision.dev/labs/ringgrid/)
runs this package in the browser. Its workbench button opens an editor with the
ring-grid detector and a sample board image selected; run it there, or on your
own image, to see marker centres and labels drawn over the image.

## Usage

```js
import init, {
  RinggridDetector,
  default_target_json,
  rect_24x24_target_json,
  default_config_json,
  scale_tiers_two_tier_standard_json,
} from "@vitavision/ringgrid";

await init();

// The constructor accepts any `ringgrid.target.v6` JSON: default_target_json()
// for the classic coded hex target, rect_24x24_target_json() for the 24×24
// plain rect target, or your own TargetLayout JSON.
const targetJson = default_target_json();
const detector = new RinggridDetector(targetJson);

// From canvas ImageData (RGBA)
const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
const resultJson = detector.detect_rgba(imageData.data, canvas.width, canvas.height);
const result = JSON.parse(resultJson);

console.log(`Found ${result.detected_markers.length} markers`);
for (const m of result.detected_markers) {
    // Coded targets key markers by `id`; plain targets by `grid_coord`.
    const key = m.id ?? `cell ${m.grid_coord}`;
    console.log(`  Marker ${key} at (${m.center[0].toFixed(1)}, ${m.center[1].toFixed(1)})`);
}
```

Every function that can fail throws an `Error`; its `message` names the argument,
key or value at fault, for example a config value outside its allowed range.

### Choosing the scale strategy

The detection strategy is configuration, as in the Rust `DetectConfig`: the
config's `scale` selects `fixed` (one pass for a marker-diameter range, the
default prior 14-66 px, reliable for rings of about 30-56 px), `adaptive` (a search for an unknown size, optionally around a
hint) or `tiers` (an explicit multi-scale tier set). `detect` runs whichever is
configured.

```js
// A partial config: omitted fields keep their defaults for this target.
const adaptive = RinggridDetector.with_config(targetJson, JSON.stringify({
  scale: { mode: "adaptive", hint_diameter_px: null },
}));
const result = JSON.parse(adaptive.detect_rgba(imageData.data, imageData.width, imageData.height));

// Switch an existing detector to a known marker size...
detector.update_config(JSON.stringify({
  scale: { mode: "fixed", diameter_min_px: 30, diameter_max_px: 34 },
}));
// ...or to an explicit tier set (the presets return the `tiers` array).
detector.update_config(JSON.stringify({
  scale: { mode: "tiers", tiers: JSON.parse(scale_tiers_two_tier_standard_json()) },
}));
```

### Known lens

With a calibrated camera, pass the lens model and detection runs in undistorted
pixels. The config needs the `fixed` scale mode (the default) and no
`self_undistort`.

```js
const lens = JSON.stringify({
  kind: "camera",
  intrinsics: { fx: 900, fy: 900, cx: 640, cy: 480 },
  distortion: { k1: -0.15, k2: 0.05, p1: 0, p2: 0, k3: 0 },   // omitted: 0
});
// or a division model: { kind: "division", lambda: -1e-7, cx: 640, cy: 480 }
const mapped = JSON.parse(
  detector.detect_with_mapper_rgba(imageData.data, imageData.width, imageData.height, lens),
);
```

`center` stays in image pixels; `center_mapped` and `homography` are in
undistorted pixels (`homography_frame` is `"working"`).

### Custom config

```js
// Get the default config, modify it, create detector with full config control
const config = JSON.parse(default_config_json(targetJson));
// Stage tuning nests under `advanced`; top-level keys are the headline knobs.
config.advanced.completion.enable = false;
config.scale = { mode: "fixed", diameter_min_px: 20, diameter_max_px: 80 };
const tuned = RinggridDetector.with_config(targetJson, JSON.stringify(config));

// Or apply a partial overlay to an existing detector
tuned.update_config(JSON.stringify({ advanced: { completion: { enable: true } } }));
```

### Sparse coded targets

`coded_hex_target_json` and `coded_rect_target_json` take an optional last
argument, `code_period` (`k`, default 1): only every `k`-th cell along both
lattice axes carries a code, the rest are plain rings, so large boards stay
within the codebook.

```js
// 40 × 40 = 1600 cells would exceed the 893-word codebook; k = 2 codes 400.
const sparse = coded_rect_target_json(14.0, 40, 40, 4.8, 3.2, 1.152, 2);
```

### Threads

The WebAssembly build is single-threaded (the `parallel` feature, and with it
`RAYON_NUM_THREADS`, applies to the Python and C bindings only); run detection
in a Web Worker to keep the page responsive.

### JSON Schemas

The npm package ships JSON Schemas (draft 2020-12) for the JSON the API takes,
so a schema-driven form can edit it. Each field carries its description, unit
(`x-unit`: `px`, `mm`, `rad`, `dpi`) and enforced bounds.

| File | Describes |
|------|-----------|
| `schemas/detect_config.json` | the detector config (`with_config`, `update_config` overlays, `config_json()`) |
| `schemas/target_spec.json` | target JSON (`default_target_json()`, the `*_target_json` builders, any `target_json` argument) |
| `schemas/target_render_options.json` | the `options_json` of `render_target_bundle` / `target_page_size_mm` |

```js
import detectConfigSchema from "@vitavision/ringgrid/schemas/detect_config.json" with { type: "json" };
```

Fields derived from `scale` and the target (proposal radii, edge-sampling
radii, code-band ratio, ...) are marked `readOnly`: the library
overwrites them whenever a config is loaded, so a form should not offer them as
inputs.

`x-unit` is an annotation keyword; a validator in strict mode must be told about
it (Ajv: `ajv.addVocabulary(["x-unit"])`).

The detector config's defaults depend on the target (scale- and geometry-coupled
values are derived from it), so seed a form from `default_config_json(target_json)`
rather than from the defaults embedded in the schema. The target schema covers
the `ringgrid.target.v6` form, the only schema the loaders accept.

## API

### `RinggridDetector`

#### Constructors

| Method | Input | Output |
|--------|-------|--------|
| `new(target_json)` | Target JSON string | `RinggridDetector` |
| `with_config(target_json, config_json)` | Target + config JSON (partial or full) | `RinggridDetector` |

#### Config access

| Method | Input | Output |
|--------|-------|--------|
| `config_json()` | — | Full config JSON string |
| `update_config(overlay_json)` | Partial config JSON | — (mutates detector) |

#### Detection

| Method | Output |
|--------|--------|
| `detect(pixels, w, h)` | JSON `DetectionResult` |
| `detect_with_mapper(pixels, w, h, lens_json)` | JSON `DetectionResult`, detected through a lens model |
| `detect_with_diagnostics(pixels, w, h, lens_json?)` | JSON `{ result, diagnostics }` |

`pixels` is a `Uint8Array` or `Uint8ClampedArray` with one gray byte per pixel.
Each method has a variant for RGBA pixels, such as the `data` of a canvas
`ImageData`: `detect_rgba`, `detect_with_mapper_rgba`,
`detect_with_diagnostics_rgba`. Alpha is ignored.

Every method runs the configured `scale` mode and `self_undistort`.

#### Proposals

| Method | Input | Output |
|--------|-------|--------|
| `propose_with_heatmap(pixels, w, h)` | Grayscale pixels | JSON `{ image_size, proposals }` |
| `propose_with_heatmap_rgba(pixels, w, h)` | RGBA pixels | JSON `{ image_size, proposals }` |
| `heatmap_f32()` | — | `Float32Array` (row-major) |
| `heatmap_width()` / `heatmap_height()` | — | `number` |

Proposals need the `fixed` scale mode.

### Free functions

| Function | Output |
|----------|--------|
| `default_target_json()` | Classic coded hex target JSON string |
| `rect_24x24_target_json()` | 24×24 plain rect target JSON string (with origin dots) |
| `coded_hex_target_json(pitch_mm, rows, long_row_cols, outer_mm, inner_mm, ring_mm, code_period?)` | Coded hex target JSON |
| `coded_rect_target_json(pitch_mm, rows, cols, outer_mm, inner_mm, ring_mm, code_period?)` | Coded rect target JSON |
| `plain_hex_target_json(pitch_mm, rows, long_row_cols, outer_mm, inner_mm, origin_dots)` | Plain hex target JSON |
| `plain_rect_target_json(pitch_mm, rows, cols, outer_mm, inner_mm, origin_dots)` | Plain rect target JSON |
| `canonical_target_spec_json(target_json)` | Validate a v6 spec and re-serialize it in canonical form |
| `target_fiducial_dots_mm(target_json)` | Origin-dot centers in board mm, as JSON `[x, y]` pairs |
| `render_target_bundle(target_json, options_json)` | `TargetBundle` — see [Target rendering](#target-rendering) |
| `render_fitted_screen_target(target_json, options_json)` | `ScreenTargetBundle` — see [Screen targets](#screen-targets) |
| `target_page_size_mm(target_json, options_json)` | JSON `[width_mm, height_mm]` of the printed page |
| `default_config_json(target_json)` | Default detection config for a target |
| `scale_tiers_four_tier_wide_json()` | Four-tier preset (8-220 px): the `tiers` array of a `tiers` scale |
| `scale_tiers_two_tier_standard_json()` | Two-tier preset (rings of about 20-66 px), same form |
| `init_panic_hook()` | Route Rust panics to `console.error` (call once, before anything else) |
| `version()` | Package version string |

## Target rendering

`render_target_bundle` returns every printable form of a target in one
call, so a browser application does not need its own generator:

```js
import init, { coded_hex_target_json, render_target_bundle } from "@vitavision/ringgrid";

await init();
const targetJson = coded_hex_target_json(8.0, 15, 14, 4.8, 3.2, 1.152);

const bundle = render_target_bundle(targetJson, JSON.stringify({
  page: { size: { kind: "a4" }, orientation: "landscape", margin_mm: 10 },
  include_scale_bar: true,
  png_dpi: 300,
}));

// bundle.json_text : canonical `ringgrid.target.v6` spec (string)
// bundle.svg_text  : printable SVG (string)
// bundle.png_bytes : printable PNG (Uint8Array, `pHYs` set from png_dpi)
// bundle.dxf_text  : fabrication DXF in board-frame millimeters (string)
document.querySelector("#preview").innerHTML = bundle.svg_text;
```

Pass `"{}"` for the defaults: a square page fitted to the target, a scale bar,
and 300 dpi. `page.size.kind` is `"fit_content"` (the default), `"a4"`,
`"letter"`, or `"custom"` with `width_mm` / `height_mm`. Rendering throws when
the target does not fit the requested page — call `target_page_size_mm` first if
you want to check without rendering.

**Who draws the scale bar.** With `include_scale_bar` (the default) ringgrid
draws it into the SVG and PNG. An application that draws its own scale line must
pass `false`, or the print carries two. The DXF never carries a scale bar or any
other page furniture — it is board-frame millimeters for fabrication — so there
the application's own line is the only one.

### Screen targets

Use `render_fitted_screen_target` to fit rows and columns at a specified
drawn marker diameter. Pass native `width_px` and `height_px`,
`pixel_pitch_mm`, `marker_diameter_mm`, and optional `margin_px` (default 8).
The returned `png_bytes` are for 1:1 display. Load `json_text` into the
detector and use `metadata` for the fit and board-to-screen placement.

## Output format

Detection results are returned as JSON strings matching the Rust `DetectionResult` type
(homography and ellipses omitted here):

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

Key fields:
- `detected_markers[].id` — codebook index on coded targets; `null` on plain targets
- `detected_markers[].grid_coord` — lattice coordinate (`[q, r]` hex, `[col, row]` rect), centered on cell `(0, 0)`; the marker key on plain targets
- `board_frame` — present when markers were labeled: `kind` is `absolute` (origin-anchored) or `relative_canonical` (plain target with no resolved origin), `complete` whether every target cell was found
- `detected_markers[].center` — `[x, y]` pixel coordinates
- `detected_markers[].confidence` — detection confidence (0-1)
- `detected_markers[].center_source` — the centre estimator, tagged by `kind` (`outer_ellipse`, `projective_center`, `photometric`); a photometric centre also carries `cov`, `systematic_px` (when determined) and `blur`
- `detected_markers[].ellipse_outer` / `ellipse_inner` — fitted ellipse parameters (`{cx, cy, a, b, angle}`)
- `homography` — 3x3 board-to-image homography matrix (if available)

Fit and decode metrics, edge points and RANSAC statistics are diagnostics:
`detect_with_diagnostics` returns them as `{ result, diagnostics }`, with
`diagnostics.markers` aligned 1:1 with `result.detected_markers`.

Heatmap is a row-major `Float32Array` of size `width * height`, representing the RSD vote accumulator.

## Config format

The config JSON contains all tunable detection parameters. Key fields for common tuning:

```json
{
  "scale": { "mode": "fixed", "diameter_min_px": 14.0, "diameter_max_px": 66.0 },
  "circle_refinement": "projective_center",
  "self_undistort": null,
  "advanced": {
    "completion": { "enable": true, "reproj_gate_px": 3.0 },
    "proposal_downscale": "off",
    "id_correction": { "enable": true }
  }
}
```

`scale` also takes `{"mode": "adaptive", "hint_diameter_px": null}` or
`{"mode": "tiers", "tiers": [{"prior": {"diameter_min_px": 14.0, "diameter_max_px": 42.0}}, ...]}`.
Use `default_config_json(target_json)` to get the full config with all defaults, then modify the fields you need. Pass partial JSON to `with_config()` or `update_config()` to change only specific fields.
