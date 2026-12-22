# ringgrid WASM demo

Interactive browser demo for the [ringgrid](https://github.com/VitalyVorobyev/ringgrid)
dense coded ring calibration target detector. It runs the full detection
pipeline entirely in the browser via WebAssembly — no image ever leaves the
device.

The public demo is the
[ringgrid lab on vitavision.dev](https://vitavision.dev/labs/ringgrid/). The
page in this directory is not built or published. `samples/` and `samples.json`
are the sample images and target specs used by the CLI examples in
[`book/src/anchoring.md`](../src/anchoring.md).

## Files

| File | Role |
|------|------|
| `index.html` | Layout and controls |
| `styles.css` | Visual system |
| `app.js` | WASM driver + overlay rendering (ellipses, centers, decoded IDs) |
| `samples/`, `samples.json` | Sample images + captions, each carrying its own inline target spec |
| `favicon.svg` | Browser-tab icon |

Targets are **data-driven**: every entry in `samples.json` carries its own
`target` spec, so the gallery covers all six valid target combinations —
`{hex, rect}` × `{coded, plain}` × `{origin dots, no dots}` — without any
per-target WASM helper. The target `<select>` (used for uploads) is populated
from those specs at load time.

## What it shows

- **Sample gallery** — one bundled image per valid target combination (coded
  and plain, hex and rect, with and without origin dots), plus your own uploads.
- **Detection overlay** — outer/inner ellipse fits, decoded marker IDs or grid
  coordinates, and the recovered board origin/frame, drawn on a pixel-accurate
  canvas.
- **Result chips** — marker count, decoded IDs / labeled cells, homography,
  resolved origin frame, and the `board_complete` signal (the success criterion
  for plain, no-dots boards).

## Notes

- Single-page static app — no JS build step or bundler.
- `app.js` imports the WASM package from the relative path `./pkg/`.
