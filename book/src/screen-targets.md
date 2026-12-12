# Screen Targets

A target can be shown on a display (an e-reader, a monitor, a tablet) instead
of printed. `ringgrid gen-screen` and `TargetLayout::render_fitted_screen_target`
build a target for one specific screen: one image pixel per display pixel,
grey levels at every edge, and the largest grid that fits at the marker size
you ask for.

## Why not show the print PNG

The print PNG is binary (each pixel tested at one point, written 0 or 255) and
drawn half a pixel off the layout, a harmless board translation. Shown at a
display's native resolution it is a binary display raster. Simulated displays
(a coded hex marker with a 1.15 mm code band at 34 camera px per marker, blur
0.8 camera px, display pitch 0.4 and 0.6 camera px):

| Display raster | Projective RMS | Photometric RMS | Per-marker repeatable error |
|---|---|---|---|
| print (reference) | 0.117 px | 0.007 px | 0.003 px |
| 16 grey levels, area coverage | 0.121 / 0.124 px | 0.007 / 0.007 px | 0.002 / 0.002 px |
| binary | 0.120 / 0.131 px | 0.010 / 0.019 px | 0.008 / 0.018 px (2.5 / 5.7 µm) |

- With area-coverage grey output at 16 or more levels the display adds nothing:
  marker-to-marker error equals print (0.5–1.3 µm) from about 30 display px
  per marker up; 4 levels stay within 2.6 µm. A binary display adds 4–7 µm at
  an e-reader's pitch and needs 140–200 display px per marker to come within
  2 µm.
- The display barely affects decoding: grey output changes decode rates by at
  most 2 percentage points, binary output by at most 4, except binary output
  below about 45 display px per marker (a code band under 1.9 display px).
  What breaks decoding is camera blur against the narrow code band: a blur σ
  of 1.5–2 camera px removes most of the contrast of a band 0.8–1.3 camera px
  wide.
- Snapping marker centres to whole display pixels costs 63 µm, because the
  drawn positions then differ from the layout's.
- Projective centres carry their own 0.12 px bias and do not see the display;
  the gain needs `--refine photometric`.

The simulation does not model e-ink pixel gaps, the panel's grey response,
glare or what the reader software does to the image.

## How the fit works

`gen-screen` takes a template target (a recipe or a `target_spec.json`) and a
screen:

1. **Scale.** The template is scaled so its drawn outer diameter (outer ring
   plus stroke) equals `marker_diameter_mm`. Pitch, radii, code band and dot
   radius scale together; lattice kind, coding, codebook and `code_period` are
   kept.
2. **Search.** The usable area is the screen minus `margin_px` per edge. Of
   all grids of at least 2 × 2 whose drawn content fits, the one with the most
   markers wins (ties: the one filling its emptier axis more, then more rows).
   A coded grid never has more coded cells than its codebook.
3. **IDs.** Coded cells get sequential IDs. A template's explicit
   `id_assignment` is kept only when the fit lands on the template's own rows
   and columns; otherwise the command fails.
4. **Placement.** The content is centred on the screen; marker centres keep
   their exact, usually fractional, lattice positions.
5. **Rasterisation.** Each display pixel gets the ink fraction of its area
   (8 × 8 samples), as an 8-bit grey level; code-sector boundaries are
   integrated like ring edges. Coverage over the pixel's area has no
   half-pixel offset.

It writes three files:

| File | Contents |
|---|---|
| `target_screen.png` | `width_px` × `height_px`, 8-bit greyscale, for 1:1 display |
| `target_spec.json` | the fitted target in millimetres: pass it to the detector |
| `screen.json` | the options, the fit (`rows`, `columns`, `marker_count`), `drawn_marker_diameter_mm` / `_px`, `code_band_width_px` (coded) and `board_origin_px` |

A board point `(x_mm, y_mm)` is displayed at
`x_px = x_mm / pixel_pitch_mm + board_origin_px[0]` (likewise `y`), integer
pixel coordinates being pixel centres.

## How to use it

1. **Pixel pitch.** `pixel_pitch_mm` is one display pixel's physical size:
   `25.4 / ppi`, or better the measured active width divided by its pixel
   count. The spec's millimetres are only as right as this number.
2. **Resolution** in the orientation you will display, in native pixels.
3. **Marker diameter.** Keep markers at 30 display px or more (code band
   1.2 display px or more with the default proportions) on a grey-level
   display; a black-and-white display needs 45 px for decoding and 140–200 px
   for print-grade centres. On the camera side, keep the code band well above
   the blur.
4. **Display 1:1**: no viewer scaling, fit-to-screen, dithering or
   thresholding. A macro photo of the screen shows whether the viewer keeps
   the grey levels.
5. **Detect** against the fitted `target_spec.json`, with
   `--refine photometric` for the centre accuracy the grey raster keeps.

For an 825 × 1200 px e-reader at 150 ppi with the default marker size:

```console
$ ringgrid example --name hex_coded --out hex_coded.toml
$ ringgrid gen-screen hex_coded.toml --width-px 825 --height-px 1200 \
    --pixel-pitch-mm 0.16933333333333334 --marker-diameter-mm 10.752 --out out/inkpad-lite
wrote out/inkpad-lite/target_screen.png
wrote out/inkpad-lite/target_spec.json
wrote out/inkpad-lite/screen.json
152 markers (16 rows, up to 10 columns), diameter 10.7520 mm / 63.50 px
code band 2.65 display px wide
```

The same from Rust:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:screen}}
```

Failures are typed `ScreenTargetError`s: `NoFit` when not even a 2 × 2 grid
fits, `ExplicitIds` for the ID case above. Python and JavaScript take the
options as a dictionary / JSON object:

```python
screen = ringgrid.TargetLayout.default_hex().render_fitted_screen_target(
    {"width_px": 825, "height_px": 1200, "pixel_pitch_mm": 25.4 / 150, "marker_diameter_mm": 10.752}
)
open("target_screen.png", "wb").write(screen.png_bytes)
```

```js
const screen = render_fitted_screen_target_json(default_board_json(), JSON.stringify({
  width_px: 825, height_px: 1200, pixel_pitch_mm: 25.4 / 150, marker_diameter_mm: 10.752,
}));
// screen.png_bytes: Uint8Array, screen.json_text: string, screen.metadata: object
```
