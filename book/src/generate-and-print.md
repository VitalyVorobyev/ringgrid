# Generate & Print

Generating a target writes four files: `target_spec.json` (the detector's
input), a printable SVG and PNG, and a DXF (2D CAD in millimetres) for laser or
CNC work. Printing is the step that can silently break the geometry the
detector assumes, so this page ends with how to print and check it.

## Recipes

`ringgrid gen` reads a *recipe*, a TOML (or JSON) file. The built-in
`hex_coded` recipe, as `ringgrid example --name hex_coded` prints it:

```toml
name = "hex_coded"
coding = { kind = "coded" }   # add codebook_profile = "extended" for >893 cells
fiducials = "none"      # coded markers must not use origin dots

[lattice]
kind = "hex"
rows = 15
long_row_cols = 14
pitch_mm = 8.0

[marker]
outer_radius_mm = 4.8
inner_radius_mm = 3.2
ring_width_mm = 1.152   # required for coded markers

[render]
dpi = 300
formats = ["json", "svg", "png", "dxf"]

# Sheet the target prints on. Omit for a square page fitted to the content;
# set `size` to place it on real paper, e.g. `size = { kind = "a4" }`.
[render.page]
margin_mm = 5.0
```

| Key | Values |
|---|---|
| `name` | target name, carried into `target_spec.json` |
| `coding` | `{ kind = "plain" }` or `{ kind = "coded", codebook_profile = "base" \| "extended", code_period = k }` |
| `fiducials` | `"none"`, `"auto"` or `{ dot_radius_mm = r }` (plain targets only) |
| `[lattice]` | `kind = "hex"` with `rows`, `long_row_cols`, `pitch_mm`; or `kind = "rect"` with `rows`, `cols`, `pitch_mm` |
| `[marker]` | `outer_radius_mm`, `inner_radius_mm`; `ring_width_mm` for coded markers |
| `[render]` | `dpi`, `formats` (`json`, `svg`, `png`, `dxf`), `scale_bar` (default `true`) |
| `[render.page]` | `size` (`{ kind = "a4" }`, `{ kind = "letter" }`, `{ kind = "custom", width_mm, height_mm }`; omitted: a square page fitted to the content), `orientation` (`"portrait"`, `"landscape"`), `margin_mm` |

Top-level keys (`name`, `coding`, `fiducials`) must come before the first
table, as TOML requires.

The built-in recipes, listed by `ringgrid example --list`:

| Recipe | Target |
|---|---|
| `hex_coded`, `rect_coded` | coded hex 15 × 14 (203 markers), coded rect 20 × 20 |
| `hex_coded_k2`, `hex_coded_k3`, `rect_coded_k2`, `rect_coded_k3` | the same boards, sparse with `code_period` 2 and 3 |
| `rect_coded_k3_large` | rect 100 × 100, `extended`, k = 3: 10 000 markers, 1 156 coded |
| `hex_plain_dots`, `rect_plain_dots` | plain hex 15 × 14, plain rect 24 × 24, with origin dots |
| `hex_plain_nodots`, `rect_plain_nodots` | the same, without dots |

```bash
ringgrid example --name rect_plain_dots --out rect_plain_dots.toml
ringgrid gen rect_plain_dots.toml --out ./out/rect
```

`gen` flags override the recipe (`--name`, `--pitch-mm`, `--dpi`,
`--margin-mm`, `--formats`, `--basename`); see [Interfaces](interfaces.md#ringgrid-gen).
`ringgrid detect --target` also accepts a recipe directly.

## From code

The Rust writers produce the same files from a `TargetLayout`
([building one](targets.md#building-a-target-in-code)):

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:write}}
```

To place the target on real paper:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:page}}
```

`render_target_svg`, `render_target_png`, `render_target_dxf` and
`render_target_artifacts` (all four in memory) return the content instead of
writing files and work without the `fs` feature. In Python:

```python
import ringgrid

rect = ringgrid.TargetLayout.plain_rect(14.0, 24, 24, 5.6, 2.8, dots=True)
rect.write_svg("rect.svg", margin_mm=5.0)
rect.write_png("rect.png", dpi=600.0)
rect.write_dxf("rect.dxf")
open("target_spec.json", "w").write(rect.to_spec_json())
```

## Size the target for the camera

Detection works on the marker's outer diameter in pixels. For a camera of
focal length `f_px` (pixels) at distance `Z_mm`:

```text
diameter_px ≈ 2 · outer_radius_mm · f_px / Z_mm
```

A 2000 px focal length at 800 mm with `outer_radius_mm = 5.6` gives 28 px.
The default single-pass detection finds rings of about 30–56 px; outside
that, set the scale ([Configuration](configuration.md#scale)). For coded targets the code
band between the rings must also stay wider than the camera blur: on the
default marker it is 0.448 mm, 1/24 of the drawn diameter, so about 1.3 px on
a 30 px marker. Decide this before printing: shrinking a board later
means a new print.

## Check that it fits the paper

`gen` reports the physical size:

```console
$ ringgrid gen rect_plain_dots.toml --out ./out/rect
...
target: rect_plain_dots — rect 24x24, pitch 14.0 mm, plain, 3 origin dots
markers: 576
print size: 351.2 x 351.2 mm (exceeds A3 297x420 mm — use a plotter or tile the print)
png: 4148 x 4148 px @ 300 dpi
print at 100% scale, then verify the printed scale bar with a ruler
```

From code, `TargetLayout::page_size_mm(&options)` returns the same figure
before anything is rendered. To shrink a board, remove rows and columns first:
a smaller pitch forces smaller markers.

## Print at 100 % and verify

- **Print the SVG.** It is resolution-independent; the PNG is only as good as
  its `dpi`.
- **Turn off every scaling option** ("fit to page", "shrink oversized
  pages"): they are the most common cause of a wrong-scale target.
- **Matte paper.** Glossy paper's highlights wash out ring contrast.
- **Measure the scale bar.** Every SVG and PNG carries one in a strip below
  the board (unless `scale_bar = false`): a bar with ticks and its true length
  printed beside it. If it reads `100 mm` and measures 97 mm, every detected
  millimetre is 3 % off. Reprint; do not edit the spec to match a bad print.

## Mount it flat

The homography assumes a plane. Mount the sheet on a rigid, stable backing
(aluminium composite, glass, thick acrylic), glued over its whole surface,
not taped at the corners. Do not fold or roll it.

## Keep the spec that was printed

Nothing in the image ties a photo to its `target_spec.json`. A spec
regenerated with a different pitch or radius detects happily and returns
plausible, wrong millimetres. Keep the spec with the board, under version
control, and give each printed target a distinct `name`.

## Check the detection

For a plain target with dots, `board_frame.kind` is `absolute` once the dots
are read. If it stays `relative_canonical`, the usual causes are: the dots out
of view or cut by the image border, fewer than four labelled rings around
them, too little contrast at the dots, or a dark speck in a neighbouring gap
that forms a second, equally good triad.
