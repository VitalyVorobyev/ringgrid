# Quick Start

Generate a target, print it, photograph it, detect it, read the result.

## Install

```bash
cargo install ringgrid --features cli   # the `ringgrid` command
cargo add ringgrid                      # the Rust library
pip install ringgrid                    # the Python package
```

## 1. Generate a target

A *recipe* is a small TOML file describing a target. Start from a built-in
one and render it:

```console
$ ringgrid example --name hex_coded --out hex_coded.toml
wrote hex_coded -> hex_coded.toml
$ ringgrid gen hex_coded.toml --out ./out/hex
wrote ./out/hex/target_spec.json
wrote ./out/hex/target_print.svg
wrote ./out/hex/target_print.png
wrote ./out/hex/target_print.dxf
target: hex_coded — hex 15 rows x 14 cols, pitch 8.0 mm, coded, no origin dots
markers: 203
print size: 200.9 x 200.9 mm (fits A4)
png: 2373 x 2373 px @ 300 dpi
print at 100% scale, then verify the printed scale bar with a ruler
```

`target_spec.json` is what the detector reads; the SVG, PNG and DXF are for
printing and fabrication. Print the SVG at 100 % and check the scale bar with
a ruler ([Generate & Print](generate-and-print.md) has the details, and the
other built-in recipes).

## 2. Detect from the command line

```console
$ ringgrid detect --image photo.png --target ./out/hex/target_spec.json --out result.json
```

Run on the repository's test image (`testdata/target_3_split_00.png`, a
720 × 540 view of a hex board with 0.8 mm ring strokes):

```console
$ ringgrid detect --image testdata/target_3_split_00.png \
    --target testdata/board_ringgrid.json --out result.json
detected 114 markers (114 decoded), board INCOMPLETE -> result.json
```

`result.json` starts like this (one of the 114 markers shown, arrays put on
one line):

```json
{
  "detected_markers": [
    {
      "id": 59,
      "grid_coord": [0, -3],
      "confidence": 0.45136762,
      "center": [462.42459147152925, 341.93571118218273],
      "board_xy_mm": [69.28203582763672, 48.0],
      "ellipse_outer": { "cx": 462.27083996889024, "cy": 341.93035585422894,
                         "a": 23.01276449172983, "b": 22.13696649934701,
                         "angle": 0.16539306941307896 },
      "ellipse_inner": { "cx": 462.36314613736704, "cy": 341.8775899417541,
                         "a": 10.759421650425047, "b": 10.37595063534042,
                         "angle": 0.014759086863202153 },
      "center_source": { "kind": "projective_center" }
    }
  ],
  "homography_frame": "image",
  "image_size": [720, 540],
  "homography": [[-4.392498393812122, 0.20320838676335065, 777.7508261765007],
                 [0.14144834291754846, -3.8810827289983982, 534.3574488621572],
                 [-3.687120492339862e-06, 0.0010318619674641945, 1.0]],
  "board_frame": { "kind": "absolute", "complete": false }
}
```

- `center` is the marker centre in image pixels, `board_xy_mm` the centre of
  its cell on the board, `grid_coord` the cell, `id` the cell's codeword.
- `board_frame.kind` is `absolute`: the labels and millimetres are on the
  physical board. `complete` is `false` because only part of the board is in
  view.
- Without `--marker-diameter`, `ringgrid detect` searches for the marker
  size itself (the adaptive scale mode). Pass `--marker-diameter <px>` when
  you know the outer diameter in pixels: one pass at that size is faster.

## 3. Detect from Rust

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_detect.rs:detect}}
```

`Detector::new` uses the default configuration: one pass configured for
markers 14–66 px across, which detects rings of about 30–56 px reliably. Then
read the result:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_detect.rs:read}}
```

and collect the correspondences for a calibration:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_detect.rs:correspondences}}
```

The complete program is
[`examples/book_detect.rs`](https://github.com/VitalyVorobyev/ringgrid/blob/main/crates/ringgrid/examples/book_detect.rs)
(`cargo run --example book_detect -- <target_spec.json> <image>`).

## 4. Detect from Python

```python
import ringgrid

target = ringgrid.TargetLayout.from_json("out/hex/target_spec.json")
detector = ringgrid.Detector(ringgrid.DetectConfig(target))
result = detector.detect("photo.png")  # a path or a uint8 numpy array: gray, RGB or RGBA

if result.board_frame is not None:
    print(result.board_frame.kind, result.board_frame.complete)
for m in result.detected_markers:
    print(m.id, m.grid_coord, m.center, m.board_xy_mm)
```

## Next

- [Targets](targets.md): which target to print.
- [Configuration & Tuning](configuration.md): scale modes and the knobs that
  matter.
- [Output Reference](output.md): every field of the result.
