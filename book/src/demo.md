# Interactive Demo

The interactive demo runs the full ringgrid detection pipeline in your browser
via WebAssembly — no image ever leaves your device. Choose a bundled sample —
one synthetic view of each dense target kind: hex and rect lattices, coded or
plain rings, plain with or without origin dots — or upload your own image, then
inspect the marker IDs or grid coordinates, the fitted ellipses, the board frame
(absolute or relative) and whether the whole board was found
(`board_frame.complete`), overlaid on the image.

<iframe
  id="ringgrid-demo"
  src="demo/index.html"
  style="width: 100%; height: 900px; border: 1px solid #ddd; border-radius: 4px;"
  loading="lazy">
</iframe>

<noscript>
The interactive demo requires JavaScript and WebAssembly support.
</noscript>

## Running locally

If the embedded demo above does not load, you can build and serve it locally:

```bash
# Build the WASM package and stage the demo into the book
bash book/build.sh

# Serve the built book
python3 -m http.server -d book/book

# Open the demo
open http://localhost:8000/demo/index.html
```

The demo source lives in `book/demo/` (see `book/demo/README.md`) — it is the
single canonical copy, staged by `book/build.sh` into the gitignored
`book/src/demo/` for both this embedded page and the standalone `/demo/`
deployment on GitHub Pages.

## Using the WASM package directly

The demo is a thin UI over the `@vitavision/ringgrid` npm package; its API is
summarised in [Interfaces](interfaces.md#webassembly).
