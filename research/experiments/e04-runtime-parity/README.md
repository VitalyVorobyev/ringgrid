# E04: do the runtimes agree?

    Claim: background
    Status: diagnostic
    Commit: 732a2fe8

## Question

The Rust CLI, the Python package and the WebAssembly package call the same core. Do they return the same IDs and centres
for the same pixels?

## Method

[parity.py](parity.py) renders four synthetic views of a 42-marker board. The same 8-bit array goes to Python directly, to
the Rust CLI through a lossless gray PNG, and to WebAssembly under Node through [parity.mts](parity.mts). All three get the
same target and scale; everything else is default. The script compares the number of markers, the set of IDs and the centres,
and fails if a centre differs by 0.01 px or more.

## Result

| D, px | Tilt | σ, px | IDs in common | Largest difference, CLI, px | Largest difference, WebAssembly, px |
|---:|---:|---:|---:|---:|---:|
| 32 | 0° | 0.8 | 42 | 0 | 5.7 × 10⁻¹⁴ |
| 32 | 35° | 0.8 | 41 | 0 | 8.0 × 10⁻¹⁴ |
| 20 | 0° | 1.6 | 38 | 0 | 0 |
| 20 | 35° | 1.6 | 34 | 0 | 0 |

Differences are measured from the Python centres. Recorded output: [parity.txt](parity.txt).

## Limits

- Four frames and 155 observations of the same codes: agreement on these inputs, not a proof for all.
- The JSON results are not compared as a whole, only the count, IDs and centres.
- No browser, RGBA input, C interface or other processor took part. All runs were on one Mac.
- The CLI was built from the checkout. The Python extension and the WebAssembly package were existing local builds of
  0.21.0. For a publication, build every runtime from one commit and also test the published packages from a clean install.

## Reproduce

Needs Node with support for `.mts` files (24.20.0 was used), and the three builds:

```sh
cargo build --locked --release --features cli -p ringgrid --bin ringgrid
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
wasm-pack build crates/ringgrid-wasm --target web --release
.venv/bin/python research/experiments/e04-runtime-parity/parity.py    # seconds; --smoke for one scene
```

Rerun on 2027-01-01 after the move, with the existing builds and without rebuilding them: output identical to the recorded
one.
