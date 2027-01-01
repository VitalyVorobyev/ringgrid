# Development guide

Setup, commands, tools and generated files. The rules that code has to follow are in [`CLAUDE.md`](../CLAUDE.md).

## Setup

Rust edition 2024, MSRV 1.91. Python tooling uses `uv` with a virtualenv at `.venv`:

```sh
uv venv .venv
uv pip install --python .venv/bin/python maturin numpy matplotlib pillow pytest mypy
VIRTUAL_ENV=$PWD/.venv .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
```

`VIRTUAL_ENV` must point at `.venv`, or maturin installs into the system Python. The install points at the checkout it
was run in: after building from another worktree, run it again here.

Other tools: `mdbook` (book), `wasm-pack` and Node (WebAssembly), `cbindgen` and CMake (C).

## Checks

```sh
tools/ci/check.sh [rust] [docs] [python] [wasm] [c] [gate] [all]    # no argument: rust docs
```

One line per step; the full output of each is in `tools/out/check/<step>.txt`. Only CI covers the Linux and Windows
builds, the moved CMake package with its consumer, and the vcpkg ports.

- **Golden snapshots** (`crates/ringgrid/tests/golden_entry_points.rs`) pin the output of every detection mode, byte for
  byte, in release builds. They are kept per platform because the math libraries differ in the last bits and detection
  amplifies that. After explaining a change, bless macOS with
  `RINGGRID_BLESS=1 cargo test --release -p ringgrid --all-features --test golden_entry_points`. For Linux, download the
  `golden-actual-ubuntu-latest` artifact of the failing CI job, compare it with the recorded files, and copy it to
  `crates/ringgrid/tests/fixtures/golden/x86_64-linux/`.
- **Guardrails** (`tools/ci/maintainability_guardrails.py`): no new `allow(dead_code)` or
  `allow(clippy::too_many_arguments)`, no function over 120 lines in the hot modules, no public item without rustdoc.
  Split the function or write the doc; do not add to `tools/ci/maintainability_baseline.json`.
  `--check-user-docs` keeps developer references and version history out of the user docs, `--check-doc-links` finds dead
  links and missing files.
- **Research wiki** (`research/check.py`): links, experiment headers, and an index that lists every experiment and question.
- **Regression gate and precision sweep**: the `/regression-gate` skill.

## Running the detector

```sh
# Published CLI: adaptive scale search unless --marker-diameter is given
cargo run --release -p ringgrid --features cli --bin ringgrid -- detect \
  --image testdata/target_3_split_00.png --target testdata/board_ringgrid.json --out /tmp/det.json
# Dev CLI: one fixed scale prior, camera flags, `bench`, codebook and board inspection
cargo run --release -p ringgrid-cli --bin ringgrid-dev -- detect \
  --image <png> --target <json> --out <json> --marker-diameter 32
```

`--refine {none,projective-center,photometric}` works on both. `RUST_LOG=debug` logs to stderr. Library examples:
`crates/ringgrid/examples/`.

## Tools

| script in `tools/` | purpose |
|---|---|
| `gen_synth_target.py`, `gen_synth.py` | synthetic datasets with ground truth: any target / coded hex |
| `run_synth_eval.py`, `score_detect.py` | generate, detect, score in one go / score one detection |
| `run_reference_benchmark.py`, `run_*_benchmark.sh` | the gate's benchmarks |
| `run_rtv3d_eval.py`, `review/server.py` | real captures (private data): counts / visual review |
| `gen_pages_perf.py`, `render_doc_assets.py` | performance dashboard / book and README images |

```sh
.venv/bin/python tools/run_synth_eval.py --n 3 --blur_px 1.0 --marker_diameter 32 --out_dir tools/out/eval_run
```

`--skip_gen` with the same `--out_dir` detects and scores again on the existing images.

## Generated files

| file | regenerate after | with |
|---|---|---|
| `schemas/` | a config, target or render-option type or its docs changed | `cargo xtask emit-schemas` |
| `crates/ringgrid-c/include/ringgrid.h` | the C surface changed | `cbindgen --config crates/ringgrid-c/cbindgen.toml --output crates/ringgrid-c/include/ringgrid.h crates/ringgrid-c` |
| Python `_api.pyi` | `_api.py` changed | `.venv/bin/python crates/ringgrid-py/tools/generate_typing_artifacts.py` |
| `book/src/assets/{hero,targets,marker-zoom}.png` | the renderer, detector or style changed | `.venv/bin/python tools/render_doc_assets.py` |

The codebook and the board fixture practically never change, because printed targets depend on them:

```sh
.venv/bin/python tools/gen_codebook.py --n 893 --seed 1 \
  --out_json tools/codebook.json --out_rs crates/ringgrid/src/marker/codebook.rs
# tools/board/board_spec.json is the `hex_coded` example recipe under another name
cargo run -p ringgrid --features cli --bin ringgrid -- example --name hex_coded --out /tmp/board.toml
cargo run -p ringgrid --features cli --bin ringgrid -- gen /tmp/board.toml \
  --out tools/board --formats json --name ringgrid_200mm_hex
mv tools/board/target_spec.json tools/board/board_spec.json
```

## Dependencies with a reason

- **`zune-jpeg` 0.5.19 or later** in every lockfile. It decodes grey JPEGs exactly like libjpeg-turbo; 0.5.15 is one grey
  level off in 0.4 % of the pixels, which moves results at the detection limit. Compare a new version with Pillow first.
- **`image` and `imageproc` without default features**: the defaults link an AVIF encoder and `exr`, whose `pulp`
  dependency breaks the Windows link of the C library (`LNK1276`). `cargo tree --edges normal -i exr` must print nothing;
  the root lockfile still lists the crates, because it records every optional path.
- **Binding crates cannot inherit workspace fields** (`version.workspace = true`): they are excluded from the workspace.
