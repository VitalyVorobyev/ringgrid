# Development Guide

This page collects contributor-facing and repo-maintainer material that was moved out of the root `README.md`.

## Local Setup

### Rust

```bash
cargo build
cargo test
```

### Python tooling

Python package management uses `uv`; the virtualenv lives at `.venv`. `VIRTUAL_ENV`
must point at `.venv` so `maturin develop` installs into it rather than system Python.

```bash
uv venv .venv
.venv/bin/uv pip install -U maturin numpy matplotlib pillow
VIRTUAL_ENV=.venv .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
```

### Docs

```bash
mdbook build book
```

## Repository Map

```text
crates/
  ringgrid/
    src/
      lib.rs       # public re-exports
      api.rs       # Detector facade
      target/      # compositional target model (lattice x ring x coding x fiducials)
      pipeline/    # single-pass / multi-pass orchestration
      detector/    # proposal, fit, decode, dedup, filter, completion
      ring/        # radial sampling and projective center logic
      marker/      # codebook, decode, marker spec
      homography/  # DLT, RANSAC, refit utilities
      conic/       # ellipse types, fitting, RANSAC, eigenvalue solver
      pixelmap/    # camera models, PixelMapper, self-undistort
    examples/      # concise library usage examples
  ringgrid-cli/    # clap-based CLI binary
  ringgrid-py/     # Python bindings and package README
  ringgrid-wasm/   # WebAssembly bindings (wasm-pack, no_std feature set)
tools/
  gen_target.py        # legacy target-spec + SVG/PNG generator (prefer the CLI
                       #   `gen-target` or the Python `TargetLayout` API, which
                       #   also emit DXF)
  gen_synth.py         # synthetic dataset generator
  gen_synth_target.py  # synthetic generator for any target (hex|rect x
                       #   coded|plain x dots), library-faithful rendering
  run_target_matrix_benchmark.py  # gated per-combination benchmark
  run_synth_eval.py    # generate -> detect -> score
  score_detect.py      # scoring utility
  viz_detect.py        # detection overlay renderer
  gen_pages_perf.py    # performance-dashboard data + overlays (.github/pages)
docs/
  backlog.md
  performance.md
  tuning-guide.md
```

For deeper ownership and layering notes (full module tree, pipeline stage
ordering, public API tiers), see the Module Layout section of
[`.claude/CLAUDE.md`](../.claude/CLAUDE.md) or the [User Guide](https://vitalyvorobyev.github.io/ringgrid/book/).

## Common Workflows

### Run Rust examples

```bash
cargo run -p ringgrid --example basic_detect -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png

cargo run -p ringgrid --example detect_with_camera -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png

cargo run -p ringgrid --example detect_with_self_undistort -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png
```

For fuller Rust-library usage and detection-mode examples, use [`../crates/ringgrid/README.md`](../crates/ringgrid/README.md). For Python-side usage, use [`../crates/ringgrid-py/README.md`](../crates/ringgrid-py/README.md).

### Regenerate shipped/generated assets

The committed codebook artifacts live in `tools/codebook.json` and `crates/ringgrid/src/marker/codebook.rs`. Regenerate them only via the generators:

```bash
.venv/bin/python tools/gen_codebook.py \
  --n 893 --seed 1 \
  --out_json tools/codebook.json \
  --out_rs crates/ringgrid/src/marker/codebook.rs

# The board fixture is the `hex_coded` example recipe, named as below.
cargo run -p ringgrid --features cli --bin ringgrid -- example --name hex_coded --out /tmp/board.toml
cargo run -p ringgrid --features cli --bin ringgrid -- gen /tmp/board.toml \
  --out tools/board --formats json --name ringgrid_200mm_hex
mv tools/board/target_spec.json tools/board/board_spec.json
```

Rebuild after regeneration:

```bash
cargo build --release
```

### Run validation checks

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test --workspace --all-targets --all-features --release   # what the release workflow runs
cargo doc --workspace --all-features --no-deps
cargo test --doc --workspace
mdbook build book
./.venv/bin/python crates/ringgrid-py/tools/generate_typing_artifacts.py --check
VIRTUAL_ENV=.venv ./.venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
./.venv/bin/python -m pytest crates/ringgrid-py/tests -q
```

The release-mode run includes the golden snapshots of every detection entry point
(`crates/ringgrid/tests/golden_entry_points.rs`), which are skipped in debug builds.
They are exact and kept per platform (`x86_64-linux`, `aarch64-macos`), because the
platform math libraries differ in the last bits and detection amplifies that. CI runs
them on both; to bless a platform you are not on, take the `golden-actual-<os>`
artifact of the failing CI job (see the test's module docs).

The `ringgrid` crate's non-default `study` feature exposes research-only API for the photometric fit (per-pixel residuals, covariance diagnostics; used by the photometric study tests and `ringgrid-cli` examples); `--all-features` covers it.

The non-default `parallel` feature runs the photometric fits and the multi-scale / adaptive tiers and candidates on rayon's thread pool. `--all-features` and every workspace build turn it on (`ringgrid-cli` enables it), so the sequential path is only built by `-p ringgrid` alone: `cargo test --release -p ringgrid --test golden_entry_points` checks it against the same snapshots, as CI does.

## More References

- [User Guide](https://vitalyvorobyev.github.io/ringgrid/book/) for end-user workflows, theory, and detailed configuration notes
- [Performance & Evaluation](performance.md) for scoring semantics and benchmark commands
- [Tuning Guide](tuning-guide.md) for symptom-driven config adjustments
- [`.claude/CLAUDE.md`](../.claude/CLAUDE.md) for the full module layout, pipeline stage ordering, and engineering conventions
