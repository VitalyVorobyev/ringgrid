# Development guide

The canonical guide for contributors: setup, where things live, the daily
loops, the checks CI runs and the documentation rules. Engineering principles,
the full module layout and the pipeline stage order are in
[`.claude/CLAUDE.md`](../.claude/CLAUDE.md).

## Local setup

### Rust

Edition 2024, MSRV 1.91.

```sh
cargo build
cargo test --workspace
```

### Python tooling

Python package management uses `uv`; the virtualenv lives at `.venv`. Use
`.venv/bin/python` and `.venv/bin/uv pip install`. `VIRTUAL_ENV` must point at
`.venv` so `maturin develop` installs into it rather than system Python.

```sh
uv venv .venv
.venv/bin/uv pip install -U maturin numpy matplotlib pillow
VIRTUAL_ENV=.venv .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
```

### Docs

```sh
mdbook build book
```

## Repository map

```text
Cargo.toml             # workspace: crates/ringgrid, crates/ringgrid-cli, xtask
crates/
  ringgrid/            # the library (published)
    src/
      lib.rs           # public re-exports only
      api.rs           # Detector facade
      bin/ringgrid.rs  # the published `ringgrid` CLI (feature `cli`):
                       #   gen, gen-screen, detect, batch, example
      cli/             # CLI support (recipes, artifacts, detect helpers)
      target/          # target model (lattice x ring x coding x fiducials)
      target_generation.rs, target_generation/  # SVG/PNG/DXF + screen rendering
      proposal/        # centre proposals (radsym fused RSD adapter)
      detector/        # per-marker fit, decode, dedup, completion, photometric stage
      ring/            # radial sampling, edge estimates, projective / photometric centre
      marker/          # codebook, decode, marker spec
      pipeline/        # orchestration: fit/decode, finalize, anchor, photometric stage
      homography/      # DLT, RANSAC, refit utilities
      conic/           # ellipse types, fitting, RANSAC, eigen solver
      pixelmap/        # camera models, PixelMapper, self-undistort
    examples/          # library usage examples and example target recipes
    benches/           # criterion benches (hotpaths, detect_fixture, photometric_fit)
    tests/             # integration tests, golden snapshots, ignored study harnesses
  ringgrid-cli/        # unpublished dev binary `ringgrid-dev` (detect with a fixed
                       #   scale prior and camera flags, bench, codebook and board
                       #   inspection) and study examples
  ringgrid-py/         # PyO3 bindings (excluded from the workspace, maturin)
  ringgrid-wasm/       # WebAssembly bindings (excluded, wasm-pack)
  ringgrid-c/          # C ABI + C++ wrapper, CMake package, vcpkg port (excluded)
xtask/                 # `cargo xtask emit-schemas [--check]`
schemas/               # JSON Schemas of the config / target / render-option types
book/                  # mdBook user guide (symptom-driven tuning: book/src/configuration.md)
docs/
  decisions/           # ADRs: one decision in force per file
  studies/             # evidence: centre precision, anchoring, real data, negative results
  migrations/          # upgrade notes for breaking releases
  backlog.md           # open work
  performance.md       # how to measure, current costs, levers
tools/                 # Python: synthetic generation, eval, scoring, benchmarks, review
  gen_synth.py, gen_synth_target.py   # synthetic datasets (any target kind)
  run_synth_eval.py, score_detect.py  # generate -> detect -> score
  run_*_benchmark.sh                  # regression benchmarks (see the gate below)
  run_rtv3d_eval.py                   # real-data eval (private data)
  gen_codebook.py                     # codebook generator
  gen_pages_perf.py                   # performance dashboard
  ci/                                 # guardrails, baselines, packaging helpers
```

## Common workflows

### Run the detector

```sh
# Published CLI
cargo run -p ringgrid --features cli --bin ringgrid -- detect \
  --image <png> --target <target.json> --out <det.json>
# Dev CLI (fixed scale prior, camera flags, bench)
cargo run -p ringgrid-cli --bin ringgrid-dev -- detect \
  --image <png> --target <target.json> --out <det.json> --marker-diameter 32.0
```

`--refine {none,projective-center,photometric}` selects the centre method on
both (`ringgrid-dev` also accepts `--circle-refine-method`). Logging goes to
stderr through `tracing`; set `RUST_LOG=debug|info|trace`.

### Rust examples

```sh
cargo run -p ringgrid --example basic_detect -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png
cargo run -p ringgrid --example detect_with_camera -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png
cargo run -p ringgrid --example detect_with_self_undistort -- \
  crates/ringgrid/examples/target.json tools/out/synth_001/img_0000.png
```

Library usage: [`crates/ringgrid/README.md`](../crates/ringgrid/README.md);
Python: [`crates/ringgrid-py/README.md`](../crates/ringgrid-py/README.md).

### Bindings

The three binding crates are excluded from the workspace and built on their
own (Python: [Local setup](#python-tooling)).

**WebAssembly.** Build the package:

```sh
wasm-pack test --node --release crates/ringgrid-wasm
wasm-pack build crates/ringgrid-wasm --target web --release
```

The public browser demo is the
[vitavision.dev lab](https://vitavision.dev/labs/ringgrid/), which uses the npm
package. The `demo/` and `book/demo/` addresses of the published site redirect
there (`.github/pages/demo/`).

**C / C++.** `crates/ringgrid-c/include/ringgrid.h` is generated by cbindgen
and committed. Regenerate it after changing the C surface; CI regenerates it
and fails on any diff:

```sh
cbindgen --config crates/ringgrid-c/cbindgen.toml \
         --output crates/ringgrid-c/include/ringgrid.h crates/ringgrid-c
cargo test --manifest-path crates/ringgrid-c/Cargo.toml --release
```

CI also builds the CMake package and a consumer project against it (Linux,
macOS, Windows) and installs the vcpkg overlay port from the checkout
(`RINGGRID_SOURCE_DIR` set) on Linux and Windows. Without `RINGGRID_SOURCE_DIR` the port fetches the
`v<version>` release tarball and checks the `SHA512` in
`crates/ringgrid-c/vcpkg/portfile.cmake`. Between a version bump and its tag
that hash is `0`, so the port fails and prints the expected hash; after
tagging, set it to `shasum -a 512` of
`https://github.com/VitalyVorobyev/ringgrid/archive/v<version>.tar.gz`.

### Synthetic eval

```sh
.venv/bin/python tools/run_synth_eval.py --n 3 --blur_px 1.0 --marker_diameter 32.0 \
  --out_dir tools/out/eval_run
.venv/bin/python tools/score_detect.py --gt <gt.json> --pred <det.json> --gate 8.0 --out <score.json>
```

`--skip_gen --out_dir <same dir>` re-runs detection and scoring on an existing
dataset. Overlays: `tools/viz_debug.py` (ground truth), `tools/viz_detect.py`
(detections). Metrics and distortion-eval commands: [performance](performance.md#accuracy-evaluation).

### Regenerate generated assets

The codebook (`tools/codebook.json`, `crates/ringgrid/src/marker/codebook.rs`)
and the board fixture (`tools/board/board_spec.json`) are generated; never edit
them by hand.

```sh
.venv/bin/python tools/gen_codebook.py --n 893 --seed 1 \
  --out_json tools/codebook.json --out_rs crates/ringgrid/src/marker/codebook.rs

# The board fixture is the `hex_coded` example recipe, named as below.
cargo run -p ringgrid --features cli --bin ringgrid -- example --name hex_coded --out /tmp/board.toml
cargo run -p ringgrid --features cli --bin ringgrid -- gen /tmp/board.toml \
  --out tools/board --formats json --name ringgrid_200mm_hex
mv tools/board/target_spec.json tools/board/board_spec.json
cargo build --release
```

After touching any config, target-spec or render-options type (or its doc
comments), regenerate the JSON Schemas: `cargo xtask emit-schemas` (CI runs
`--check`).

The README and book illustrations (`book/src/assets/hero.png`, `targets.png`,
`marker-zoom.png`) are rendered by `tools/render_doc_assets.py`: targets from
`ringgrid gen`, a sparse coded hex board in perspective from
`gen_synth_target.render_sample` with a fixed camera pose and seed, detections
from `ringgrid detect`, overlays drawn with Pillow. The output is
byte-identical from run to run; rerun it after a change to the renderer, the
detector or the style, and pass `--work-dir <dir>` to keep the intermediate
targets, views and detection JSON.

```sh
.venv/bin/python tools/render_doc_assets.py
```

## Checks

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
cargo test --workspace --all-targets --all-features --release   # what the release workflow runs
cargo doc --workspace --all-features --no-deps
cargo test --doc --workspace
cargo xtask emit-schemas --check
mdbook build book
.venv/bin/python crates/ringgrid-py/tools/generate_typing_artifacts.py --check
VIRTUAL_ENV=.venv .venv/bin/maturin develop -m crates/ringgrid-py/Cargo.toml --release
.venv/bin/python -m pytest crates/ringgrid-py/tests -q
.venv/bin/python tools/ci/maintainability_guardrails.py          # static + rustdoc
```

The release-mode run includes the golden snapshots of every detection entry
point (`crates/ringgrid/tests/golden_entry_points.rs`), skipped in debug
builds. They are exact and kept per platform (`x86_64-linux`,
`aarch64-macos`), because the platform math libraries differ in the last bits
and detection amplifies that. CI runs them on both; to bless a platform you
are not on, take the `golden-actual-<os>` artifact of the failing CI job (see
the test's module docs).

Features of the `ringgrid` crate that matter for checks:

- `study` (off by default) exposes research-only API for the photometric fit
  (per-pixel residuals, covariance diagnostics), used by the study tests,
  the `photometric_fit` bench and `ringgrid-cli` examples; `--all-features`
  covers it.
- `parallel` (off by default) runs the photometric fits and the multi-scale /
  adaptive tiers and candidates on rayon's pool, with bit-identical output.
  `--all-features`, the `cli` feature and every workspace build turn it on
  (`ringgrid-cli` enables it), so the sequential path is only built by
  `-p ringgrid` alone: `cargo test --release -p ringgrid --test
  golden_entry_points` checks it against the same snapshots, as CI does.

**JPEG decoding.** The CLIs and the Python package read JPEGs through
`zune-jpeg`, and a decoder that differs by one grey level moves detection
results at the limit (steep tilt, rings cut by the border). The lockfiles
therefore need `zune-jpeg` 0.5.19 or later: it decodes grey JPEGs
bit-identically to libjpeg-turbo, 0.5.15 is one level off in 0.4 % of the
pixels. Compare a new version with Pillow before taking it.

**Maintainability guardrails** (`tools/ci/maintainability_guardrails.py`):
`--check static` (no new `allow(dead_code)` or
`allow(clippy::too_many_arguments)`, no new oversized functions in the hot
modules), `--check rustdoc` (missing-docs warnings do not grow), both by
default; baselines in `tools/ci/maintainability_baseline.json`.
`--check-user-docs` is a separate mode with its own CI step: it
lists the lines of the user docs that break the documentation rules below
(denylist: ADR / ALGO references, links into `docs/studies/` or
`docs/decisions/`, `ringgrid-dev`, "since 0.x", "removed in 0.x", "no
longer", "PR #n"; links into `docs/migrations/` are allowed) and exits
non-zero when there are any.

**Regression gate** (after significant changes; the `/regression-gate`
skill): `tools/run_reference_benchmark.sh`, `tools/run_distortion_benchmark.sh`,
`tools/run_blur2_benchmark.sh`, `tools/run_target_matrix_benchmark.sh` and,
where the private data exists, `tools/run_rtv3d_eval.py`
([real data](studies/real-data.md)), validated against
`tools/ci/regression_baseline.json`.

## Documentation rules

- **User docs** — the root `README.md`, the crate READMEs, the book
  (`book/src/`) and rustdoc — describe current behaviour only. No references
  to ADRs, studies, backlog tickets or PRs; no version-history phrasing ("since
  0.x", "no longer", "removed in"); no `ringgrid-dev` (users get the published
  `ringgrid` CLI). Breaking changes go to `CHANGELOG.md` and, when they need
  steps, a note in `docs/migrations/`.
- **Developer docs** — `docs/decisions/`, `docs/studies/`, `docs/backlog.md`,
  `docs/performance.md`, this guide — describe the current state: decisions in
  force and their rationale, current evidence numbers, negative results and
  exact reproduction commands. No dated amendment blocks, progress logs,
  superseded numbers, PR / branch / commit references or "previously". When a
  decision or a number changes, rewrite it in place; history lives in git and
  `CHANGELOG.md`.
- An ADR is one decision in force (template:
  [`docs/decisions/000-template.md`](decisions/000-template.md)); a study
  holds the question, the current numbers, the reproduction commands and a
  Limits section; a backlog item is one paragraph with a priority and a link
  to its evidence, deleted when done.
- Private data (`data/`) and anything derived from it stay in the gitignored
  `data/` and `tools/out/`; docs report aggregates only.
