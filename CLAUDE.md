# ringgrid

Pure-Rust detector for ring calibration targets: hex or rect lattice; coded, plain or sparse coded rings. It
finds markers, reads their 16-sector IDs, places them on the board and fits a homography. Published as a Rust
crate with a CLI, and as Python, WebAssembly and C/C++ bindings. Pre-1.0. Its proposal stage is `radsym`
(`~/vision/radsym`, same owner); grid labelling is `projective-grid`.

## What matters most

- **A wrong output is worse than a missing one.** Results feed camera calibration, where one wrong ID or centre
  spoils the fit. Judge a detection change by wrong IDs, positions and centres first, recall second. When
  evidence is missing, report nothing (ADR-024).
- **Claims need evidence.** Reproduce a bug before explaining it, measure a speedup before keeping it, and show
  the output. Reading code is not a diagnosis.
- **Push back.** Treat a request, the owner's included, as the start of a design discussion. If it would
  duplicate a concept, leak internals or widen the API for a hypothetical need, say so and offer the simpler
  design. Prefer the better design over compatibility: breaking changes are fine with a migration note.
- **Ask when the goal is ambiguous.** Do not ask what the code or a measurement can answer.

## Where things are

| Need | Place |
|---|---|
| Public API and its tiers | `crates/ringgrid/src/lib.rs` (re-exports only), then rustdoc on the item |
| Order of the pipeline stages | `pipeline/run.rs` (modes) → `pipeline/fit_decode.rs` → `pipeline/finalize/` → `pipeline/photometric.rs` |
| Commands, tools, regenerating files | `docs/development.md` |
| Why it is built this way | `docs/decisions/README.md` (index, one line per ADR) |
| Was this idea tried already? | `docs/studies/negative-results.md`, then the study of the topic |
| Open work | `docs/backlog.md` |
| Research towards a paper: claims, evidence, next step | `research/README.md` |
| Speed: how to measure, where time goes | `docs/performance.md` |

`crates/ringgrid` is the library and the published CLI (`src/bin/ringgrid.rs`), `crates/ringgrid-cli` the
unpublished `ringgrid-dev`. `crates/ringgrid-{py,wasm,c}` are **outside the workspace**: `cargo … --workspace`
does not build, lint or test them, and each has its own `Cargo.lock`.

## Checks

```sh
tools/ci/check.sh              # rust + docs: before every commit that touches Rust
tools/ci/check.sh python       # or wasm, c: when a binding or the public API changed
tools/ci/check.sh all          # everything CI runs, except the platform matrix
tools/ci/check.sh gate         # accuracy benchmarks (/regression-gate): after a detection change
```

Python: `.venv/bin/python`, and `uv pip install --python .venv/bin/python` for packages; never system Python or plain `pip`.

## Rules the compiler does not enforce

Detection:
- **Ask the cell, not the target.** Whether a marker has an ID is `TargetLayout::id_of(cell)`. A coded target can
  have cells without one (sparse coding, ADR-030), so `is_coded()` is the wrong question in the back half.
- **Output is bit-identical** with the `parallel` feature on or off and for any thread count. Parallel work goes
  through `parallel::map_ordered` / `join`; everything folded over it is folded afterwards, in input order.
- **Golden snapshots are exact and per platform**, and run in release builds only. If one changes, find out why
  before blessing it. How to bless macOS and Linux: `docs/development.md`.
- **Photometric refinement runs once per call**, last, on the finished result; never per pass, tier or candidate.

Configuration:
- **Validate, never clamp.** Each numeric field has a rule in its section's `validate`, mirrored by its `schemars`
  range. A stage must not repair or replace a configured value.
- **Derived fields have one writer**, `DetectConfig::rederive`. Values that follow from the scale or the target are
  `pub(crate)` and output-only in JSON.
- **A new mode is a `ScaleMode` variant** resolved into `pipeline::Flow`, not a new `Detector` method. An unsupported
  combination is a typed error, never ignored (ADR-031).
- **JSON is strict**: unknown keys are errors, and renamed keys get no aliases.

One definition each; call it instead of repeating it:
- `ring::filled_footprint` (ink of a cell without a code), `ringgrid::gray` (pixels to gray), `LensModel` (lens JSON),
  `TargetLayout::{id_of, coord_of_id, cell_xy_mm}`, `TARGET_SCHEMA_VERSION`, and defaults in the config section that
  owns them. Bindings call the core; they do not re-implement it.

Public surface:
- Expose what callers need. Per-marker measurements belong in `ringgrid::diagnostics`, tuning in
  `ringgrid::config`, research code behind the `study` feature.
- No `projective_grid`, `radsym` or `nalgebra` types in public signatures: lattice coordinates are `GridCoord`.
- An API change updates Rust, the three bindings, `CHANGELOG.md` and `docs/migrations/` in **one** PR; the bindings do
  not compile otherwise.

Dependencies:
- No OpenCV. `image` and `imageproc` stay on `default-features = false`: their defaults bring in `exr`, which breaks the
  Windows link of the C library. `cargo tree --edges normal -i exr` must print nothing.

Generated, never edited by hand: `marker/codebook.rs`, `tools/board/board_spec.json`, `schemas/`,
`crates/ringgrid-c/include/ringgrid.h`, the Python `_api.pyi`.

Private: `data/` and everything derived from it stay in the gitignored `data/` and `tools/out/`. Docs, commits and
PRs give aggregates only.

## Writing docs

- **User docs** (READMEs, `book/`, rustdoc) describe current behaviour. No ADR, study, ticket or PR references, no
  `ringgrid-dev`, no version history. CI checks this.
- **Developer docs** (`docs/`) hold what is true now, short enough to read whole. Rewrite in place; history belongs to
  git and `CHANGELOG.md`. What the code says is not repeated here or there.
- Keep this file to rules that change what a session does and cannot be read from the code.

## Working in this repo

- One branch and PR per topic, squash-merged when every CI check is green. A macOS job cancelled with "not acquired
  by Runner" is missing capacity, not a failure: `gh run rerun <id> --failed`.
- Releases: `/release`. Implementation work for a subagent: the `implementer` agent. Read-only reviews: `auditor`.
