# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

`ringgrid` is a pure-Rust detector for ring calibration targets on a hex or rect lattice, with coded, plain or sparse coded rings. It detects markers, decodes 16-sector IDs, estimates homography, and exports structured JSON. No OpenCV bindings — all image processing is in Rust. The goal is to provide a polished external Rust library API.

## Workspace Structure

Cargo workspace (edition 2024, MSRV 1.91) with three members plus excluded bindings:
- `crates/ringgrid/` — detection algorithms, math primitives, result types; also the published `ringgrid` CLI (`src/bin/ringgrid.rs`, feature `cli`)
- `crates/ringgrid-cli/` — the unpublished dev binary `ringgrid-dev` (clap-based; fixed scale prior, camera flags, `bench`, codebook/board inspection) and study examples
- `xtask/` — `cargo xtask emit-schemas [--check]` (JSON Schemas in `schemas/`)
- `crates/ringgrid-py/` — PyO3 Python bindings (excluded from workspace, built via maturin)
- `crates/ringgrid-wasm/` — WebAssembly bindings (excluded from workspace, built via wasm-pack)
- `crates/ringgrid-c/` — C/C++ ABI (excluded from workspace, cbindgen header + C++ RAII wrapper, CMake package + vcpkg overlay port)
- `tools/` — Python utilities for synthetic data generation, evaluation, scoring, and visualization

Key external dependency: `radsym` crate provides the proposal-stage center detection (fused RSD with Scharr gradient). Python package management uses `uv` (virtualenv at `.venv`).

## Engineering principles & critical review

Hold every change to a high design bar, and actively keep this workspace
from drifting back into undisciplined, copy-paste "agentic slop." Apply
these principles by default — not only when explicitly asked:

- **SOLID** — one responsibility per type/module; extend behavior through
  the detector / refiner / orientation traits, not by editing parallel
  match arms; depend on trait abstractions (`DenseDetector`, the refiner
  traits), not concretions.
- **DRY / single source of truth** — one canonical definition per concept.
  Lower config to core params in exactly one place; never let a
  threshold's or parameter's meaning be duplicated or diverge across
  crates.
- **KISS & YAGNI** — choose the simplest design that meets the actual
  requirement; do not add config knobs, enum variants, or abstraction
  layers for hypothetical future needs.
- **Make illegal states unrepresentable** — push invariants into the type
  system (enum-with-payload over a discriminator + parallel fields;
  `Option` / newtypes over magic sentinels) so misuse fails to compile.
- **Least astonishment & orthogonality** — APIs do what their names say;
  keep independent concerns independent (orientation is a cross-cutting
  stage, not a sub-mode of one detector).
- **Minimal, honest public surface** — expose only what callers need; keep
  diagnostics and internals out of the stable API (see *Public surface
  hygiene*).

**Be critical of every proposal — including the user's.** Treat a request
as the start of a design discussion, not an instruction to implement
verbatim. Before coding, review it against the principles above and the
existing architecture; if it would introduce duplication, leak internals,
add a dominated alternative, widen the public surface needlessly, or
otherwise degrade the design, **say so and offer the cleaner alternative**
rather than building it as-stated. When the better design needs a breaking
change and the crate is pre-1.0, prefer the better design (see *Decisive
cleanup*). Every change should leave the workspace's design and style
better than it found them.

## Module Layout

```
crates/ringgrid/src/
├── lib.rs              # Re-exports only (public API: root + config/proposal/diagnostics/codebook tiers)
├── api.rs              # Detector facade + propose_with_* free functions
├── validation.rs       # ConfigError + the check_* rules every config section's `validate` uses
├── gray.rs             # Public `ringgrid::gray`: the one BT.601 conversion + raw buffer layout check
├── parallel.rs         # map_ordered / join: rayon with feature `parallel`, sequential without
├── bin/ringgrid.rs     # Published CLI (feature `cli`): `gen`, `gen-screen`, `detect`, `batch`, `example`
├── cli/                # Internal CLI support (#[doc(hidden)], feature `cli`)
│   ├── recipe.rs       # TargetRecipe/RenderRecipe authoring schema (TOML/JSON)
│   ├── artifacts.rs    # write_target_artifacts — renders the bundle, writes files
│   └── detect.rs       # Shared detect/load helpers
├── target/             # Compositional target model (lattice × ring × coding × fiducials)
│   ├── layout.rs       # TargetLayout + presets (default_hex, coded_hex, rect_24x24)
│   ├── grid_coord.rs   # GridCoord — the public lattice coordinate (converts to projective_grid::Coord internally)
│   ├── lattice.rs      # LatticeGeometry (Hex | Rect) + cell generation
│   ├── ring.rs         # RingGeometry, MarkerCoding (Coded16 | Plain), CodedRingSpec (code_period), filled_footprint
│   ├── page.rs         # PageSpec/PageSize/PageOrientation (printed sheet)
│   ├── fiducials.rs    # OriginFiducials (validation: rotation-asymmetry, clearance)
│   ├── schema.rs       # JSON v6 (the only supported schema)
│   └── error.rs        # TargetValidationError, TargetLoadError
├── target_generation.rs # SVG/PNG/DXF rendering + TargetRenderOptions/TargetArtifacts
├── proposal/           # Public `ringgrid::proposal`: center proposals (delegates to radsym)
│   ├── mod.rs          # Adapter: radsym fused RSD → ringgrid Proposal types (ImageGradient: radius-independent half; proposals_together: one shared multi-band vote)
│   ├── config.rs       # ProposalConfig (translated to radsym RsdConfig)
│   └── tests.rs        # Behavioral tests
├── detector/           # Per-marker detection primitives
│   ├── config/         # DetectConfig + sub-configs
│   │   ├── mod.rs      # DetectConfig, AdvancedDetectConfig, prior derivation
│   │   ├── fit.rs      # InnerFitConfig, OuterFitConfig
│   │   ├── scale.rs    # ScaleMode, MarkerScalePrior, ScaleTier(s), ProposalDownscale
│   │   └── stages.rs   # Completion/ProjectiveCenter/IdCorrection/Recovery configs
│   ├── outer_fit/      # RANSAC ellipse fitting (Fitzgibbon direct LS)
│   │   ├── mod.rs, sampling.rs, scoring.rs, solver.rs
│   ├── inner_fit.rs    # Inner ring ellipse fit
│   ├── inner_as_outer_recovery.rs # Recover inner ring from outer-fit failures
│   ├── marker_build.rs # DetectedMarker, FitMetrics structs + builder
│   ├── dedup.rs        # Spatial + ID-based deduplication
│   ├── global_filter.rs# RANSAC homography filter
│   ├── completion.rs   # Conservative fits at missing cells (Id- or Coord-keyed)
│   ├── center_correction.rs # Projective center application
│   └── id_correction/  # BFS hex-neighbor ID consensus (fallback only)
│       ├── mod.rs, engine.rs, workspace.rs, types.rs, index.rs
│       ├── local.rs, homography.rs, vote.rs, math.rs
│       ├── bootstrap.rs, consistency.rs, cleanup.rs, diagnostics.rs
├── ring/               # Ring-level sampling & estimation primitives
│   ├── outer_estimate.rs    # Radius hypotheses via radial profile peaks
│   ├── inner_estimate.rs    # Inner ring scale estimation
│   ├── radial_profile.rs    # Radial intensity profile sampling
│   ├── radial_estimator.rs  # Radial profile estimator
│   ├── edge_sample.rs       # Edge point sampling (distortion-aware)
│   └── projective_center.rs # Unbiased center from inner+outer conics
├── marker/             # Code decoding & marker specification
│   ├── decode.rs       # Phase-aligned 16-sector sampling → exact match on the target's codewords
│   ├── codec.rs        # Codebook matching logic
│   ├── codebook.rs     # Generated codeword tables: base (893) + extended (2180)
│   └── marker_spec.rs  # MarkerSpec type
├── pipeline/           # Detection pipeline orchestration
│   ├── mod.rs          # Module glue, re-exports
│   ├── run.rs          # `Flow` dispatch: single pass, two-pass mapper, self-undistort, tiers, adaptive
│   ├── fit_decode.rs   # Proposals → fit → decode → dedup
│   ├── finalize/       # Pipeline back half
│   │   ├── mod.rs      # run/premerge/postmerge entry points
│   │   ├── grid.rs     # Grid-first back half (every target): label → anchor → identify → complete → H → verify
│   │   ├── fallback.rs # No grid: ID correction + decode-anchored global filter (coded), pass-through (plain)
│   │   └── common.rs   # Final H, frame mapping, correspondence sync, geometric verify
│   ├── assign.rs       # Grid labeling (projective_grid::detect_grid) + f64 frame H
│   ├── anchor.rs       # Origin resolution: decoded-ID vote (coded) or origin dots (plain)
│   ├── geometric_verify.rs # Local/global geometric consistency checks
│   ├── photometric.rs  # Last stage: photometric center refinement + final-H refit (once per call)
│   ├── scale_probe.rs  # Ring angular-variance sweep → dominant radius estimates
│   ├── proposals.rs    # ProposalImage: proposal downscale + per-image gradient shared by every pass; seeds_together votes passes known together in one call
│   ├── axis_ratio_filter.rs # Ellipse axis-ratio gating
│   ├── stats.rs        # Pipeline counters
│   ├── time_compat.rs  # wasm-safe Instant
│   ├── prelude.rs      # Common imports for pipeline modules
│   └── result.rs       # DetectionResult, DetectedMarker, BoardFrame(Kind), diagnostics
├── homography/         # Homography estimation & utilities
│   ├── core.rs         # DLT + RANSAC, RansacStats
│   ├── utils.rs        # Refit, reprojection error, matrix conversion
│   └── correspondence.rs # Point correspondence matching
├── conic/              # Ellipse/conic math
│   ├── types.rs        # Ellipse type
│   ├── fit.rs          # Direct ellipse fitting (Fitzgibbon)
│   ├── ransac.rs       # RANSAC ellipse fitting
│   └── eigen.rs        # Generalized eigenvalue solver
├── pixelmap/           # Camera, distortion, pixel mapping
│   ├── cameramodel.rs  # CameraModel, CameraIntrinsics
│   ├── distortion.rs   # RadialTangentialDistortion, DivisionModel (None outside their domain)
│   ├── lens.rs         # LensModel: Camera | Division, read from strict JSON, itself a PixelMapper
│   └── self_undistort/ # Self-undistort estimation
│       ├── mod.rs, config.rs, result.rs
│       ├── estimator.rs, objective.rs, optimizer.rs, policy.rs
```

## Detection Pipeline Architecture

### Single-pass stages (in order)

1. **Proposal** (`proposal/mod.rs`) — radsym fused RSD (Scharr gradient + magnitude voting + NMS) → candidate centers
2. **Outer Estimate** (`ring/outer_estimate.rs`) — radius hypotheses via radial profile peaks
3. **Outer Fit** (`detector/outer_fit/`) — RANSAC ellipse fitting (Fitzgibbon direct LS)
4. **Decode** (`marker/decode.rs`) — 16-sector code band sampled at the estimated sub-sector phase, dark-on-light only, accepted only as an exact match (any rotation) of a codeword the target's cells carry (profile base 893 / extended 2180 from the target); no distance/margin gates — reports a continuous code rotation (ADR-027)
5. **Inner Fit** (`detector/inner_fit.rs`) — inner ring ellipse fit
6. **Dedup** (`detector/dedup.rs`) — spatial + ID-based deduplication
7. **Projective Center** (`detector/center_correction.rs`) — correct fit-decode marker centers (once per marker)
8. **Grid Labeling** (`pipeline/assign.rs`) — label every fitted ring, decoded or not, with lattice coords (relative frame)
9. **Anchor + Identify** (`pipeline/anchor.rs`, `finalize/grid.rs`) — decoded IDs vote for the board placement (targets with codes; a vote counts only for symmetries whose predicted code rotation matches the decoded one; the chance model counts coded cells) or origin dots verify it (plain); each labeled ring takes its cell's ID — `None` on a cell without one (plain targets, uncoded cells of a sparse target, ADR-030); a ring whose decode names another cell leaves the labeling
10. **Join + Completion** (`finalize/grid.rs`, `detector/completion.rs`) — on a board anchored by decoded IDs, decoded dropped rings join via RANSAC and completion grows from the patch then sweeps every board cell, adopting dropped rings before refitting missing cells; plain targets only grow (no pool, no sweep; ALGO-030); gates are per cell (decode required on cells with an ID, forbidden on cells without)
11. **Final H Refit + Geometric Verify** (`finalize/common.rs`, `pipeline/geometric_verify.rs`)

Fallback (`finalize/fallback.rs`) when no grid is labeled (targets with codes: and anchored): hex ID correction (`detector/id_correction/`, only where coded cells have coded neighbours — never sparse targets) → global RANSAC filter over decodes → completion; with fewer than 6 consistent decodes, markers without IDs, labels or H. Markers are identified by cell (`grid_coord` + `board_xy_mm`); `id` is a per-cell attribute — never branch the back half on `is_coded()` where the question is "does this cell carry an ID?" (`TargetLayout::id_of`). Stages 1–6 in `pipeline/fit_decode.rs`, 7–11 in `pipeline/finalize/`, sequencing in `pipeline/run.rs`.

### Multi-scale / adaptive pipeline

Detection modes are configuration (ADR-031): `DetectConfig::scale` is a `ScaleMode` — `Fixed(MarkerScalePrior)` (default), `Adaptive { hint_diameter_px }`, `Tiers { tiers }` — and `DetectConfig::self_undistort: Option<SelfUndistortConfig>`. `api.rs` resolves config + optional mapper into one `pipeline::Flow` (`SinglePass | Mapper | SelfUndistort | Tiers | Adaptive`); lens handling composes with `Fixed` only, and every other combination is a typed `DetectError` (`UnsupportedMode`, `ConflictingLensModels`) — never silently ignored. Add a mode by extending `ScaleMode`/`Flow`, not by adding `Detector` methods.

For multi-scale detection (`ScaleMode::Tiers` and `ScaleMode::Adaptive`), the pipeline is split at the finalize boundary:

- **`finalize_premerge`** — runs stage 7 (projective center) only. Called once per tier.
- **`merge_multiscale_markers`** (`detector/dedup.rs`) — size-consistency-aware NMS across all tier outputs. Prefers markers whose outer radius matches the neighborhood median (k=6 hex-lattice neighbors); confidence breaks ties.
- **`finalize_postmerge`** — runs stages 8–11 (and the fallback) exactly once on the merged pool.

Tiers (up to the merge) and adaptive candidates (up to selection) are independent and run through `parallel::map_ordered`; the scale probe and its candidate run alongside the fixed candidates (`parallel::join`). Merge, selection and the anchored-candidate join stay sequential in candidate order, so results are bit-identical with `parallel` on or off. All passes over one image share one `ProposalImage` (`pipeline/proposals.rs`): the image gradient is computed once per downscale factor, and the passes known at the same time are voted together (`ProposalImage::seeds_together` → `radsym::rsd_response_fused_bands`, grouped by downscale factor and gradient threshold; each distinct radius voted once, one response map and its own NMS per pass): adaptive detection votes every fixed candidate's tiers plus the scale probe's pass in one call, then the probe candidate's tiers in a second; `ScaleMode::Tiers` votes its tiers in one call. A shared map equals the pass's own fused vote up to `f32` summation order, so a proposal can move by a one-pixel tie; the output does not depend on the thread count. No two tiers request the same proposal config (checked on all 103 rtv3d tiles), so whole passes are not cached. `StageTimings` stage fields for these entry points are work summed over tiers and candidates; only `total_ms` is wall clock (set once per call, in `detect_into`).

Within a pass, the fit and decode of each proposal (`fit_decode.rs`) and the per-marker centre corrections also run through `map_ordered`; rejects, counters and markers are folded in proposal order.

Scale probe (`pipeline/scale_probe.rs`): ring angular-variance sweep at top-K gradient proposals over 20 geometric radius candidates (4–110 px). High variance at a radius indicates the code band (alternating bright/dark sectors). Code-band midpoint ≈ 0.8× outer ring radius; results feed the crate-private `ScaleTiers::from_detected_radii`.

Default `MarkerScalePrior` (the default `ScaleMode::Fixed`) is **[14, 66] px**; a pass detects rings from about half its upper bound to a little below it, so the default finds about 30–56 px rings (ALGO-042). Adaptive and tiers modes derive their base config from the default prior.

## Public API

All detection goes through the `Detector` struct (`api.rs`): `new`, `with_config`, `config`, `update_config`, `detect`, `detect_with_mapper`, `detect_with_diagnostics(image, Option<&dyn PixelMapper>)`, `propose`, `propose_with_heatmap` (fixed scale mode only). Every call runs `DetectConfig::validate` first and honours every config field; there are no per-mode methods (`study` adds `detect_with_photometric_residuals` / `detect_with_photometric_study`). `Detector` is `Debug + Clone`. Standalone proposal functions live in `ringgrid::proposal` (below).

Key public types (root tier):
- `Detector`, `DetectError` (`InvalidConfig(ConfigError)`, `UnsupportedMode`, `ConflictingLensModels`) — entry point
- `DetectConfig::validate` / `ConfigError` — every numeric field has its rule in its section's `validate`, next to the field and mirrored by the `schemars` range (a test holds the two together). Never clamp or replace a configured value in a stage: add a rule instead. `RansacConfig` has no `Default`: each section owns its defaults and reads a partial `ransac` object onto them.
- `DetectConfig`, `ScaleMode`, `MarkerScalePrior`, `CircleRefinementMethod` — configuration (`scale` and `target` are private: `scale()`/`set_scale`/`with_scale` and `target()`/`with_target` re-derive the coupled params; `ScaleMode::fixed_diameter_px` is the one diameter-hint helper). **Derived parameters are not writable:** `proposal.r_min/r_max/min_distance`, `edge_sample.r_min/r_max`, `outer_estimation.search_halfwidth_px`, `marker_spec.r_inner_expected`, `decode.code_band_ratio` (and the unserialized `min_semi_axis`/`max_semi_axis`) are `pub(crate)`, written only by `apply_marker_scale_prior` / `apply_target_geometry_priors`. JSON: output-only — serialized `readOnly`; `Deserialize` (serde `remote = "Self"` + a hand impl) and `with_json_overlay` ignore document values and re-derive. `DetectConfig::rederive` is the one derivation path; every entry into a `Detector` runs it (`with_config`, and `update_config(|cfg| ..)` after its closure — there is no `config_mut`), so a wholesale-replaced sub-config never reaches detection with stale derived values.
- `ScaleTier`, `ScaleTiers` — multi-scale tier configuration (presets: `four_tier_wide`, `two_tier_standard`, `single`)
- `DetectionResult`, `DetectedMarker`, `BoardFrame`, `BoardFrameKind`, `PhotometricCenter`, `CenterSource`, `DetectionFrame` — stable results. Centres are always image pixels (no `center_frame`; `DetectionFrame` is only `homography_frame`). `board_frame: Option<BoardFrame { kind, complete }>` — completeness is computed once, in `PipelineResult::split`. `CenterSource::Photometric(PhotometricCenter { cov, systematic_px, blur })` carries the photometric report (no parallel field; `DetectedMarker::photometric()` / `CenterSource::photometric()` read it, `center_error_cov()` delegates). JSON: `center_source` is internally tagged by `kind` (`{"kind": "projective_center"}`, `{"kind": "photometric", "cov": …}`), like `board_frame.kind`.
- `GridCoord { u, v }` (serde `[u, v]`) — the one public lattice coordinate: `DetectedMarker::grid_coord`, `TargetCell::coord`, `TargetLayout::{cell_xy_mm, id_of, coord_of_id}`. `projective_grid` types never appear in the public API; internal code converts at `GridCoord::from_lattice` / `.lattice()` and uses the `pub(crate)` `TargetLayout::lattice_{cell_xy_mm, id_of, coord_of_id}` twins.
- `TargetLayout` + `LatticeGeometry`/`RingGeometry`/`MarkerCoding`/`OriginFiducials` — target geometry (JSON is `ringgrid.target.v6` only: v4/v5 files are rejected with an "unsupported schema" error, convert them by loading with 0.15 and re-saving; the `BoardLayout`/`BoardMarker` types were removed in 0.9). `TARGET_SCHEMA_VERSION` is the one definition of the emitted schema string.
- `TargetRenderOptions`, `TargetArtifacts`, `PageSpec`/`PageSize`/`PageOrientation`, `TargetGenerationError` — target rendering. `render_target_artifacts` returns all four formats in memory and works without the `fs` feature, so every binding shares one contract. Error enums have the same variants with and without `fs`; foreign encoder errors are boxed behind `Encoding(Box<dyn Error + Send + Sync>)` (`source()` keeps them), never named in the API.
- `CodebookProfile` — `Base` (893) or `Extended` (2180). Lives on `CodedRingSpec`, i.e. on the **target**: rendering draws from it and decoding matches only the target's own codewords from it (`TargetCodes`), so a printed target can never be decoded against a different table.
- `CodedRingSpec` is `#[non_exhaustive]`: `CodedRingSpec::new(ring_width_mm).with_code_period(k).with_codebook_profile(p).with_id_assignment(ids)`; `TargetLayout::with_code_period(k)` re-codes and re-validates a built target. `max_marker_id()` is `Option` (`None` on plain), `marker_bounds_mm()` / `marker_span_mm()` are not.
- `CodedRingSpec::code_period` (`k`, `NonZeroU32`, default 1) — sparse coded targets (ADR-030): a cell is coded iff both lattice coords differ from the first generated cell's by multiples of `k` (`CodedRingSpec::codes_cell`, the one rule; preserved by every lattice symmetry about a coded cell). Other cells have `id: None` and are plain rings filling the coded footprint `[r − h, R + h]` (`ring::filled_footprint` / `MarkerCoding::plain_cell_ink_radii_mm_f64` — the one definition; never recompute it). IDs and `id_assignment` index coded cells in generation order; capacity checks use `TargetLayout::n_coded_cells()`. A coded target therefore does **not** imply every cell has an ID. Detection identifies every cell: identify, join, completion and sync decide per cell via `TargetLayout::id_of`, never per target. The photometric stage refines every labelled cell with its own print — a cell with an ID gets the code band, any other cell the filled footprint — and estimates print radii edge by edge from the markers that print them: the coded markers' consensus when there is one, otherwise the hole edge from the plain cells with the code band kept nominal.
- `CameraModel`, `CameraIntrinsics`, `DivisionModel`, `LensModel` (JSON, tagged by `kind`; the one mapper schema of every binding), `PixelMapper` (`Send + Sync`) — camera/distortion. The built-in models return `None` outside their domain, never a wrong point
- `Ellipse` — conic geometry

Every config section (`DetectConfig`, `ScaleMode` and its priors, all of `ringgrid::config`, `ProposalConfig`) is `deny_unknown_fields`: no legacy-key tolerance. Public enums and structs that may grow are `#[non_exhaustive]`; a struct users build gets a constructor or builder (`PageSpec::new`, `TargetRenderOptions::with_*`, `ProposalConfig::new`).

Tiered modules (deliberately not at the root):
- `ringgrid::config` — per-stage tuning: `AdvancedDetectConfig` and its sections (`ProposalDownscale`, `SeedProposalConfig`, `EdgeSampleConfig`, `OuterEstimationConfig`, `DecodeConfig`, `MarkerSpecConfig`, `AngularAggregator`, `GradPolarity`, `InnerFitConfig`, `OuterFitConfig`, `RansacConfig`, `ProjectiveCenterConfig`, `PhotometricConfig`, `CompletionConfig`, `IdCorrectionConfig`, `InnerAsOuterRecoveryConfig`) and `SelfUndistortConfig`
- `ringgrid::proposal` — the proposal stage on its own: `find_ellipse_centers`, `find_ellipse_centers_with_heatmap`, `propose_with_marker_scale`, `propose_with_heatmap_and_marker_scale`, `Proposal`, `ProposalConfig` (`new(r_min, r_max, min_distance)`; radii are read-only inside a `DetectConfig`), `ProposalResult`
- `ringgrid::diagnostics` — opt-in channel from `detect_with_diagnostics`: `DetectionDiagnostics`, `MarkerDiagnostics`, `FitMetrics`, `DecodeMetrics`, `DetectionSource`, `InnerFitReason`, `InnerFitStatus`, `RansacStats`, `StageTimings`
- `ringgrid::codebook` — codebook inspection: `CodebookInfo`, `CodewordMatch`, `codebook_info`, `decode_word`

## Build & Development Commands

```bash
# Build
cargo build --release

# Tests
cargo test --workspace

# Lint & format
cargo fmt --all
cargo clippy --all-targets --all-features -- -D warnings

# Python bindings (uses uv for package management)
# VIRTUAL_ENV must point at .venv so maturin installs into it, not system Python.
cd crates/ringgrid-py && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release && cd ../..

# WASM bindings
wasm-pack build crates/ringgrid-wasm --target web --release

# JSON Schemas (schemas/*.json, shipped in the npm package) — regenerate after
# touching any config / target-spec / render-options type or its doc comments.
# CI runs the --check form.
cargo xtask emit-schemas [--check]

# Run detector
cargo run -p ringgrid-cli --bin ringgrid-dev -- detect --image <path> --target <path> --out <path> --marker-diameter 32.0

# End-to-end synthetic eval (generate → detect → score)
.venv/bin/python tools/run_synth_eval.py --n 3 --blur_px 1.0 --marker_diameter 32.0 --out_dir tools/out/eval_run

# Score a single detection
.venv/bin/python tools/score_detect.py --gt <gt.json> --pred <det.json> --gate 8.0 --out <score.json>

# Regenerate embedded codebook/board constants (don't hand-edit these)
.venv/bin/python tools/gen_codebook.py --n 893 --seed 1 --out_json tools/codebook.json --out_rs crates/ringgrid/src/marker/codebook.rs
# tools/board/board_spec.json is the `hex_coded` example recipe rendered with `--name ringgrid_200mm_hex`:
cargo run -p ringgrid --features cli --bin ringgrid -- example --name hex_coded --out /tmp/board.toml
cargo run -p ringgrid --features cli --bin ringgrid -- gen /tmp/board.toml --out tools/board --formats json --name ringgrid_200mm_hex
mv tools/board/target_spec.json tools/board/board_spec.json
cargo build  # rebuild after regenerating
```

## Key Math Modules

- `conic/` — ellipse/conic types (`types.rs`), direct fitting (`fit.rs`), generalized eigenvalue solver (`eigen.rs`), RANSAC (`ransac.rs`)
- `homography/` — DLT with Hartley normalization + RANSAC (`core.rs`), refit & reprojection utilities (`utils.rs`)
- `ring/projective_center.rs` — unbiased center recovery from inner+outer conics

## Center Correction Strategies

Single-choice selector `DetectConfig::circle_refinement` (`CircleRefinementMethod`): `None` | `ProjectiveCenter` (default) | `Photometric`

CLI (both `ringgrid` and `ringgrid-dev`): `--refine {none,projective-center,photometric}`; when absent the config/default applies. `ringgrid-dev` keeps `--circle-refine-method` as an alias (tools use it).

The conic seed is computed once per marker: before grid labeling for fit-decode markers, and after completion for newly refitted markers only. Logic is in `pipeline/finalize/`.

After applying the output contract, `ProjectiveCenter` uses the final homography's vanishing line to fit one physical center to both rims (`pipeline/joint_center.rs`, `ring/joint.rs`). A failed fit preserves the seed. Successful updates trigger a homography refit.

`Photometric` starts from the same conic seed and uses its own final estimator, a per-marker fit of the blurred printed pattern (`ring/photometric_center.rs`, stage wrapper `detector/photometric_refine.rs`). It is opt-in because it costs milliseconds per marker, and it is the pipeline's last stage (`pipeline/photometric.rs`): `detect_into` in `pipeline/run.rs` (behind `detect` and the `study` variant) runs it exactly once per `Detector` call, on the finished result (after adaptive candidate selection, never per pass/tier/candidate), then refits the final homography and its `RansacStats` from the refined centers via finalize's `phase_final_h`. Its research-only API (per-pixel residuals, covariance diagnostics) is behind the non-default `study` cargo feature.

## Camera / Distortion Support

Optional radial-tangential distortion model (`pixelmap/`). When camera intrinsics are provided:
- Two-pass detection: pass-1 without mapper, pass-2 with mapper using pass-1 seeds
- Final centers mapped back to image space; ellipse/homography in working frame
- `PixelMapper` trait allows custom distortion adapters

Self-undistort mode estimates a division-model distortion correction from detected ellipse edge points, then re-runs detection with the estimated mapper.

## Versioning

The workspace version is defined once in `Cargo.toml` under `[workspace.package]`.
`ringgrid` and `ringgrid-cli` inherit it via `version.workspace = true`.

The three binding crates (`ringgrid-py`, `ringgrid-wasm`, `ringgrid-c`) are
`exclude`d from the workspace and each declares its own `[workspace]` table, so
they **cannot** use `version.workspace = true` — cargo inheritance is only
available to workspace members, and rewriting them to inherit breaks
`cargo metadata` outright. Their package fields are deliberate literals.

When bumping the version, update **seven** locations:
1. `Cargo.toml` — `[workspace.package] version` (single source of truth for workspace crates)
2. `crates/ringgrid-cli/Cargo.toml` — `ringgrid` dependency version
3. `crates/ringgrid-py/Cargo.toml` — `version` field + `ringgrid` dependency version
4. `crates/ringgrid-py/pyproject.toml` — `project.version` field
5. `crates/ringgrid-wasm/Cargo.toml` — `version` field + `ringgrid` dependency version
6. `crates/ringgrid-c/Cargo.toml` — `version` field + `ringgrid` dependency version
7. `crates/ringgrid-c/` packaging: `CMakeLists.txt` `project(... VERSION ...)` **and**
   `vcpkg/vcpkg.json` `version` (guarded against the tag by `publish-crates.yml`)

**Release step for the vcpkg port:** `vcpkg.json`'s version is what the
portfile's released-tarball mode fetches as `v${VERSION}`, so between the bump
and the git tag that mode cannot work. `portfile.cmake` therefore carries
`SHA512 0` between a bump and its tag — it fails and prints the expected hash,
rather than failing on a stale hash from an older release. **After tagging,
replace it with the real hash** (`shasum -a 512` of the
`github.com/VitalyVorobyev/ringgrid/archive/v<version>.tar.gz` tarball). CI is
unaffected either way — both vcpkg jobs build from the local checkout via
`RINGGRID_SOURCE_DIR`.

CI workflows (`.github/workflows/publish-crates.yml`, `release-pypi.yml`) verify
version consistency between the git tag and the Cargo/pyproject files using
`tomllib` (`publish-crates.yml` guards `ringgrid` + `ringgrid-c`, including
its `CMakeLists.txt` and `vcpkg.json`;
`release-pypi.yml` guards `ringgrid` + both `ringgrid-py` files + `ringgrid-c`;
`release-npm.yml` checks the wasm crate inline). The CI scripts also resolve
`version.workspace = true` by falling back to the workspace root, for the two
workspace member crates that do inherit.

After bumping, run `cargo update --workspace` at the root **and** for each of
the three binding crates so their sibling `Cargo.lock` files stay in sync.

**No `exr` in the graph (do not re-add it).** `image` is declared once at the
workspace root with `default-features = false` and an explicit codec set
(`png`, `jpeg`, `tiff`, `bmp`), and `imageproc` with `default-features = false`
(its `default` pulls `image/default` back in). That keeps `exr`, `ravif`/`rav1e`
and the rest of the codec stack out of every artifact — the published library,
the wasm cdylib and the C shared library alike. Restoring `image`'s default
features re-links an AVIF encoder into all of them and reintroduces `exr`, whose
`pulp` dependency breaks the MSVC link of `ringgrid-c`'s test binary under fat
LTO (`LNK1276: invalid directive`) and turns the Windows C/C++ ABI job red.

Check it with `cargo tree --edges normal -i exr`, which must print nothing.
The root `Cargo.lock` still lists `exr`/`ravif` as entries — a lockfile records
the union of the graph over all feature selections, and `imageproc` declares an
optional `image/default` path — but no build enables them, and
`cargo clean -p exr` finds no artifacts. The three binding lockfiles do not
list them at all.

## Feature Flags (ringgrid crate)

- `fs` (default; named `std` before 0.20) — file I/O only: `from_json_file`, `write_json_file`, `write_target_svg`/`_png`/`_dxf`. Disable for WASM targets. Test targets/examples that read files declare `required-features = ["fs"]` (and `tests/support/golden_scenes.rs` is `cfg(feature = "fs")`), so `cargo test -p ringgrid --no-default-features` builds.
- WASM crate uses `default-features = false` to exclude `fs`. Rendering is unaffected: `render_target_svg`/`_png`/`_dxf` and `render_target_artifacts` (PNG bytes included) work with the feature off, because `png` is a plain dependency — `image`'s png codec links it anyway, so it costs nothing.
- `cli` — the published `ringgrid` binary (`gen`, `gen-screen`, `detect`, `batch`, `example`). Off by default; implies `parallel`.
- `parallel` — runs independent work on rayon's global pool (`RAYON_NUM_THREADS` sizes it; no config knob): the proposal stage's gradient, voting and peak search (radsym `rayon`), each proposal's fit and decode, the per-marker centre corrections, the photometric stage's per-marker fits, and the scale tiers and adaptive candidates of multi-scale / adaptive detection. Off by default (a library does not start a thread pool unasked; wasm stays thread-free); `ringgrid-cli`, `ringgrid-py` and `ringgrid-c` enable it. Results are bit-identical to the sequential build: the work goes through ordered maps (`parallel::map_ordered`, `parallel::join`) and everything folded over them is folded afterwards in input order. It also enables radsym's `rayon` feature, which votes in fixed cache-sized tiles; its output too is identical for every thread count and with `rayon` off. CI checks it by running the golden snapshots (blessed sequentially) with the feature on (`--all-features`) and off (`-p ringgrid`).
- `study` — research-only photometric study API (`photometric_residuals`, `Detector::detect_*_with_photometric_residuals`). Off by default, not exposed by the bindings or schemas; `ringgrid-cli` enables it for its examples through a dev-dependency only, so `ringgrid-dev` is built without it.

## Documentation rules

- **User docs** (root `README.md`, crate READMEs, `book/src/`, rustdoc): current behaviour only. No ADR / study / backlog-ticket / PR references, no version-history phrasing ("since 0.x", "no longer", "removed in"), no `ringgrid-dev`. Breaking changes go to `CHANGELOG.md` and, when they need steps, `docs/migrations/`. `tools/ci/maintainability_guardrails.py --check-user-docs` lists violations and fails CI on any.
- **Developer docs** (`docs/decisions/`, `docs/studies/`, `docs/backlog.md`, `docs/performance.md`, `docs/development.md`): the current state — decisions in force with their rationale, current numbers, negative results, exact reproduction commands. No dated amendments, progress logs, superseded numbers, PR / branch / commit references or "previously"; rewrite in place, history lives in git and `CHANGELOG.md`. Details: `docs/development.md`.

## Decision-Making Rules

- **Never draw conclusions without reproducible evidence.** Every claim about correctness, performance, or behavior must be backed by a test, benchmark, or concrete reproducing example. "I believe this works" is not acceptable — run the code, show the output.
- **When in doubt, stop and ask.** If the task is ambiguous, the expected behavior is unclear, or there are multiple reasonable interpretations, do not guess. Ask the user for clarification before proceeding.
- **Do not speculate about root causes.** When debugging, reproduce the issue first, then form a hypothesis, then verify it with a test. Do not propose fixes based on reading code alone — run the failing case and confirm the diagnosis.

## Conventions

- Algorithms go in `ringgrid`; CLI/file I/O in `ringgrid-cli`
- External JSON uses `serde` structs (see `DetectionResult` in `pipeline/result.rs`)
- Never introduce OpenCV bindings
- `marker/codebook.rs` is generated; board target is runtime JSON (`tools/board/board_spec.json`) — regenerate via the generators / `ringgrid gen`, never hand-edit generated Rust
- Logging via `tracing` crate; control with `RUST_LOG=debug|info|trace`
- `lib.rs` is purely re-exports; type definitions live at their construction sites
- Keep one source of truth for shared configs/defaults: if a config is used by multiple stages, define it once and reuse it directly.
- Avoid mirrored structs (`*Params` vs `*Config`) that carry the same fields/defaults; consolidate into one type unless domains are genuinely different.
- Avoid duplicated thresholds/gating logic across modules; centralize constants and semantics.
- If a translation layer is unavoidable, document why it exists and ensure only one side owns defaults.
- Python package management uses `uv`. Virtual environment at `.venv`. Use `.venv/bin/python` and `.venv/bin/uv pip install` for all Python operations.

## CI / checks

GitHub Actions workflows in `.github/workflows/`:
- `ci.yml` — fmt, clippy, test, WASM build smoke test on push/PR; also the release
  workflow's `cargo test --workspace --all-targets --all-features --release` on ubuntu
  and macOS, which runs the per-platform golden snapshots (`tests/golden_entry_points.rs`)
- `publish-crates.yml` — publish ringgrid to crates.io on tag (ringgrid-cli is intentionally unpublished, installable from source)
- `release-pypi.yml` — build and publish Python wheels to PyPI on tag
- `release-npm.yml` — build and publish WASM npm package on tag (copies `schemas/` into the package via `tools/ci/package_schemas.sh`)
- `release.yml` — create GitHub release
- `publish-docs.yml` — build and deploy mdBook docs
- `audit.yml` — dependency audit

Run locally:
```bash
cargo fmt --all
cargo clippy --all-targets --all-features -- -D warnings
cargo test
```

## Regression Gate

The `/regression-gate` skill runs the full regression suite (invoke after significant changes):

1. Build release + Python bindings
2. Run 4 synthetic benchmarks + 1 real-world benchmark (rtv3d, local-only):
   - `bash tools/run_reference_benchmark.sh`
   - `bash tools/run_distortion_benchmark.sh`
   - `bash tools/run_blur2_benchmark.sh`
   - `bash tools/run_target_matrix_benchmark.sh`
   - `.venv/bin/python tools/run_rtv3d_eval.py` (skipped if `data/rtv3d_0` absent;
     primary strategy: adaptive detection; results in `docs/studies/real-data.md`)
3. Validate against `tools/ci/regression_baseline.json`
4. Run `tools/ci/maintainability_guardrails.py`

Baselines: `tools/ci/regression_baseline.json` (synthetic + rtv3d thresholds), `tools/ci/maintainability_baseline.json` (function size, dead code, doc coverage).
