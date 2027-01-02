# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.21.1] - 2027-01-02

Detection fixes. Nothing to change in your code: the API, the configuration, and
the target, lens and result JSON are those of 0.21.0. Detection results do
change, mostly by rings that were missing before. If you calibrated with
`Photometric` centres and a lens model, calibrate again.

### Fixed

- **Photometric centres with a lens model or self-undistort** were pulled towards
  the image centre: by 0.014 px on average for rings of 20 px radius under a
  strong lens (k1 = −0.35), growing with the squared ring size. Now the average is
  below 0.001 px. A calibration hid the error: its residuals looked normal while
  its rays were off by 0.04 px.
- **Centres 2–3 px off on rings with the right ID.** The outer ellipse could
  follow the ring's edge on one side and the code band on the other. Such a fit is
  now repaired from the image, or the ring is not reported.
- **Rings missing with a lens model or self-undistort.** Good rings that only the
  lens explains were dropped before the lens was applied. In rendered views with
  the camera's model, recall rises from 0.94 to 0.97 (mild lens) and from 0.86 to
  0.94 (strong lens). `Photometric` was not affected.
- **Rings missing near the image border of coded targets.** Complete rings there
  are now tried too, and reported when at least eight decoded markers around them
  confirm their position to 0.7 px. Together with the previous fix, recall within
  20 px of the border rises from 0.41 to 0.95 (mild lens) and from 0.25 to 0.93
  (strong lens) in the same views. Plain targets do not gain from this one. In a
  strongly distorted image detected without a lens model, a few rings elsewhere
  can be lost for those gained at the border.

## [0.21.0] - 2026-12-30

Breaking release: see the
[0.20 → 0.21 migration notes](docs/migrations/0.20-to-0.21.md).

### Added

- `DetectConfig::validate`. Every detection and proposal call checks the
  configuration and reports an unusable value with its field name
  (`DetectError::InvalidConfig`). Before, such values were clamped, replaced or
  made an image look empty.
- `LensModel`, a camera or division model read from JSON, and `ringgrid::gray`,
  the one conversion of colour images and raw pixel buffers.
- C: `ringgrid_last_error_message`, RGB images and padded rows.
- WebAssembly: detection with a lens model.
- Python: `diagnostics.timings`, two more fit metrics, `cfg.proposal_downscale`.

### Changed

- `Detector::propose*` and the functions of `ringgrid::proposal` return a
  `Result`, and `propose*` reject the adaptive and tiers modes.
- `circle_refinement` is written `none`, `projective_center` or `photometric` in
  JSON, like every other setting.
- `FitMetrics::n_angles_with_both_edges` is `n_angles_with_outer_edge`, which is
  what it counted.
- Unknown keys are errors everywhere in target, recipe and lens JSON.
- A target holds at most 16 384 cells and a PNG at most 600 million pixels,
  checked before memory is used.
- `ringgrid batch` exits with an error when an image failed.
- Python: config sections are immutable. Assign `dataclasses.replace(...)`; an edit
  in place used to be lost without a word. Unusable values, misspelt settings and
  derived parameters raise when they are assigned.
- Python hands images to the detector much faster: 0.14 ms instead of 8 ms for a
  5-megapixel gray array, 0.23 ms instead of 22 ms for RGB.
- C ABI 3: image functions take one `RinggridImage`, which replaces the `_rgba`
  variants, and an unusable config value is reported when the detector is
  created.
- WebAssembly: failures throw an `Error` instead of a string, and
  `default_board_json` is `default_target_json`.
- Detection is faster, above all on large images and with a lens model. On an
  Apple M4 Pro with 12 threads, 0.20.4 against this version:

  | | 0.20.4 | now |
  |---|---:|---:|
  | 720×540, single pass | 27.6 ms | 13.4 ms |
  | 720×540, adaptive | 40 ms | 30 ms |
  | 4096×3000, single pass | 330 ms | 124 ms |
  | 4096×3000, adaptive | 5.8 s | 1.4 s |
  | camera model, 720×540 | 84 ms | 30 ms |
  | self-undistort, 720×540 | 159 ms | 30 ms |

  Proposals are fitted in parallel (cargo feature `parallel`), and radsym 0.9
  votes large images in cache-sized tiles. On synthetic views the counts of wrong
  IDs, positions and centres are unchanged; single weak rings can appear or
  disappear.
- Adaptive detection of a 12-megapixel image needs about 2.0 GB of memory at its
  peak instead of 1.3 GB.
- `DivisionModel::distort_point` computes the exact inverse. The previous
  iteration could be more than 10 px off under strong distortion.
- JPEG images are decoded exactly as libjpeg-turbo decodes them, in the Python
  wheels, the C library and `--locked` CLI builds too. Some pixels change by one
  grey level, so results on JPEGs can move slightly.

### Removed

- `Detector::adaptive_tiers`: it ignored the configuration and did not return the
  tiers adaptive detection runs. Also `ScaleTiers::from_detected_radii`,
  `MarkerScalePrior::normalized` and `RansacConfig::default`.

### Fixed

- `CameraModel` and `DivisionModel` return `None` for points outside their
  domain. They returned a wrong point, 342 px off for a strong barrel lens 2 %
  past its limit.
- A partial `ransac` object in a config file keeps the defaults of its own
  section.
- `proposal.max_candidates: null` means no limit. It stopped at 4096.
- `StageTimings` covers both passes when a pixel mapper or self-undistort is
  used.
- `ringgrid batch` no longer overwrites a result when two images share a name
  without extension, or when an image is called `summary`.
- The C library can be moved after installation on macOS and Linux, and CMake
  rebuilds it when its Rust sources change.
- Python: `result.plot` no longer draws ellipses at the wrong place when a lens
  model or self-undistort was used, and `max_candidates=None` removes the limit.
- Colour image files give the same detections as the same image in an array.
- A known marker size on a widely spaced target finds its markers. The search
  radii came out reversed, and nothing was proposed.
- Plain boards anchor when one origin dot lies beside a glare. A clearly visible
  dot was left unread when a few percent of its surroundings were clipped, and
  the whole view then lost its board positions. Such a dot now completes a
  placement that the other two dots already show.
- Views with many small rings keep their labels when a camera model, a pixel
  mapper or self-undistort is used. The second pass started from at most 512
  rings of the first pass; in a view with more, the gaps could break the grid,
  and a fully visible board came back without IDs or positions. It now starts
  from every ring the first pass found (`seed_proposals.max_seeds` defaults to
  no limit).

## [0.20.4] - 2026-12-25

### Fixed

- Plain boards at the edge of detectability anchor reliably again. An origin
  dot is now compared with a plane fitted to the equivalent gaps around it
  instead of their median, so a drift of the background with blur or
  illumination no longer hides a dot or imitates one. Versions 0.20.1 to
  0.20.3 can leave a plain board unanchored that 0.20.0 anchors, and can
  anchor one wrongly under strong blur with the dots at or beyond the image
  border (4 of 13920 synthetic views). With the fix none of these views anchors
  wrongly and no correct anchor is lost. On real images, borderline boards are
  found again.
- No ring is reported at another ring's board position any more. Completion
  could label rings with their neighbours' cells where the labelled patch was
  slanted or broken, mostly on plain and sparse coded boards. It now fills cells
  next to labelled rings only, never labels a ring twice, and the final checks
  no longer take their limits from completed rings alone.
- A coded board whose rings form no grid is reported only when six rings with
  their own decode pass the final check. Before, up to three rings at wrong
  positions could remain from codes that agreed by chance.

## [0.20.3] - 2026-12-25

### Changed

- The browser demo is the
  [ringgrid lab on vitavision.dev](https://vitavision.dev/labs/ringgrid/). The
  published `demo/` and `book/demo/` pages redirect to it.
- Requires projective-grid 0.15.1, whose rect bound accepts either axis
  order, and drops the quarter-turn labelling retry for non-square rect
  boards. No detection change.
- Requires radsym 0.8 (was 0.5). Where neighbouring pixels share the highest
  proposal response, the first one is kept; before, all were dropped. In 4776
  synthetic runs, 53 give slightly different results, with no new false
  detection and the same centre accuracy.

## [0.20.2] - 2026-12-21

### Changed

- The default projective estimator jointly fits both rims using the board
  vanishing line. On matched synthetic 32 px rings with lens distortion,
  RMS fell from 0.141 to 0.027 px without calibration and from 0.132 to
  0.027 px with calibration. Labels and counts stayed fixed. Strong glare
  under heavy blur still produces larger errors. See the
  [joint fit study](docs/studies/joint-rims.md).

## [0.20.1] - 2026-12-21

### Changed

- Projective centres balance opposing samples on the two rims to reduce
  edge bias under blur and tilt. On the coded synthetic sweep, geometric
  mean RMS fell from 0.214 to 0.119 px under tilt and from 0.289 to
  0.096 px at blur σ ≥ 2 px. The returned marker set can change.
- Photometric refinement accounts for correlated blur across circular
  edges and sector boundaries. On held-out distorted scenes the combined
  changes reduced calibrated RMS from 0.027 to 0.020 px. The eight-worker
  fixed-scale benchmark took about 10% longer with photometric refinement.
  See [centre validation](docs/studies/center-validation.md) for coverage,
  camera modes and timing details.

### Fixed

- Corrected the centre sign and conditioning in synthetic ellipse metadata.
  Ground-truth centres are projected independently.

## [0.20.0] - 2026-12-12

Every detection mode is configuration: `DetectConfig::scale` selects fixed,
adaptive or tiered detection, `self_undistort` is optional, and each
`Detector` method honours every config field, in Rust and in every binding.
The public surface is tiered (`ringgrid::config`, `ringgrid::proposal`),
derived parameters are read-only, results group what belongs together, and
sparse coded targets (codes on a sublattice, plain rings elsewhere) are
generated and detected cell by cell. Adaptive and multi-scale detection run
in parallel under the new `parallel` feature. Upgrade steps for every
breaking item: [`docs/migrations/0.19-to-0.20.md`](docs/migrations/0.19-to-0.20.md).

### Breaking

- **One detection entry model** (ADR-031;
  [migration](docs/migrations/0.19-to-0.20.md#detection-modes-and-config)).
  - `DetectConfig::scale: ScaleMode` (`Fixed(MarkerScalePrior)` by default,
    `Adaptive { hint_diameter_px }`, `Tiers { tiers }`; JSON tagged by
    `mode`) replaces the `marker_scale` field. Set it with `set_scale` /
    `with_scale`; `ScaleMode::fixed_diameter_px` replaces the diameter-hint
    helpers and constructors.
  - `DetectConfig::self_undistort` is `Option<SelfUndistortConfig>` (`None`
    by default); `SelfUndistortConfig::enable` is removed.
  - `Detector` keeps `new`, `with_config`, `config`, `update_config`,
    `detect`, `detect_with_mapper`, `detect_with_diagnostics(image,
    Option<&dyn PixelMapper>)`, `propose`, `propose_with_heatmap` and
    `adaptive_tiers`. Removed: `with_marker_scale`,
    `with_marker_diameter_hint`, `from_target_json_file*`,
    `detect_adaptive*`, `detect_multiscale`, `detect_with_mapper_diagnostics`,
    `config_mut` and the adaptive `study` twins.
  - `DetectError::UnsupportedMode` (adaptive or tiers with a mapper or
    self-undistort) and `DetectError::ConflictingLensModels` (a mapper plus
    self-undistort) are returned where a setting used to be silently ignored.
  - `DetectConfig::require_complete_board`, `DetectError::IncompleteBoard`
    and the CLI `--strict` flag are removed; gate on
    `result.board_frame.is_some_and(|f| f.complete)`.
  - `PixelMapper` requires `Send + Sync`.
- **Derived parameters are read-only**
  ([migration](docs/migrations/0.19-to-0.20.md#derived-parameters)).
  `proposal.{r_min, r_max, min_distance}`, `edge_sample.{r_min, r_max}`,
  `outer_estimation.search_halfwidth_px`, `marker_spec.r_inner_expected` and
  `decode.code_band_ratio` are derived from the scale and the target only.
  In JSON they are output-only (`readOnly`; a document or overlay value is
  ignored). `Detector::config_mut` is replaced by
  `Detector::update_config(|cfg| ...)`, and every way into a `Detector`
  re-derives them. `DetectConfig::target` is private (`target()`,
  `with_target`). `ProposalConfig::new(r_min, r_max, min_distance)` builds a
  standalone proposal config.
- **Module tiers and features**
  ([migration](docs/migrations/0.19-to-0.20.md#modules-and-features)).
  Per-stage tuning types moved to `ringgrid::config`, the standalone proposal
  stage to `ringgrid::proposal`. The cargo feature `std` is renamed `fs`.
  More public types are `#[non_exhaustive]` (enums need a wildcard arm,
  structs a constructor or builder).
- **JSON config is strict**
  ([migration](docs/migrations/0.19-to-0.20.md#json-config)). Every config
  section rejects unknown keys, so `marker_scale`, `require_complete_board`,
  `self_undistort.enable`, the pre-0.8 alias
  `projective_center.max_center_shift_px` and other removed keys fail to load
  instead of being ignored. `PhotometricConfig::max_center_shift_px` is
  renamed `max_correction_shift_px` (Rust, JSON, Python).
- **Result model**
  ([migration](docs/migrations/0.19-to-0.20.md#results)).
  - `DetectionResult::center_frame` is removed: centres are always image
    pixels.
  - `board_frame` is `Option<BoardFrame { kind: BoardFrameKind, complete }>`;
    `board_complete` is removed. JSON:
    `"board_frame": {"kind": "absolute", "complete": true}`.
  - `CenterSource::Photometric(PhotometricCenter { cov, systematic_px, blur })`
    replaces `DetectedMarker::{center_cov, center_systematic_px, blur}`; read
    it with `DetectedMarker::photometric()`. JSON `center_source` is an object
    tagged by `kind` for every marker. `CenterSource` is no longer `Eq`/`Hash`.
  - `DetectedMarker::grid_coord` is a `GridCoord { u, v }` (JSON still
    `[u, v]`).
- **Target model**
  ([migration](docs/migrations/0.19-to-0.20.md#targets)).
  - `GridCoord` replaces `projective_grid::Coord` in `TargetCell::coord` and
    `TargetLayout::{cell_xy_mm, id_of, coord_of_id}`; no public item names a
    `projective_grid` type, and `TargetLayout::lattice_kind` is removed.
  - `CodedRingSpec` is `#[non_exhaustive]`: build it with
    `CodedRingSpec::new(ring_width_mm)` and its `with_*` setters.
  - `TargetLayout::max_marker_id()` returns `Option<usize>` (`None` on a
    plain target); `marker_bounds_mm()` and `marker_span_mm()` no longer
    return `Option`.
  - Target JSON is unchanged (`ringgrid.target.v6`).
- **Errors** ([migration](docs/migrations/0.19-to-0.20.md#errors)).
  - `TargetGenerationError` is `#[non_exhaustive]` with the same variants
    with and without `fs`; `Image` and `PngEncoding` become one
    `Encoding(Box<dyn Error + Send + Sync>)`. `TargetLoadError::Io` always
    exists.
  - `ScreenTargetError` variants carry the offending values, and `Png` becomes
    `Encoding`.
  - `TargetValidationError`: the ring-geometry fields are renamed
    `marker_* → ring_*`; `CodebookCapacityExceeded` reports `n_coded_cells`
    (was `n_cells`), and `IdAssignmentLength::expected` is the coded-cell
    count (both equal the cell count on a fully coded target).
- **Bindings follow the Rust model**
  ([migration](docs/migrations/0.19-to-0.20.md#bindings)).
  - Python: the scale is `cfg.scale` (`FixedScale`, `AdaptiveScale`,
    `TiersScale`), `cfg.self_undistort` may be `None`; `detect_adaptive*`,
    `detect_multiscale`, `detect_with_mapper_diagnostics`, `marker_scale`, the
    flat shortcuts (`completion_enable`, `inner_fit_required`,
    `homography_inlier_threshold_px`, `self_undistort_enable`) and the
    `ProposalDiagnostics` alias are removed. Results expose `GridCoord`,
    `CenterSource`, `PhotometricCenter` and `BoardFrame`. `ScaleTier` /
    `ScaleTiers` serialize in the native form (`ScaleTiers.to_list` /
    `from_list`).
  - WebAssembly: `with_marker_scale`, `with_marker_diameter`,
    `detect_adaptive*` and `detect_multiscale*` are removed; select the mode
    with `with_config(board, '{"scale": {...}}')` or `update_config`.
  - C ABI version 2: `ringgrid_detector_with_marker_{scale,diameter}`,
    `ringgrid_detect_adaptive*`, `ringgrid_detect_multiscale*` and
    `ringgrid_detect_with_mapper_diagnostics*` are removed;
    `ringgrid_detect_with_diagnostics(_rgba)` takes a nullable `mapper_json`,
    and `ringgrid_detector_with_config` a partial config. The C++ wrapper
    follows.
  - The scale-tier presets of all bindings return the canonical `ScaleTiers`
    JSON (`[{"prior": {...}}, ...]`).

### Added

- **Sparse coded targets** (ADR-030). `CodedRingSpec::code_period` (`k`,
  `NonZeroU32`, default 1) codes only the cells whose lattice coordinates
  differ from the first cell's by multiples of `k`; every other cell is a
  plain ring filling the coded marker's footprint. Capacity scales with `k²`
  (a 100 × 100 rect board at `k = 3` with the extended profile: 10 000
  markers, 1 156 coded).
  - Target JSON stays `ringgrid.target.v6` (`coding.code_period` written
    only above 1). `TargetLayout::n_coded_cells()`,
    `TargetLayout::with_code_period(k)` (re-codes and re-validates;
    `TargetValidationError::CodePeriodOnPlainTarget` on a plain target) and
    `TargetLayout::coded(lattice, ring, spec)` for boards too large to code
    fully.
  - SVG, PNG, DXF and screen rendering draw the filled footprint on plain
    cells; the CLI recipe takes `code_period`, with the example recipes
    `hex_coded_k2`, `hex_coded_k3`, `rect_coded_k2`, `rect_coded_k3` and
    `rect_coded_k3_large`. Python `Coded16.code_period`,
    `TargetLayout.coded_hex` / `coded_rect(code_period=)` and
    `with_code_period`; WebAssembly `coded_{hex,rect}_target_json` take an
    optional `code_period`.
  - Detection identifies every cell: coded cells decode and anchor the board,
    and every labeled ring is reported with its `grid_coord` and
    `board_xy_mm`; `id` is the cell's ID, `None` on plain cells. The anchor's
    chance model counts coded cells, and ID correction never runs on sparse
    targets. Fully coded and plain targets detect as before.
  - Photometric refinement refines every labeled cell with its own print
    (code band or filled footprint) and estimates print radii from the
    markers that print each edge.
  - `docs/studies/anchoring.md` and
    `tools/run_sparse_sparsity_study.py`: capacity per `k`, how much of the
    board a view must show to anchor (about 3k × 3k cells), runtime against
    `k`.
- `parallel` cargo feature (off by default): proposal voting, the photometric
  per-marker fits, and the tiers and candidates of multi-scale and adaptive
  detection run on rayon's global pool (`RAYON_NUM_THREADS`). Results are
  bit-identical to the sequential build. The `cli` feature, `ringgrid-cli`
  and the Python and C bindings enable it; the WebAssembly package does not.
- `Detector` implements `Debug` and `Clone`.
- Python detection, proposals and target rendering release the GIL, so one
  `Detector` serves several threads concurrently. The examples
  `detect_adaptive.py` and `detect_multiscale.py` become
  `detect_scale_modes.py`.
- Photometric fit benchmark (`cargo bench -p ringgrid --features study
  --bench photometric_fit`, thread CPU time) and a test pinning its fit
  outputs.

### Changed

- `radsym` 0.4.4 → 0.5.
- `StageTimings` of multi-scale and adaptive calls: the stage fields are work
  summed over every tier and candidate (with `parallel` they can exceed the
  wall-clock `total_ms`).

### Fixed

- **`ScaleTiers::two_tier_standard()` covers the ring sizes it is for.** Its
  tiers are `[12, 36]` and `[24, 72]` px (were `[14, 42]` and `[36, 100]`),
  for rings of about 20–66 px; the old tiers left a hole between 36 and
  56 px (45 px rings on `testdata/target_3_split_00.png`: 4 markers and no
  IDs, now 90 IDs). Adaptive detection runs the preset as one of its
  candidates, so its output changes where that candidate now anchors.
- **Non-square rect boards label in every orientation.** On a frontal,
  axis-aligned view the grid labeling of a non-square board (plain or coded)
  could be refused when a sub-pixel shift flipped the axis order it was
  checked in; it is now retried against the quarter-turned bound. On 864
  views of eight non-square boards, 797 label instead of 760 and 374 anchor
  instead of 357, with no wrong outputs before or after.
- **The printed scale bar no longer overlaps the board or its label.** It
  sits one bar height below the board's lowest ink, with its label to its
  right. The strip is part of the drawn content: a `FitContent` page grows by
  it when needed (`rect_24x24` with a 5 mm margin: 343.2 → 351.2 mm square), a
  fixed page must hold it (`include_scale_bar = false` drops it). Marker
  geometry in board millimetres is unchanged.

### Performance

- The photometric centre fit is about 2.1× faster per fit (2.4–6 ms at a
  20 px outer radius, 10–26 ms at 45 px); results change by rounding only
  (≤ 1.6e-10 px in the golden snapshots).
- Under `parallel`, the photometric stage runs its per-marker fits
  concurrently (107-marker fixture, 12 cores: 2.4–3.9 s → 0.29–0.79 s).
- Adaptive and multi-scale detection run their tiers and candidates in
  parallel, and every proposal pass over one image shares its gradient. On
  `testdata/target_3_split_00.png` (12 cores) adaptive detection goes from
  467 to 88 ms, with `--refine photometric` from 665 to 291 ms; one thread
  runs as fast as before.
- With radsym 0.5 the proposal vote itself runs in parallel, and the passes
  known together (the adaptive candidates' tiers and the scale probe, the
  tiers of `ScaleMode::Tiers`) are voted in one shared call, each distinct
  radius once. Measured on top of the previous item: `detect` 38 → 30 ms,
  adaptive 75 → 60 ms (one thread 422 → 228 ms). Response maps change by
  `f32` summation order only: the golden snapshots are unchanged, and the
  rtv3d captures give 8300 adaptive IDs (8299 before).

### Documentation

- The README, crate READMEs and book are rewritten around the current API:
  a 15-page book whose Rust code is compiled examples and whose CLI/JSON
  output comes from real runs; README Rust snippets compile as doctests.
- Illustrations are rendered deterministically by
  `tools/render_doc_assets.py` into `book/src/assets/`.
- Developer docs (ADRs, studies, performance, backlog, development guide)
  describe the current state only; `docs/tuning-guide.md` moved into the
  book's Configuration & Tuning page.
- CI checks the user docs with
  `tools/ci/maintainability_guardrails.py --check-user-docs`.
- The docs state the default scale prior's measured working range: the
  14–66 px prior detects rings of about 30–56 px reliably; set
  `ScaleMode::fixed_diameter_px(d)` for a known size, or use `Adaptive`.

## [0.19.3] - 2026-12-11

### Changed

- `projective-grid` 0.14.4 to 0.15.0. Its 0.14.5 labeling fixes (a hex
  component survives a hole; the lattice fit is an exact f64 DLT) label more
  of the board: plain hex boards under lens distortion go from 0.57 to 0.95
  recall in the precision harness, and rtv3d adaptive IDs from 8258 to 8299.
  With the unconfirmed-ring test below, the coded synthetic sweep reports
  exactly the same off-centre markers as on 0.14.4 (issue #130). Only one
  `projective-grid` copy is built again downstream.

### Fixed

- A ring whose own code band did not decode is no longer reported when it sits
  more than 2 px from where a homography fitted to the decoded rings within
  three lattice steps puts its cell, judged only when at least eight of them
  surround it (a new test in the final geometric verification). Under strong
  uncorrected lens distortion, rings labeled from the lattice or refit by
  completion at the image edge sat 2–3 px off side by side, where the
  neighbour tests could not see them (issue #130). The four-tier entry point
  on a distorted coded hex sweep goes from 99.05 % to 99.63 % of IDs within
  1 px with projective-grid 0.15. The test only interpolates, so scenes where
  few rings decode (blur, low contrast) are unaffected. On the rtv3d captures
  it costs 1.4 % of adaptive IDs (8376 → 8258), mostly rings 1.5–3 px from
  their photometric centres.
- Every choice among lattice symmetries (relative-frame canonicalization, the
  decoded-ID origin vote, the dot-evidence ranking) is keyed by the transform,
  not its position in projective-grid's symmetry table, so it no longer
  depends on that table's order (#131).

### Security

- Lockfiles (workspace and the Python, WASM and C bindings) move to
  `serde_json` 1.0.157 for RUSTSEC-2026-0649 and RUSTSEC-2026-0650 (#135).

## [0.19.2] - 2026-12-06

### Changed

- `radsym` 0.4.1 to 0.4.4 (`box-image-pyramid` 2.1), which also removes the
  duplicate `box-image-pyramid` from the dependency graph. Golden snapshots
  are unchanged; `projective-grid` stays on 0.14.4.
- Review app (`tools/review/app`, internal tool): `@vitavision/stage2d` 0.17.

## [0.19.1] - 2026-12-04

### Fixed

- Small plain boards with origin dots anchor again under blur. A dot site
  whose window clipped less than its neighbours' was not read, and a
  blurred dot darkens its own window: on clipped white paper (a
  well-exposed print, a noise-free render) every dot went unread from blur
  σ 2 px, so rect 6 × 7 and 10 × 12 and hex 5 × 5 and 9 × 9 boards at 47 px
  rings no longer anchored. Only a site clipped more than its neighbours (a
  glare) is now left unread, and the dot fit samples whole pixels, so noise
  on white paper no longer makes equivalent sites look clipped differently.
  On rect and hex boards 5 × 5 to 12 × 12, rings 12–60 px, blur σ 0.5–3 px,
  clean, noisy and dim, 514 of 540 views anchor (318 in 0.19.0), none
  wrongly; on a focus-gradient capture of a plain rect board 96 of 115
  views with the triad in view anchor (92), all correct.

## [0.19.0] - 2026-12-04

The photometric centre reports an honest error: a statistical covariance with
a floor for sharp markers, plus the predicted blur-gradient displacement as a
separate systematic term, and it no longer releases centres blurred beyond a
quarter of the marker radius. Plain boards anchor their origin under defocus.
Photometric confidences move and strongly blurred markers drop out (below).

### Added

- `study` feature: `PhotometricStudyOptions` (fixed print radii, validated
  against the target, and the projectively corrected ink-moment comparator)
  and `Detector::detect[_adaptive]_with_photometric_study`; the ignored
  `center_metrology_matrix` test, the `metrology_frame` example and the
  real-capture / focus-field study tools.
- `DetectedMarker::center_systematic_px` (`Option<[f64; 2]>`, serialized
  when present): the systematic part of a photometric centre's error, the
  bias a blur gradient across the marker causes, `κ(σ/R) · σ · ∇σ` towards
  the sharper side. An uncertainty to add, not a correction:
  `DetectedMarker::center_error_cov()` returns `center_cov + b bᵀ`, the
  covariance to weight by. In Python, C and WASM JSON alike.
- `PhotometricConfig::center_floor_rel` (default 0.0015): a floor of the
  reported centre standard deviation, as a fraction of the outer radius,
  added in quadrature to `center_cov` (0 reports the fit's covariance alone).
- `PhotometricStatus::TooBlurred` (`"too_blurred"`).

### Changed

- Photometric print radii: the per-image consensus is the plain mean of the
  converged free-radii fits within 4 robust sigmas of their median (it was
  precision-weighted and gated, which favoured thick-stroke fits and biased
  it low by 1–2.7 % where blur and stroke width trade off), accepted when its
  standard error is at most 0.008 of the outer radius; free-radii fits get
  4× the iteration budget.
- Photometric model: the blurred circular edge is second order in `σ/R`
  (`Φ(z (1 − ε²/4) + ε/2)`); real-image photometric centres move by about
  0.008 px RMS.
- Photometric centre error model: `center_cov` includes the floor above
  (sharp markers on real captures scattered 1.6–2.6× more than stated); the
  blur-gradient coefficient depends on `σ/R` (an envelope from −3 to −1.4
  over Gaussian and disc PSFs) instead of the constant −1.24; `confidence`
  uses the total `center_error_cov()`. Photometric confidences drop on
  sharp markers (by about 0.2 on synthetic images); a threshold tuned on
  them needs retuning.
- A photometric fit whose blur exceeds a quarter of the outer radius is
  rejected (`too_blurred`) and the marker keeps its previous centre; such
  centres were released without a blur estimate and up to 0.7 px off. A
  marker whose edge-fitted confidence is then below `min_confidence` is no
  longer reported.
- Plain-board origin anchoring reads the origin dots as evidence: at every
  candidate dot site a disc fit in the gap, on a homography of the labeled
  rings around the site, normalized against the equivalent empty sites
  nearby; a site reads present, absent or undecided with stated error
  rates, and a view anchors only when one placement's posterior error
  probability is at most 1e-3, with at least two dots present and all three
  measured. Sites clipped unlike their neighbours (a glare and its halo) are
  not read. It replaces the absolute contrast thresholds (0.10, margin
  0.05), which failed on dark, low-contrast and blurred images. On a
  focus-gradient capture of a plain rect board, 92 of the 115 views with the
  triad in view anchor (23 before), all correct; on synthetic sweeps (blur
  σ 0.6–4 px and focus gradients, rings 12–40 px across, rect, displayed
  rect and hex boards, glare) 367 of 576 views with the triad in view anchor
  (238 before) and 148 of 288 with it near the image border (124 before),
  none wrongly. A view whose triad the image border cuts stays unanchored,
  as before.

### Fixed

- A photometric fit on a patch more than half masked as saturated whose
  centre σ exceeds 0.08 px is rejected as `insufficient_pixels`, and the
  marker keeps its previous centre (such fits were accepted up to 2.2 px off).
- Anchored plain completion grows the labeled patch one lattice ring per
  round, as unanchored completion does, instead of one sweep over the whole
  board. The sweep seeded cells far from the patch from the refits made just
  before, a chain that strong perspective walked onto the neighbouring ring,
  so whole columns were reported one cell off.

## [0.18.0] - 2026-11-22

The photometric centre now reports the blur it measured: each marker carries
its edge width, PSF anisotropy and their covariance, usable as a focus
observation (differences between markers of one image). Detection results are
otherwise unchanged. Breaking: one diagnostics field moved (below).

### Added

- **`DetectedMarker::blur`** (`BlurEstimate`, re-exported at the crate root;
  Python `ringgrid.BlurEstimate`): the blur the photometric fit measured at
  each photometric centre — `sigma_px`, the Gaussian edge width including
  pixel integration (≈ `√(σ_psf² + 1/12)`), the PSF `anisotropy` `[a, b]`,
  and `cov`, the 3×3 covariance of `(σ, a, b)` from the correlation-aware
  sandwich of `center_cov`. `cov` is honest for differences between markers
  of one image; with print radii estimated per image (the default) every
  marker of an image shares one further σ offset it does not contain
  (≈ 0.001 px coded, 0.008–0.05 px plain). `None` when σ exceeds a quarter
  of the marker's outer radius in pixels. Measured accuracy and limits: the
  book's *Photometric Center Refinement → Blur*.
- `study` feature: `PhotometricResidualMarker::blur_covariance` and
  `blur_covariance_white`.
- `study` feature: `PhotometricResidualMarker::blur_gradient_bias`, the
  predicted blur-gradient bias `−1.24 σ ∇σ` of an accepted centre (∇σ from
  the neighbouring markers' fitted blur); `blur_gradient_bias_matrix`
  reports the centre corrected by it (ALGO-018, closed).

### Changed

- **Breaking (diagnostics tier):** `PhotometricMetrics::blur_sigma_px` is
  removed (Python `PhotometricMetrics.blur_sigma_px` too); read
  `DetectedMarker::blur.sigma_px`. Detection results are unchanged.

## [0.17.0] - 2026-11-19

Detection finds far more markers on dark, low-contrast and blurred images and
on large rings: the outer-edge gate is contrast-relative, completion reaches
rings of any size, and the inner-edge search follows blur (rtv3d adaptive
4985 → 8376 IDs with no duplicate or conflicting ID; no new wrong ID in the
precision audit). Decoding samples the code band at its true
sub-sector phase and accepts only exact matches of the target's own codewords
(ADR-027); a photometric centre's `confidence` follows its predicted centre
error (ADR-029); on large plain plates seen obliquely `detect_adaptive`
reports 99 % of the fully visible rings (was 62 %); and
screen targets render a target fitted to a display. Breaking: decode,
completion, recovery and ID-correction config fields are removed or
redefined, and `DecodeMetrics` reports only the exact match; see
[`docs/migrations/0.16-to-0.17.md`](docs/migrations/0.16-to-0.17.md).

### Added

- **Screen targets.** `TargetLayout::render_fitted_screen_target`
  (`ScreenTargetOptions` → `ScreenTargetArtifacts`) fits a target template to a
  display: it scales the template to a requested drawn marker diameter, fits
  the grid with the most markers inside the screen margins, and renders a
  native-resolution 8-bit grayscale PNG by area coverage (8 × 8 samples per
  pixel) with marker centres at their exact, unsnapped positions. Returns the
  fitted `target_spec.json` and the screen placement. Exposed as
  `ringgrid gen-screen`, the Python method of the same name,
  `render_fitted_screen_target_json` in WASM, and a dialog in the review tool.
  The print PNG is binary and, at a display's own resolution, matches the
  binary mode of `docs/studies/displayed-target.md` (5.0 µm marker-to-marker
  photometric centre error against 0.6 µm with 16 grey levels in that
  simulation of a 166 dpi e-reader). See the book's *Screen targets* section.

### Changed

- **Defocused rings keep their inner edge.** Blur merges each ring stroke's
  two edges, which pulls the inner edge's derivative peak towards the centre
  (and the outer edge's outwards) by up to the blur sigma, so in defocused
  rows the inner-edge search's peak sat on its fixed window's inner bound
  (`PeakAtSearchWindowEdge`): no inner ellipse, no projective centre, ring
  not reported. When the nominal search ends there, it now searches once
  more with that bound moved in by `(1 + r_inner) σ / R`, `σ` from the outer
  edge's measured ramp width; rays vote within the nominal window's width
  around the selected radius. Rings whose nominal search succeeds are
  unaffected.
- **A cell held by an unreportable ring is not lost.** A labeled ring the
  output contract would drop because its confidence is below
  `min_confidence` (not only because it lacks a corrected centre) now has its
  cell offered to completion's refit, and `detect_adaptive`'s candidate join
  replaces such a ring with another candidate's reportable one at the same
  cell. The output contract also no longer reports a ring whose outer radius
  is below the inner-as-outer `ratio_threshold` of its neighbours' (its outer
  fit took an inner edge).
  rtv3d (102 tiles): adaptive 7408 → 8376 IDs, photometric 8981 → 9033;
  "gap" cells (missing between two detected lattice neighbours) 738 → 226;
  no duplicate or conflicting ID; centres > 2 px off the local lattice (LOO
  proxy) 124 → 128 (at confidence ≥ 0.1: 16 → 15). Precision
  audit: no new wrong ID, position or homography; the newly reported
  markers are > 1 px off for 0.6 % in confidence [0.03, 0.1), 0.1 % in
  [0.1, 0.2), none above.
- **The outer-edge depth gate is contrast-relative.** An edge point needed an
  absolute intensity step of 8 % of full scale across ±2 px, which dark or
  low-contrast images (and blurred edges) fail while the same view at full
  gain passes. The point must now sit on the edge's full ink-to-paper rise
  along the ray (however wide blur makes it), and that rise must be 0.4 of
  the ray's own swing, above an absolute noise floor
  `edge_sample.min_ring_depth` (default 0.08 → 0.03). Inner-as-outer
  recovery uses the same gate; its relaxed
  `inner_as_outer_recovery.min_ring_depth` override is removed.
- **Completion reaches rings of any size.** The refit's edge search was capped
  by `completion.roi_radius_px`, derived from the scale prior (30 px for the
  default prior), so `detect_adaptive` could not complete rings larger than
  that. It is now sized from each cell's expected radius (neighbour median),
  and `completion.roi_radius_px` (and the dev CLI's `--complete-roi-radius`)
  is removed.
  rtv3d (102 tiles): adaptive 4985 → 7408 IDs, photometric 5874 → 8945,
  tiles under 10 IDs 2 → 0, no duplicate or conflicting ID; the new
  adaptive IDs arrive at low confidence (74 % below 0.1). Precision audit:
  0 wrong IDs before and after, centres > 1 px off 336 → 290.
- **Decoding reads the code band at its true sub-sector phase and accepts only
  exact matches of the target's own codewords.** The 16 sectors were sampled
  on a fixed grid; cyclic matching absorbs whole sectors only, so at a
  half-sector offset every sampled sector straddled two printed ones. The
  decoder now samples densely, picks the phase that separates the sector
  means best, matches dark-on-light only, against the codewords the target's
  cells carry, and accepts distance 0 only. Raw decodes contradicting their
  lattice cell on the rtv3d captures: 26.9 % → 0.31 %; correctly decoded
  rings 59 % → 89 %; final IDs on the 86 anchored tiles 4021 → 4062, none
  wrong before or after (ADR-027).
- **Anchor votes check the code rotation.** A decode votes only for lattice
  symmetries under which its decoded code rotation is the one the board
  predicts at that ring; the chance model counts the measured agreement rate
  of misreads. Two agreeing decodes now anchor boards of 611 cells or more.
- **A photometric centre's `confidence` follows its predicted centre error
  (ADR-029).** Its centre support is `1/(1 + σ/0.03 px)`, `σ` from the fit's
  covariance plus the blur-gradient bias it does not correct
  (`1.24 · σ_blur · |∇σ_blur|`, the gradient from the neighbouring fits'
  blur); edge sharpness no longer enters it. The old 0.1 px scale left the
  covariance factor at 0.93–0.99 for nearly every fit, so the confidence
  ranked edge width and ring size instead. Synthetic study (held-out
  scenes): rank correlation with the true error −0.39 → −0.56, ROC AUC for
  errors beyond 0.05 px 0.82 → 0.92; a confidence cut now keeps blurred
  centres that are as precise as sharp ones. The rtv3d symptom that
  prompted it — the top band with the worst leave-one-out residuals and the
  highest confidence — was mostly the displayed board's geometry, which
  grows with ring size in pixels. `tests/precision_audit.rs` takes
  `RINGGRID_PRECISION_REFINE` to run the sweep with another refinement.
- **rtv3d evaluation measures adaptive detection** (repository tooling, not
  shipped). `tools/run_rtv3d_eval.py` runs `ringgrid detect` without
  `--marker-diameter` (`detect_adaptive`, the primary gated strategy) and with
  `--refine photometric`, next to the single-pass A/B/D strategies, and reports
  IDs per tile, tiles with 0 / fewer than 10 IDs, IDs per tile-row band and
  runtime. The review server takes `--primary NAME` (the run the page opens
  as A) and allow-lists the repo's `ringgrid` build. Status, failure modes
  and next steps: `docs/studies/rtv3d-status.md`.

### Removed

- `DecodeConfig::max_decode_dist`, `min_decode_margin`,
  `min_decode_confidence` and `codebook_profile` (the profile is the
  target's); the matching `ringgrid-dev` flags and Python aliases.
- `DecodeMetrics::best_dist`, `margin`, `decode_confidence`;
  `best_rotation: u8` is replaced by the continuous `rotation: f32`.
- The inverted-polarity decode fallback.
- `IdCorrectionConfig::confirm_by_consistency` and its pass (it promoted
  non-exact decodes, which no longer exist); `seed_min_decode_confidence` is
  renamed `seed_min_confidence` (it gates IDs without their own decode by
  marker confidence).
- `CompletionConfig::roi_radius_px` and the dev CLI's `--complete-roi-radius`
  (completion's reach follows each cell's expected ring radius), and
  `InnerAsOuterRecoveryConfig::min_ring_depth` (recovery uses the detector's
  edge gate). See
  [`docs/migrations/0.16-to-0.17.md`](docs/migrations/0.16-to-0.17.md).

### Fixed

- **Large plain rings on oblique views (ADR-026).** On 56 real views of a
  58 × 58 plain precision plate (rings ~110 px, axis ratio down to 0.57, a
  focus gradient) `detect_adaptive` with photometric centres reported 62 %
  of the fully visible rings and left three views unanchored; it now reports
  94 %, every view anchored, no wrong label. Precision harness: +12 %
  correct markers, wrong IDs / positions / labels unchanged in scope.
  - The outer fit re-samples every ray at the fitted ellipse (ellipse-exact
    refinement) after a seed pass whose window covers the second-harmonic
    model's error on eccentric rings.
  - Grid labels are checked against the fitted ring shapes: a sheared lattice
    basis is re-indexed, an unexplainable labeling refused.
  - A photometric centre's confidence measures sharpness against the ring's
    size (`max(3 px, 0.1875 r)`).
  - `detect_adaptive` ranks candidates by reported board positions and skips
    the code-band scale probe for plain targets.
  - Completion refits anchored rings whose centre correction failed.
  - Coded completion refits need 3 fitted rings within 3 lattice spacings
    (no extrapolated IDs under lens distortion).
- **The last recall tail on large plain plates (ADR-028).** On the same 56
  views `detect_adaptive` with photometric centres now reports 99.0 % of the
  fully visible rings (was 94 %), no wrong label.
  - Geometric verification's local test takes second differences of each
    marker's deviation from the final homography (perspective cancels; the
    raw neighbour midpoint missed by 2–3 px on large oblique rings), runs on
    the markers the global test keeps, tests corner markers one-sided, and
    removes labelled markers no test can vouch for (no labelled neighbour,
    global threshold loosened past half a pitch by uncorrected distortion).
  - With photometric refinement verification runs after the photometric
    stage, on the refined centres.
  - An accepted photometric centre's `confidence` uses the fit's centre
    covariance instead of rim coverage and inner-edge agreement.
  - `detect_adaptive` joins the anchored markers other candidates found at
    cells the selected one lacks (same board placement), then re-verifies.
- **Coverage tooling:** `tools/score_coverage.py` scores a detection on a real
  image without ground truth (expected rings from a homography fit, wrong-label
  suspects, H / H+k1 residuals); `tools/run_ipgs_eval.py` drives it on the
  private plate dataset.

## [0.16.0] - 2026-11-17

Detection fails closed: it reports fewer markers rather than a wrong ID,
board position or centre, coded targets are identified from the grid, and
`confidence` predicts centre accuracy behind one `min_confidence` knob. Plain
targets anchor partial views of large boards and their photometric fits
converge. Breaking: only `ringgrid.target.v6` target JSON loads, and dead and
research-only API items are removed; see
[`docs/migrations/0.15-to-0.16.md`](docs/migrations/0.15-to-0.16.md).

### Added

- **Detection review tool** (`tools/review/`, repository tooling, not
  shipped): a local web page for reviewing detection results on real images —
  flag wrong IDs, centres and false positives, pin missed markers, compare
  detector runs — writing the feedback as JSON to be read back as ground
  truth.

### Changed

- **`DetectedMarker::confidence` now predicts centre accuracy, and
  `DetectConfig::min_confidence` (default `0.03`) is the one knob trading
  recall for it.** Confidence = decode / fit evidence × outer inlier ratio ×
  `1/(1 + rms/2)` × rim coverage `exp(−gap/(π/4))` × inner-edge ray agreement
  × sharpness `1/(1 + (w/3 px)²)` (`w`, the outer edge width, is new in
  `FitMetrics::outer_edge_width_px`) × border `min(1, d/2)` (`d` in outer
  radii). Precision harness, single-board in-range scenes: ROC AUC for a
  centre error beyond 1 px 0.95 (previous confidence: 0.89). Markers below
  `min_confidence` are dropped once on the finished result and the
  homography is refit. At the default, centres beyond 1 px roughly halve
  (operating-range grid: hex 314 → 182, Extended 435 → 272, rect 299 → 133,
  plain hex 231 → 118, plain rect 215 → 81) for 1–3 recall points (contrast
  scenes: 3–9); ADR-024 has the numbers. `0` restores the old
  output set (with the new confidence values). Values of `confidence`
  change for every marker.
  Measured and not adopted on top of it: a lower outer ring-depth gate
  (0.03; +6–22 points of dark recall, no new wrong output, but 2–18× more
  centres beyond 1 px in dark/low-contrast views at any threshold) and a
  lower outer theta consistency (wrong IDs on steep views). ADR-024.
- **One board per image is the supported case.** Scenes with a second board
  in view stay in the precision harness as a reported, non-gating group.
- **Detection fails closed: it reports less rather than a wrong ID, board
  position or centre.** Measured on a new ground-truth harness
  (`tests/precision_audit.rs`, 678 synthetic scenes of every target kind; the
  same images run through 0.15.0): on the 450-scene operating-range grid
  (blur σ ≤ 2 px, rings ≥ 20 px) wrong IDs 226 → 0, wrong homographies 2 → 0,
  centres beyond `max(2 px, 10 % of the diameter)` 168 → 3. What changes for
  users:
  - IDs are reported only with a corroborated board placement. Without one —
    1–6 isolated markers, an unreadable code band — markers come back without
    IDs, board positions or homography (raw decodes there were 77 % wrong).
  - The decoded-ID anchor accepts a placement whose agreeing decodes beat
    chance and rejects ambiguous ones (a runner-up beyond chance), instead of
    requiring a strict majority: more views anchor under heavy misreads.
  - A ring whose own decode names another board cell no longer takes its
    cell's ID; the decode-anchored fallback needs `min_inliers` of its
    homography's inliers to carry their own decode, and grows completion from
    the identified patch only.
  - **Markers without a perspective-corrected centre are not reported** when
    a centre correction is configured (default `ProjectiveCenter`): an
    outer-ellipse-only centre was 1.5–8× less accurate. This costs recall
    (operating-range grid, 0.15.0 / without this rule / now: hex 0.80 /
    0.80 / 0.69, rect 0.74 / 0.85 / 0.70, Extended 0.82 / 0.87 / 0.71),
    concentrated on small, tilted rings; `--refine photometric` corrects
    them and restores it (catalogue).
  - Geometric verify tightens its global floor to 2 px and gains an
    ellipse-shape test (axis ratio vs the homography's prediction).
  See ADR-024. A homography-based centre for outer-only markers (the pole of
  the vanishing line w.r.t. the outer ellipse) was measured and not adopted:
  it moves centres by under 0.2 px while their error is the outer edge fit
  (share beyond 1 px stays 2–5× the two-conic centre's on the grid, ~16× on
  steep tilt) and it reported 3 new
  wrong IDs on second-board views (ADR-024). Also measured and not adopted:
  a neighbour-supported inner-ellipse retry (+0.3–1 point recall, but its
  centres were 6–11× more often beyond 1 px) and contrast-relative forms of
  the outer-edge ring-depth gate (~+20 points on dark, low-contrast frames,
  but new wrong IDs on second-board views). The precision harness gains a
  `dark` scene group (low dynamic range, dark offset) with recall floors.

- **With `CircleRefinementMethod::Photometric`, the returned homography is
  refit from the refined centres.** It used to stay the one fitted to the
  pre-refinement centres. After the photometric stage accepts any fit, the
  homography and `DetectionDiagnostics::ransac` are refit from the centres now
  in the result (refined and unrefined markers) with finalize's own final-H
  step (the refit is kept when it reprojects the centres better), and each
  marker's `fit.h_reproj_err_px` is recomputed against it. Homography error at
  the true cell centres, synthetic scenes: clean coded hex 0.20 → 0.007 px,
  adaptive detection with glare 0.12 → 0.003 px; no study scene worse
  (273 scenes, mean and p95). On distorted images a homography cannot model
  (no camera model; self-undistort) the mean still improves but the p95 rose
  on one image each (3.84 → 3.89 px, 0.108 → 0.130 px). Photometric off:
  nothing changes.
- **Photometric refinement is a pipeline stage.** It runs once per detection
  call on the finished result (after adaptive candidate selection, never per
  pass, scale tier or candidate), as before, but is now owned by the pipeline
  rather than the `Detector` facade; single-pass `StageTimings::total_ms`
  includes it.
- **CLI: `--refine {none,projective-center,photometric}`** on `ringgrid detect`
  and `ringgrid batch`, overriding the `--config` overlay's
  `circle_refinement`. `ringgrid-dev` uses the same flag; its
  `--circle-refine-method` remains an alias.

- **Coded targets now identify markers from the grid, not from each marker's
  own code band.** Every fitted ring — decoded or not — is labeled with lattice
  coordinates; the decoded IDs vote for where that labeling sits on the board,
  and each ring then takes its cell's ID (a misread code is overridden by the
  cell's ID). Previously only rings that decoded fed the board homography and
  the rest were refitted from scratch. What changes for users:
  - more markers identified: real-image benchmark +2.2% (strategy A), +5.9%
    (default prior), +6.1% (per-strip prior); strong perspective / partial
    views up to +13 points of recall (synthetic rect tilt 45°: 0.86 → 0.99,
    radial distortion without a camera model: 0.73 → 0.87);
  - coded rect targets get an ID consistency check (they had none: ID
    correction was hex-only); on the rect-coded benchmark 94% of markers come
    from their own fitted ring instead of 73%;
  - `DetectedMarker.id` is the cell's ID; `diagnostics.markers[].decode` still
    reports what the code band itself decoded, so the two can differ;
  - finalize is faster on large boards (1239-cell board: 223 → 87 ms; total
    493 → 358 ms per image) and on the default board (8 → 4 ms);
  - ID correction (`advanced.id_correction`) now runs only in the fallback for
    views where no grid can be labeled, hex coded targets only, before the
    decode-anchored homography filter. See ADR-023.
- **Codebook matching is ~9× faster, with identical results.** Decoding used to
  scan every rotation of every codeword twice (observed word, then its
  complement) with a branchy best/second-best update. One branchless pass now
  keeps per-rotation lanes for both polarities (the complement's distance is
  `16 − d`) and merges them into exactly the sequential scan's result, checked
  against the old scan in a unit test. Per decode: Base 17.4 → 1.8 µs,
  Extended 38 → 4.3 µs; single-pass detect on the 1239-cell Extended board
  585 → 502 ms per image. Benchmarks `codebook_match_{base,extended}_64words`.
- **Completion markers use the same `confidence` formula as every other
  marker.** Completed markers used to report the raw decode confidence
  (distance × margin), or arc coverage × inlier ratio when undecoded; they now
  report the composite score fit-decoded and recovered markers already used
  (decode distance × outer angular coverage × inlier ratio × inner-fit quality ×
  RMS penalty). Reported `confidence` of completed markers drops (synthetic
  benchmarks: mean 0.98–1.00 before, 0.65–0.87 after, matching the fit-decoded
  markers of the same benchmark); no detection, centre, ID, homography or
  completion gate changes
  (`completion.min_fit_confidence` still gates on arc coverage × inlier ratio).

- **Regression gate covers every target combination.** The rect benchmark is
  generalised into `tools/run_target_matrix_benchmark.sh`: rect plain with and
  without dots (unchanged numbers), rect coded, hex plain with and without dots,
  and a 1239-cell hex board on the Extended codebook. `gen_synth_rect.py` /
  `score_detect_rect.py` became `gen_synth_target.py` / `score_detect_target.py`
  (any v6 target spec; coded markers rendered like the printed target), and
  `tools/ci/check_regression_baseline.py` checks all benchmark outputs against
  `tools/ci/regression_baseline.json`.
- **Dev CLI (`ringgrid-dev detect`): flags no longer clobber `--config`.**
  `--ransac-thresh-px`, `--ransac-iters`, `--complete-reproj-gate`,
  `--complete-min-conf`, `--circle-refine-method`, `--proj-center-max-residual`,
  `--proj-center-min-eig-sep`, `--proposal-downscale`,
  `--self-undistort-lambda-min/-max` and `--self-undistort-min-markers` used to
  carry their own clap defaults and overwrite the config file's values even when
  not passed; the switch flags (`--no-global-filter`, `--no-complete`,
  `--complete-require-perfect-decode`, `--require-inner-fit`,
  `--self-undistort`) likewise reset the file's setting. Every tuning flag is now
  an override applied only when given, so the core crate owns all defaults
  (unchanged output when no `--config` is passed). The camera-vs-self-undistort
  conflict is now checked on the resolved config, so it also catches
  `self_undistort.enable` set in the file. The binary now names itself
  `ringgrid-dev`, its about text covers rect and plain targets, and
  `--dump-config` honours `--target`.
- **`crates/ringgrid-cli/config_sample.json` is a real overlay.** Its stage
  sections sat at the top level, where `DetectConfig` silently ignores them; they
  now nest under `advanced` (values unchanged in effect: they equal the current
  defaults, so runs using the file detect identically). The diverged duplicate
  `tools/config_sample.json` was removed.

### Removed

- **Loading v4 and v5 target JSON.** `TargetLayout::from_json_*` (and everything
  built on it: `Detector::from_target_json_file*`, the CLIs' `--target`, the
  Python / WASM / C detector constructors) accepts only `ringgrid.target.v6`.
  A `ringgrid.target.v4` or `v5` file fails with an `unsupported target schema`
  error that names the supported version. To convert a file, load it with
  ringgrid 0.15 and save it again. Also gone:
  `TargetValidationError::LegacyDotsMismatch`, and the `expected` field of
  `TargetValidationError::UnsupportedSchema`. The checked-in fixtures
  (`tools/board/board_spec*.json`, `testdata/board_ringgrid.json`,
  `crates/ringgrid/examples/target.json`) are v6;
  `board_spec_extended_opt.json`, which never loaded as v4, is now a valid v6
  file with `codebook_profile: "extended"`. `tools/gen_board_spec.py` is
  removed (use `ringgrid example --name hex_coded` and `ringgrid gen`); the
  ID-optimization tools read and write v6. See
  [`docs/migrations/0.15-to-0.16.md`](docs/migrations/0.15-to-0.16.md).
- **`PhotometricMetrics::covariance_inflation` and
  `PhotometricMetrics::residual_autocorrelation`, and `ResidualAutocorrelation`**
  (Rust diagnostics, Python). They are research diagnostics: they moved to the
  study output (`PhotometricResidualMarker`), so the stable diagnostics type has
  one serde shape. Old JSON carrying the keys still deserializes.
- **The photometric study API without the `study` feature.** The doc-hidden
  `photometric_residuals` module and
  `Detector::detect_with_photometric_residuals` /
  `detect_adaptive_with_photometric_residuals` now exist only with the
  non-default `study` cargo feature (not exposed by the bindings).

- **`SeedProposalConfig::merge_radius_px` and `SeedProposalConfig::seed_score`**
  (Rust, Python, JSON schema). Neither was ever read: pass 2 uses the pass-1
  centers as its only proposals, scored by marker confidence. Configs that still
  carry the keys keep loading (unknown keys are ignored).
- **`DetectError::UnsupportedTarget`.** No longer constructed since every
  lattice × coding combination detects; `IncompleteBoard` is the only variant.

### Fixed

- **Photometric fits of large plain markers converge.** A plain ring looks
  the same rotated about its centre, so one direction of the per-marker map
  correction was held only by its weak prior. On large, tilted plain rings
  the solver crept along it (the centre with it) and most fits hit the
  iteration cap: `not_converged`, the marker kept its projective centre.
  Plain markers now keep the board homography's rotation and fit the other
  three directions of the correction; coded markers are unchanged (identical
  output). Real images of a plain plate (rings 80–120 px across, blur σ
  0.8–6 px; 56 images, 6356 markers): photometric centres 32.5 % → 100 %
  (`not_converged` 4285 → 0), median 9 iterations instead of the cap,
  photometric stage 2.5× faster (12.8 → 5.1 s per image); per-image
  smooth-fit residual of the markers accepted before unchanged (0.0238 →
  0.0237 px RMS), 0.0163 px over all markers now accepted. Synthetic plain
  markers at 30° tilt: centre RMS 19–67 % lower at outer radius 33–45 px
  (e.g. 0.0104 → 0.0069 px at 45 px and blur 1.5), up to 22 % at 20 px, no
  fit left unconverged where the model fits the scene; untilted markers and
  10 px markers unchanged. ADR-022.
- **A partial view of a large plain board anchors whenever its origin dots are
  in view.** Dot anchoring enumerated every placement of the labeled patch on
  the board and gave up beyond 512, so a small window of a large plain board
  (a 14 × 11-ring window of a 58 × 58 board has ~17,000 placements) stayed in
  the relative frame with the dots plainly visible. Placements are now
  enumerated by the cell that carries the dot triad, at and one step around
  the labeled patch, and scored through one homography of the patch: the cost
  follows the visible patch, not the board, and small boards resolve exactly
  as before. A plain view whose labeled patch stops short of the dots is
  anchored once more after completion has grown the patch. Acceptance is
  unchanged (weakest dot contrast ≥ 0.10, margin ≥ 0.05 over every other
  placement), so views without the dots, with one or two of them, or with a
  dark speck forming a second triad stay relative. Precision harness: no new
  wrong output; plain rect recall (grid 0.489 → 0.550, blur 0.459 → 0.535,
  dark 0.172 → 0.384, tilt 0.265 → 0.325, partial 0 → 0.152), plain hex
  (grid 0.402 → 0.415, dark 0.189 → 0.211, partial 0.614 → 0.777); coded
  targets unchanged. ADR-025.
- **A placement covering one board line could block the board anchor.** In
  the decoded-ID vote, a reflected placement whose board points are collinear
  has an undetermined homography; centre noise could let it pass as a
  runner-up and send the view to the fallback, which re-fits most cells by
  completion. Such placements are now rejected as degenerate (ADR-024).
- **Documentation snippets that no longer worked.** Recipe TOML examples in the
  README and book used `coding = "coded"` / `"plain"` and `[render] margin_mm`
  (now `coding = { kind = "coded" }` and `[render.page] margin_mm`); the crate
  README and target-generation chapter used the removed
  `SvgTargetOptions` / `PngTargetOptions` (now `TargetRenderOptions`) and pinned
  `ringgrid = "0.11"`; the Python bindings overview called a no-argument
  `TargetLayout.coded_hex()` and a non-existent `Detector.detect_path`; the
  pipeline chapters described a `detect_with_self_undistort` method (self-undistort
  runs through `detect` with `self_undistort.enable`).

- **Mirrored relative-frame labels on hex plain targets without origin dots.**
  `projective_grid::detect_grid` labels a lattice only up to its full symmetry
  group, reflections included, and its hex labels come out uniformly mirrored
  (they inherit the Delaunay triangle winding); the hex canonicalization only
  tried rotations, so `grid_coord` and the reported homography were
  orientation-reversing in the `RelativeCanonical` frame (coord accuracy 0.074
  on the target-matrix benchmark). Plain-grid canonicalization now picks, for
  both lattices, the symmetry that makes the labeling orientation-preserving
  before aligning it with the image axes, so relative labels differ from the
  board by a rotation + translation only whenever the labelled patch has
  neighbours along both lattice axes (`hex_plain_nodots` coord accuracy
  1.0; every other benchmark mode unchanged).

---

## [0.15.0] - 2026-11-14

The photometric centre refinement works on every target kind and reports a
covariance that stays honest under correlated noise. Opt-in, as before.

### Added

- **Photometric centres for plain targets.** `CircleRefinementMethod::Photometric`
  now refines plain (uncoded, filled-annulus) markers as well as coded ones,
  on hex and rect lattices, with or without origin dots. The printed pattern
  around each marker — its ink annulus, the code sectors of a coded marker,
  the outer edges of the neighbouring markers and nearby origin dots — is
  derived from the target definition, so every kind goes through the same
  model. Plain markers are placed by their lattice label (absolute or relative
  board frame). On synthetic 17–33 px markers under Gaussian blur σ ≤ 3 px
  (contrast 40–80, tilt 0–30°, σ = 2 noise) the photometric centre RMS is
  0.005–0.042 px for every plain target kind, where the projective centre
  errs by 0.05–1.3 px RMS.
- **`PhotometricStatus::NoBoardPosition`.** With the photometric method
  selected, every marker now reports a photometric status; markers without a
  decoded id or lattice label, or results without a board homography, say
  `no_board_position` instead of carrying no status.
- **`PhotometricMetrics::covariance_inflation`** (reported centre σ over the
  independent-pixel σ) and **`PhotometricMetrics::residual_autocorrelation`**
  (`ResidualAutocorrelation`: residual correlation at lags 1–6 px along image
  x and y), in the diagnostics. Python: `PhotometricMetrics.covariance_inflation`,
  `PhotometricMetrics.residual_autocorrelation`, `ResidualAutocorrelation`.

### Changed

- **`DetectedMarker::center_cov` accounts for spatially correlated
  residuals.** It was the inverse Fisher information, which assumes
  independent pixels; with sensor noise correlated over about a pixel
  (demosaicing, compression, sharpening) it understated the centre scatter
  about threefold. It is now a sandwich estimate with a fitted
  white-plus-Gaussian-correlated residual noise model, taken from the part of
  the residuals antisymmetric about the centre so that a centrally symmetric
  model misfit is not mistaken for noise. With white residuals it equals the
  previous value wherever the data, not the prior, determine the centre.
  Synthetic Monte-Carlo, reported over empirical centre σ with noise
  correlated over 1 px: 0.33–0.38 before, 0.99–1.04 now, for every target
  kind. Under a coded marker's asymmetric model misfit (anisotropic or disc
  PSF, heavy blur) it is conservative, up to about 2× the scatter.
- The PSF of the photometric model is an anisotropic Gaussian (two more
  fitted parameters, held near isotropic by a weak prior): astigmatic optics
  no longer leave a structured residual. Centre RMS under a PSF with axis
  ratio 1.8 improves by 2–13 % depending on the target kind; isotropic scenes
  are unchanged.
- Print-radius estimation also runs on plain targets (the annulus' inner
  edge), and its priors and gates scale with the marker instead of being fixed
  millimetre values. `DetectionDiagnostics::photometric_print_radii_mm` of a
  plain target holds the inner edge and then the outer edge three times.

## [0.14.0] - 2026-11-14

Blur-robust photometric marker centers with a per-marker covariance. Opt-in;
default detection output gains a `center_source` field but no default number
changes.

### Added

- **`CircleRefinementMethod::Photometric`.** After detection, each decoded
  marker of a coded target is re-fitted from its pixels with a model of the
  blurred printed pattern (rings, the marker's own code sectors, neighbours'
  rings, fitted Gaussian blur, smooth illumination, saturated pixels masked).
  The reported center is the image of the ring center under the fitted local
  map. On synthetic 33 px markers with 40–80 grey levels of contrast and
  σ = 2 noise, center RMS drops from 0.45–0.74 px (projective center) to
  0.008–0.040 px for blur σ 0.8–3 px. Tuning in
  `AdvancedDetectConfig::photometric` (`PhotometricConfig`:
  `saturation_level`, `max_iterations`, `estimate_print_radii`,
  `max_center_shift_px`). The printed ring and code-band radii are estimated
  from the image by default, since printed boards often differ from the
  nominal stroke width.
- **`DetectedMarker::center_source`** (`CenterSource`: `outer_ellipse`,
  `projective_center`, `photometric`) says which estimator produced the
  center — including when projective correction was rejected and the
  outer-ellipse center was kept.
- **`DetectedMarker::center_cov`**: 2×2 center covariance (px²) for
  photometric centers. It reflects pixel noise; model mismatch (a non-Gaussian
  lens PSF, glare) is not included.
- **`MarkerDiagnostics::photometric`** (`PhotometricMetrics`: status, fitted
  blur, contrast, residual) and
  **`DetectionDiagnostics::photometric_print_radii_mm`**.
- **`Detector::detect_adaptive_with_diagnostics`**, and the Python
  `Detector.detect_adaptive_with_diagnostics`.
- Python: `CircleRefinementMethod.PHOTOMETRIC`, `PhotometricConfig`,
  `PhotometricMetrics`, `DetectedMarker.center_source` / `center_cov`.
- CLI: `--circle-refine-method photometric`.

### Changed

- **Breaking:** `CircleRefinementMethod` has a new variant; exhaustive
  `match`es need an arm for `Photometric`.

## [0.13.2] - 2026-10-30

Builds whichever `nalgebra` Cargo resolves for `projective-grid`. No API or
detection output changed.

### Fixed

- **`ringgrid` compiles when Cargo resolves `projective-grid` to `nalgebra`
  0.34.** `projective-grid` accepts `nalgebra` 0.34 or 0.35 while `ringgrid`
  uses 0.35, and the points and homographies passed between them were built in
  `ringgrid`'s own `nalgebra`; in a lockfile that resolved `projective-grid` to
  0.34 the crate failed to compile. They now cross through
  `projective_grid::nalgebra`, so both resolutions build. Requires
  `projective-grid` 0.14.4.

## [0.13.1] - 2026-10-03

JSON Schemas for the configs the WASM package accepts, so a schema-driven form
can edit them. Additive only: no serde representation or public API changed.

### Added

- **JSON Schemas in `schemas/` and in the `@vitavision/ringgrid` npm package**
  (`schemas/detect_config.json`, `schemas/target_spec.json`,
  `schemas/target_render_options.json`, JSON Schema draft 2020-12). They
  describe the detector config passed to `RinggridDetector.with_config` /
  `update_config`, the target JSON returned by `default_board_json` and the
  target builders (and accepted wherever a `target_json` is taken), and the
  options passed to `render_target_bundle_json`. Every field carries its doc comment as `description`;
  pixel, millimetre, radian and dpi fields carry an `x-unit` annotation, and
  bounds the code enforces (clamps, validation) appear as `minimum` /
  `maximum` / `exclusiveMinimum`; fields the library re-derives from
  `marker_scale` and the target on every load are `readOnly`. The detector config's defaults depend on the
  target layout (`default_config_json(board_json)` re-derives them), which the
  top-level description states. The target schema describes the canonical
  `ringgrid.target.v6` form only; legacy v5/v4 files are still migrated on load.
- **`schemars` feature on `ringgrid`** (off by default). It derives
  `schemars::JsonSchema` for `DetectConfig` and every type reachable from it,
  for `TargetRenderOptions` and the page types, and exposes
  `ringgrid::target_spec_schema()` for the private v6 wire type.
- **`cargo xtask emit-schemas [--check]`** regenerates `schemas/`; CI runs the
  `--check` form so the committed files cannot drift from the source types.
  `tests/config_schemas.rs` validates real library output (defaults, board-
  derived configs, every target preset and builder, render options) and
  rejects hand-built invalid documents against the generated schemas.

### Changed

- The release workflow copies `schemas/` into the npm package and fails if
  `npm pack --dry-run` does not list all three files; CI's `wasm-build` job
  runs the same check (`tools/ci/package_schemas.sh`).
- `.gitattributes` now normalizes line endings to LF (`* text=auto eol=lf`) so
  the byte-compared schema files never pick up CRLF on Windows checkouts.

## [0.13.0]

Target rendering is now reachable from every binding, and can place a target on
real paper. Closes [#71].

[#71]: https://github.com/VitalyVorobyev/ringgrid/issues/71

### Added

- **`TargetLayout::render_target_artifacts`** returns the canonical spec JSON,
  the SVG, the PNG bytes and the DXF in one call. It needs no `std`, so the
  WASM binding gets the same bundle as native callers, and `ringgrid::cli`'s
  file writer now renders through it instead of mapping options itself.
- **A page model.** `PageSpec` (`PageSize::{FitContent, A4, Letter, Custom}`,
  `PageOrientation`, `margin_mm`) places a target on real paper: the content is
  centered in what the margin leaves, and a target that does not fit is
  rejected with `ContentExceedsPage` rather than cropped. `FitContent` is the
  default and reproduces the previous square, content-sized page byte for byte.
  The JSON shape matches `calib-targets`' page model so an application driving
  both target families handles one contract.
- **`TargetLayout::page_size_mm`** reports the printed page as
  `[width_mm, height_mm]` before anything is rendered.
- **A selectable codeword table on the target.** `CodedRingSpec` gains
  `codebook_profile` (`base`, 893 words, or `extended`, 2180). It is a property
  of the printed target: the renderers draw from it and
  `DetectConfig::with_target` derives `advanced.decode.codebook_profile` from
  it, so a target cannot be printed from one table and decoded against another.
  `extended` is what lifts the 893-cell cap on coded targets. The field is
  omitted from serialized specs when it is `base`, so existing target files
  keep their exact JSON and the schema stays at `ringgrid.target.v6`.
- **WASM: target rendering and construction.** `render_target_bundle_json`
  returns `{ json_text, svg_text, png_bytes, dxf_text }` (PNG as a
  `Uint8Array`, with a declared `TargetBundle` TypeScript type), alongside
  `target_page_size_mm`, `target_preset_json`, `coded_hex_target_json`,
  `coded_rect_target_json`, `plain_hex_target_json`, `plain_rect_target_json`
  and `canonical_target_spec_json`.
- **Python: `TargetLayout.render_artifacts()` and `page_size_mm()`**, returning
  the same four fields as a `TargetArtifacts` dataclass. The path-based
  `write_svg` / `write_png` / `write_dxf` are unchanged.
- **CLI page and profile flags.** `ringgrid-dev gen-target` gains `--page`
  (`fit-content`, `a4`, `letter`), `--orientation`, and `--codebook-profile`
  for hex targets.
- **`ringgrid::TARGET_SCHEMA_VERSION`** — the emitted schema string, previously
  duplicated as a literal in the dev CLI.

### Changed

- **Breaking:** `SvgTargetOptions` and `PngTargetOptions` are replaced by a
  single `TargetRenderOptions { page, include_scale_bar, png_dpi }`. The two
  carried the same fields with the same defaults and could not express a page.
- **Breaking:** `TargetLayout::print_side_mm(margin_mm) -> f32` is replaced by
  `page_size_mm(&TargetRenderOptions) -> Result<[f32; 2], _>`; one number
  cannot describe a rectangular page.
- **Breaking:** the `[render]` section of a target recipe takes the page as
  `[render.page]` (`margin_mm` moved there), and `coding` is tagged —
  `coding = { kind = "coded" }` rather than `coding = "coded"` — so
  `codebook_profile` cannot be written on a plain target. Both old spellings
  now fail to parse rather than being silently ignored.
- **Breaking:** `advanced.decode.codebook_profile` is derived from the target
  and no longer settable through a config overlay; set it on the target's
  coding instead.
- **Breaking:** the CLI and Python bindings decode PNG, JPEG, TIFF and BMP
  inputs only. `image` is now declared with `default-features = false` and an
  explicit codec set, which keeps the AVIF encoder (`ravif`/`rav1e`) and
  OpenEXR out of the published library, the wasm cdylib and the C shared
  library — the `default-features = false` those two crates already declared
  had no effect, because the core crate re-enabled everything. `imageproc` is
  likewise pinned to `default-features = false`, since its `default` feature
  pulls `image/default` straight back in. The `exr` pin is gone from all four
  lockfiles and nothing compiles `exr` any more, so the MSVC `LNK1276` fat-LTO
  failure it guarded cannot recur. (The root lockfile still *lists* `exr` and
  `ravif`, because a lockfile records the union of the graph over all possible
  feature selections and `imageproc` declares an optional `image/default` path;
  no build enables it — `cargo tree --edges normal -i exr` prints nothing.)
- **Breaking:** the `std` feature now gates file I/O only. PNG encoding, and
  therefore `render_target_artifacts`, works with it off; `png` became a plain
  dependency, which costs nothing because `image`'s png codec already links it.
- Updated `projective-grid` 0.12 → 0.14. `detect_grid` is now deterministic for
  a fixed input — it could previously return different labellings across
  processes, dropping a whole component of a 24×24 grid in roughly one run in
  thirty — and rejects labels whose local basis orientation is flipped. Both
  affect ringgrid's plain-target path.

### Fixed

- The vcpkg overlay port's tarball `SHA512` was still v0.10.1's, so the
  released-tarball mode had been broken for external users since 0.11.0. It is
  now `0` between a version bump and its tag (failing with the expected hash
  rather than a stale one), and `publish-crates.yml` guards
  `ringgrid-c/CMakeLists.txt` and `vcpkg/vcpkg.json` against the tag so neither
  can drift silently again.
- CI now runs `cargo fmt`, `clippy` and `cargo test` for `ringgrid-wasm`. The
  crate is excluded from the workspace, so `--workspace` never reached it and
  its native parity tests had never run in CI.
- Documentation that still described `ringgrid.target.v5` as the emitted schema,
  and module paths that moved (`marker/codebook.rs`, `pipeline/finalize/`,
  `pipeline/result.rs`).

## [0.12.0]

Dependency-graph refresh. Released as a minor bump rather than a patch because
the MSRV raise below is a breaking change for downstream consumers.

### Changed

- Updated the Rust dependency graph, including `projective-grid` 0.10.1 → 0.12,
  `nalgebra` 0.34 → 0.35, `rayon` 1.10 → 1.12, and `toml` 0.8 → 1.1. The
  projective-grid adapter now uses its facade/builders and curated `expert`
  namespace while preserving ringgrid's existing square and hex label frames.
- **Breaking:** raised the workspace and binding-crate MSRV from Rust 1.88 to
  1.91, required by `projective-grid` 0.12.

### Fixed

- Pinned the transitive `exr` dependency to 1.74.0 in all four lockfiles.
  `exr` 1.74.2 pulls in `pulp` (and `raw-cpuid` on x86 Windows), whose SIMD
  multiversioning emits a corrupt `.drectve` section under the `ringgrid-c`
  release profile's fat LTO, failing the MSVC link with `LNK1276: invalid
  directive`. Unpin once that is fixed upstream — `exr` reaches us only through
  `image`'s default codec set and nothing here uses OpenEXR.
- The Windows vcpkg CI job now keeps `RINGGRID_SOURCE_DIR` across vcpkg's port
  env sanitization. Without it the portfile could not see the variable and fell
  back to downloading the released `v${VERSION}` tarball, so the step passed
  only while that tag existed and never exercised the local-source path it was
  written to test.

## [0.11.0] — 2026-07-23

Makes every row of the target matrix reachable in one call, and stops storing
origin-dot coordinates that could go stale. Two breaking changes need attention
when upgrading — centered rect `grid_coord` values and target schema v6; see the
[0.10 → 0.11 migration notes][migration].

Previously only `coded_hex` had a scalar constructor; the other five
combinations — including plain rect with origin dots — required composing
`LatticeGeometry`, `RingGeometry`, `MarkerCoding`, and an invented name through
`with_auto_fiducials`, and Python could not express them at all. Origin dots
were stored as absolute board millimeters, so a triad copied onto a board of
different dimensions validated cleanly while sitting off the marker field.

### Added

- **A constructor per target-matrix row** on `TargetLayout`, all taking plain
  scalars: `coded_rect`, `plain_hex`, `plain_rect` (joining the existing
  `coded_hex`). Plain constructors take an `OriginDots` selector (`Auto` places
  the validated dot triad, `None` omits it); coded constructors take none.
  Each derives a deterministic geometry-based name, and the new
  `TargetLayout::with_name` attaches a human-readable one.
- **`OriginDots`** — new root-tier enum, the two-state origin-dot selector.
- **Python parity**: `TargetLayout.coded_rect`, `.plain_hex`, `.plain_rect`
  (with `dots: bool = True`). Python callers no longer need to hand-author dot
  coordinates — auto placement was previously Rust-only, so the docs had them
  copying the frozen `rect_24x24` triad onto boards it did not fit.
- **`TargetLayout::print_side_mm(margin_mm)`** — the printed page side in
  millimeters (the page is square), computed from the same canvas layout the
  renderers use.
- **`ringgrid gen` now summarizes what it built**: geometry, marker and dot
  counts, physical print size with a paper-fit note, and PNG pixel size. The
  default 24×24 rect target is 343 mm square — larger than A3 — which nothing
  previously surfaced.
- **New book chapter, [Print & Verify]** covering the previously undocumented
  middle third of generate → print → detect: sizing a target for a camera,
  paper fit, printing at 100 % scale, verifying with the printed scale bar,
  mounting, and archiving the spec.
- **`examples/generate_targets.rs`** — all six combinations, one call each.

- **`OriginDots` addressing rework** — origin-dot *positions* are now derived
  from the lattice instead of stored (see [ADR-021]). `OriginFiducials` carries
  only `dot_radius_mm`; read positions back with
  `TargetLayout::fiducial_dots_mm()` (Rust), `TargetLayout.fiducial_dots_mm()`
  (Python), or `target_fiducial_dots_mm()` (WASM). Placement is an L of three
  lattice gaps around cell `(0, 0)`, which reproduces the frozen `rect_24x24`
  triad exactly, so boards printed from that preset keep anchoring.

### Changed

- **Breaking:** rect lattice coordinates are **centered** — each axis runs
  `-(n-1)/2 ..= n-1-(n-1)/2`, so a 24-wide board is `-11..=12` and cell `(0, 0)`
  is central, matching the hex axial convention. Board millimeters, printed
  geometry, and `board_xy_mm` are unchanged; only integer `grid_coord` labels
  move. Stored rect ground truth must be regenerated.
- **Breaking:** target JSON is **schema v6** (`fiducials` = `dot_radius_mm`
  only). v5 and v4 still load; a v5 file whose stored `dots_mm` disagree with
  the derived positions fails with `LegacyDotsMismatch` rather than silently
  detecting against dots the board does not have. Only rect targets generated
  with `fiducials = "auto"` by 0.10.x are affected.
- **Breaking:** `TargetLayout::new` now rejects coded targets that carry origin
  fiducials with `TargetValidationError::CodedWithFiducials`. This was already
  the documented "one excluded combination" and was already rejected by the CLI
  recipe; the rule now lives in one place and applies to every construction
  path, including the JSON loaders. `RecipeError::CodedWithFiducials` is removed
  — it surfaces as `RecipeError::Validation` instead.
- Doc comments referenced a recipe key `dots: auto` that never existed; the
  field is `fiducials = "auto"`.

- The dev CLI's `gen-target rect --dot_mm x,y` flag is replaced by `--dots`
  (with an optional `--dot_radius_mm` size override).
- `TargetValidationError::EmptyFiducialDots` and `NonFiniteDot` are removed —
  derived positions make those states unrepresentable. New:
  `OriginDotsOutsideBoard` (board too small for the triad) and
  `LegacyDotsMismatch` (v5 migration guard).

[migration]: https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/migrations/0.10-to-0.11.md
[Print & Verify]: https://vitalyvorobyev.github.io/ringgrid/book/targets/print-and-verify.html
[ADR-021]: https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/decisions/021-derived-origin-fiducials.md

## [0.10.1] — 2026-07-05

Completes the **C / C++ / vcpkg** binding (ADR-018) — C and C++ integrations now
have a first-class, package-manager-distributable path. Library changes are
additive; the only breaking change is to the unpublished `ringgrid-c` scaffold
ABI. Also lands review-driven test and doc hardening.

### Added

- **Full C ABI** (`crates/ringgrid-c`), isomorphic to the WASM binding: an
  opaque `RinggridDetector` handle, a `RinggridStatus` error enum with
  out-parameters and `catch_unwind` panic firewalls, the full detection surface
  (grayscale/RGBA; single-pass, diagnostics, adaptive, adaptive-with-hint,
  multiscale, external mapper, proposal + borrowed heatmap), config
  load/dump/overlay, target and scale-tier presets, and an `abi_version` guard.
  Targets, configs, and results cross as JSON strings.
- **cbindgen-generated C header** (`include/ringgrid.h`, committed and
  CI-diff-guarded) and a header-only **C++ RAII wrapper** (`include/ringgrid.hpp`):
  a move-only `ringgrid::Detector`, `std::string` results, and exceptions.
- **CMake package** (`find_package(ringgrid)` → `ringgrid::ringgrid`) with
  static/shared selection and a `pkg-config` file, plus a **vcpkg overlay port**.
- A `capi` CI job (cbindgen diff, crate tests + marshalling parity, `find_package`
  C/C++ consumer, vcpkg overlay install) and `ringgrid-c` version-sync guards in
  the crates.io and PyPI release workflows.
- Unit-test coverage for previously thin modules (ID-correction internals, ring
  estimators, completion) and runnable library doctests.

### Changed

- Bumped the `radsym` proposal backend to **0.4.1** and enabled its new
  `unsafe-opt` feature. radsym 0.4.1 vectorizes the separable Gaussian blur —
  the dominant proposal-stage cost — into cache-line-contiguous column strips,
  and `unsafe-opt` elides the (proven-in-bounds) bounds checks in the voting
  scatter loops. Both produce **bit-identical output**, so detection accuracy
  is unchanged, while proposal-stage time drops ~7–27 % (up to −23 % on the
  `proposal_*` micro-benchmarks). Performance docs and the live dashboard were
  re-measured.
- The `ringgrid-c` scaffold's NULL-on-error convention was replaced by the
  status-code + out-parameter model (a deliberate break of the unpublished
  crate) for a lossless error channel.

## [0.10.0] — 2026-07-05

Ships a published, user-facing `ringgrid` CLI and completes the target matrix:
all six valid `{hex, rect}` × `{coded, plain}` × `{origin dots, no dots}`
combinations are now generatable, detectable, and exercised end-to-end
(including in the interactive WASM demo). Library changes are additive.

### Added

- **Published `ringgrid` CLI** (built with `--features cli`): `gen`, `detect`,
  `batch`, and `example` subcommands. `gen` is recipe-driven — a small TOML/JSON
  target recipe (with CLI flag overrides) lowers to a `TargetLayout` and renders
  `target_spec.json` + SVG/PNG/DXF. Example recipes for all six valid target
  combinations ship embedded (`ringgrid example --list`) and in
  `crates/ringgrid/examples/targets/`. The feature is off by default so library
  builds keep a clean dependency graph (`cargo install ringgrid --features cli`).
- **Automatic origin-dot placement** — `OriginFiducials::auto` and
  `TargetLayout::with_auto_fiducials` place a valid asymmetric dot triad in the
  gaps near the board center (breaks every lattice rotation while staying inside
  the densely-labeled interior). Single source of truth for automatic placement,
  used by the recipe `dots: auto` option. (The `rect_24x24` preset keeps its own
  frozen dot geometry for print compatibility.)
- **Board-completeness signal** — `DetectionResult::board_complete`,
  `DetectConfig::require_complete_board`, and `DetectError::IncompleteBoard`.
  This is the success criterion for plain, no-dots targets, whose orientation can
  only be resolved from a fully-detected board.
- End-to-end test coverage of all six valid target combinations
  ({hex, rect} × {coded, plain} × {dots, no dots}, excluding coded + dots).

### Fixed

- **Hex origin-dot anchoring** — the plain-target origin anchor now enumerates
  the full dihedral symmetry group (rotations **and** reflections) and lets the
  physical orientation-preserving check select the valid embedding. The hex
  relative-labeling frame is mirrored relative to the board's axial frame, so
  hex + plain + dots boards previously never resolved an `Absolute` frame.

### Changed

- The in-repo dev CLI binary is renamed `ringgrid` → `ringgrid-dev`
  (`cargo run -p ringgrid-cli --bin ringgrid-dev -- …`), unpublished, freeing the
  `ringgrid` name for the published CLI. Its target writing now delegates to the
  shared library helper.
- Pre-1.0 migration guides moved from the mdBook to `docs/migrations/`.
- The interactive WASM demo now covers all six target combinations (one bundled
  sample each) instead of two, is data-driven (each sample carries its own
  inline target spec — no per-target WASM helpers), and surfaces the
  `board_complete` signal in the results.

## [0.9.0] — 2026-07-04

Post-0.8 cleanup: the deprecated v4 `BoardLayout` facade is removed, the private
"ISRA" label is gone from the public surface, targets export DXF for
fabrication, the Python `TargetLayout` API is fully typed and can render, and the
release pipeline is idempotent.

### Added

- **DXF target export** (`TargetLayout::render_target_dxf` /
  `write_target_dxf`, Python `TargetLayout.write_dxf`, and a `.dxf` from every
  CLI `gen-target` run): a pure-Rust R12 DXF in millimeters for laser/CNC
  fabrication of both coded-hex and plain-rect targets — ring boundaries as
  circles, dark code-band sectors as closed polylines, split across
  `rings` / `code` / `fiducials` layers.
- **Typed Python `TargetLayout` API** (mixed Rust/Python package): dataclasses
  mirroring the v5 model (`HexGeometry`/`RectGeometry`, `RingGeometry`,
  `Coded16`/`Plain`, `OriginFiducials`), presets, `from_json`/`from_dict`
  round-trips, and `Detector.from_target(...)`. `TargetLayout` now also exposes
  `write_svg` / `write_png` / `write_dxf` (previously only the deprecated
  `BoardLayout` could render).

### Changed

- **Breaking:** renamed the `isra_rect_24x24` preset to `rect_24x24` across
  every public token — Rust `TargetLayout::rect_24x24()`, the emitted JSON
  `name` value `rect_24x24`, CLI `gen-target preset rect24x24`, and WASM
  `rect_24x24_target_json()`. "ISRA / XG3D / drawing 5256-57-102" references are
  removed from docs and help; the geometry is unchanged.

### Removed

- **Breaking:** the deprecated v4 `BoardLayout` / `BoardMarker` facade (and the
  `BoardLayoutValidationError` / `BoardLayoutLoadError` aliases, the
  `Detector.from_board` / `DetectConfig.board` Python paths, and the Python v4
  `board_spec.json` helpers) is removed from the Rust and Python public API.
  It was a pure shim over `TargetLayout` — use `TargetLayout` instead
  (`TargetLayout::default_hex()` is the geometry-identical replacement). Legacy
  v4 `board_spec.json` files still load unchanged: `TargetLayout::from_json_*`
  (Rust) / `ringgrid.TargetLayout.from_json(...)` (Python) auto-migrate the v4
  schema to v5.

### CI

- Release workflows tolerate an already-published version (manual publish
  before tagging no longer fails the tag job): crates.io checks the sparse
  index and falls back to swallowing "already exists"; PyPI uses
  `skip-existing`; npm guards on `npm view`.

### Docs

- New book pages: consolidated **Plain / Rect Target Detection** algorithm page
  and a **both-targets** generate→detect→interpret tutorial; ADR-017 records the
  compositional-target-model and plain-detection rationale.
- Performance dashboard shows a **varied** scene set (sparse/dense hex + plain
  rect, differing resolutions) each with a **detection overlay**.

## [0.8.0] — 2026-07-04

The compositional target model ships end to end: rect lattices and plain
(uncoded) rings are first-class alongside the classic coded hex board, origin
fiducials resolve absolute board frames for targets with no per-marker IDs,
and the public surface is tiered so diagnostics/codebook internals no longer
crowd the stable root. Outer-radius estimation and code-band sampling both
become ellipse-aware, holding accuracy at tilt without touching the nominal
benchmark suite; several id-correction and conic-degeneracy soundness gaps
found in review are closed. The interactive WASM demo moves into the book and
the 0.8 documentation pass is complete.

### Added

- **Compositional target model** (`TargetLayout`, new `target` module): a
  printed target is now lattice (`hex` | `rect`) × ring geometry × coding
  (`coded16` | `plain`) × optional origin fiducials. Presets:
  `TargetLayout::default_hex()` (the classic board) and
  `TargetLayout::rect_24x24()` (24×24 rect lattice of plain rings at
  14 mm pitch with three Ø2.8 mm origin dots). Fiducial validation enforces
  dot/ring clearance and requires the dot pattern to break every rotational
  symmetry of the lattice (rotations only — an opaque planar target always
  images through an orientation-preserving homography, so reflections cannot
  cause ambiguity).
- **Target JSON schema v5** (`ringgrid.target.v5`): compositional
  lattice/marker/coding/fiducials shape. Loaders (`TargetLayout::from_json_*`,
  CLI `--target`, Python/WASM detector construction) accept v5 and
  auto-migrate legacy v4; writers emit v5.
- **Rect target generation**: SVG/PNG rendering dispatches on coding
  (stroked rings + 16-sector code band vs. filled annulus) and draws origin
  fiducial dots. CLI `gen-target` becomes a subcommand family:
  `hex` (classic flags), `rect` (`--rows --cols --pitch_mm ...` with optional
  `--dot_mm x,y` / `--dot_radius_mm`), `preset` (`rect24x24`, `default-hex`),
  and `from-spec` (render any target JSON). Output spec file is
  `target_spec.json` (v5).
- `DetectError` — `Detector::detect*` now return
  `Result<DetectionResult, DetectError>`, reserving room for future failure
  modes (currently infallible for all built-in targets).
- **Plain-target detection**: every built-in lattice × coding combination now
  detects end-to-end. Plain (uncoded) rings skip decoding entirely — a
  photometric ring-evidence score (annulus + inner-edge contrast) fills the
  decode slot in outer-fit candidate ranking — and are labeled with lattice
  coordinates by `projective_grid::detect_grid` (labeling only; the frame
  homography is refit in `f64` by ringgrid's RANSAC). Completion and
  geometric verification are coordinate-keyed and lattice-generic; plain
  completion grows the labeled patch iteratively, recovering cells the
  labeler drops.
- **Origin resolution** (`pipeline/anchor`): when a plain target carries
  origin fiducials, every (rotation × translation) labeling candidate is
  scored by verifying dot darkness at its predicted image positions through
  the candidate homography; the winner must clear an absolute contrast
  threshold plus a runner-up margin. Orientation-reversing candidates are
  rejected outright (physically impossible for an opaque planar target).
  Without fiducials — or when verification is ambiguous — outputs stay in a
  canonical relative frame and no millimeter positions are emitted.
- **Result surface**: `DetectedMarker.grid_coord: Option<[i32; 2]>` (lattice
  cell coordinate; the only key for plain targets, which have no IDs) and
  `DetectionResult.board_frame: Option<BoardFrame>`
  (`absolute` | `relative_canonical`). Exposed in the Python typed API and in
  the WASM/CLI JSON output.
- **Rect synthetic eval**: `tools/gen_synth_rect.py` (rect-plain
  renderer with in-plane rotation), `tools/score_detect_rect.py`
  (coordinate-keyed scoring with best-over-symmetry matching for unresolved
  frames, origin-resolution metrics), `tools/run_rect_benchmark.sh`
  (dots + no-dots modes), with baselines appended to
  `tools/ci/regression_baseline.json`.
- **Embedded live browser demo** (`book/demo/`, served at `/demo/` and iframe-
  embedded on the book's new Interactive Demo page): runs always-adaptive
  WASM detection over hex-coded and rect-plain sample images directly from
  the documentation, replacing the old standalone
  `crates/ringgrid-wasm/demo/` page (retired).
- **0.8 book documentation pass completed**: every chapter now reflects the
  compositional `TargetLayout` model, the `gen-target` subcommand family, and
  the 0.8 config/result surface — new Targets part, a 0.7→0.8 migration
  guide, and updated pipeline/config-reference/output-schema/CLI pages.

### Changed

- **`DetectConfig.board` → `DetectConfig.target: TargetLayout`** (breaking);
  `with_board` → `with_target`. `DetectConfig::from_target*` and `Detector`
  constructors now take `impl Into<TargetLayout>`, so existing `BoardLayout`
  callers keep compiling via `From<BoardLayout> for TargetLayout`.
- `BoardLayout` is now a thin facade over the target module: validation and
  hex cell generation have exactly one implementation, and the facade's
  geometry is bit-identical to `TargetLayout::default_hex()` (locked by a
  parity test). `BoardLayoutValidationError` / `BoardLayoutLoadError` are
  aliases of `TargetValidationError` / `TargetLoadError`.
- Free proposal helpers (`propose_with_marker_scale`,
  `propose_with_heatmap_and_marker_scale`) take `&TargetLayout`.
- ID correction (hex-neighbor BFS consensus) now runs only for hex coded
  targets — its algorithmic domain; rect coded targets rely on the global
  filter + geometric verification instead.
- **Public surface tiered** (breaking): the opt-in diagnostics types
  (`DetectionDiagnostics`, `MarkerDiagnostics`, `FitMetrics`, `DecodeMetrics`,
  `DetectionSource`, `InnerFitReason`, `InnerFitStatus`, `RansacStats`,
  `StageTimings`) moved from the crate root to `ringgrid::diagnostics`;
  codebook inspection helpers (`CodebookInfo`, `CodewordMatch`,
  `codebook_info`, `decode_word`) moved to `ringgrid::codebook`. The stable
  primary output (`DetectionResult` and its field types) stays at the root.
- `ProjectiveCenterConfig.max_center_shift_px` →
  `max_correction_shift_px` — the old name collided with the unrelated
  inner-fit gate `InnerFitConfig.max_center_shift_px`. A serde alias keeps
  0.7.x JSON configs loading; the Python `ProjectiveCenterConfig` dataclass
  mirrors the rename with the same back-compat.
- New `TargetLayout::coded_hex(pitch_mm, rows, long_row_cols, outer_r,
  inner_r, ring_width)` constructor with the deterministic geometry-derived
  name previously exclusive to `BoardLayout::new`; the name generator now has
  a single implementation shared by both.
- WASM `default_board_json()` now emits the v5 schema (consumers already
  accept v4 and v5 on input).
- New `DetectConfig::with_json_overlay(overlay)` — the canonical way to
  apply a partial config overlay (recursive merge + legacy-key
  normalization + target re-attachment). The CLI `--config`, Python, and
  WASM overlay paths now share this one implementation instead of three
  copies; it also keeps pre-0.8 overlays loading (a legacy
  `max_center_shift_px` key merged onto a serialized base would otherwise
  be rejected as a duplicate of the renamed field).
- Internal float orderings use `total_cmp` instead of
  `partial_cmp().unwrap()` — identical order for finite values, no panic
  path on NaN.
- `detector/config.rs` and `pipeline/finalize.rs` split into focused
  submodules (`config/{fit,scale,stages}`, `finalize/{coded,plain,common}`);
  pure moves, no behavior change.
- **Decode samples the code band along the fitted ellipse** at uniform
  parametric angle instead of a circle at the mean radius. A circle drifts
  off the elliptical code band on tilted views and corrupts sectors near the
  minor axis; parametric sampling keeps every sector's angular support equal
  at any eccentricity (the constant offset is absorbed by cyclic matching,
  exactly like image rotation). Equal-or-better across the whole benchmark
  suite (reference center-mean 0.0849 → 0.0846 px / 0.0600 → 0.0598 px).
- **Outer estimation is eccentricity-aware**: a second-harmonic radius model
  `r(θ) = c0 + c1·cos2θ + c2·sin2θ` (the first-order elliptical signature)
  is fitted to the per-theta edge peaks; when it clears its attach gates
  (same-edge bound, plausible amplitude, 2× SNR over its own residuals, and
  strictly better theta-consistency than the constant radius) it drives both
  the consistency gate and the per-ray refine centers, so strongly tilted
  markers stop losing rays near the major/minor axes. Near-circular and
  noisy (heavily blurred) peak fields keep the constant-radius path — the
  nominal benchmark suite is unchanged.
- `projective_center.max_correction_shift_px = None` now means "auto"
  (nominal marker diameter at the point of use). Previously the value was
  re-derived into the config on every `with_target`, silently clobbering
  explicit settings.
- One canonical neighborhood-radius statistic (`detector/neighbors`) backs
  the dedup, completion, and recovery size gates: f64, proper median,
  self-excluded. Completion seeds previously used an f32 upper median, and
  the recovery ratio included the queried marker's own radius in its own
  neighborhood median.

### Deprecated

- `BoardLayout`, `BoardMarker`, `BoardLayoutValidationError`,
  `BoardLayoutLoadError` (the flat v4 hex facade) — use `TargetLayout` and
  the target error types. The facade stays fully functional for the 0.8
  release cycle and will be removed after it.

### Fixed

- Target rendering drew each marker's codeword from its **cell index** instead
  of its assigned marker ID, so boards with a non-sequential `id_assignment`
  printed wrong codes. SVG/PNG generation now uses the assigned ID
  (regression-tested); sequential boards are unaffected.
- Coded-target validation now rejects boards with more cells than the
  embedded codebook (893) and `id_assignment` entries beyond it — both
  previously wrapped or decoded to unreachable IDs silently.
- Origin fiducial dots placed outside the marker bounding box were clipped
  from rendered SVG/PNG targets; canvas bounds now include fiducial extents.
- The inner-as-outer recovery warn threshold now follows the configured
  `ratio_threshold` instead of a separately hardcoded 0.75.
- ID-correction scale-vote predictions converted one-hop image distances to
  millimeters via the axial pitch, but hex board-adjacent centers sit at
  `pitch·√3` — predictions fell ~42 % short and outside the acceptance
  tolerance, so the scale-vote fallback silently never fired on hex boards.
- ID-correction scale votes now follow the locally-estimated board→image
  rotation (from the same trusted adjacent pairs); the previous axis-aligned
  prediction assumed an unrotated board and, near the hex 60° symmetry,
  voted for exactly the wrong lattice site.
- The ID-correction affine hypothesis casts one vote instead of one per
  neighbor — a single ill-conditioned affine could satisfy `min_votes` by
  itself with zero corroboration.
- Within one ID-correction batch, duplicate claims on the same ID are
  resolved by anchor-homography reprojection error (previously both applied,
  and the later confidence-based conflict pass could evict a correct
  assignment in favor of a confident wrong one).
- `homography_min_trusted` now acts as a ceiling — the effective floor
  scales with the visible marker count (`max(8, n/3)`), so sparse/partial
  views are no longer locked out of the geometric fallback.
- `conic_to_ellipse` degeneracy guards are scale-relative (conic
  coefficients are homogeneous; the old absolute epsilons falsely rejected
  validly-shaped small-scaled conics), and the ellipse-constrained
  eigenvalue solve survives repeated eigenvalues, falling back to nalgebra's
  Schur eigenvalues when the closed-form cubic route fails.
- **Python bindings**: `to_dict()` now serializes
  `projective_center.max_correction_shift_px`, `completion.max_attempts`, and
  `seed_proposals.max_seeds` as explicit JSON `null` when the Python value is
  `None`, instead of omitting the key. Overlays merge rather than replace, so
  omitting the key left a previously-set explicit value stuck forever —
  resetting to auto/unlimited could never round-trip.

- **Dependency migration: `projective-grid` 0.9 → 0.10.1.** The 0.10 release
  rewrote projective-grid's public API; ringgrid's three call sites migrate
  with no intended behavior change:
  - `GridCoords { i, j }` → `Coord { u, v }` (hex axial `q, r` map to `u, v`).
    Grid coordinates are in-memory only — no serialized output changes.
  - The deleted `hex::hex_predict_grid_position` → the lattice-generic
    `predict_grid_position(&grid, coord, LatticeKind::Hex)` introduced in
    projective-grid 0.10.1 (same opposite-pair midpoint math, so the
    geometric-verify local test and completion seeding keep their numerics).
  - Root `estimate_homography` → `geometry::estimate_homography` (move only;
    identical signature and math).
- `radsym` 0.4: no source changes required — ringgrid's proposal adapter uses
  only the RSD path, which the 0.4 API revision left intact.

## [0.7.0] — 2026-06-30

Production-grade precision for sensor calibration. Detection now provably rejects
markers that are geometrically inconsistent with the hex lattice, so only trusted
`{id, board_xy_mm, center}` correspondences reach the output — a single false
correspondence poisons a calibration bundle-adjust, so precision is paramount.
This is a precision-first behavior change: a few geometrically impossible
detections that previously survived (with merely reduced confidence) are now
removed.

### Added

- **Final geometric verification gate** (`AdvancedDetectConfig::geometric_verify`,
  default `true`). After the final homography, every decoded marker is checked
  against the hex lattice via two complementary tests and removed if inconsistent:
  a **local hex-midpoint** prediction (homography-free, locally affine so robust
  to lens distortion) and a **global final-H reprojection** backstop for boundary
  markers. Both thresholds adapt to the observed inlier-residual distribution
  (`max(floor, median + k·MAD)`), so the gate is recall-safe on clean and
  distorted boards alike. Set `geometric_verify = false` to keep every decoded
  marker and apply your own filtering.
- **Confirm-by-consistency** ID recovery
  (`IdCorrectionConfig::confirm_by_consistency`, default `true`): correctly
  decoded but non-exact markers in sparse/partial views that the voting stages
  cannot reach are promoted to trusted when a board-adjacent neighbor supports
  them and none contradicts — precision-first, never confirming an ID a confident
  local vote disputes.
- Opt-in `ProposalConfig::radius_step` to subsample voting radii for a faster
  proposal stage (default `1` = full coverage; subsampling trades recall under
  blur and is therefore opt-in).

### Changed

- **BREAKING (behavior): markers geometrically inconsistent with the hex lattice
  are now removed** rather than kept with a softened confidence. For calibration
  consumers a `Some(id)` marker is now a trusted, lattice-consistent
  correspondence.
- The axis-ratio consistency filter now **removes** outlier markers instead of
  clearing their `id` (which previously left a phantom `id: None` blob that
  scoring counts as a false positive).
- `FitMetrics::h_reproj_err_px` is now computed in the working frame by the
  geometric verification gate (fixing a latent frame-mixing inflation under an
  active distortion mapper); the gate is its sole writer.
- Hardening: non-finite guard in radial edge sampling, NaN-safe `total_cmp`
  ordering in radial-profile aggregation, and a deterministic ID tie-break in
  nearest-neighbor lookup.

### Removed

- **BREAKING: `AdvancedDetectConfig::topology_filter_threshold_px`** — superseded
  by the always-adaptive `geometric_verify` gate. The old fixed-threshold filter
  shipped disabled because no single threshold suited both clean and distorted
  boards; the adaptive gate makes that choice automatically and ships on.
- **BREAKING: `AdvancedDetectConfig::h_reproj_confidence_alpha`** and its soft
  confidence penalty — replaced by the hard geometric gate. The soft penalty also
  wrongly down-weighted true peripheral markers under uncorrected distortion.
- Dead `ProposalConfig` fields `edge_thinning` and `accum_sigma` (never read by
  the radsym-0.2 adapter).

Old JSON configs carrying the removed fields still deserialize (unknown fields are
ignored); only Rust callers that named those fields need updating.

## [0.6.0] — 2026-05-18

Public API revision: a deliberate, batched breaking cleanup of the `ringgrid`
crate surface. The goal is a small, stable contract — primary results stay
compact, opt-in diagnostics are a separate channel, and per-stage tuning is no
longer part of the durable API.

### Removed

- **Hidden `codec` / `codebook` module re-exports.** `ringgrid::codec` and
  `ringgrid::codebook` (previously `#[doc(hidden)]` re-exports of raw decoder
  internals) are gone. Use the new `ringgrid::{codebook_info, decode_word}`
  functions, which return `CodebookInfo` / `CodewordMatch`.
- **`DetectionResult::seed_proposals()`** — the pipeline-internal seed helper is
  no longer on the public primary result.
- **`DetectionResult::ransac`** — homography RANSAC statistics moved to
  `DetectionDiagnostics` (see below). `homography` and `self_undistort` remain on
  `DetectionResult`.
- **`DetectedMarker` fields `fit`, `decode`, `source`, `edge_points_outer`,
  `edge_points_inner`** — moved to the new `MarkerDiagnostics` type.
- **BREAKING: `Ellipse::to_conic` is now crate-private (`pub(crate)`).** It
  returned `ConicCoeffs`, a type in the private `conic` module that is not
  re-exported — callers could invoke the method but never name its return
  type, making it dead public API.
- **BREAKING: `DecodeConfig::DEFAULT_*` associated constants are now
  crate-private (`pub(crate)`).** The nine `DEFAULT_*` constants restated the
  `Default` impl as public API; no other stage config exposed its defaults
  this way. The `Default` impl remains the public contract for defaults.
- **BREAKING: the `proposal` module is no longer a public path.**
  `ringgrid::proposal` is now private — it was `pub` *and* its contents were
  root re-exported, so every item was reachable twice. The five public items
  (`Proposal`, `ProposalConfig`, `ProposalResult`, `find_ellipse_centers`,
  `find_ellipse_centers_with_heatmap`) remain available at the crate root;
  only the duplicate `ringgrid::proposal::*` access path is removed.
- **BREAKING: `propose_with_marker_diameter` and
  `propose_with_heatmap_and_marker_diameter` removed.** Each was exactly its
  `_scale` sibling with `MarkerScalePrior::from_nominal_diameter_px` applied to
  the argument — a public function for a one-call transform. Migration: call
  `propose_with_marker_scale(img, board,
  MarkerScalePrior::from_nominal_diameter_px(d))` (and likewise
  `propose_with_heatmap_and_marker_scale`).

### Changed

- **BREAKING: `DetectConfig` split into stable + advanced.** Per-stage tuning
  knobs moved under a nested `advanced: AdvancedDetectConfig`. The top level now
  holds only the durable user choices: `board`, `marker_scale`,
  `circle_refinement`, `self_undistort`. Migration: `cfg.inner_fit` becomes
  `cfg.advanced.inner_fit`, and likewise for every stage sub-config
  (`outer_fit`, `decode`, `proposal`, `edge_sample`, `completion`,
  `id_correction`, `ransac_homography`, `use_global_filter`, …). The config
  dump/overlay JSON now nests stage tuning under an `"advanced"` object — old
  flat config JSON no longer deserializes.
- **BREAKING: `DetectedMarker` slimmed.** It now carries only `id`, `confidence`,
  `center`, `center_mapped`, `board_xy_mm`, `ellipse_outer`, `ellipse_inner`.
  The detailed fit/decode/source/edge-point fields are on `MarkerDiagnostics`,
  obtained via `Detector::detect_with_diagnostics`.
- **BREAKING: `DetectionResult` slimmed.** `ransac` was removed (now on
  `DetectionDiagnostics`) and the `seed_proposals()` method was removed.
  `homography` and `self_undistort` are unchanged.
- **BREAKING: `BoardLayout` geometry fields are now getter methods.** Use
  `board.name()`, `board.pitch_mm()`, `board.rows()`, and
  `board.long_row_cols()` instead of direct field access. This protects the
  validated marker cache from going out of sync.
- **BREAKING: CLI detection JSON nests diagnostics.** Per-marker
  `fit` / `decode` / `source` / `edge_points_*` and the per-result `ransac`
  block moved under a nested `diagnostics` object in `detect.json`.
- **BREAKING: `#[non_exhaustive]` added to public config, diagnostics, and
  result structs.** `DetectConfig`, `AdvancedDetectConfig`, the 11 stage
  sub-configs, the diagnostics structs (`FitMetrics`, `DecodeMetrics`,
  `MarkerDiagnostics`, `DetectionDiagnostics`), and the result types can no
  longer be built with a struct literal from outside the crate. Construct them
  through their constructors or `Default` and mutate fields afterwards.
- **BREAKING: four stage sub-config types renamed for naming consistency.**
  Every per-stage tuning struct in `AdvancedDetectConfig` now ends in `Config`:
  `CompletionParams` → `CompletionConfig`, `ProjectiveCenterParams` →
  `ProjectiveCenterConfig`, `SeedProposalParams` → `SeedProposalConfig`, and
  `MarkerSpec` → `MarkerSpecConfig`. Pure type renames — field names, the
  `AdvancedDetectConfig` field names (`completion`, `projective_center`,
  `seed_proposals`, `marker_spec`), and all serde JSON keys are unchanged.
- **BREAKING: `RansacHomographyConfig` removed; merged into `RansacConfig`.**
  The two types had the identical four-field shape (`max_iters`,
  `inlier_threshold`, `min_inliers`, `seed`) and differed only in defaults.
  `AdvancedDetectConfig::ransac_homography` keeps its field name but its type
  is now `RansacConfig`; the homography defaults (`2000 / 5.0 / 6 / 0`) are
  preserved by `AdvancedDetectConfig::default()`. `RansacConfig` gained
  `#[non_exhaustive]` and `#[serde(default)]`. The `ransac_homography` serde
  JSON key is unchanged. Python bindings rename the `RansacHomographyConfig`
  dataclass to `RansacConfig` accordingly.
- **BREAKING: `ScaleTiers` tuple field is now private.** `ScaleTiers` exposed
  its `Vec<ScaleTier>` as a `pub` tuple field *and* offered a `tiers()`
  accessor — two read paths for the same data, with the `pub` field letting any
  consumer inject an empty tier list. The field is now private; construct
  custom tier sets with the new `ScaleTiers::new(tiers: Vec<ScaleTier>)`
  constructor and read them via `tiers()`. The preset constructors
  (`four_tier_wide`, `two_tier_standard`, `single`, `from_detected_radii`) are
  unchanged. The Python-level `ScaleTiers([...])` API is unaffected.

### Added

- **`Detector::detect_with_diagnostics`** (and the mapper variant
  `detect_with_mapper_diagnostics`) — returns
  `(DetectionResult, DetectionDiagnostics)`. `detect()` keeps its signature and
  returns the slim result; request diagnostics explicitly when you need
  per-marker fit/decode internals, edge points, or homography RANSAC stats.
- **`DetectionDiagnostics`** and **`MarkerDiagnostics`** — the opt-in
  debugging/tuning channel. `MarkerDiagnostics` is positionally aligned 1:1 with
  `DetectionResult` markers.
- **`codebook_info`** / **`decode_word`** and the **`CodebookInfo`** /
  **`CodewordMatch`** types — a small explicit codebook-inspection API replacing
  the removed raw `codec` / `codebook` re-exports.
- **`AdvancedDetectConfig`** — the advanced per-stage tuning struct now reachable
  from `DetectConfig::advanced`.
- **Root re-exports of `RansacConfig`, `AngularAggregator`, `GradPolarity`, and
  `UndistortConfig`** — types that previously appeared in public signatures or
  config fields without being nameable from the crate root.

### Migration

Before (0.5.x):

```rust
let mut cfg = DetectConfig::from_target(board);
cfg.completion.enable = false;
cfg.inner_fit.require_inner_fit = true;
let result = Detector::with_config(cfg).detect(&image);
for m in &result.detected_markers {
    println!("{:?} dist={}", m.id, m.decode.best_dist);
}
```

After (0.6.0):

```rust
let mut cfg = DetectConfig::from_target(board);
cfg.advanced.completion.enable = false;
cfg.advanced.inner_fit.require_inner_fit = true;
let (result, diag) = Detector::with_config(cfg).detect_with_diagnostics(&image);
for (m, d) in result.detected_markers.iter().zip(&diag.markers) {
    println!("{:?} dist={}", m.id, d.decode.best_dist);
}
```

## [0.5.6] — 2026-04-09

### Added

**WASM bindings: full config and detection API**
- `RinggridDetector.with_config(board_json, config_json)` — constructor with full config control.
- `config_json()` — get current detection config as JSON.
- `update_config(overlay_json)` — apply partial config overlay (only provided fields are updated).
- `detect_adaptive_with_hint` / `detect_adaptive_with_hint_rgba` — adaptive detection with nominal diameter hint.
- `detect_multiscale` / `detect_multiscale_rgba` — explicit multi-scale detection with custom tier sets.
- `default_config_json(board_json)` — free function returning default config for a board.
- `scale_tiers_four_tier_wide_json()` / `scale_tiers_two_tier_standard_json()` — scale tier preset JSON helpers.
- Config dump/overlay types mirror the Python bindings' proven pattern, including 3 fields not yet exposed in Python: `h_reproj_confidence_alpha`, `topology_filter_threshold_px`, `proposal_downscale`.

**Optimized marker ID assignment**
- Optional `id_assignment` field in `ringgrid.target.v4` board spec JSON for non-sequential codebook ID assignment optimized for local dissimilarity.
- Python optimizer (`tools/optimize_id_assignment.py`): greedy initialization + simulated annealing to maximize minimum cyclic Hamming distance between hex-adjacent markers.
- Pre-optimized board specs: `tools/board/board_spec_optimized.json` (base profile, min adjacent distance 5) and `tools/board/board_spec_extended_opt.json` (extended profile).
- Diagnostic script (`tools/board_adjacency_report.py`) for analyzing adjacency distance statistics.
- Results on default 203-marker board: min adjacent distance raised from 2 (sequential) to 5 (optimized base), mean from 4.67 to 6.54.

**WASM demo enhancements**
- Detection config panel with quick controls (marker scale, completion toggle, circle refinement, proposal downscale) and full JSON editor.
- Two new detection modes: `detect_adaptive` with diameter hint and `detect_multiscale` with tier presets.
- Edge point visualization toggle (outer and inner edge points rendered as dots).
- Persistent detector lifecycle: detector is created once and reused across detections.

### Changed

- Demo now requires serving from the repository root for correct test image and WASM module paths.

## [0.5.5] — 2026-04-08

### Fixed

- Fix npm publish 404 by using scoped package name `@vitavision/ringgrid` in the release workflow.
- Guard pixel-count multiplication against overflow in WASM validation (wasm32 `usize` is 32-bit).

## [0.5.4] — 2026-04-07

### Fixed

- Fix WASM runtime panic ("RuntimeError: unreachable") caused by `std::time::Instant` usage in the detection pipeline. The `wasm32-unknown-unknown` target does not implement `Instant::now()`. Replaced with `web-time` crate on `wasm32` targets, which delegates to `performance.now()` in browsers.

### Added

- Comprehensive unit tests for `ringgrid-wasm` crate (20 native parity tests + 6 headless WASM integration tests):
  - Detection parity: verify WASM bindings produce identical results to native Rust for `detect`, `detect_adaptive`, `detect_rgba`, and `propose_with_heatmap`.
  - WASM integration tests run in headless Safari via `wasm-pack test` with embedded fixture image.
- Interactive browser demo (`crates/ringgrid-wasm/demo/index.html`):
  - Three detection modes: `detect`, `detect_adaptive`, `propose_with_heatmap`.
  - Overlay visualization with ellipses, centers, IDs, and confidence color coding.
  - Heatmap canvas, collapsible JSON result panel, timing display.
- `init_panic_hook()` WASM export for better error messages via `console_error_panic_hook`.
- mdBook documentation page for WASM usage and demo instructions.

### Dependencies

- Added `web-time` (1.x) as a conditional dependency for `wasm32` targets in `ringgrid`.
- Added `console_error_panic_hook` (0.1) to `ringgrid-wasm`.

## [0.5.3] — 2026-04-05

### Added

- Integrated `projective-grid` crate as a dependency for hex-lattice geometry.
- Hex-neighbor completion seeds via `hex_predict_grid_position`: completion now
  predicts missing marker positions from axial midpoints of detected hex
  neighbors before falling back to local affine or global homography.
  Validated on rtv3d dataset: +6 decoded markers on strategy A, +5 on strategy B.
- Optional topology-aware outlier filter (`topology_filter_threshold_px` config):
  flags markers whose image positions deviate from hex-neighbor midpoint
  predictions. Disabled by default; available for high-false-positive scenarios.


### Changed

**Proposal stage: replaced internal implementation with `radsym` RSD**
- The proposal module now delegates center detection to radsym's fused Radial
  Symmetry Detector (`rsd_response_fused`) with Scharr gradient, instead of
  the internal Scharr gradient voting implementation.
- Uses radsym 0.1.3's fused multi-radius API: all radii accumulated in a single
  pass with one Gaussian blur, matching the old code's algorithmic structure.
- Deleted internal `gradient.rs`, `nms.rs`, and `voting.rs` (~440 lines); the
  proposal module is now a thin adapter over radsym (~60 lines of glue code).
- Public API unchanged: `Proposal`, `ProposalConfig`, `ProposalResult`,
  `find_ellipse_centers`, and `find_ellipse_centers_with_heatmap` retain their
  signatures and serde format.
- `imageproc` moved from runtime dependency to dev-dependency (only used in
  test utilities).
- Performance at parity: 5.5% faster on the 720×540 fixture benchmark (29.5ms
  vs 30.1ms on main); larger synthetic images ~25% slower due to Gaussian blur
  scaling.
- All 4 regression benchmarks pass (reference, distortion, blur3, rtv3d).

**Workspace versioning**
- Introduced shared `workspace.package` fields (version, edition, license,
  repository, homepage, rust-version) in the root `Cargo.toml`. Crate-level
  manifests now inherit these via `field.workspace = true`.

## [0.5.1] — 2026-03-28

### Added

**Rust CLI target generation**
- Added `ringgrid gen-target` to generate canonical `board_spec.json` plus
  printable SVG/PNG artifacts directly from board geometry arguments.
- The Rust CLI path is now documented as equivalent to the Rust API writers and
  the repo-local `tools/gen_target.py` workflow for the same geometry/print
  settings.
- Added `gentarget.sh` as a repo helper for common target-generation inputs.

**Proposal diagnostics as public API**
- Extracted proposal generation into a standalone public `ringgrid::proposal`
  module with `find_ellipse_centers(...)` and
  `find_ellipse_centers_with_heatmap(...)`.
- Added detector-backed Rust helpers `Detector::propose(...)` and
  `Detector::propose_with_heatmap(...)`, plus size-aware free functions that
  derive proposal tuning from board geometry and marker scale hints.
- Added Python proposal diagnostics surfaces:
  `Detector.propose(...)`, `Detector.propose_with_heatmap(...)`,
  module-level `ringgrid.propose(...)`, `ringgrid.propose_with_heatmap(...)`,
  and the `ProposalResult` payload with proposals plus accumulator heatmap.
- Added `ringgrid.viz.plot_proposal_diagnostics(...)` and the repo-local
  `tools/plot_proposal.py` workflow for overlaying proposal peaks and heatmaps.
- Added CLI output support for proposal diagnostics via
  `ringgrid detect --include-proposals`, which writes top-level
  `proposal_frame`, `proposal_count`, and `proposals` fields.

**Performance instrumentation**
- Added a dedicated `detect_fixture` benchmark and checked-in detection fixture
  data for proposal-stage performance work and reproducible measurements.

### Changed

**Proposal stage architecture**
- Refactored the old monolithic proposal implementation out of
  `detector/proposal.rs` into a dedicated `proposal/` module split across
  `config`, `gradient`, `voting`, `nms`, and focused tests.
- This separation makes proposal generation usable as a standalone stage without
  routing through the full detection pipeline and clarifies the ownership
  boundary between pass-1 center finding and later fit/decode stages.

**Proposal-stage tuning and throughput**
- Optimized the proposal voting hot path and added benchmark coverage for the
  dominant proposal-stage workload.
- Added `ProposalDownscale` to `DetectConfig` so pass-1 proposals can run on a
  downscaled image while all downstream fitting and decoding stays at full
  resolution.
- Surfaced proposal downscale and related proposal diagnostics controls through
  the CLI/config plumbing, making proposal-cost tuning explicit instead of
  implicit.

**Documentation and interface framing**
- Reworked the root `README.md` into a user-oriented entry point that routes
  readers to the CLI guide, Rust crate docs, Python package docs, output-format
  reference, and performance notes.
- Expanded the Rust and Python READMEs so target generation, proposal-only
  diagnostics, and output-contract references are documented consistently across
  interfaces.

### Documentation

- Added a dedicated mdBook page for the detection output schema, covering
  `DetectionResult`, top-level frame metadata, optional homography/RANSAC,
  CLI-only `camera`, and CLI-only proposal diagnostics fields.
- Added a dedicated mdBook page for proposal diagnostics, including standalone
  Rust/Python proposal APIs, the accumulator heatmap contract, and the plotting
  workflow.
- Extended the CLI guide, fast-start docs, and target-generation docs to cover
  `ringgrid gen-target`, printable artifact generation parity, and the
  `--include-proposals` detection-output option.
- Added `docs/proposal-performance-analysis.md` to capture the current proposal
  hotspot profile, the rationale for the existing algorithm, and the most
  credible future alternatives.

### CI

- Modernized GitHub Actions workflows to current stable major versions for core
  checkout, Python setup, artifact upload/download, and GitHub release steps.
- Replaced hand-rolled tool installation in CI with maintained installer
  actions, added tighter default permissions and job timeouts, and added
  Dependabot updates for GitHub Actions dependencies.

## [0.5.0] — 2026-03-12

### Added

**Rust target generation**
- `BoardLayout` now exposes file-oriented target generation for canonical `ringgrid.target.v4`
  JSON plus printable SVG/PNG output from the Rust crate.
- Added deterministic JSON/SVG/PNG fixtures and integration coverage for the new generator
  surface.

**Python target generation**
- `ringgrid-py` now exposes installed-package target-generation helpers on `BoardLayout`:
  `to_spec_json()`, `write_svg()`, and `write_png()`.
- Added dedicated repo CLI `tools/gen_target.py` for print-target generation without going
  through the synth pipeline.

**Codebook profiles**
- Added opt-in `extended` codebook profile while preserving shipped `base` IDs `0..892`.
- Surfaced profile selection through CLI helpers, Rust/Python config, and regenerated
  codebook artifacts/docs.

**CLI calibration loading**
- `ringgrid detect --calibration <file.json>` now loads a Brown-Conrady `CameraModel`
  from JSON as an additive alternative to inline `--cam-*` flags.
- The CLI accepts either the direct serde camera-model shape or detector-output JSON with
  a top-level `camera` wrapper.

**Rust CLI target generation**
- Added `ringgrid gen-target` to generate canonical `board_spec.json` plus
  printable SVG/PNG directly from the Rust CLI.
- The Rust CLI generation command matches the dedicated `tools/gen_target.py`
  geometry/print options and writes the same artifact set.

### Changed

**Dependency upgrades**
- `rand` upgraded to `0.10`.
- `criterion` upgraded to `0.8`.
- `nalgebra` upgraded to `0.34`.

**`rand` API migration**
- Replaced deprecated/removed `Rng::gen_range(...)` calls with
  `RngExt::random_range(...)` across library code, tests, and benchmarks.
- Kept deterministic behavior intact by preserving all explicit `StdRng::seed_from_u64(...)`
  seeds in test and benchmark fixtures.

**`criterion` API migration**
- Replaced deprecated `criterion::black_box(...)` with `std::hint::black_box(...)`
  in benchmark code.
- Bench harness remains compatible with `criterion_group!` / `criterion_main!`.

**Tooling compatibility**
- Updated benchmark/test support code to compile cleanly with `-D warnings`
  under the new dependency set.

**Python config performance**
- `ringgrid-py` `DetectConfig` now caches resolved JSON snapshots for hot getter/setter paths
  while preserving `to_dict()` output and overlay semantics.

**Completion and fit robustness**
- Completion now seeds missing IDs from a local board-mm affine fit when 3-4 nearby decoded
  neighbors are available, falling back to the global homography otherwise.
- Outer-edge sampling now drops rays whose recovered radius differs from the expected outer
  radius by more than 40%, screening inner-ring contamination before ellipse fitting.
- Final marker cleanup now clears IDs whose inner/outer mean-axis ratio deviates strongly from
  the global fit-decoded median, catching residual inner-as-outer failures missed earlier in
  the pipeline.

**Documentation and onboarding**
- Refactored the root `README.md` into a user-first landing page with quickstart and interface
  routing.
- Split maintainer-focused material into `docs/development.md` and scoring/benchmark guidance
  into `docs/performance.md`.
- Expanded `crates/ringgrid-py/README.md` with a full Python-facing `DetectConfig` field guide.
- Reconciled codebook docs and decision records with shipped baseline invariants and the new
  `extended` profile contract.

**Target-generation documentation**
- Reworked README and mdBook target-generation guidance so Rust API, Rust CLI,
  and Python script workflows are documented as equivalent paths over the same
  target-generation engine.
- Canonical target JSON moved to `ringgrid.target.v4` with explicit
  `marker_ring_width_mm`; the runtime loader no longer accepts `v3`.

### Fixed

- `hotpaths` benchmark build now passes with latest `rand`/`criterion` APIs.
- `tools/gen_codebook.py --base_json ...` now preserves source-seed provenance in emitted JSON
  and Rust metadata.
- Legacy Python decode-config payloads missing `codebook_profile` now default to `"base"`.
- The `extended` codebook appendix excludes new complement-collision exact matches under
  inverted polarity.

## [0.4.0] — 2026-03-01

### Added

**Detection provenance**
- `DetectionSource` enum (`FitDecoded | Completion | SeededPass`) on `DetectedMarker`
  — tags the pipeline stage that produced each marker; serialised as `"fit_decoded"`,
  `"completion"`, `"seeded_pass"` in JSON output.

**Fit diagnostics in `FitMetrics`**
- `h_reproj_err_px: Option<f32>` — reprojection error (pixels) between the marker center
  and its board position projected through the final homography; populated for all markers
  with a valid decoded ID after the final H refit.
- `radii_std_outer_px: Option<f32>` — standard deviation of per-ray outer radii; high
  values (> 30 % of the mean) indicate inner/outer edge contamination.

**Completion quality gates**
- `CompletionParams::max_radii_std_ratio` (default `0.35`) — rejects completion candidates
  whose outer-radii coefficient of variation exceeds the threshold; prevents contaminated
  fits where some rays sample the inner ring.
- `CompletionStats::n_decode_mismatch` — counts how many completion attempts produced a
  valid fit that decoded to a different ID than the expected board position.

**Confidence refinement**
- `DetectConfig::h_reproj_confidence_alpha` (default `0.2`) — after annotating
  `h_reproj_err_px`, applies a soft penalty: `confidence *= 1 / (1 + alpha × err)`.
  A 5 px reprojection error reduces confidence by ≈ 50 %. Set to `0.0` to disable.

**Documentation**
- `docs/` — adaptive-scale detection guide and fast-start usage guide.

**Python API**
- Adaptive tier introspection: `ScaleTiers.tiers` property exposes the configured
  `ScaleTier` list from Python.
- Simplified `detect_adaptive` call: keyword-argument defaults mirror the Rust API
  without requiring explicit tier construction for common cases.

---

## [0.3.0] — 2026-03-01

### Added

**Adaptive multi-scale detection**
- `Detector::detect_adaptive(image, config)` — automatically estimates dominant marker
  radius via a ring angular-variance sweep (`scale_probe`), selects the appropriate
  scale tier, and runs the full pipeline.
- `Detector::detect_adaptive_with_hint(image, config, hint)` — same as above with a
  user-supplied radius hint bypassing the probe.
- `Detector::detect_multiscale(image, tiers, config)` — runs one fit-decode pass per
  `ScaleTier` and merges results with size-consistency-aware NMS.
- `ScaleTier` — single-scale configuration (min/max diameter in px).
- `ScaleTiers` — ordered collection of tiers; built-in presets:
  - `four_tier_wide` — `[8–24, 20–60, 50–130, 110–220]` px (widest coverage)
  - `two_tier_standard` — `[14–42, 36–100]` px
  - `single` — single tier matching `MarkerScalePrior`
  - `from_detected_radii` — derives tiers from a pass-1 radius histogram

**Scale probe**
- `pipeline/scale_probe.rs` — ring angular-variance sweep over 20 geometric radius
  candidates (4–110 px) at top-K gradient proposals; code-band midpoint at ≈ 0.8×
  outer radius; results feed `ScaleTiers::from_detected_radii`.

**Multi-scale pipeline split**
- `finalize_premerge` — projective-center correction per tier; returns
  `Vec<DetectedMarker>` without global filter or completion.
- `merge_multiscale_markers` — size-consistency-aware NMS across all tier outputs;
  prefers markers whose outer radius matches the k = 6 hex-lattice neighbor median;
  confidence breaks ties.
- `finalize_postmerge` — global filter + H-guided completion + final H refit, run
  exactly once on the merged pool.

**Python**
- Python 3.14 support.

### Changed

- `MarkerScalePrior` default updated from `[20, 56]` to `[14, 66]` px,
  yielding +11.4 % on the rtv3d benchmark dataset.

---

## [0.2.5] — 2026-02-28

### Fixed

- CI: pinned manylinux Python interpreter for maturin wheel builds.
- CI: removed unsupported `replace()` call from PyPI release workflow.

---

## [0.2.2] — 2026-02-28

### Changed

- Python docstrings polished with structured parameter and return documentation.
- Example image paths updated to reference `testdata/` directory.

---

## [0.2.1] — 2026-02-22

### Fixed

- CI: maturin `develop` command now runs inside a virtual environment.
- CI: miscellaneous Python release pipeline fixes.

---

## [0.2.0] — 2026-02-22

### Added

- **Python bindings** via PyO3 and maturin; published to PyPI as `ringgrid`.
- `Detector`, `DetectConfig`, `DetectedMarker`, `FitMetrics`, `DecodeMetrics`, and
  `DetectionResult` exposed to Python with full docstrings.

---

## [0.1.0] — 2026-02-22

Initial release. Full detection pipeline for dense coded ring calibration targets on a
hex lattice.

### Detection pipeline

- **Proposal** — Scharr gradient voting + NMS for candidate center extraction.
- **Outer estimate** — radial intensity profile peak-finding for radius hypotheses.
- **Outer fit** — Fitzgibbon direct ellipse fitting + RANSAC (Sampson distance inlier
  metric).
- **Decode** — 16-sector ring code sampling → match against 893-codeword codebook with
  cyclic rotation search and Hamming margin.
- **Inner fit** — inner ring ellipse from radial edge samples; configurable quality gates.
- **Dedup** — spatial NMS + per-ID deduplication.
- **Projective center** — unbiased center recovery from inner + outer conic pair.
- **Structural ID correction** — BFS hex-neighborhood consensus with local 2-D affine
  fitting; corrects swapped IDs and clears unverifiable detections.
- **Global filter** — RANSAC homography (DLT + Hartley normalization) from decoded
  markers; outlier rejection gate in pixels.
- **H-guided completion** — conservative fits at board positions projected by H but not
  yet detected; optional perfect-decode gate for high-distortion setups.
- **Final H refit** — homography updated from the full corrected marker pool.

### Result types

- `DetectedMarker` — center (image px), optional inner/outer ellipses, optional edge
  point arrays, fit metrics, decode metrics, board-space coordinates (`board_xy_mm`).
- `FitMetrics` — RANSAC inlier ratios, RMS Sampson residuals, angular gap, inner fit
  status and rejection reason, neighbor radius ratio, inner theta consistency.
- `DecodeMetrics` — observed word, best ID, best rotation, Hamming distance, margin,
  decode confidence.
- `DetectionResult` — detected markers, homography, RANSAC stats, image size.

### Configuration

- `DetectConfig` — unified config struct; all sub-configs (proposal, edge sampling,
  decode, inner/outer fit, projective center, completion, homography RANSAC,
  self-undistort, ID correction) accessible as named fields.
- `MarkerScalePrior` — min/max diameter range in working-frame pixels.
- `BoardLayout` — hex-lattice geometry loader from JSON.
- `MarkerSpec` — inner/outer radius ratio and sector geometry.

### Camera / distortion support

- `CameraModel` + `CameraIntrinsics` — optional radial-tangential distortion model.
- Two-pass detection: pass-1 without mapper; pass-2 with mapper using pass-1 seeds.
- `SelfUndistortConfig` — estimates a single-parameter division-model distortion from
  detected ellipse edge points; re-runs detection with the estimated mapper.

### Infrastructure

- Pure Rust — no OpenCV bindings.
- `tracing`-based structured logging (`RUST_LOG=debug|info|trace`).
- Typed reject-reason enums throughout the pipeline (no stringly-typed errors).
- Baseline-locked maintainability guardrails enforced in CI.
- CLI binary (`ringgrid detect`) with `--image`, `--out`, `--marker-diameter`,
  `--circle-refine-method`, and camera calibration flags.
