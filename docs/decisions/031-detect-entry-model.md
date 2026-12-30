# ADR-031: One detection entry model

- **Status:** accepted
- **Author role:** pipeline-architect
- **Supersedes:** none
- **Evidence:** golden snapshots (`tests/golden_entry_points.rs`), unchanged
  byte for byte under the new entry points; migration notes in
  [`docs/migrations/0.19-to-0.20.md`](../migrations/0.19-to-0.20.md)

## Context

Up to 0.19, `Detector` had seventeen detection and constructor methods.
Detection modes were split between methods and config. Adaptive and
multi-scale detection were separate methods. Self-undistort was a config flag
that `detect_with_mapper`, `detect_adaptive*` and `detect_multiscale` ignored
without warning. Each mode needed a `*_diagnostics` twin and a `study` twin,
and each binding mirrored the full matrix. A config could not say which mode
it was tuned for.

## Decision

Every detection mode is configuration. Entry points differ only in inputs and
outputs.

1. **`DetectConfig::scale: ScaleMode`** selects the scale strategy. The
   variants are `Fixed(MarkerScalePrior)` (the default),
   `Adaptive { hint_diameter_px: Option<f32> }` and `Tiers { tiers: ScaleTiers }`.
   The enum is `#[non_exhaustive]`, and its JSON is internally tagged by
   `mode`. The field is private: `set_scale` / `with_scale` re-derive the
   scale-coupled stage parameters, so they cannot drift from the mode.
   `ScaleMode::fixed_diameter_px` is the one diameter-hint helper.
2. **`DetectConfig::self_undistort: Option<SelfUndistortConfig>`** has no
   `enable` flag. `None` means off.
3. **`Detector`** keeps `detect`, `detect_with_mapper`,
   `detect_with_diagnostics(image, Option<&dyn PixelMapper>)` and the proposal
   helpers, which need the `Fixed` mode. Each validates the config, reports an
   unusable value as `DetectError::InvalidConfig`, and honours every field.
   Internally
   the API resolves config and mapper into one pipeline `Flow`. Photometric
   refinement runs once on its result.
4. **Unsupported combinations are typed errors**, returned before any image
   work. A setting is never ignored.

   | scale mode | no lens handling | pixel mapper | `self_undistort` |
   |------------|------------------|--------------|------------------|
   | `Fixed`    | yes              | yes          | yes              |
   | `Adaptive` | yes              | `UnsupportedMode` | `UnsupportedMode` |
   | `Tiers`    | yes              | `UnsupportedMode` | `UnsupportedMode` |

   A mapper together with `self_undistort` is `ConflictingLensModels` in every
   mode. Distortion-aware detection runs a seeded second pass at one scale
   prior, and the multi-pass modes have no single prior to seed it with.
5. **`PixelMapper: Send + Sync`**, so a call may use the mapper from worker
   threads.
6. **`require_complete_board` and `DetectError::IncompleteBoard` are
   removed.** `DetectionResult::board_complete` already reports completeness,
   and a caller that needs a complete board gates on it.

### Alternatives rejected

- **A mode argument on `detect`**: the mode would sit outside the config, so
  saved configs would not say how they were tuned.
- **Composing multi-pass scale modes with a mapper**: each tier or candidate
  would need its own seeded second pass and a merge policy across lens
  models. The pipeline does not implement this, and inventing it here would
  be an algorithm change, not an API change.
- **Silently falling back to `Fixed` for unsupported combinations**: this is
  the behaviour that hid `self_undistort` before.
- **Keeping `require_complete_board` as a convenience**: it duplicated
  `board_complete` as a second, fatal channel for the same fact.

## Consequences

**Positive:**
- One method per input/output shape. Bindings map their old methods onto
  `scale` internally and keep their surfaces.
- A config file fully describes the run. `mode` is in the JSON and the schema.

**Negative:**
- Breaking for Rust callers and for JSON configs: `marker_scale`,
  `require_complete_board` and `self_undistort.enable` are rejected.
- The adaptive and tiers modes build on the default scale prior, as
  `detect_adaptive` did on a default detector. A custom fixed prior does not
  carry into them.

**Neutral:**
- Results are unchanged. The golden snapshots match byte for byte.

## Affected Modules

- `crates/ringgrid/src/api.rs`
- `crates/ringgrid/src/detector/config/{mod.rs,scale.rs}`
- `crates/ringgrid/src/pipeline/run.rs`
- `crates/ringgrid/src/pixelmap/{mod.rs,self_undistort/config.rs}`
- `crates/ringgrid/src/cli/detect.rs`, `crates/ringgrid/src/bin/ringgrid.rs`
