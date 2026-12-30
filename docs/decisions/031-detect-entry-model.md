# ADR-031: One detection entry model

**Context.** A method per detection mode multiplies: each mode needs its own diagnostics and `study`
twin, every binding mirrors the matrix, and a setting that one method does not support is easily ignored
without warning. A saved config then cannot say which mode it was tuned for.

**Decision.** Every detection mode is configuration; entry points differ only in inputs and outputs.

1. `DetectConfig::scale: ScaleMode` is `Fixed(prior)` (default), `Adaptive { hint_diameter_px }` or
   `Tiers { tiers }`. The field is private, and its setters re-derive the scale-coupled parameters, so
   they cannot drift from the mode.
2. `DetectConfig::self_undistort` is an `Option`; `None` means off. There is no `enable` flag.
3. `Detector` has `detect`, `detect_with_mapper` and `detect_with_diagnostics`, plus proposal helpers
   that need `Fixed`. Each validates the config and honours every field. Internally the call resolves to
   one pipeline `Flow`.
4. An unsupported combination is a typed error, returned before any image work:

   | scale mode | no lens handling | pixel mapper | `self_undistort` |
   |---|---|---|---|
   | `Fixed` | yes | yes | yes |
   | `Adaptive`, `Tiers` | yes | `UnsupportedMode` | `UnsupportedMode` |

   A mapper together with `self_undistort` is `ConflictingLensModels` in every mode.
5. Completeness is reported in the result (`BoardFrame::complete`), never as an error.

Add a mode by extending `ScaleMode` and `Flow`, not by adding `Detector` methods.

**Rejected.**

- A mode argument on `detect`: saved configs would not say how they were tuned.
- Multi-pass scale modes with a mapper: distortion-aware detection runs a seeded second pass at one scale
  prior. Each tier or candidate would need its own second pass and a merge policy across lens models,
  which is an algorithm change, not an API change.
- Falling back to `Fixed` for unsupported combinations: it hides a setting that was ignored.
- A `require_complete_board` option: a second, fatal channel for a fact the result already reports.

**Consequences.**

- Adaptive and tiers modes start from the default scale prior; a custom fixed prior does not carry over.
- A mapper must be `Send + Sync`, because a call may use it from worker threads.
