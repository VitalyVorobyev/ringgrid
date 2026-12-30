# Migration notes

Upgrade notes for breaking pre-1.0 releases, kept out of the user guide.
`ringgrid` is pre-1.0 and favours the cleaner design over source stability, so
each breaking release that needs more than the `CHANGELOG.md` entry gets a note
here. Notes for releases older than 0.15 live in git history.

- [0.15 → 0.16](0.15-to-0.16.md) — only `ringgrid.target.v6` target JSON loads;
  dead and research-only items removed; confidence, `min_confidence` and
  fail-closed output.
- [0.16 → 0.17](0.16-to-0.17.md) — exact decoding against the target's codewords:
  decode gates, `codebook_profile` and the distance fields of `DecodeMetrics` removed;
  `completion.roi_radius_px` and `inner_as_outer_recovery.min_ring_depth` removed,
  `edge_sample.min_ring_depth` re-defined; photometric confidence from the
  predicted centre error, shape-checked grid labels.
- [0.19 → 0.20](0.19-to-0.20.md) — one detection entry model: `DetectConfig::scale`
  (`ScaleMode`) and `self_undistort: Option<_>` replace the adaptive/multi-scale
  methods, `marker_scale` and `enable`; read-only derived parameters
  (`update_config`); `ringgrid::config` / `ringgrid::proposal` tiers and the
  `fs` feature; strict JSON config; `BoardFrame`, `PhotometricCenter` and
  `GridCoord` in results and targets; the Python, WebAssembly and C bindings
  follow (C ABI 2).
- [0.20 → 0.21](0.20-to-0.21.md) — invalid configuration values and unknown JSON
  keys are errors; `propose*` return `Result`; `adaptive_tiers` removed;
  snake_case `circle_refinement`; lens models return `None` outside their domain;
  the bindings follow (C ABI 3).

Target files older than v6 (`board_spec.json` / `target_spec.json` v4 and v5)
must be converted first: load them with 0.15 and re-save (see the 0.15 → 0.16
notes).
