# ADR-024: Fail-closed finalize

**Context.** A wrong ID, board position or centre corrupts a calibration; a missing one only costs data.
Raw decodes cannot be trusted alone: 77 % (197 of 257) of the IDs a decode-only fallback reported without
a homography were wrong. `tests/precision_audit.rs` is the ground-truth harness: about 290 hard scenes
plus a 450-scene operating-range grid.

**Decision: acceptance rules.**

| Rule | Failure it prevents |
|---|---|
| No homography: no IDs, labels or board positions | Raw decodes passed through |
| A fallback homography needs `min_inliers` inliers with their own decode, and again after verify | IDs corrected around misread seeds fit tightly (7/15 inliers at 0.09 px → 110 wrong IDs); six misreads agree within 5 px by chance |
| An anchor must beat chance (≤ 1e-3; formula in [ADR-027](027-phase-aligned-exact-decode.md)) | Misreads anchor a board; a strict majority would instead reject good anchors (8 of 40 votes, runner-up 2) |
| The runner-up must look like chance (≥ 0.1) | A skipped lattice row splits correct decodes 7 / 6 (78 wrong IDs) |
| Collinear placements are rejected | Their homography is undetermined; a mirrored one blocks the true anchor |
| A decode that contradicts its cell removes the ring from the labelling; off-board decodes are overridden | Lattice slips under distortion; rings of a second board |
| The join needs `min_inliers` joined rings and most identified rings as inliers | Two far misreads bend the homography (365 wrong IDs) |
| Growth refits only next to the patch, never on a labelled ring; the board sweep needs local support ([ADR-026](026-large-plain-ring-recall.md)); the fallback has no sweep | Extrapolated seeds land on neighbouring rings (up to 374 wrong in a view) |
| Completed rings are judged by thresholds from the detection's own rings | Many wrong refits raise the threshold that should reject them (223 px in one view) |
| Verify's global floor is 2 px; distortion loosens it through the MAD | Foreign rings 2–8 px from a hidden cell |
| Verify compares each ellipse's axis ratio with the homography's prediction | Wrong centres (catches 38 of 46 at 0.5 % false rejection) |

**Decision: output contract**, applied once to the finished result, after the photometric stage:

- **Corrected centres only.** With a correction configured, a marker that still has its outer-ellipse
  centre is not reported, but it stays lattice evidence. Such centres have 0.25–1.0 px median error
  against 0.12–0.21 px projective.
- **Not an inner ring.** A ring far smaller than its neighbours' median radius is not reported.
- **At least `min_confidence`.** Confidence is a product of what the fits measured (evidence, outer fit,
  rim coverage, inner agreement, edge width, border distance); photometric centres use
  [ADR-029](029-photometric-confidence-error-model.md). The default 0.03 cuts the share of centres beyond
  1 px from 2.5 % to 1.5 % (hex) and 1.6 % to 0.7 % (rect) for under 2 points of recall. At 0.05,
  recall in dark scenes falls further (hex 0.564 without a floor, 0.528 at 0.03, 0.446 at 0.05).
- **One board per image.** Second-board scenes are scored but do not gate.

Outer edge points must sit on the edge's full rise, at least 0.4 of the ray's own swing, so the gate is
contrast-relative; `min_ring_depth` is only a noise floor.

**An outline must follow the rim on all sides.** An outer ellipse can take the ring's edge on one side and the
code band's inner edge on the other: 10–14 % too small, 2–3 px off, with normal residuals, coverage and decode. It
shows as ink beyond the outline on one side (`detector/outer_fit/rim_check.rs`). The fit is then repeated from where
the ink ends, and refused when it still cuts the ring or the two fits disagree by more than 0.5 px or 3 % of the
radius. A dark sample counts as paper only when the ray has an edge of its own before it and no larger one after it;
where the image ends first, it counts as ink.

| | before | after |
|---|---|---|
| 720 rendered views, strong or mild lens, no lens model: rings reported | 244,211 | 246,018 |
| … centres beyond 1 px | 22 | 0 |
| 738 harness scenes, coded and plain: rings reported | 164,694 | 165,129 |
| … centres beyond 1 px / wrong IDs | 58 / 1 | 46 / 1 |

**Rejected** (recall on the operating-range grid unless stated).

- Reject contradicted decodes at completion refits: Extended blur recall 0.93 → 0.57–0.66.
- Label gate back to 2 px: plain rect distortion recall 0.92 → 0.54.
- Drop the board sweep: −2 to −4 points, no wrong output removed.
- Drop ID correction from the fallback: chance 6-inlier homographies (958 wrong IDs on one scene).
- The anchor's chance formula for the fallback homography: any four points fit one, and with four free
  votes 5 of 6 agreeing decodes are never enough.
- Relax outer theta consistency to 0.2: 29 wrong IDs at tilt 58–65°. Lower ring depth: +6 to +22 points of
  dark recall, but 2–18× the share beyond 1 px at every threshold.
- Correct outer-only centres by the homography: hex recall 0.694 → 0.789, but 10.8 % of them beyond 1 px
  against 2.7 %. The outer edge fit is wrong, not the perspective.
- Find displaced outlines by the neighbours' radius ratio: 0.86–0.93 for them, from 0.93 for good ones, no margin.
  By `confidence`: 0.03–0.08, which good ones have too. By the amount of ink beyond the outline, on any side: flags
  239 of 67,252 good plain rings, small, blurred and steep, whose outline is short at both ends.
- One ink level for the whole outline: on the rtv3d tiles, shaded paper counts as ink and 1–2 % of the IDs go.
- Retry the inner edge from the neighbours' radius ratio: +0.3 to +1.0 point, 16.2 % beyond 1 px (hex).
- Edge depth relative to the candidate's median ±2 px step: dark recall +20 points, but wrong IDs, a wrong
  homography and 4–9× the centres beyond 1 px. A ±2 px step against the whole swing loses half the rings
  of a plate at σ = 6 px.
- Reprojection residual as a confidence factor: AUC 0.950, but near-oracle only on synthetic views and
  unknown when the marker is built. The chosen product also reaches 0.950.

**Consequences.**

- The full sweep has no wrong ID, position or homography on single-board scenes; the known exception is 5
  label errors on six isolated plain rings. Run it after any change to these rules:
  `cargo test --release -p ringgrid --test precision_audit -- --ignored precision_full_sweep --nocapture`.
- `min_confidence` costs 9 to 13 % of the decoded IDs on the real e-reader captures, on purpose.
- The corrected-centre rule costs most of the recall; photometric refinement recovers it. At 20 px and
  55° only 143 of 390 identified rings have a corrected centre (ALGO-038).
- Not covered: a second board of the same layout, and isolated plain rings labelled as neighbours
  (ALGO-039).
- `use_global_filter = false` skips the homography and returns raw decodes.
