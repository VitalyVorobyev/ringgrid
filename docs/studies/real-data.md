# Real data: the rtv3d captures

How does ringgrid do on the project's most important real dataset, a six-camera rig with tilted
sensors imaging a coded target on an e-reader display?

The data is private. It lives in the gitignored `data/rtv3d_0` and is never committed or copied
elsewhere; this doc names files only and reports aggregates.

## Findings

- Adaptive detection finds IDs on all 102 tiles (8267 in total, at least 18 per tile) at a median of
  38 ms per tile. Single-pass detection leaves at least 40 tiles empty.
- Photometric refinement brings the total to 8774 IDs at 186 ms per tile.
- No proxy shows a wrong ID, but there is no ground truth.
- The weak spot is the top band of each tile, which is both blurred and low in contrast.

## Setup

- **Scene.** The `default_hex` target (203 cells, pitch 8 mm, base codebook) on a display that snaps
  each column and row of markers to display pixels, which gives a geometry error per marker ([centre
  precision](center-precision.md)). The tilted (Scheimpflug) sensors put a band of focus across the
  middle rows; the top and bottom rows are heavily defocused.
- **Images.** 19 strips of 4320×540 px, each with six camera tiles of 720×540. The eval skips
  `target_0` and `target_7`, which leaves 17 strips, 102 tiles.
- **Bands.** Top, middle and bottom are thirds of the tile height. Their mean p98−p2 grey range is
  79 / 111 / 131 levels.

## Results (102 tiles)

| strategy | decoded IDs | IDs / tile (mean, median) | tiles with 0 IDs | tiles < 10 IDs | top / middle / bottom | runtime / tile (median, max) |
|---|---|---|---|---|---|---|
| **adaptive** (primary) | 8267 | 81.0, 97.5 | 0 | 0 | 1574 / 4057 / 2636 | 38 ms, 274 ms |
| adaptive + photometric | 8774 | 86.0, 103 | 0 | 0 | 1777 / 4142 / 2855 | 186 ms, 306 ms |
| A: single pass, [20, 56] px | 5902 | 57.9, 85.5 | 42 | 42 | 670 / 3015 / 2217 | 19 ms, 33 ms |
| B: single pass, default [14, 66] px | 4963 | 48.7, 72.5 | 40 | 42 | 345 / 2523 / 2095 | 19 ms, 25 ms |
| D: single pass, a fixed prior per strip | 3550 | 34.8, 0 | 58 | 60 | 317 / 1787 / 1446 | 9 ms, 24 ms |

The adaptive strategies run the published `ringgrid detect` without `--marker-diameter`; the others
run `ringgrid-dev detect`. Runtime is wall clock per process on an idle Apple M4 Pro, including
start-up, PNG load and JSON output.

- Adaptive's weakest three tiles keep 18, 22 and 22 IDs.
- Photometric refinement adds 667 IDs, 182 of them without an inner ellipse, and drops 160. [Centre
  validation](center-validation.md) has the effect of added blur on the same IDs.

## Precision proxies

None of these can rule out a wrong ID.

- **No duplicate IDs** within a tile, in any strategy.
- **No ID disagreements.** Every ring that adaptive and another strategy both report within 3 px
  carries the same ID: 8105 pairs (photometric), 5690 (A), 4886 (B), 3488 (D).
- **Leave-one-out centre consistency.** The residual of each decoded marker against a homography
  fitted to its 8 nearest decoded neighbours, all within 30 mm:

  | | markers | median | p95 | over 2 px |
  |---|---:|---:|---:|---:|
  | adaptive | 7856 | 0.23 px | 0.79 px | 22 |
  | adaptive + photometric | 8483 | 0.22 px | 0.75 px | 11 |

  The display's pixel snapping floors this proxy, so only gross values count. It catches only about
  a third of the centres that a person flags as wrong; centre quality still needs the review tool.
- **Cubic warp over 20 neighbours,** which absorbs the display's smooth curvature: photometric
  centres have a median residual of 0.047 px ([centre precision](center-precision.md)).

## Known failure modes

1. **Top band.** It holds 19 % of the adaptive IDs against 32 % in the bottom band, which is
   defocused as well. Low contrast together with blur is the likely cause (not tested). Contrast of
   the whole tile does not predict the ID count (r = −0.02).
2. **Rings at the image border.** On the skipped `target_0`, most missing cells next to a detection
   fail the outer estimate (`OuterEstimateNoPolarityCandidates`) within one ring radius of the tile
   border. Re-centring proposals cannot help, because the completion seed is the lattice prediction.
   Loosening the per-ray agreement from 0.75 px to 0.2 R recovers 7 of 37 such cells and creates 3
   refits that fail the 3 px reprojection gate, so it is not adopted. Completion now tries the
   rings that are completely visible and keeps those their neighbours confirm
   ([ADR-028](../decisions/028-plain-recall-tail.md)); rings that the border cuts stay missing.
3. **Inner fits on defocused rings.** The remaining failures are mostly `ThetaInconsistent`: rays
   disagree on the inner edge. The blur-aware window of
   [ADR-026](../decisions/026-large-plain-ring-recall.md) handles only an inner edge that blur pulls
   past the nominal window.
4. **Absolute decode-contrast floor.** `min_decode_contrast` (0.03 of full scale) does not bind on
   rtv3d, but a synthetic view at σ 2 px and 22 grey levels of contrast decodes nothing with it and
   182 IDs with the floor at 0.

## Gate

`tools/ci/regression_baseline.json` (`rtv3d_benchmark`) sets a floor on the total IDs of every
strategy: 8118 for adaptive, 8610 for adaptive + photometric. These two, the primary targets, also
allow no tile with 0 IDs and at most one tile with fewer than 10. The skipped strips are not gated.

## Reproduce

```sh
cargo build --release              # target/release/ringgrid and ringgrid-dev
.venv/bin/python tools/run_rtv3d_eval.py          # about 30 s; tools/out/rtv3d_eval/report.json
.venv/bin/python tools/run_rtv3d_eval.py --strategies adaptive adaptive_photometric
# visual review
.venv/bin/python tools/review/server.py --data data/rtv3d_0 --split 6 --open --primary <run>
```

Detections land in `tools/out/rtv3d_eval/detections/` as `<tile>_<strategy>.json`. The scripts
behind the precision proxies are not committed; the text above states their method.

## Limits

- One coded target on a display, one rig, one lighting setup. No printed, plain or sparse target.
- No independent geometry: the display floors every centre proxy, so the numbers rank strategies and
  catch gross errors, not differences below 0.1 px.
