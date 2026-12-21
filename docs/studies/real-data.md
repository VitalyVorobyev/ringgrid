# Real data: the rtv3d captures

How does ringgrid do on the project's most important real dataset, a
six-camera rig with tilted sensors imaging a coded target on an e-reader
display? This doc holds the current results, the precision proxies, the known
failure modes and how to reproduce them. The data is private and lives in the
gitignored `data/rtv3d_0`; it is never committed or copied elsewhere, and this
doc names tiles by file name only and reports aggregates.

## Setup

- **Scene.** The coded hex target (`default_hex`, 203 cells, pitch 8 mm, outer
  and inner radius 4.8 / 3.2 mm, base codebook) is shown on an e-reader display
  that snaps each column and row of markers to display pixels (per-marker
  geometry error, see [centre precision](center-precision.md#photometric-confidence)).
  Each camera has a tilted (Scheimpflug) sensor, so the plane of focus crosses
  each image in a band: the middle rows of a tile are sharp, the top and bottom
  rows heavily defocused.
- **Images.** 19 strips of 4320×540 px, each holding six camera tiles of
  720×540 (`tools/strip_tiles.py`). The eval skips the strips in
  `SKIP_STRIPS` (`target_0`, `target_7`), which leaves 17 strips, **102
  tiles**.
- **Board spec.** `tools/board/board_spec.json` (the built-in `default_hex` in
  v6 form), passed by default.
- **Bands.** "Top / middle / bottom" is the third of the tile height (180 px
  each) that holds the decoded marker's centre. The mean p98−p2 grey range of
  the bands is 79 / 111 / 131 grey levels: the top band is both blurred and the
  lowest in contrast; the bottom band is blurred too but has the highest
  contrast.

## Strategies

| strategy | what runs |
|---|---|
| **adaptive** (primary) | the published CLI, `ringgrid detect --target …` without `--marker-diameter`: `Detector::detect_adaptive`, default config |
| adaptive + photometric | the same with `--refine photometric` |
| A | `ringgrid-dev detect`, single pass, scale prior [20, 56] px |
| B | single pass, the default prior [14, 66] px |
| D | single pass, the best prior per strip |

Runtime is wall clock per CLI process (start-up, PNG load, detection, JSON
write), strategies run one after another on one machine (Apple M4 Pro, release
build, the `parallel` feature as the CLIs enable it). Concurrent validation
work increased contention. Use the [interleaved measurements](center-validation.md#runtime-and-real-captures) for timing comparisons.

## Results (102 tiles)

| strategy | decoded IDs | IDs / tile (mean, median) | tiles with 0 IDs | tiles < 10 IDs | top / middle / bottom | runtime / tile (median, max) | total |
|---|---|---|---|---|---|---|---|
| **adaptive** | 8238 | 80.8, 99.5 | 0 | 0 | 1526 / 4069 / 2643 | 206 ms, 731 ms | 22.4 s |
| adaptive + photometric | 8804 | 86.3, 105.5 | 0 | 0 | 1780 / 4146 / 2878 | 752 ms, 1529 ms | 81.3 s |
| A [20, 56] px | 5890 | 57.8, 85.5 | 42 | 42 | 648 / 3003 / 2239 | 79 ms, 197 ms | 7.8 s |
| B [14, 66] px | 4905 | 48.1, 71.5 | 40 | 42 | 331 / 2490 / 2084 | 73 ms, 144 ms | 7.4 s |
| D per strip | 3513 | 34.4, 0 | 58 | 60 | 309 / 1766 / 1438 | 67 ms, 137 ms | 7.0 s |

Per strip (sum over six cameras):

| strip | adaptive | adaptive + photometric | A | B | D |
|---|---:|---:|---:|---:|---:|
| target_1 | 305 | 329 | 0 | 0 | 0 |
| target_2 | 459 | 495 | 423 | 434 | 434 |
| target_3 | 600 | 648 | 568 | 558 | 558 |
| target_4 | 732 | 771 | 662 | 579 | 579 |
| target_5 | 762 | 803 | 665 | 469 | 469 |
| target_6 | 210 | 244 | 0 | 0 | 0 |
| target_8 | 229 | 247 | 0 | 0 | 0 |
| target_9 | 187 | 217 | 0 | 0 | 0 |
| target_10 | 238 | 252 | 0 | 0 | 0 |
| target_11 | 201 | 242 | 0 | 16 | 16 |
| target_12 | 220 | 238 | 0 | 0 | 0 |
| target_14 | 707 | 734 | 613 | 498 | 0 |
| target_16 | 686 | 738 | 595 | 489 | 489 |
| target_17 | 634 | 666 | 537 | 445 | 0 |
| target_18 | 739 | 774 | 653 | 498 | 498 |
| target_19 | 667 | 700 | 593 | 449 | 0 |
| target_20 | 662 | 706 | 581 | 470 | 470 |

- Adaptive finds IDs on every tile. Its weakest three tiles retain 18,
  22 and 23 IDs. The single-pass strategies have at least 40 empty tiles.
- Photometric refinement adds 704 IDs (278 top, 131 middle, 295 bottom),
  including 199 without an inner ellipse, and drops 138. See the
  [centre comparison](center-validation.md#runtime-and-real-captures)
  for the effect of added blur on the same IDs.

## Precision proxies

There is no ground truth, so these are proxies; none can rule out a wrong ID.

- **No duplicate IDs** within a tile, in any strategy.
- **No ID disagreements between strategies.** Every ring that adaptive and
  another strategy both report within 3 px carries the same ID: 8065 pairs
  (photometric), 5658 (A), 4825 (B), 3454 (D), 0 disagreements.
- **Centre consistency (LOO).** For each decoded marker a homography (board mm
  → image px) is fitted to its 8 nearest decoded neighbours (all within 30 mm),
  using centred coordinates and linear least squares. The residual is
  measured on the omitted marker. The
  display's pixel snapping floors this proxy, so only gross values count:

  | | markers | median | p95 | over 2 px |
  |---|---:|---:|---:|---:|
  | adaptive | 7813 | 0.37 px | 1.22 px | 31 |
  | adaptive + photometric | 8519 | 0.21 px | 0.73 px | 10 |

- A cubic-warp proxy over 20 neighbours, which absorbs the display's smooth
  curvature, puts the photometric centres at a median 0.047 px
  ([photometric confidence](center-precision.md#photometric-confidence)).
- The LOO proxy misses most centres a person flags as wrong in visual review
  (about a third caught); centre quality still needs the review tool or a
  better automatic reference (see backlog).

## Known failure modes

1. **Top band.** The top band holds 19 % of the adaptive IDs (1526 of 8238)
   against 32 % in the bottom band, which is defocused as well. The top band
   also has the lowest contrast (79 against 131 grey levels); contrast and blur
   together are the likely cause (not tested).
2. **Low tile contrast is not the tile-level factor.** Tile contrast (p98−p2)
   does not predict the adaptive ID count (r = −0.02); the weakest tiles sit at
   both ends of the contrast range.
3. **Rings at the image border.** On the skipped `target_0` strip most in-frame
   cells next to a detection that stay missing fail the outer estimate
   (`OuterEstimateNoPolarityCandidates`) within one ring radius (35–40 px) of
   the tile border. The completion seed is the lattice prediction, not a
   proposal, so proposal re-centring cannot help them; loosening the outer
   estimate's per-ray agreement (0.75 px) to 0.2 R recovers 7 of 37 such cells
   and creates 3 refits that fail the 3 px reprojection gate.
4. **Inner fits on defocused rings.** The inner failures left are mostly
   `ThetaInconsistent`: rays disagree on the defocused inner edge. The
   blur-aware inner-edge window
   ([ADR-026](../decisions/026-large-plain-ring-recall.md)) handles the case
   where blur pulls the inner edge past the nominal window bound.
5. **Absolute decode-contrast floor.** The decoder's `min_decode_contrast`
   (0.03 of full scale across the 16 sector means) is absolute: on a synthetic
   view at σ = 2 px blur and 22 grey levels of contrast it decodes nothing (182
   IDs with the floor at 0). It does not bind on rtv3d.

## Gate

`tools/ci/regression_baseline.json` (`rtv3d_benchmark`) gates every strategy.
The adaptive strategies are the primary target.

| strategy | min_total_decoded | other thresholds |
|---|---:|---|
| adaptive | 8118 | `max_tiles_zero_ids` 0, `max_tiles_lt10_ids` 1 |
| adaptive_photometric | 8610 | `max_tiles_zero_ids` 0, `max_tiles_lt10_ids` 1 |
| A_old_default_20_56 | 5763 | |
| B_new_default_14_66 | 4863 | |
| D_per_strip_best | 3462 | |

## Reproduce

```sh
cargo build --release              # builds target/release/ringgrid and ringgrid-dev
.venv/bin/python tools/run_rtv3d_eval.py          # ≈ 75 s; report: tools/out/rtv3d_eval/report.json
.venv/bin/python tools/run_rtv3d_eval.py --strategies adaptive adaptive_photometric
.venv/bin/python tools/run_rtv3d_eval.py --data-dir <path> --out <dir>
```

Per-tile detections land in `tools/out/rtv3d_eval/detections/`
(`<tile>_<strategy>.json`, gitignored). The precision proxies above (LOO
residuals, cross-strategy ID agreement, photometric-only IDs) are computed from
those files by short scripts that are not committed; their method is stated
inline. Visual review:

```sh
.venv/bin/python tools/review/server.py --data data/rtv3d_0 --split 6 --open --primary <run>
```

## Limits

- One target (a coded hex shown on a display), one rig, one lighting setup; no
  printed target and no plain or sparse target.
- No independent geometry: the display's pixel snapping and smooth curvature
  floor every centre proxy, so these numbers rank strategies and catch gross
  errors, not sub-0.1 px differences.
- The skipped strips (`target_0`, `target_7`) are not gated.
- Runtimes are from one machine and include process start-up.
