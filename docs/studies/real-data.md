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
build, the `parallel` feature as the CLIs enable it).

## Results (102 tiles)

| strategy | decoded IDs | IDs / tile (mean, median) | tiles with 0 IDs | tiles < 10 IDs | top / middle / bottom | runtime / tile (median, max) | total |
|---|---|---|---|---|---|---|---|
| **adaptive** | **8299** | 81.4, 97.5 | 0 | 0 | 1568 / 4056 / 2675 | 125 ms, 318 ms | 13.4 s |
| adaptive + photometric | **8777** | 86.0, 105 | 0 | 0 | 1765 / 4139 / 2873 | 446 ms, 750 ms | 46.1 s |
| A [20, 56] px | 5890 | 57.8, 86 | 42 | 42 | 642 / 3016 / 2232 | 53 ms, 242 ms | 5.4 s |
| B [14, 66] px | 4945 | 48.5, 71.5 | 40 | 42 | 346 / 2487 / 2112 | 50 ms, 82 ms | 4.9 s |
| D per strip | 3520 | 34.5, 0 | 58 | 60 | 323 / 1747 / 1450 | 45 ms, 85 ms | 4.7 s |

Per strip (sum over six cameras):

| strip | adaptive | adaptive + photometric | A | B | D |
|---|---:|---:|---:|---:|---:|
| target_1 | 310 | 338 | 0 | 0 | 0 |
| target_2 | 467 | 489 | 416 | 441 | 441 |
| target_3 | 606 | 646 | 563 | 562 | 562 |
| target_4 | 725 | 768 | 651 | 588 | 588 |
| target_5 | 760 | 795 | 648 | 468 | 468 |
| target_6 | 217 | 237 | 0 | 0 | 0 |
| target_8 | 226 | 253 | 0 | 0 | 0 |
| target_9 | 184 | 225 | 0 | 0 | 0 |
| target_10 | 242 | 267 | 0 | 0 | 0 |
| target_11 | 216 | 241 | 0 | 15 | 15 |
| target_12 | 219 | 241 | 0 | 0 | 0 |
| target_14 | 697 | 727 | 613 | 510 | 0 |
| target_16 | 705 | 728 | 611 | 479 | 479 |
| target_17 | 640 | 651 | 545 | 450 | 0 |
| target_18 | 742 | 778 | 649 | 494 | 494 |
| target_19 | 676 | 689 | 593 | 465 | 0 |
| target_20 | 667 | 704 | 601 | 473 | 473 |

- **Single-pass strategies lose seven whole strips** (1, 6, 8, 9, 10, 11, 12):
  the marker size there is outside their scale prior. Adaptive finds IDs on
  every tile; its weakest tiles are `target_9_02` (17), `target_9_01` (20) and
  `target_12_04` (26).
- **Photometric refinement** reports 643 IDs the projective adaptive run does
  not (227 top, 147 middle, 269 bottom; 154 of them without an inner ellipse,
  which only a photometric centre can report) and drops 165 it reports. It
  costs 3.6× the runtime: acceptable for offline calibration, not for
  interactive use.

## Precision proxies

There is no ground truth, so these are proxies; none can rule out a wrong ID.

- **No duplicate IDs** within a tile, in any strategy.
- **No ID disagreements between strategies.** Every ring that adaptive and
  another strategy both report within 3 px carries the same ID: 8092 pairs
  (photometric), 5695 (A), 4876 (B), 3471 (D), 0 disagreements.
- **Centre consistency (LOO).** For each decoded marker a homography (board mm
  → image px) is fitted to its 8 nearest decoded neighbours (all within 30 mm),
  leaving the marker out, and the residual of its centre is measured. The
  display's pixel snapping floors this proxy, so only gross values count:

  | | markers | median | p95 | over 2 px |
  |---|---:|---:|---:|---:|
  | adaptive | 7911 | 0.38 px | 1.24 px | 59 |
  | adaptive + photometric | 8503 | 0.22 px | 0.78 px | 19 |

- A cubic-warp proxy over 20 neighbours, which absorbs the display's smooth
  curvature, puts the photometric centres at a median 0.047 px
  ([photometric confidence](center-precision.md#photometric-confidence)).
- The LOO proxy misses most centres a person flags as wrong in visual review
  (about a third caught); centre quality still needs the review tool or a
  better automatic reference (see backlog).

## Known failure modes

1. **Top band.** The top band holds 19 % of the adaptive IDs (1568 of 8299)
   against 32 % in the bottom band, which is defocused as well. The top band
   also has the lowest contrast (79 against 131 grey levels); contrast and blur
   together are the likely cause (not tested).
2. **Low tile contrast is not the tile-level factor.** Tile contrast (p98−p2)
   does not predict the adaptive ID count (r = 0.01); the weakest tiles sit at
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
