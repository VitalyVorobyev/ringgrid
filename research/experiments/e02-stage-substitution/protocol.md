# E02 protocol: the stage-substitution bench

[Summary](README.md) · [Instrumentation](build.py) · [Geometry in Rust](oracle.rs) · [Generator and runs](run.py) ·
[Aggregation](report.py)

## Build

[build.py](build.py) exports the sources of ringgrid 732a2fe8 and radsym 9d42db8 into
`tools/out/e02-stage-substitution/`, checks that every replacement matches exactly once, and builds three release CLIs.
`stock` and `locked` use the lock file and the published radsym 0.9.0. In `local` the dependency is replaced by the exported
radsym, which is the same version with support for a known tilt. All insertions exist only in the copy. The bench changes
neither the configuration schema nor the library.

Each detector process uses two Rayon threads, with up to four processes at a time. Time was not measured in this setup.

## Truth and units

The [renderer](../common/boards.py) draws the shipped arcs on a 6 x 7 board with a pitch of 14 mm and an outer radius of
5.376 mm. IDs 0 to 41 are permuted in the same way for paired runs. The camera is a pinhole with f = 600 px, integer pixel
centres, +x right and +y down. The focal length and the pose are known to the synthesis only; the detector receives the
board configuration and a fixed diameter range of 0.65 D to 1.25 D. D is the frontal diameter at the centre, σ the standard
deviation of the Gaussian optical blur in pixels before integration over the sensor pixel. Levels are 80 and 180, noise
σ = 1.5, 8 bits.

| Scene | D | Tilt | σ |
|---|---:|---:|---:|
| clean | 32 | 0° | 0.8 |
| small | 20 | 0° | 1.6 |
| oblique | 20 | 35° | 1.6 |
| tilted | 32 | 55° | 1.0 |
| steep | 32 | 65° | 1.0 |
| blur | 20 | 0° | 2.1 |

Six repetitions combine rolls of 0, 7, −12, 16, 3 and −6°, noise, sub-pixel offset, permutation and crop position. The same
six draws serve all six scenes. The full frame of 14 D and the crop of 5.2 D come from the same pixels. The 7 x 7
integration and the 11 x 11 control repeat the same scenes and add no independent poses. Every image goes through `stock`
and the 28 experimental arms. The parsed JSON of `stock` and `base` must be equal.

The known homography is reconstructed from the generator parameters and the translation given by the true centres. For a
cell with local map M, the conic is $M^{-T}\mathrm{diag}(1,1,-R^2)M^{-1}$. The tests project points of the circle directly
and check the equation of the ellipse. The projection of the centre of the circle and the centre of the resulting ellipse
differ.

## What each arm replaces

| Arm | Replacement |
|---|---|
| base / local | Normal processing with the locked or the exported version of the dependency |
| add | After the limit on the number of candidates, add the exact centres of the missing inner cells. Extra peaks and the error of the existing ones remain |
| snap | Move nearby starting points to the true centres. The set of candidates stays |
| scale | Give the first search for the outer contour the exact semi-major axis. The other configuration values stay. This tests one particular convention of scale |
| tilt | In the exported radsym, vote with the known global axis ratio (cosine of the tilt) and direction of the major axis. Radii and smoothing of the accumulator stay standard. Under perspective the local shape differs |
| bank | No knowledge of the tilt. Maximum response over the circle and six directions with axis ratio 0.5; seven votings |
| loose | Halve `min_distance` when extracting peaks. This changes both the non-maximum suppression window and the suppression by distance |
| ray | For a start near a cell and inside the semi-minor axis, replace the choice of the initial radial hypothesis by the exact distance to the outer ellipse along each ray. Others are processed normally. The narrow gradient search and the fit to the image still run |
| affine | The same bypass of the hypothesis choice, but every candidate gets one ellipse centred on its own starting point, a = D/2, b = a cos(tilt). Both replacements of the contour search fix the known polarity and also act in the repeated search that completes the lattice |
| ellipse | The exact outer conic in the code reading only. The orientation is converted to the parametrization of the original ellipse |
| phase | The constant shift closest to the truth on the standard phase grid. The 16 true borders are projected at a radius of 4 mm and the circular difference of the parametric angles is averaged. Under perspective no exact constant shift may exist |
| map | All samples of the band through the true local M, keeping the detector's radial scheme. The zero direction is aligned with the start of sector 0; the phase search stays. map+phase also fixes the phase. These arms are not orthogonal |
| id | After the choice of the outer hypothesis and before the marker record is built, give the correct word, ID and rotation. Derived confidence values change. This is an idealized reading in the first pass, not a pure replacement of an integer |
| center | Replace the `center` field of the first record before duplicates are removed. The original contours stay, and later stages may compute the centre again |
| origin | If a relative lattice exists, find its symmetry and shift that agree with all matched inner cells (at least four). The homography estimate is the standard one. If this is impossible, the normal placement runs. It creates no missing relative labels |
| view | Use the true homography for the final profiles only, where the detector has its own. The estimate of local curvature stays standard |
| seed | Switch off the final joint fit and keep everything before it |
| photo | The standard `--refine photometric`. It also changes the set of accepted observations |

A plus sign combines interventions. Matching uses the nearest true centre within D/4. Replacements per cell are limited to
inner centres, at least 0.55 D from the border. At strong tilt this visibility criterion is conservative and the matching
areas may overlap. Duplicate starts stay; each cell counts once for coverage.

## Reading the files

`run.py` writes one row per view and arm to `tools/out/e02-stage-substitution/frames7.csv` and `frames11.csv` (1.8 MB each,
not tracked). [summary7.csv](summary7.csv) and [summary11.csv](summary11.csv) are their sums per scene, with `all` for the
36 views.

- `peak` is counted after the non-maximum suppression of radsym and before the further suppression of ringgrid, `prop` after
  that and the limit on their number, `input` is what the first fit really received. A missing `peak` does not separate no
  response, a weak response and suppression inside radsym.
- `fit` and `keep` are cells with a first record before and after the two kinds of deduplication. `read` is a correct ID
  after deduplication, `bad` the number of wrong local readings among these records, `off` starting points far from every
  cell. `rejects` (frames only) lists reasons for attempts near inner centres, with possible duplicates. `stages` (frames
  only) holds indices of cells, not of words.
- `resolved` counts how often the `origin` intervention acted. `anchor` is an absolute frame of coordinates. `wrong` is a
  wrong reported ID, `extra` a duplicate or a result outside the tolerance anywhere in the frame, unplaced results included.
  `success` needs `anchor`, no `wrong`, no `extra` and at least one correct inner point. This does not guarantee that the
  frame is good enough for a pose.
- `points` are correct inner observations with an absolute placement. `errors` (frames only) holds squared errors in px² by
  cell. `rms` weights each observation equally. `paired`, `base_rms` and `arm_rms` use the correct observations that the arm
  and the baseline share in each frame; this is a separate intersection for every row. An empty value means no data.
- Filters and the completion of the lattice can add points after the first fit. Changes of the counts along the columns are
  not a decomposition into independent failure probabilities. Stages are compared one at a time and in combinations. Gains
  must not be added.
