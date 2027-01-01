# E01 in detail: window shape and choice of words, a paired 2 x 2 trial

[Summary](README.md) · [Aggregated results](results/factor_summary.csv) · [Paired differences](results/factor_contrasts.csv)

**The choice depends on the field of view.** If the main loss is failure on a partial board, round windows with words
selected for optical contrast look best. If changing the drawing is expensive, new IDs on the shipped arcs give a large
part of the gain. On the full board, selection by contrast alone made the centres worse. These results do not justify a new
target format.

## Main comparison

Number of frames with a correct absolute placement. Each combination of arm and size has 256 trials: eight conditions with
32 repetitions, all with equal weight. This is an experimental mix of conditions, not their frequency in use.

| Side of the frame | Arcs, original IDs | Arcs, selected | Windows, original IDs | Windows, selected | Gain of both changes, pp, 95 % interval |
|---|---:|---:|---:|---:|---:|
| 3.8 D | 15 | 26 | 33 | 45 | +11.7 [6.3, 17.6] |
| 4.3 D | 42 | 97 | 97 | 122 | +31.3 [24.2, 38.3] |
| 5.2 D | 135 | 201 | 186 | 225 | +35.2 [29.3, 41.4] |
| 6.1 D | 191 | 241 | 232 | 249 | +22.7 [19.1, 26.2] |
| Full board | 249 | 256 | 256 | 256 | +2.7 [0.8, 5.1] |

**Interaction.** At 5.2 D, windows instead of arcs with the original IDs give +19.9 pp, selected words on arcs +25.8 pp. The
joint gain is 10.5 pp below the sum; the interval for the difference of differences is −17.2 to −3.9 pp. The effects partly
overlap on the scale of success probability. This experiment does not separate the ceiling at 100 % from shared causes of
failure. Going from selected arcs to selected windows still gives +9.4 pp [5.9, 13.3].

**Dependence on the scene.** At 5.2 D every arm has 32 of 32 on the sharp display. On the defocused display both selected
arms have 29 of 32, against 6 and 11 with the original IDs. At 35° and D = 20 the counts are 1, 6, 4 and 17 of 32. At 4.3 D
on the plain gray display, on the contrary, windows with the original IDs beat windows with selected words, 21 to 19. The
smallest crops are unreliable even for the best combination. On the sharp image at 3.8 D all four arms reach only 12 of 32,
so the minimum number of points needed to recover the lattice deserves its own study.

## Accuracy and risk

The five series together make 9200 detector calls, with no wrong final ID and no extra result under the chosen geometric
tolerance. The calls reuse scenes and nested crops many times, so the probability of a rare error must not be estimated as
if they were 9200 independent trials.

| Rectangular board | Arcs | Arcs, selected | Windows | Windows, selected |
|---|---:|---:|---:|---:|
| Correct points at 5.2 D, of 2643 | 1102 | 1575 | 1550 | 1801 |
| Wrong local readings at 5.2 D | 7 | 36 | 4 | 16 |
| Correct local readings at 5.2 D | 927 | 1357 | 1363 | 1561 |
| RMS at 5.2 D on 794 common observations, px | 0.02151 | 0.02189 | 0.02171 | 0.02233 |
| Correct points on the full board, of 10 752 | 9577 | 9560 | 9798 | 9558 |
| RMS on the full board on 7853 common observations, px | 0.02430 | 0.02673 | 0.02450 | 0.02762 |

Wrong local readings are visible in the diagnostics of the returned markers and do not necessarily become reported IDs. As
the selected words became easier to read, these errors also became more frequent, so the rejections and the final geometric
agreement have to stay.

On the full board the pooled RMS of the joint arm is about 14 % above the original, 0.0033 px in absolute terms. The pooled
number misleads: the increase is +31 to +35 % at 35° and under defocus, and between −2 and +15 % in the other five
conditions ([table](README.md)). The RGB and binary rows carry a large error that all arms share (for RGB mostly a
translation of the whole frame, caused by the position of the colour stripes), so their small percentages are not evidence
of a small added error. Word selection alone accounts for +10.0 %, windows alone for +0.8 %. The influence on a calibration
has not been measured.

At a small field of view the intersection of detections selects easy cases: at 4.3 D, 163 of the 199 common observations come
from the sharp display, and at 5.2 D there is no common observation at 35° and D = 20.

## Transfer checks

- The [random control](results/factor_random.csv) replaces the first 42 words by 42 random ones of the 893 for every board.
  At 5.2 D it gives 10, 32, 19, 37 successful frames of 48, in the column order of the main table.
- The [fixed order](results/factor_fixed.csv) leaves IDs 0 to 41 in their standard places and places the selected words by
  descending score: 10, 24, 20, 30 of 48. Both controls use new blocks and only three difficult conditions (gray and
  defocused display, 35° at D = 20), so their rates cannot be compared with the main mix.
- The [hexagonal board](results/factor_hex.csv) has 203 markers. The ranking rule is kept and the best 203 of 893 words are
  taken; identifiers are permuted in pairs. There are 12 repetitions per condition, for a continuous drawing with D = 20 and
  f = 650 px: 0° with σ = 1.6 or 2.0, and 35° with σ = 1.6. This series was added after the main result had been seen.

| Hexagonal, side | Arcs | Arcs, selected | Windows | Windows, selected |
|---|---:|---:|---:|---:|
| 4.3 D | 13/36 | 22/36 | 17/36 | 27/36 |
| 5.2 D | 17/36 | 25/36 | 22/36 | 29/36 |
| 6.1 D | 21/36 | 30/36 | 25/36 | 34/36 |
| 8.3 D | 28/36 | 33/36 | 33/36 | 35/36 |
| Full | 36/36 | 36/36 | 36/36 | 36/36 |

On 5196 common points of the full hexagonal board the RMS is 0.02332, 0.02473, 0.02442 and 0.02572 px. Again the gain on
crops comes with a loss of accuracy on the full board.

## How the words were selected

[factorial.py](factorial.py) fixes two shapes from an earlier stage. Each light bit is drawn either as an arc 0.448 mm wide
at a mean radius of 4 mm, or as a disc of radius √0.224 mm centred on the same circle; the area is 0.224π mm² in both cases.
No new code words are made. The first group uses the first 42 IDs of the base profile, the second selects 42 of the same 893.
This is a discrete choice of shape and of one common subset, without optimization of radii or placement.

For each shape and word the margin is m = min over light bits of sᵢ − max over dark bits of sᵢ, with sᵢ the value at the
centre of sector i and the phase known. It is computed on isolated images for three pairs (D, σ), (24, 1.8), (24, 2.2) and
(28, 2.5), and four combinations of roll and offset ([optics.py](../common/optics.py)). Within each condition the margin
becomes a rank from 0 to 1 among all words. For each shape the 10th percentile over the 12 conditions is taken, and the
score is the smaller of the two percentiles. Ties go to the smaller first harmonic, then the smaller ID. One common subset
for both shapes is needed to measure the effect of the shape alone. The score was not trained on full-detector scenes.

The [42 selected words](results/subset.csv) have on average 4.48 transitions between bits instead of 7.90, and a mean first
harmonic of 0.1294 instead of 0.1123. Only two of them are among the original 42. The
[list for 203 cells](results/subset203.csv) continues the same ranking. These files list IDs; they are not a new target
format. Only the research renderer can draw round windows.

## A later attempt to reduce the centre error

After the main experiment [two constraints were added](guarded.py): a first harmonic of at most 0.12, and a Hamming distance
of at least three between different selected words under any cyclic shift. Words are added greedily in the order of the
previous ranking. The mean first harmonic of [this set](results/guarded_ids.csv) is 0.0744. On
[24 new blocks](results/factor_guard.csv) with three difficult conditions each, plain selection is compared with constrained
selection. The numbers are comparable within this series only.

| At 5.2 D | Correct frames of 72 | Wrong local readings | RMS on 138 common points, px |
|---|---:|---:|---:|
| Arcs, selected | 47 | 13 | 0.02762 |
| Arcs, constrained | 28 | 8 | 0.01723 |
| Windows, selected | 60 | 7 | 0.03070 |
| Windows, constrained | 42 | 11 | 0.01708 |

On the full board both window sets reach 72 of 72, and on 2092 common observations the RMS falls from 0.02736 to 0.01753 px;
the constrained arcs reach 70 of 72. Both constraints changed together, so their separate contributions are unknown. A larger
distance between words did not guarantee fewer wrong readings. The next candidate is a small set of easily read anchor IDs
spread over the visible crops, with a small first harmonic for the other markers. A simple random mix did not give such
coverage in an earlier trial.

## Protocol

- A block is one permutation of the 42 cells and one crop offset of up to 32 px per axis at D = 20. Phases, noise and
  position are shared by the four arms. The crops are nested; their nominal width is 76, 86, 104 and 122 px at D = 20, scaled
  and rounded for D = 32. `size` 0 in the tables is the full frame. The board has 6 x 7 cells with a pitch of 14 mm.
- The first five rows of the figure use a display seen from the front with 30 panel pixels per marker diameter and D = 20
  ([display.py](display.py)): σ = 0.8 for the sharp, 1.6 for the gray, RGB and binary, 1.9 for the defocused display. Linear
  coverage in 16 levels with 8 x 8 samples, except for binary. The panel model has no colour filter array, demosaicing,
  aberrations, temporal effects, camera nonlinearity or panel tilt, and its RGB parameters are illustrative. The other three
  rows are a continuous drawing without a display, 7 x 7 samples, f = 600 px: D = 20 at 0° and 35° with σ = 1.6, and D = 32 at
  35° with σ = 2.4. The noise is additive with σ = 1.5 levels. There is no distortion.
- The detector runs with `projective_center` and a diameter range of 0.65 D to 1.25 D, without the photometric template,
  which assumes arcs. Inner points are at least 0.55 D from the border. A point matches the nearest true centre within D/4.
  Wrong IDs, duplicates and extra points are checked over the whole image. A success needs `origin_resolved`, at least one
  correct inner point and none of these errors. The common RMS uses the cells placed correctly by all four arms; an empty
  value means that there are none.
- The intervals are percentiles of 10 000 paired bootstrap samples of whole blocks, each with all its conditions and shapes.
  They are conditional on the selected word lists and the set of scenes, without correction for multiple comparisons, and say
  nothing about other cameras. The protocol was not registered in advance, and the shapes and the selection rule came from
  earlier trials under similar conditions.

**Scope.** Before a physical prototype both selection profiles are worth keeping. Their practical value has to be judged by
the rate of false placements on foreign boards and by the accuracy of an independent calibration at equal poses, area and
coverage. The library was not changed.
