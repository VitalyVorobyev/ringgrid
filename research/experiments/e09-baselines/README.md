# e09: Are rays from rings better than from discs, ChArUco and PuzzleBoard?

Claim: C1, C2
Status: diagnostic
Commit: 468b08d5; arm R3 with ringgrid e57df4b8

## Question

With the same poses, camera and board area, how good are the calibrated rays from ringgrid compared with plain discs, ChArUco and PuzzleBoard? Does the
reprojection error order them correctly?

## Answer

Ray error RMS, px, medians over sequences, same region of every image:

| | mild, sharp | mild, defocus | strong, sharp | strong, defocus |
|---|---:|---:|---:|---:|
| R1 rings, joint fit with lens | 0.0014 | 0.0077 | 0.0012 | 0.0106 |
| R2 rings, photometric with lens, ringgrid 0.21.0 | 0.0102 | 0.0116 | 0.0432 | 0.0430 |
| R3 the same, repaired | **0.0007** | **0.0014** | **0.0005** | **0.0022** |
| D1 discs, centroid as centre | 0.0822 | 0.0864 | 0.0705 | 0.0672 |
| D2 discs, exact model | 0.0016 | 0.0041 | 0.0015 | 0.0023 |
| C1 ChArUco, default corners | 0.0025 | 0.0064 | 0.0032 | 0.0060 |
| P1 PuzzleBoard, default corners | 0.0025 | 0.0065 | 0.0033 | 0.0060 |
| C2 ChArUco, joint refiner | 0.0167 | 0.0102 | 0.0683 | 0.0628 |
| P2 PuzzleBoard, joint refiner | 0.0118 | 0.0049 | 0.0470 | 0.0438 |

- **Rings are not needed to avoid the hidden errors.** Disc centroids with the exact disc model cannot be told from the joint fit of both rims (R1) in sharp images and are better under defocus. The default corners
  of ChArUco and PuzzleBoard cannot be told from R1 in three cells and are 0.002 px worse in one (strong, sharp), although each corner is about four times noisier. This weakens C2 as a statement about rings.
- **Repaired photometric ring centres (R3) have the lowest median in every cell.** Against corners the interval excludes zero in all four. Against D2 it does in two; mild, sharp and strong, defocus are undecided. The differences are 0.001 to 0.005 px.
- **The hidden error is not special to rings.** The corner library's optional joint refiner lowers the reprojection error in every sequence. It worsens the rays in every sequence of three cells, about 20 times for ChArUco under the strong lens in sharp images; mild, defocus is undecided.
- **On one target the reprojection error picks the wrong estimator** whenever the one with less noise has a pull: R2 over R1 in 41 of 42 sequences, C2 over C1 in 38, P2 over P1 in 35. With the repair it picks the right ring estimator in 36 of 42.

## Method

Camera, lenses, poses, blur, noise and their seeds are those of [e06](../e06-image-calibration/README.md), and so is its renderer, which now takes the printed pattern as an argument; its images are
unchanged byte for byte. All boards cover the same 31×28 cells. e06 scales the 14 mm board by 4.8/5.376, and this is kept: pitch 12.5 mm, outer diameter 9.6 mm, 52 and 40 px on average.

- **R0** `ProjectiveCenter` without a lens model; **R1** the same with the lens of its first pass; **R2** `Photometric` with the lens of its first pass. These are the detections of e06 (arms c, d and f).
  **R3** is R2 on the same images and with the same lens, but with photometric centres that follow the bend of the lens across the marker.
- **D1, D2**: black discs with the outer diameter of the rings. An idealised detector: grey centroid after background subtraction in the circle inscribed in the cell, followed until it is stationary,
  started at the true centre plus a random offset of up to 1 px. D1 takes the centroid for the centre. D2 predicts the centroid of the projected disc by integration through the lens inside the calibration; it stands for published unbiased disc
  methods, none of which was run.
- **C1, P1**: ChArUco (`DICT_4X4_1000`, marker 0.75 of the square) and PuzzleBoard, 31×28 squares of one pitch, drawn and detected by calib-targets 0.19.1 with its recommended sweep and its default corner refiner (saddle point, radius 2).
  **C2, P2**: the same corners after its optional joint photometric refiner.
- Calibration: unweighted, started at the truth, no outlier rejection. *Trimmed* is a second calibration without residuals above 6 robust sigmas, the same rule for all arms.
- *Common region*: board cells of a view whose ring and disc all arms have measured and whose corners both corner boards have found. A corner belongs to it if two of its four cells do. Corners therefore reach up to half a pitch further out, which favours them.
- *White*: ray error of true points plus white noise of the arm's centre RMS, one draw.

**Number of sequences.** After the pilot of two sequences per cell this rule was set: look after 6, and continue to 12 only in cells with an undecided main comparison (interval includes zero, medians differ by more than 30 %), R3 against R1, D2, C1, P1,
C1 against C2, P1 against P2. Strong, defocus had none and has 6 sequences; the others have 12. Looking twice makes the intervals slightly too narrow. They are not corrected for the number of comparisons.

## Result

Common region, px. D2's centre error is measured from the exact centroid. *Radial* is the mean signed error away from the principal point.

| Lens, blur | Arm | Points | Centre RMS | Radial | Reprojection RMS | Ray error RMS | p95 | Focal error | White | Ray error minus R1, 95 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mild, sharp | R0 | 5551 | 0.0060 | +0.0001 | 0.0058 | 0.0160 | 0.0208 | −0.0496 | 0.0005 | +0.0139 [+0.0129, +0.0158] |
| mild, sharp | R1 | 5551 | 0.0059 | +0.0005 | 0.0058 | 0.0014 | 0.0021 | −0.0021 | 0.0008 |  |
| mild, sharp | R2 | 5551 | 0.0057 | −0.0036 | 0.0039 | 0.0102 | 0.0140 | +0.0315 | 0.0008 | +0.0091 [+0.0082, +0.0098] |
| mild, sharp | R3 | 5551 | 0.0039 | +0.0001 | 0.0039 | 0.0007 | 0.0012 | −0.0015 | 0.0005 | −0.0008 [−0.0012, +0.0001] |
| mild, sharp | D1 | 5551 | 0.1167 | −0.0031 | 0.0105 | 0.0822 | 0.1092 | −0.2546 | 0.0149 | +0.0809 [+0.0761, +0.0918] |
| mild, sharp | D2 | 5551 | 0.0103 | +0.0000 | 0.0102 | 0.0016 | 0.0028 | −0.0005 | 0.0018 | −0.0005 [−0.0013, +0.0023] |
| mild, sharp | C1 | 5774 | 0.0232 | +0.0000 | 0.0231 | 0.0025 | 0.0051 | −0.0002 | 0.0026 | +0.0007 [−0.0005, +0.0044] |
| mild, sharp | C2 | 5774 | 0.0094 | −0.0070 | 0.0049 | 0.0167 | 0.0233 | +0.0497 | 0.0014 | +0.0154 [+0.0140, +0.0161] |
| mild, sharp | P1 | 5774 | 0.0232 | +0.0000 | 0.0231 | 0.0025 | 0.0051 | −0.0002 | 0.0036 | +0.0007 [−0.0005, +0.0044] |
| mild, sharp | P2 | 5774 | 0.0086 | −0.0049 | 0.0066 | 0.0118 | 0.0164 | +0.0359 | 0.0011 | +0.0104 [+0.0090, +0.0113] |
| mild, defocus | R0 | 5734 | 0.0090 | +0.0003 | 0.0086 | 0.0216 | 0.0279 | −0.0670 | 0.0010 | +0.0136 [+0.0130, +0.0151] |
| mild, defocus | R1 | 5734 | 0.0089 | +0.0009 | 0.0086 | 0.0077 | 0.0105 | −0.0234 | 0.0012 |  |
| mild, defocus | R2 | 5734 | 0.0075 | −0.0035 | 0.0062 | 0.0116 | 0.0157 | +0.0352 | 0.0007 | +0.0036 [+0.0027, +0.0050] |
| mild, defocus | R3 | 5734 | 0.0062 | +0.0001 | 0.0062 | 0.0014 | 0.0019 | +0.0044 | 0.0010 | −0.0062 [−0.0079, −0.0055] |
| mild, defocus | D1 | 5734 | 0.1171 | −0.0046 | 0.0118 | 0.0864 | 0.1151 | −0.2683 | 0.0141 | +0.0781 [+0.0756, +0.0855] |
| mild, defocus | D2 | 5734 | 0.0115 | +0.0001 | 0.0114 | 0.0041 | 0.0063 | −0.0127 | 0.0007 | −0.0033 [−0.0048, −0.0012] |
| mild, defocus | C1 | 5952 | 0.0326 | +0.0003 | 0.0324 | 0.0064 | 0.0091 | −0.0192 | 0.0048 | −0.0004 [−0.0036, +0.0014] |
| mild, defocus | C2 | 5952 | 0.0103 | −0.0067 | 0.0068 | 0.0102 | 0.0140 | +0.0288 | 0.0011 | +0.0018 [−0.0001, +0.0055] |
| mild, defocus | P1 | 5952 | 0.0326 | +0.0003 | 0.0324 | 0.0065 | 0.0092 | −0.0189 | 0.0044 | −0.0006 [−0.0036, +0.0011] |
| mild, defocus | P2 | 5952 | 0.0111 | −0.0045 | 0.0097 | 0.0049 | 0.0073 | +0.0145 | 0.0018 | −0.0029 [−0.0042, −0.0000] |
| strong, sharp | R0 | 5214 | 0.0097 | −0.0050 | 0.0060 | 0.0419 | 0.0647 | −0.0861 | 0.0020 | +0.0403 [+0.0376, +0.0440] |
| strong, sharp | R1 | 5214 | 0.0060 | +0.0011 | 0.0058 | 0.0012 | 0.0022 | −0.0049 | 0.0011 |  |
| strong, sharp | R2 | 5214 | 0.0160 | −0.0134 | 0.0041 | 0.0432 | 0.0597 | +0.1296 | 0.0037 | +0.0412 [+0.0390, +0.0455] |
| strong, sharp | R3 | 5214 | 0.0039 | +0.0001 | 0.0039 | 0.0005 | 0.0008 | −0.0002 | 0.0006 | −0.0009 [−0.0019, −0.0005] |
| strong, sharp | D1 | 5214 | 0.1298 | −0.0665 | 0.0115 | 0.0705 | 0.1161 | +0.1898 | 0.0175 | +0.0691 [+0.0639, +0.0712] |
| strong, sharp | D2 | 5214 | 0.0102 | −0.0001 | 0.0102 | 0.0015 | 0.0023 | −0.0011 | 0.0018 | +0.0002 [−0.0008, +0.0009] |
| strong, sharp | C1 | 5440 | 0.0233 | −0.0006 | 0.0232 | 0.0032 | 0.0058 | −0.0031 | 0.0056 | +0.0020 [+0.0004, +0.0027] |
| strong, sharp | C2 | 5440 | 0.0296 | −0.0248 | 0.0088 | 0.0683 | 0.0951 | +0.2022 | 0.0041 | +0.0661 [+0.0627, +0.0689] |
| strong, sharp | P1 | 5440 | 0.0233 | −0.0006 | 0.0232 | 0.0033 | 0.0058 | −0.0031 | 0.0041 | +0.0020 [+0.0004, +0.0027] |
| strong, sharp | P2 | 5440 | 0.0215 | −0.0173 | 0.0083 | 0.0470 | 0.0662 | +0.1412 | 0.0038 | +0.0456 [+0.0420, +0.0494] |
| strong, defocus | R0 | 5350 | 0.0113 | −0.0050 | 0.0085 | 0.0464 | 0.0684 | −0.0997 | 0.0016 | +0.0377 [+0.0351, +0.0395] |
| strong, defocus | R1 | 5350 | 0.0088 | +0.0014 | 0.0084 | 0.0106 | 0.0145 | −0.0311 | 0.0023 |  |
| strong, defocus | R2 | 5350 | 0.0165 | −0.0133 | 0.0061 | 0.0430 | 0.0589 | +0.1300 | 0.0034 | +0.0305 [+0.0292, +0.0415] |
| strong, defocus | R3 | 5350 | 0.0060 | +0.0001 | 0.0059 | 0.0022 | 0.0037 | +0.0055 | 0.0009 | −0.0084 [−0.0120, −0.0010] |
| strong, defocus | D1 | 5350 | 0.1305 | −0.0661 | 0.0125 | 0.0672 | 0.1110 | +0.1805 | 0.0271 | +0.0582 [+0.0527, +0.0650] |
| strong, defocus | D2 | 5350 | 0.0114 | −0.0002 | 0.0113 | 0.0023 | 0.0033 | −0.0012 | 0.0029 | −0.0073 [−0.0117, −0.0016] |
| strong, defocus | C1 | 5610 | 0.0315 | −0.0005 | 0.0314 | 0.0060 | 0.0092 | −0.0130 | 0.0056 | −0.0019 [−0.0073, +0.0027] |
| strong, defocus | C2 | 5610 | 0.0299 | −0.0248 | 0.0098 | 0.0628 | 0.0879 | +0.1855 | 0.0037 | +0.0547 [+0.0486, +0.0637] |
| strong, defocus | P1 | 5610 | 0.0314 | −0.0005 | 0.0313 | 0.0060 | 0.0094 | −0.0132 | 0.0040 | −0.0021 [−0.0073, +0.0031] |
| strong, defocus | P2 | 5610 | 0.0226 | −0.0173 | 0.0108 | 0.0438 | 0.0623 | +0.1297 | 0.0040 | +0.0327 [+0.0285, +0.0421] |

All points of each arm; ray error without and with trimming:

| | mild, sharp: points | reproj. | ray | mild, defocus: points | reproj. | ray | strong, sharp: points | reproj. | ray | strong, defocus: points | reproj. | ray |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 5764 | 0.0058 | 0.0169 / 0.0163 | 5916 | 0.0086 | 0.0226 / 0.0227 | 5311 | 0.0315 | 0.0421 / 0.0453 | 5450 | 0.0086 | 0.0463 / 0.0466 |
| R1 | 6332 | 0.0059 | 0.0010 / 0.0009 | 6416 | 0.0088 | 0.0076 / 0.0077 | 6090 | 0.0059 | 0.0019 / 0.0019 | 6176 | 0.0087 | 0.0090 / 0.0090 |
| R2 | 6563 | 0.0041 | 0.0100 / 0.0098 | 6642 | 0.0064 | 0.0106 / 0.0105 | 6708 | 0.0044 | 0.0414 / 0.0415 | 6796 | 0.0066 | 0.0403 / 0.0405 |
| R3 | 6563 | 0.0040 | 0.0007 / 0.0007 | 6642 | 0.0064 | 0.0010 / 0.0007 | 6708 | 0.0041 | 0.0007 / 0.0006 | 6796 | 0.0064 | 0.0011 / 0.0011 |
| D1 | 7677 | 0.0109 | 0.0901 / 0.0890 | 7677 | 0.0127 | 0.0940 / 0.0921 | 8618 | 0.0138 | 0.0255 / 0.0255 | 8690 | 0.0157 | 0.0199 / 0.0209 |
| D2 | 7677 | 0.0104 | 0.0010 / 0.0010 | 7677 | 0.0121 | 0.0060 / 0.0055 | 8618 | 0.0104 | 0.0011 / 0.0011 | 8690 | 0.0124 | 0.0060 / 0.0049 |
| C1 | 7454 | 0.0351 | 0.0052 / 0.0021 | 7486 | 0.0751 | 0.0168 / 0.0045 | 8176 | 0.0516 | 0.0094 / 0.0022 | 8146 | 0.0813 | 0.0086 / 0.0060 |
| C2 | 7454 | 0.0062 | 0.0135 / 0.0144 | 7486 | 0.0086 | 0.0074 / 0.0086 | 8176 | 0.0104 | 0.0589 / 0.0590 | 8146 | 0.0119 | 0.0530 / 0.0534 |
| P1 | 7856 | 0.0234 | 0.0015 / 0.0015 | 7850 | 0.0345 | 0.0031 / 0.0040 | 8677 | 0.0236 | 0.0022 / 0.0021 | 8765 | 0.0354 | 0.0039 / 0.0028 |
| P2 | 7856 | 0.0075 | 0.0095 / 0.0103 | 7850 | 0.0114 | 0.0038 / 0.0043 | 8677 | 0.0094 | 0.0398 / 0.0401 | 8765 | 0.0135 | 0.0351 / 0.0349 |

- **D1** has 0.02 to 0.09 px. Under the strong lens perspective and distortion pull in opposite directions and partly cancel ([e05](../e05-hidden-bias/README.md)), so its smaller error there is luck of this camera.
- **Under defocus** R1 keeps 0.008 to 0.011 px, which e06 found before. R3 keeps 0.001 to 0.002 px.
- Rings are found in 59 to 82 % of the places inside the image, corners in 93 to 98 %. With all its points R3 is still ahead of both corner boards in every cell.

### Does the lowest reprojection error belong to the lowest ray error?

Sequences, common region:

| Choice | mild, sharp | mild, defocus | strong, sharp | strong, defocus | all |
|---|---:|---:|---:|---:|---:|
| same target: rings R0, R1, R2 | 1 of 12 | 0 of 12 | 0 of 12 | 0 of 6 | 1 of 42 |
| same target: rings with R3 | 9 of 12 | 12 of 12 | 10 of 12 | 5 of 6 | 36 of 42 |
| same target: discs D1, D2 | 12 of 12 | 12 of 12 | 12 of 12 | 6 of 6 | 42 of 42 |
| same target: ChArUco C1, C2 | 0 of 12 | 4 of 12 | 0 of 12 | 0 of 6 | 4 of 42 |
| same target: PuzzleBoard P1, P2 | 0 of 12 | 7 of 12 | 0 of 12 | 0 of 6 | 7 of 42 |
| different targets: R1, D2, C1, P1 | 5 of 12 | 1 of 12 | 6 of 12 | 1 of 6 | 13 of 42 |
| different targets: R3, D2, C1, P1 | 8 of 12 | 9 of 12 | 12 of 12 | 4 of 6 | 33 of 42 |

Of all pairs of arms on different targets, 791 of 1512 (52 %) are in the right order. Between targets the random part of the error differs, so the reprojection error there says mostly how noisy a point is. With R3 it is often right because the least noisy
arm happens to have no pull; the reprojection error itself cannot tell. `ranking.csv` has the winners and the same table for all points.

### Why the joint corner refiner pulls

Mean radial error in px by distance from the principal point, sequence 0, sharp, without the few corners off by more than 1 px:

| | 0-150 px | 150-300 | 300-450 | 450-600 | 600-850 |
|---|---:|---:|---:|---:|---:|
| C2, strong lens | −0.0061 | −0.0135 | −0.0208 | −0.0295 | −0.0392 |
| P2, strong lens | −0.0042 | −0.0091 | −0.0142 | −0.0201 | −0.0265 |
| C2, k1 = k2 = 0 | −0.0001 | −0.0002 | +0.0000 | +0.0003 | +0.0013 |
| P2, k1 = k2 = 0 | −0.0001 | −0.0001 | +0.0000 | +0.0002 | +0.0009 |
| C1, strong lens | −0.0004 | −0.0003 | −0.0014 | −0.0004 | −0.0019 |

The pull grows in proportion to the distance, the form that distortion gives to a pull (e05), and is gone without radial distortion. The cause is thus the bend of the edges in the refiner's window. The default refiner looks at 2 px around the corner and hardly sees it. It is noisier and has almost no pull.

### Wrong outputs

No wrong ID and no duplicate in any arm. Right ID but more than 1 px off:

| | R0 | R1, R2, R3, D | C1 | C2 | P1 | P2 |
|---|---:|---:|---:|---:|---:|---:|
| centres or corners | 9 | 0 | 279 of 326,463 | 3 | 8 of 340,422 | 0 |

They reach 3.1 px for R0 and 2.6 px for C1. They spoil the calibration of C1 on all its points (ray error about four times that after trimming in two cells) and hardly touch the common region.

## Fairness checks

- **Pixel centre and board origin.** One clean frontal view per board: all 810 corners have the right position, and the mean offset is below 0.0002 px. This is a test.
- **Pattern.** The ink agrees with the library's own raster drawing, and samples on edges see their mean ink. The paper goes on around the board, so the quiet zone is unlimited.
- **ChArUco corners 1 to 2.6 px off.** Three of the worst were looked at in the image: the true position is on the visible saddle point, the joint refiner agrees with it to 0.02 px, and the default position is displaced towards the marker next to it, which is only 2.4 to 4.4 px away in steep views. So
  it is the default refinement on this board, not our pattern. A smaller marker might help; not tried.
- **Refiner setting.** On six difficult views radius 1, 4 and no image refiner are worse than the default radius 2, radius 3 is about equal or slightly better. All have the gross errors.
- **Discs.** The model agrees with brute force through the lens to 0.001 px, the detector with the model to 0.005 px in a clean image, and it does not depend on the start. Exact centroids give back the true camera.
- **R3.** The first pass is bit-identical in both bindings; this is asserted on one view of every sequence.

## Limits

- Synthetic images, one camera, one board size, and the calibration uses the true lens model. The ray errors of the good arms, 0.0005 to 0.01 px, are below what a real camera will show.
- D1 and D2 cannot fail to find or to identify a disc. A real disc board needs a detector and a start model.
- C1 and P1 are one library, whose author is also the author of ringgrid. In the common region they agree because the default refiner sees only the 5×5 px at the corner, which both boards print alike. OpenCV was not run.
- At this pitch a defocused disc reaches the edge of its window in steep views, which may explain part of D2's error under defocus.
- R3 was compared only with the lens of a first pass, and was added after the design was fixed.

## Reproduce

About five hours with two workers and 80 MB in `tools/out/e09`. Needs the detections of e06 in `tools/out/e06` (its steps `render` and `detect`), an environment for the corner boards, and one with the binding of ringgrid e57df4b8 in
`tools/out/venv-fixed` for R3. Every step skips what exists and takes `--reps first:end`, `--lens` and `--cond`; strong, defocus was run with `--reps 0:6`.

```sh
uv venv --python .venv/bin/python tools/out/venv-e09
uv pip install --python tools/out/venv-e09/bin/python calib-targets==0.19.1 numpy==2.4.2 pillow==13.0.0
run=research/experiments/e09-baselines/baselines.py
.venv/bin/python $run detect
tools/out/venv-fixed/bin/python $run repaired
.venv/bin/python $run evaluate
.venv/bin/python $run report    # sequences, differences, comparisons, ranking, wrong
.venv/bin/python $run pull      # corner_pull.csv
.venv/bin/python -m pytest -q research/experiments/e09-baselines
```
