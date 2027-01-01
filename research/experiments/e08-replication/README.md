# e08: Does the result of e06 survive a second implementation?

Claim: C1, C2
Status: settled
Commit: 408f6677

## Question

[e06](../e06-image-calibration/README.md) says that the reprojection error prefers ringgrid's photometric centres although they give much worse rays. Is that a
property of the estimators, or of the code of e06?

## Method

Written by a reviewer who did not write e06 and was asked to refute it. Nothing is shared except ringgrid and the code table: own renderer (the printed ink is integrated forward through the exact lens, blurred
and averaged over pixels), own poses, own ray metric, and the published solver `vision-calibration` 1.10.0, which gets no start values. Centroids in the
renderer agree with the closed form to 3e-8 px and with brute force through the lens to 8e-4 px; on exact points the solver returns the true camera.

16 views per sequence. Base case: the strong lens of e06, sharp, 5 sequences. Four variations with 2 sequences each.

## Result

Medians in px, markers common to all estimators. Both estimators detect with the lens calibrated from their own first pass.

| Case | Reprojection: joint fit | photometric | Ray error: joint fit | photometric | noise of the size of the joint fit |
|---|---:|---:|---:|---:|---:|
| base | 0.0059 | **0.0041** | **0.0014** | 0.0478 | 0.0018 |
| f = 1600 px, 1920×1200 | 0.0058 | **0.0040** | **0.0008** | 0.0346 | 0.0019 |
| rings half as large | 0.0085 | **0.0068** | **0.0030** | 0.0129 | 0.0017 |
| k1 = +0.25 | 0.0059 | **0.0040** | **0.0007** | 0.0223 | 0.0008 |
| no noise | 0.0028 | **0.0018** | **0.0014** | 0.0449 | 0.0012 |

- **In all 13 sequences the photometric centres have the lower reprojection error and the larger ray error.** The ratio of the ray errors is 4 for half-size rings and 30 to 40 otherwise.
- Without a lens model the base case has 0.048 px (joint fit) and 0.119 px (photometric) of ray error; e06 has 0.041 and 0.108.
- It does not come from the free rotation of the ray metric or from extrapolating to the image corners: without the rotation the base case has 0.049 against 0.005 px, and where markers were seen 0.040 against 0.001 px.
- Four of 68,093 centres of the joint fit without a lens model are 2.8 to 3.1 px off, one of them in a noise-free image. None with a lens model.

### After the repair of the photometric centres

ringgrid `e57df4b8` models the bend of the lens across a marker. The whole experiment again, same images, medians in px (`results-repaired.csv`):

| Case | Reprojection: photometric before | after | Ray error: before | after | joint fit |
|---|---:|---:|---:|---:|---:|
| base | 0.0041 | 0.0038 | 0.0478 | **0.0009** | 0.0014 |
| f = 1600 px, 1920×1200 | 0.0040 | 0.0038 | 0.0346 | **0.0006** | 0.0008 |
| rings half as large | 0.0068 | 0.0068 | 0.0129 | **0.0015** | 0.0030 |
| k1 = +0.25 | 0.0040 | 0.0039 | 0.0223 | **0.0007** | **0.0007** |
| no noise | 0.0018 | 0.0008 | 0.0449 | **0.0005** | 0.0014 |

- **Better rays in 13 of 13 sequences, by a factor of 8 to 112, while the reprojection error of the noisy sequences falls by 0 to 7 %.** In 11 of 13 the rays are also better than those of the joint fit.
- Controls: the detections without a lens model and those of the joint fit are bit-identical in both versions, and the same 86,602 markers are found. No centre is more than 1 px off.

## Limits

- The mild lens, defocus and the ellipse estimators of e06 were not repeated.
- The calibration model is the true lens model here as well.

## Reproduce

Needs an environment with `vision-calibration` and `scipy` (`$vc`) next to the one with ringgrid. About 15 minutes with three workers and 0.5 GB in `tools/out/e08`.

```sh
cd research/experiments/e08-replication
jobs="base:0 base:1 base:2 base:3 base:4 f1600:0 f1600:1 half:0 half:1 posk1:0 posk1:1 clean:0 clean:1"
../../../.venv/bin/python detect.py 1 $jobs    # render, detect without a lens model
$vc calib.py $jobs
../../../.venv/bin/python detect.py 2 $jobs    # detect with the lens of the first pass
$vc evaluate.py $jobs && $vc evaluate.py
```
