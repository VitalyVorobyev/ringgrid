# e10: Can a calibration find the bias of its own detector, without the truth?

Claim: C1, C2
Status: diagnostic
Commit: 8ad1d8dd; ringgrid 0.21.0, arm R3 with ringgrid e57df4b8

## Question

The reprojection error can prefer the worse detector ([e09](../e09-baselines/README.md)). Does this check do better, and can it also correct the points?

1. Calibrate as usual. 2. Render the target with the estimated camera and poses. 3. Run the same detector on the renderings. 4. Compare with the projected points, which are known exactly here.

The differences are the detector's own error at the poses that matter. A calibration from the detections of step 3 gives the **self error**: how far the detector moves a camera that is known. Subtracting the differences from the real detections is the **repair**.

## Answer

**It finds the better detector, in sharp images always. It does not replace a correct model of lens, print and blur.**

| Right choices of the better detector | self error | reprojection error | smooth part of the residuals | held-out, ring points | held-out, corners |
|---|---:|---:|---:|---:|---:|
| sharp | **60 of 60** | 24 | 25 | 57 | 51 |
| defocus | **53 of 58** | 25 | 24 | 56 | 54 |
| rendered with 20 % too little blur | **20 of 20** | 8 | 8 | 19 | 17 |
| rendered with 20 % too much blur | **20 of 20** | 8 | 8 | 19 | 17 |
| light falls off across the image | **20 of 20** | 8 | 6 | 19 | 16 |
| printed ink 1 % of a pitch too wide on each side | 14 of 20 | 14 | 7 | 18 | 16 |
| calibration without k2 | 3 of 20 | 11 | 4 | 15 | 10 |

- **Rank** passes its limit of 90 % for sharp images, defocus, blur and light. It fails for ink spread and for the wrong lens model.
- **Repair** passes for sharp images only: it removes 94 to 99 % of the ray error of R2, C2 and P2. It fails for defocus under the mild lens.
- In sharp images the self error is also right in size: within 10 % of the true ray error for every arm with a pull (R0, R2, C2, P2, D1).
- **Points of another sequence, held out, rank nearly as well**, so the check is not the only way. Their differences are about 0.0002 px on a residual of 0.006 to 0.03 px, they need a second sequence, and here they came from detectors with little pull (R1, C1).
  Whether a detector's own held-out points would do was not tested.

## Acceptance, fixed before the first run over more than the pilot

Ray errors are those of [e09](../e09-baselines/README.md), on the points of its common region (here without the discs, whose start positions came from the truth).

- **Rank** works if, in the pairs R1/R2, C1/C2, P1/P2, R0/R1, R3/R2, the self error picks the better detector in at least 90 % of the sequences whose true ray errors differ by more than 0.002 px.
  The same is counted for the reprojection error, for the smooth part of the residuals in px (a), and for the held-out points (b).
- **Repair** works if it removes at least 80 % of the median ray error of R2, C2 and P2, and no arm becomes worse by more than 0.001 px in the median.
- Each holds or fails separately for sharp images, for defocus and for each mismatch; the repair has to hold under both lenses.
- First 2 sequences per lens (pilot), then 6 per cell; 12 only if the counts are undecided.

## Method

Images, detections and arms are those of e09. Sharp and defocus have 6 sequences per lens, each mismatch 2 per lens, sharp. The calibration starts from homographies, not from the truth. Blur and the grey levels of paper and ink are fitted to the image centre of the first four views, one
value each per sequence. The truth is used to make the images and to score, nowhere else.

Rings are rendered by the independent renderer of [e08](../e08-replication/README.md). The other targets use the renderer that made the images, with fewer samples.

## Result

Medians over 6 sequences, px. `repair.csv` has the other columns; `floor` there is the ray error of true points with noise of the size of the repaired reprojection error, one draw.

| | mild, sharp: ray | self | repaired | strong, sharp: ray | self | repaired | mild, defocus: ray | self | repaired | strong, defocus: ray | self | repaired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | 0.0160 | 0.0149 | 0.0008 | 0.0401 | 0.0439 | 0.0036 | 0.0207 | 0.0144 | 0.0070 | 0.0464 | 0.0441 | 0.0037 |
| R1 | 0.0014 | 0.0007 | 0.0008 | 0.0011 | 0.0011 | 0.0015 | 0.0077 | 0.0010 | 0.0073 | 0.0106 | 0.0016 | 0.0085 |
| R2 | 0.0102 | 0.0100 | 0.0003 | 0.0427 | 0.0413 | 0.0008 | 0.0117 | 0.0094 | 0.0026 | 0.0430 | 0.0396 | 0.0032 |
| R3 | 0.0005 | 0.0002 | 0.0004 | 0.0006 | 0.0002 | 0.0007 | 0.0017 | 0.0006 | 0.0022 | 0.0022 | 0.0002 | 0.0021 |
| D1 | 0.0822 | 0.0804 | 0.0018 | 0.0711 | 0.0727 | 0.0017 | 0.0839 | 0.0804 | 0.0050 | 0.0672 | 0.0669 | 0.0024 |
| C1 | 0.0025 | 0.0017 | 0.0033 | 0.0031 | 0.0026 | 0.0029 | 0.0057 | 0.0016 | 0.0065 | 0.0060 | 0.0017 | 0.0049 |
| C2 | 0.0168 | 0.0170 | 0.0003 | 0.0682 | 0.0679 | 0.0006 | 0.0102 | 0.0167 | 0.0063 | 0.0628 | 0.0684 | 0.0043 |
| P1 | 0.0025 | 0.0017 | 0.0035 | 0.0031 | 0.0024 | 0.0027 | 0.0058 | 0.0018 | 0.0055 | 0.0060 | 0.0019 | 0.0047 |
| P2 | 0.0120 | 0.0122 | 0.0007 | 0.0476 | 0.0484 | 0.0011 | 0.0049 | 0.0119 | 0.0070 | 0.0438 | 0.0490 | 0.0061 |

Share of the median ray error that the repair removes, and the largest median harm to any arm:

| | R2, mild / strong | C2 | P2 | Largest harm, px | Verdict |
|---|---:|---:|---:|---:|---|
| sharp | 97 % / 98 % | 98 % / 99 % | 94 % / 98 % | +0.0006 (C1, mild) | passes |
| defocus | 78 % / 93 % | 38 % / 93 % | -43 % / 86 % | +0.0024 (P2, mild) | fails |
| 20 % too little blur | 96 % / 96 % | 98 % / 98 % | 95 % / 94 % | +0.0004 (P1, mild) | passes |
| 20 % too much blur | 97 % / 95 % | 97 % / 99 % | 92 % / 95 % | +0.0020 (R1, strong) | fails, harm only |
| light falls off | 96 % / 96 % | 95 % / 99 % | 93 % / 95 % | +0.0012 (R1, strong) | fails, harm only |
| ink spread | 96 % / 95 % | 58 % / 82 % | 91 % / 96 % | +0.0006 (R1, strong) | fails |
| calibration without k2 | -2 % / 0 % | -4 % / 0 % | -3 % / 0 % | +0.2638 (R0, strong) | fails |

- **Defocus.** The rendering has one blur for the whole sequence, while the real blur changes across a tilted board. The check therefore misses the pull that comes from this change: R1 has 0.0077 px under the mild lens and a self error of 0.0010 px. All five wrong choices are
  C1/C2 and P1/P2 under the mild lens, where the default corners have a larger true error than the joint refiner. Probably that is their own defocus pull, which the check does not render; not traced. Rendering with the blur of each depth is the obvious next step; not done.
- **Ink spread.** The six wrong choices are all between corner estimators; rings are right in 12 of 12. With wider ink the default corners scatter: in one sequence 73 of 5778 ChArUco corners are more than 1 px off, and none in the ideal print. The check renders the ideal print and sees none of this.
- **Wrong lens model.** Without k2 the rays are off by 0.15 px (mild) and 3.3 px (strong) for every arm. The check asks only what the detector adds to the estimated camera, so it cannot see an error of the camera model. The pairs then differ by little compared with the common error.
- **Repair of a good detector** gains nothing and can cost 0.001 to 0.002 px.
- Over all pairs of ring and corner arms, including different targets (not part of the acceptance), the self error is right in 272 of 279 for sharp images and 246 of 295 for defocus, the reprojection error in 148 and 150.

## Limits

- Synthetic images, one camera, one board. The mismatches have 4 sequences each: they show failures, and do not prove robustness.
- For corners and discs the real and the rendered image share a renderer, so an error of that renderer would go unseen. For rings they do not.
- The pairs share their images, so the counts are not independent trials.
- The common region was chosen with all arms of e09. A user has one detector and its own points.

## Reproduce

About eight hours with two workers, 130 MB in `tools/out/e10`. Needs the detections and environments of e09. Every step skips what exists.

```sh
run=research/experiments/e10-self-check/selfcheck.py
.venv/bin/python $run run --workers 2 --cond sharp defocus
tools/out/venv-fixed/bin/python $run run --workers 2 --cond sharp defocus --arms R3
.venv/bin/python $run run --workers 2 --variant k1 blur-20 blur+20 ink light --reps 0:2 --arms R0 R1 R2 C1 C2 P1 P2
tools/out/venv-fixed/bin/python $run run --workers 2 --variant k1 blur-20 blur+20 ink light --reps 0:2 --arms R3
.venv/bin/python $run report --workers 4
.venv/bin/python -m pytest -q research/experiments/e10-self-check
```
