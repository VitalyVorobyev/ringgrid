# e12: What do the detection fixes of ringgrid 0.21.1 gain for a calibration?

Claim: C5, C2
Status: diagnostic
Commit: 919dacb5; ringgrid 0.21.0 and 0.21.1

## Question

ringgrid 0.21.1 follows the bend of the lens in photometric centres, refits or refuses centres 2 to 3 px off, keeps rings that only the lens explains, and recovers complete rings near the image
border of coded boards. Are its calibrated rays better than those of 0.21.0, and is that due to more points or to better points?

## Answer

**0.21.1 is better by the rule fixed before the run. With photometric centres the gain is large and comes from better points. With the joint fit, ringgrid's default, it is at most 0.001 px and not shown in three of four cells.**

Ray error RMS over the whole image, px, medians over sequences; difference is the median of the paired differences, 95 % interval:

| | mild, sharp | mild, defocus | strong, sharp | strong, defocus |
|---|---:|---:|---:|---:|
| sequences | 12 | 6 | 12 | 6 |
| joint fit, 0.21.0 | 0.0010 | 0.0080 | 0.0019 | 0.0090 |
| joint fit, 0.21.1 | 0.0008 | 0.0082 | 0.0015 | 0.0080 |
| difference | −0.0001 [−0.0004, −0.0001] | −0.0002 [−0.0005, +0.0003] | −0.0002 [−0.0010, +0.0002] | −0.0007 [−0.0010, +0.0006] |
| 0.21.1 lower in | 10 of 12 | 5 of 6 | 8 of 12 | 4 of 6 |
| photometric, 0.21.0 | 0.0100 | 0.0102 | 0.0414 | 0.0403 |
| photometric, 0.21.1 | 0.0005 | 0.0012 | 0.0004 | 0.0011 |
| difference | −0.0095 [−0.0102, −0.0084] | −0.0092 [−0.0105, −0.0086] | −0.0405 [−0.0447, −0.0388] | −0.0396 [−0.0422, −0.0367] |
| 0.21.1 lower in | 12 of 12 | 6 of 6 | 12 of 12 | 6 of 6 |

- **No wrong output in either version**: no wrong ID, no duplicate, no centre more than 1 px off among 461,593 and 495,843 reported rings. Both had none, so this shows no harm but cannot show a gain.
- **But 0.21.1 adds a few joint-fit centres that are 0.09 to 0.25 px off**, below the 1 px of the rule and 15 to 40 times the usual error: 6 in 24 sharp sequences. They make the rays worse in the sequences they hit, in one from 0.0011 to 0.0055 px. Photometric centres have none. See [below](#centres-01-to-03-px-off).
- **Recall within 50 px of the border rises** from 0.22 to 0.58 (joint fit) and from 0.41 to 0.59 (photometric) under the strong lens. Of the complete rings in the size range given to the detector, 98.5 to 99.3 % are now reported, before 86 to 97 %.
- **The recovered edge itself gains little or nothing measurable in the rays.** Compared with 0.21.1 restricted to the rings of 0.21.0, the additional rings gain the joint fit 0.0002 px in mild, sharp; no other cell has a significant change without trimming.

## Acceptance, fixed before the first run

**0.21.1 is better** if, in every cell (lens × blur) and for both estimators,

1. it has no more wrong outputs than 0.21.0: wrong IDs, duplicates, and right IDs more than 1 px off, summed over the sequences;
2. under the strong lens its recall within 50 px of the image border is higher by at least 0.15 (median of the paired differences);
3. the median of the paired differences of the ray error over the whole image is at most +0.0005 px.

More wrong outputs in any cell are the headline, whatever else improves. The gain in the rays has no limit: it is reported with its interval and may be zero.

*Visible* is a ring whose centre is in the image, as in [e09](../e09-baselines/README.md). *Recall* counts a visible ring that is reported with the right ID within 1 px. *Distance* is that of the outer edge of the ring from the image border.
Rings that the border cuts are visible in this sense and count as "within 50 px", although the detector does not aim at them; they are also shown separately.

First 2 sequences per cell, then 6. 12 only in cells where the ray error of 0.21.1 against 0.21.0 is undecided: the interval includes zero and the medians differ by more than 30 %.

**Check before the run.** The counts of e09 are repeated exactly, in each of its 42 sequences and for its arms R0, R1 and R2: 58.6 to 81.5 % of the visible rings are reported.

**Verdict.** All three conditions hold in every cell. Recall: median of the paired differences within 50 px of the border.

| | | Wrong outputs, 0.21.0 → 0.21.1 | Recall within 50 px | Limit | Ray error, px | Limit |
|---|---|---:|---:|---:|---:|---:|
| joint fit | mild, sharp | 0 → 0 | +0.229 [+0.219, +0.242] | none | −0.0001 | +0.0005 |
| | mild, defocus | 0 → 0 | +0.223 [+0.191, +0.229] | none | −0.0002 | +0.0005 |
| | strong, sharp | 0 → 0 | +0.355 [+0.347, +0.362] | +0.15 | −0.0002 | +0.0005 |
| | strong, defocus | 0 → 0 | +0.365 [+0.326, +0.391] | +0.15 | −0.0007 | +0.0005 |
| photometric | mild, sharp | 0 → 0 | +0.112 [+0.100, +0.119] | none | −0.0095 | +0.0005 |
| | mild, defocus | 0 → 0 | +0.102 [+0.097, +0.115] | none | −0.0092 | +0.0005 |
| | strong, sharp | 0 → 0 | +0.182 [+0.168, +0.186] | +0.15 | −0.0405 | +0.0005 |
| | strong, defocus | 0 → 0 | +0.183 [+0.153, +0.194] | +0.15 | −0.0396 | +0.0005 |

After 6 sequences only the joint fit in sharp images was undecided, under both lenses, so the sharp cells have 12 sequences. Mild, sharp became significant on this second look, at 0.0001 px. For the joint fit under the strong lens, condition 3 is not safe: the upper ends
of its intervals are +0.0002 and +0.0006 px, and after the first two sequences strong, sharp stood at +0.0006.

## Method

Images, seeds, detector settings and calibration are those of [e06](../e06-image-calibration/README.md): 16 views per sequence, diameter range 22 to 64 px. Its detections are the arms of 0.21.0. Its images are rendered again for 0.21.1, by the same code: first pass, calibration,
second pass with that lens, each version with its own. For the first view of each of the 36 sequences, 0.21.0 gives the stored detections again on the same image, bit for bit.

- **Joint fit** is `ProjectiveCenter` with lens (R1 of e09), **photometric** is `Photometric` with lens (R2 of e09 for 0.21.0; for 0.21.1 it contains the repair of R3).
- **Rings of 0.21.0**: the points of 0.21.1 restricted to the rings that 0.21.0 reports too. Against 0.21.0 this shows *better points*, and all of 0.21.1 against it shows *more points*. 0.21.0 alone reports 377 rings, which are therefore missing in the first comparison.
- Calibration as in e09: unweighted, started at the truth, no rejection, all points of the arm. *Trimmed* is its second calibration without residuals above 6 robust sigmas.
- Ray error: RMS of the angles over a grid on the whole image after the best common rotation. *Outer zone*: the same angles, only within 15 % of the image width or height from a side.
- Intervals are paired bootstraps of the median over sequences, not corrected for the two looks or the number of comparisons. With 6 sequences they are rough.

## Result

### Where the rings are found

Share of the visible rings, by distance of the outer edge from the border. *In range*: complete, and at least 22 px across in the short direction.

| | | All | Cut by the border | 0–20 px | 20–50 | 50–100 | over 100 | In range | In range, 0–20 px |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| joint fit, mild, sharp | 0.21.0 | 0.779 | 0.047 | 0.301 | 0.697 | 0.821 | 0.880 | 0.936 | 0.356 |
| | 0.21.1 | 0.827 | 0.093 | 0.817 | 0.836 | 0.835 | 0.882 | 0.989 | 0.949 |
| joint fit, mild, defocus | 0.21.0 | 0.780 | 0.037 | 0.323 | 0.705 | 0.819 | 0.879 | 0.941 | 0.383 |
| | 0.21.1 | 0.824 | 0.070 | 0.817 | 0.843 | 0.830 | 0.880 | 0.991 | 0.947 |
| joint fit, strong, sharp | 0.21.0 | 0.671 | 0.019 | 0.162 | 0.355 | 0.565 | 0.830 | 0.858 | 0.216 |
| | 0.21.1 | 0.779 | 0.040 | 0.720 | 0.742 | 0.751 | 0.845 | 0.985 | 0.935 |
| joint fit, strong, defocus | 0.21.0 | 0.677 | 0.015 | 0.156 | 0.363 | 0.582 | 0.835 | 0.860 | 0.206 |
| | 0.21.1 | 0.784 | 0.027 | 0.729 | 0.758 | 0.768 | 0.849 | 0.986 | 0.927 |
| photometric, mild, sharp | 0.21.0 | 0.806 | 0.108 | 0.484 | 0.813 | 0.835 | 0.881 | 0.964 | 0.573 |
| | 0.21.1 | 0.829 | 0.120 | 0.818 | 0.837 | 0.836 | 0.882 | 0.989 | 0.949 |
| photometric, mild, defocus | 0.21.0 | 0.808 | 0.120 | 0.506 | 0.828 | 0.832 | 0.880 | 0.970 | 0.598 |
| | 0.21.1 | 0.829 | 0.135 | 0.823 | 0.846 | 0.833 | 0.880 | 0.993 | 0.954 |
| photometric, strong, sharp | 0.21.0 | 0.739 | 0.062 | 0.299 | 0.645 | 0.712 | 0.844 | 0.940 | 0.398 |
| | 0.21.1 | 0.781 | 0.073 | 0.722 | 0.742 | 0.751 | 0.846 | 0.986 | 0.937 |
| photometric, strong, defocus | 0.21.0 | 0.748 | 0.074 | 0.304 | 0.667 | 0.732 | 0.849 | 0.943 | 0.402 |
| | 0.21.1 | 0.788 | 0.082 | 0.738 | 0.763 | 0.768 | 0.849 | 0.987 | 0.938 |

What is still missing, 17 to 22 % of the visible rings, is thus almost only rings cut by the border or smaller than the range that e06 gave to the detector. The comparison of e09 with the 93 to 98 % of corner boards charges ringgrid for both.

### More points or better points

Median of the paired differences of the ray error, px. Bold: the interval excludes zero.

| | | 0.21.1 − 0.21.0 | outer zone | trimmed | better points | more points | more points, outer zone | more points, trimmed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| joint fit | mild, sharp | **−0.0001** | **−0.0002** | **−0.0001** | +0.0000 | **−0.0002** | **−0.0002** | **−0.0002** |
| | mild, defocus | −0.0002 | −0.0002 | −0.0001 | **−0.0002** | +0.0000 | +0.0000 | +0.0000 |
| | strong, sharp | −0.0002 | −0.0003 | **−0.0003** | +0.0001 | −0.0005 | −0.0006 | **−0.0005** |
| | strong, defocus | −0.0007 | −0.0008 | −0.0005 | −0.0000 | −0.0005 | −0.0006 | −0.0004 |
| photometric | mild, sharp | **−0.0095** | **−0.0113** | **−0.0093** | **−0.0095** | −0.0001 | −0.0001 | −0.0001 |
| | mild, defocus | **−0.0092** | **−0.0109** | **−0.0092** | **−0.0092** | +0.0001 | +0.0001 | +0.0001 |
| | strong, sharp | **−0.0405** | **−0.0480** | **−0.0406** | **−0.0403** | −0.0001 | −0.0002 | −0.0001 |
| | strong, defocus | **−0.0396** | **−0.0468** | **−0.0397** | **−0.0396** | +0.0001 | +0.0001 | +0.0001 |

- **Photometric: better points, all of it.** The centres that follow the lens remove 88 to 99 % of the ray error, as R3 showed in e09. The additional rings change nothing that can be seen; no interval excludes zero.
- **Joint fit: more points, in sharp images only, and little.** In mild, sharp the gain is significant but 0.0001 to 0.0002 px. In strong, sharp, where recall at the edge rises most, it is significant only after trimming (10 of 12 sequences lower, without trimming 8 of 12).
  Under defocus the additional rings show no gain; there the error is 0.008 px and a pull of the joint fit (e06), which more points do not remove.
- **The outer zone tells the same story** as the whole image, with errors 1.1 to 1.25 times as large. No comparison is significant there and not in the whole image.
- With exact points, losing the whole outer 50 or 100 px costs a factor of 1.2 or 1.7 ([e07](../e07-coverage/README.md)). The medians in strong, sharp have such ratios (0.0022 to 0.0015 px and 0.0006 to 0.0004 px), but the sequences scatter too much to confirm it.

### Centres 0.1 to 0.3 px off

Found after the run, so not part of the acceptance; the limit of 0.05 px was chosen then. Joint fit with lens, centres with the right ID that are more than 0.05 px off:

| | 0.21.0 | 0.21.1 | of these, not reported by 0.21.0 |
|---|---:|---:|---:|
| sharp, 24 sequences | 4 | 10 | 6 |
| defocus, 12 sequences | 1 | 1 | 0 |

- The six added ones, in four sequences, are 0.09 to 0.25 px off. In two of these sequences they spoil the result: 0.0011 → 0.0055 px (mild 6) and 0.0012 → 0.0031 px (strong 10), and trimming repairs both (0.0007 and 0.0009 px).
- In mild 7 both versions have such centres in one view, four and five, and a ray error of 0.016 px. Trimming brings both below 0.001 px.
- Eight of the ten in sharp images are longer than 64 px, the upper end of the configured range. The other two are 58 and 63 px long. They are not mainly border rings: 25 to 240 px away from it. 
- **Cause:** their outer ellipse is fitted to an edge inside the ring. In the five views that contain all ten, exactly these rings have an outer ellipse of 0.69 to 0.70 of the true size; the other 1,495 rings of these views and 1,971 in five more are within 2.5 %.
  ringgrid compares a ring's size with its neighbours' and accepts from 0.75; these have 0.75 to 1.0, because their neighbours carry the same fault or are smaller by perspective. Against the size that the board's homography predicts they have 0.70, and good rings 0.98 to 1.01 (eight views).
- The photometric centres of 0.21.1 have none. Those of 0.21.0 have 74 under the strong lens, its pull towards the image centre.

### First pass, without a lens model

Where 0.21.0 had centres 2 to 3 px off. Over all cells the joint fit of 0.21.0 has 9 of them (up to 3.05 px, all under the strong lens), that of 0.21.1 none. No wrong ID or duplicate in either. Recall rises by 0.01 to 0.02 only: without the lens, border rings of a distorted image stay out. `first_pass.csv` has the counts.

## Limits

- Synthetic images, one camera, one coded board, the true lens model, and a calibration started at the truth. Differences below 0.001 px will not be seen with a real camera.
- Wrong outputs are rare events: none in 36 sequences does not show that there are none. Clutter, glare, occlusion and plain boards are not in these images.
- The two versions differ in all fixes at once. *Better points* is not split into the photometric repair and the rest, nor *more points* into the seeds and the border rings. The restricted arm uses the lens of 0.21.1's own first pass.
- The two estimators and the two blurs share poses, so their cells are not independent.

## Reproduce

About 1.2 hours with two workers on a busy machine, 65 MB in `tools/out/e12`. Needs the detections of e06 in `tools/out/e06` and an environment with 0.21.1; `.venv` has 0.21.0. Every step skips what exists.

```sh
uv venv --python .venv/bin/python tools/out/venv-0211
uv pip install --python tools/out/venv-0211/bin/python ringgrid==0.21.1 numpy==2.4.2 scipy==1.18.1 pillow==12.1.0 pytest==9.0.2
new=tools/out/venv-0211/bin/python; gain=research/experiments/e12-release-gain/gain.py
$new $gain detect --reps 0:6
$new $gain detect --reps 6:12 --cond sharp
.venv/bin/python $gain check --reps 0:6      # and --reps 6:12 --cond sharp
$new $gain evaluate --reps 0:6               # the same
$new $gain report    # sequences, differences, recall, far, first_pass
$new -m pytest -q research/experiments/e12-release-gain
```
