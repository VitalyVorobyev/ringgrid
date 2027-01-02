# e12: What do the detection fixes of ringgrid 0.21.1 gain for a calibration?

Claim: C5, C2
Status: planned
Commit: none

## Question

ringgrid 0.21.1 follows the bend of the lens in photometric centres, refits or refuses centres 2 to 3 px off, keeps rings that only the lens explains, and recovers complete rings near the image
border of coded boards. Are its calibrated rays better than those of 0.21.0, and is that due to more points or to better points?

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
