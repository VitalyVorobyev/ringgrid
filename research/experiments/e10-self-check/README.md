# e10: Can a calibration find the bias of its own detector, without the truth?

Claim: C1, C2
Status: planned
Commit: none

## Acceptance, fixed before the first run over more than the pilot

Ray errors are those of [e09](../e09-baselines/README.md), on the points of its common region (here without the discs, whose start positions came from the truth).

- **Rank** works if, in the pairs R1/R2, C1/C2, P1/P2, R0/R1, R3/R2, the self error picks the better detector in at least 90 % of the sequences whose true ray errors differ by more than 0.002 px.
  The same is counted for the reprojection error, for the smooth part of the residuals in px (a), and for the held-out points (b).
- **Repair** works if it removes at least 80 % of the median ray error of R2, C2 and P2, and no arm becomes worse by more than 0.001 px in the median.
- Each holds or fails separately for sharp images, for defocus and for each mismatch; the repair has to hold under both lenses.
- First 2 sequences per lens (pilot), then 6 per cell; 12 only if the counts are undecided.
