# C5: Which observations improve the rays?

**Answer so far.** Markers near the image edge, and some tilt. Not small views. [e07](../experiments/e07-coverage/README.md), exact points with random
noise, strong lens, 12 views:

- Views that show only a fragment of the board add nothing next to full views. So C4 does not matter for the calibration.
- Losing the outer 100 px of the image raises the ray error by a factor of 1.65, the outer 200 px by 5.9.
- 45° of tilt instead of 15° lowers it by a factor of 4.9, 65° instead of 45° by another quarter. So C3 is worth a little.
- These are random errors of about 0.001 px. The hidden errors of [C1](c1-hidden-bias.md) are larger than all of them.

**ringgrid lost exactly the valuable markers.** In e07 (ringgrid 0.21.0) it found nearly all visible rings more than 100 px from the edge, but only 0 to 64 % within 20 px of it,
depending on size and lens, although the rings are complete and sharp. That is repaired for coded boards, in two steps (`b5e9ee01`, `8e857ea8`): in 720 rendered views
detected with the true lens, recall within 20 px of the border rises from 0.41 to 0.95 (mild lens) and from 0.25 to 0.93 (strong lens). Plain boards do not gain from the
second step, because nothing there can confirm a ring at the border (`ALGO-037` in the [backlog](../../docs/backlog.md)).

**What the recovered edge gains in the rays: little, and mostly not shown.** [e12](../experiments/e12-release-gain/README.md) calibrates from the rendered views of e06 with ringgrid 0.21.0 and 0.21.1.
Recall within 50 px of the border rises from 0.22 to 0.58 for the joint fit and from 0.41 to 0.59 for photometric centres (strong lens), without a wrong ID or a centre more than 1 px off. The effect of the additional rings alone:

- **Joint fit:** 0.0002 px lower ray error in sharp images with the mild lens; 0.0005 px with the strong lens, significant only after trimming. Under defocus nothing is shown.
- **Photometric centres:** no significant change in any cell.
- A few of the additional joint-fit centres are 0.1 to 0.25 px off, because the outer ellipse was fitted to an inner edge. In two of 24 sharp sequences they cost more than the edge gains.

The large gain of 0.21.1, 0.01 to 0.04 px for photometric centres, comes from better centres ([C2](c2-two-rims.md)), not from coverage.

## What would prove it wrong

Another camera for which fragments help, or a recovered image edge that does not improve the rays.

## Open

- Does the edge gain what e07 predicts, a factor of up to 1.2 (outer 50 px) or 1.7 (outer 100 px)? The medians of e12 under the strong lens in sharp images are of that size, but without trimming the interval includes zero. That needs more sequences.
- Cameras that never see the whole board, such as tilted sensors with a shallow focus. There fragments may be all there is.
