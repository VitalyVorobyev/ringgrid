# C5: Which observations improve the rays?

**Answer so far.** Markers near the image edge, and some tilt. Not small views. [e07](../experiments/e07-coverage/README.md), exact points with random
noise, strong lens, 12 views:

- Views that show only a fragment of the board add nothing next to full views. So C4 does not matter for the calibration.
- Losing the outer 100 px of the image raises the ray error by a factor of 1.65, the outer 200 px by 5.9.
- 45° of tilt instead of 15° lowers it by a factor of 4.9, 65° instead of 45° by another quarter. So C3 is worth a little.
- These are random errors of about 0.001 px. The hidden errors of [C1](c1-hidden-bias.md) are larger than all of them.

**ringgrid loses exactly the valuable markers.** More than 100 px from the edge it finds nearly all visible rings, within 20 px of the edge only 0 to 64 %,
depending on size and lens, although the rings are complete and sharp.

## What would prove it wrong

Another camera for which fragments help, or a recovered image edge that does not improve the rays.

## Open

- Repair the image edge in ringgrid (`ALGO-037` in the [backlog](../../docs/backlog.md)) and measure the gain with the images of e06.
- Cameras that never see the whole board, such as tilted sensors with a shallow focus. There fragments may be all there is.
