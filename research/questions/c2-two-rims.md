# C2: Can the two rims of a ring avoid the hidden errors?

**Answer so far.** On exact contours, yes. Perspective and distortion pull both grow with the squared radius, so the centres of two
concentric edges give the centre at radius zero:

$$c_0 = c_i + k\,(c_i - c_o),\qquad k = \frac{r_i^2}{r_o^2 - r_i^2}.$$

What is left is of fourth order in the radius. It needs neither a lens model nor a homography. In
[e05](../experiments/e05-hidden-bias/README.md) a bias of 0.13 px falls below 0.0001 px.

The formula is the known one for concentric circles under perspective. That it also covers lens distortion follows in one line, because
both errors grow with the squared radius; we found nobody stating it, and call it an observation, not a method
([literature](../literature.md)).

**The price is noise.** With equal errors on both edges the standard deviation grows by $\sqrt{(1+k)^2+k^2}$: 1.35 for the standard
marker (2.624 and 5.376 mm) and 1.97 for a ring of 3.2 and 4.8 mm. Blurred edges also shift, each differently. ringgrid's default
centre instead fits both edges jointly with the perspective offsets from the board homography
([joint rims](../../docs/studies/joint-rims.md)); earlier measurements show no distortion pull in it, but no calibration was done with it.

## What would prove it wrong

Calibrated rays no better than with plain outer ellipses or discs, at equal images.

## Open

- e06: the joint fit, the extrapolation and the photometric fit in a full calibration.
- The difference of the two rim centres as a check on real images, where the truth is unknown.
- Comparison with `discocal`, ChArUco and PuzzleBoard.
- Read before claiming anything: Bu et al. 2021 (concentric grids with lens distortion) and He et al. 2013; only their abstracts were checked.
