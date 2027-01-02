# C1: Which errors does a calibration hide?

**Answer so far.** Perspective, lens distortion and defocus shift centres in a way that a calibration absorbs.

- On exact correspondences 98 to 99.9 % of the energy of such an error disappears from the residuals, and at equal size it damages the calibrated rays 10 to 35 times more than random
  noise. [e05](../experiments/e05-hidden-bias/README.md)
- In rendered images ringgrid's own centres behave this way, and **the reprojection error prefers the wrong one.** Strong lens, sharp images, medians of 12 calibrations:
  photometric centres have 0.0041 px reprojection error and 0.043 px ray error, the joint fit of both rims 0.0058 and 0.0017 px (both with the calibrated lens).
  [e06](../experiments/e06-image-calibration/README.md)
- A second implementation, written to refute this, finds the same in 13 of 13 sequences, also with another focal length, half-size rings, a lens of opposite sign and no noise.
  [e08](../experiments/e08-replication/README.md)
- **Removing the cause proves it.** With the bend of the lens in the photometric model, the ray error falls by a factor of 8 to 112 in the same images, and the reprojection error with noise by at most 7 %.
  [e08](../experiments/e08-replication/README.md#after-the-repair-of-the-photometric-centres)
- **It is not special to rings.** An optional refiner for chessboard corners, which fits a window without the lens, lowers the reprojection error in 42 of 42 calibrations and worsens the rays in 38 (ChArUco) and 35
  (PuzzleBoard), about 20 times for ChArUco under the strong lens in sharp images. Its pull grows with the distance from the image centre and is gone without distortion.
  [e09](../experiments/e09-baselines/README.md)
- **Between targets the reprojection error says how noisy a point is, not how good the camera is.** The lower of two values belongs to the better rays in 52 % of the pairs. This share depends on the methods compared, several of which were chosen because they have
  a pull. [e09](../experiments/e09-baselines/README.md)
- **It can be found without the truth.** Render the target with the calibrated camera and poses and detect it again: the error there picks the better detector in 60 of 60 comparisons in sharp images and 53 of 58 with defocus; the reprojection error in 24 and 25. It fails when
  the lens model is wrong, and for corners when the ink has spread. Held-out points of a second sequence rank nearly as well. [e10](../experiments/e10-self-check/README.md)
- **The camera model does not matter much.** On exact points a sensor tilted by up to 10°, k3, or k4 to k6 leave at least 96.5 % of each bias hidden, and it harms the rays 8 to 38 times more than equal noise. The reprojection error prefers the biased points in all of these calibrations. Images behind a tilted sensor were not rendered.
  [e11](../experiments/e11-camera-models/README.md)

**What is known already** ([literature](../literature.md)). Disc centres are biased by perspective and by distortion; the $k_1$ case below, factor 3
included, is in Lenz and Fritsch (1988). Photogrammetry knows that camera pose and focal length absorb most of the perspective offset (Otepka and
Fraser 2004). Harder et al. (2026) show that calibrations absorb the bias of two other detectors, also with a real camera, without giving a cause. **What we did not find:** the reason, the rule for higher distortion terms, the defocus case, and a comparison of all three against
noise of equal size in one calibration.

## Why

A calibration with observations $u$ and Jacobian $J$ over camera and poses turns a small error field $b$ into the parameter shift
$(J^\top J)^{-1}J^\top b$ and leaves only $(I - JJ^+)b$ in the residuals. An error is hidden if it lies in the column space of $J$.
Three common ones nearly do.

**Distortion.** Let $D$ be the lens map in normalized coordinates and take a disc of small image radius $R$. To second order in $R$,
and first order in the distortion, the centroid of its image is off by

$$b = \tfrac{R^2}{8}\left(\nabla^2 D + 2\,\nabla(\nabla\cdot D)\right).$$

For one radial term $D = k\,x\,r^{2n}$ this is $\tfrac{3}{2}n(n+1)\,k R^2\, x\, r^{2n-2}$: **a radial term of the next lower order.** The
pull of $k_1$ is a change of focal length by the factor $1 + 3k_1R^2$; the pull of $k_2$ is a change of $k_1$ by $9k_2R^2$. If all
markers had the same image size, the biased data would be exact data of another camera with the same model. Only the variation of $R$ over the views
can reveal it, and much of that variation goes into the distance of each board.

**Defocus.** With a thin lens the signed blur of a board point is affine in its inverse depth, and the inverse depth of a plane is
affine in ideal image coordinates. So $\sigma = a + g\cdot x$ in each view. A centre bias $\kappa\,\sigma\nabla\sigma$ is then
$\kappa(a\,g + g\,g^\top x)$, an affine map per view, which board pose and camera absorb between them. The size and even the sign of $\kappa$ depend on the estimator and on how the board emits light: in e06 it is about 1.1 for the joint fit
and 0 for photometric centres.

**Perspective.** For a disc of radius $\rho$ seen with foreshortening $w = 1 + qX$, the ellipse centre is off by about
$-q\rho^2/w^3$ along the tilt. Its leading parts are a translation and a scale of the view.

Errors that differ from marker to marker, such as a shift that depends on the code, are not hidden and do little harm.

## What would prove it wrong

Full calibrations that disagree with the first-order shift (they agree), or other cameras and targets for which the wrong preference disappears.

## Open

- Several cameras with shared parameters: do they expose the bias?
- The truth-free check renders one blur per sequence and misses the pull of defocus. Does the blur of each depth repair that? ([e10](../experiments/e10-self-check/README.md))
- Would the held-out points of a detector with a pull rank it correctly? ([e10](../experiments/e10-self-check/README.md))
- Song et al. (2024) see high reprojection errors for biased methods when the distance varies. This fits: with discs of 60 px radius the
  reprojection error reaches 0.17 px, while the rays are 3.3 px off ([e05](../experiments/e05-hidden-bias/README.md)). Check with their setup.
- Read before writing: Lenz and Fritsch 1990. Dold 1996 is read: he shows the hiding for the perspective offset.
