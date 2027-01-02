# e11: Does the hiding of a bias depend on the camera model?

Claim: C1
Status: planned
Commit: none

## Question

[e05](../e05-hidden-bias/README.md) shows with one camera model that a calibration hides the centre biases of perspective, lens distortion and defocus, and that they harm the
rays far more than noise. Is this also true for a tilted sensor, and for a lens model with more or fewer parameters?

## Acceptance, fixed before the first run

Each bias and white noise are scaled to 0.05 px RMS. 20 pose sequences per lens and case; medians, with 95 % bootstrap intervals over sequences.

- Case A has to reproduce the sequences of e05. Otherwise stop.
- The effect is **general** if in every case of A, B and C, for both lenses and each bias, at least 90 % of its energy is hidden and its ray error is at least 5 times that of white noise.
  A cell *holds* if both intervals lie above their limits, *fails* if one lies below, and is *undecided* otherwise. A failing cell is reported as a camera model that exposes the bias.
- The **ranking** is wrong in a case if, in at least 90 % of the sequences, biased points with little noise have the lower reprojection error and the worse rays than unbiased points with more noise.
- Case D is reported without a limit.

## Method

Camera, lenses, poses, bias fields and solver are those of e05, whose camera now optionally takes k3 to k6 and two sensor tilts. Exact correspondences, no images.

- **A**: f (two values), principal point, k1, k2, p1, p2.
- **B**: sensor tilted by 2, 5 and 10° about one axis, and by the same angle about each of two axes. The tilt is fitted, or known.
- **C**: the lens of A, fitted with k3 as well, or with k4 to k6 as well (rational model).
- **D**: principal point known; one focal length; k2 left out although the lens has it.

*Hidden* and *ray error* compare the calibration with the bias to the one without it. They are the definitions of e05 unless the model lacks a parameter (k2 left out); there this separates the bias from the error of the model.

*Ranking*: photometric centres have 0.0041 px reprojection error, the joint fit 0.0058 px ([e06](../e06-image-calibration/README.md), sharp images, arms f and d; [e09](../e09-baselines/README.md) has nearly the same). The first get a distortion pull of 0.0042 px (mild)
or 0.0157 px (strong), which is their centre error in e06 beyond the noise; the second get none.
