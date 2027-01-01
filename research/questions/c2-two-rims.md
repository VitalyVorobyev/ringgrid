# C2: Can the two rims of a ring avoid the hidden errors?

**Answer so far.** Yes, if both rims are fitted together and the lens is known from a first calibration. In sharp rendered images the
ray error is then 1 to 2 times that of purely random centre errors of the same size; under defocus 0.008 px remain.
[e06](../experiments/e06-image-calibration/README.md), ray error RMS in px, medians of 12 calibrations:

| Centre | mild, sharp | mild, defocus | strong, sharp | strong, defocus |
|---|---:|---:|---:|---:|
| outer ellipse | 0.101 | 0.060 | 0.056 | 0.044 |
| two ellipses, extrapolated | 0.013 | 0.050 | 0.014 | 0.027 |
| joint fit of both rims, no lens model | 0.016 | 0.022 | 0.041 | 0.046 |
| **joint fit, calibrated lens** | **0.001** | **0.008** | **0.002** | **0.008** |
| photometric, no lens model | 0.030 | 0.030 | 0.108 | 0.110 |
| photometric, calibrated lens | 0.010 | 0.012 | 0.043 | 0.045 |
| white noise, size of the joint fit with lens | 0.001 | 0.001 | 0.002 | 0.002 |

So the procedure is: detect, calibrate, detect again with that lens, calibrate again. The joint fit is ringgrid's default centre.
The loop itself is known for concentric circles ([Wei 2024](../literature.md#is-the-claim-new)); what we add is the measured effect on the rays and why the reprojection error cannot show it.

A second implementation confirms the strong, sharp column and extends it to other cameras and ring sizes: [e08](../experiments/e08-replication/README.md).

Without a lens model the joint fit reports about 1 centre in 10,000 under the strong lens that is 2 to 3 px off although its ID is right. That is a detector fault, not a hidden bias.

## Why

- **Joint fit** ([joint rims](../../docs/studies/joint-rims.md)): the homography supplies only the perspective offset of each rim, and the rims are
  followed through the lens. Without a lens model a small part of the distortion pull is left.
- **Photometric fit:** it used to replace the lens around a marker by the best homography, which cannot hold the quadratic part of the distortion, so a fifth of the
  pull survived even with the true lens. Since `e57df4b8` the model bends with the lens. Its rays are then better than those of the joint fit in 11 of 13 sequences
  ([e08](../experiments/e08-replication/README.md#after-the-repair-of-the-photometric-centres)). The table above is from before.
- **Extrapolation** $c_0 = c_i + k\,(c_i - c_o)$, $k = r_i^2/(r_o^2 - r_i^2)$: cancels perspective and distortion to fourth order on exact contours
  ([e05](../experiments/e05-hidden-bias/README.md)), but fitted ellipses of blurred rims are off by about 0.1 px, and it amplifies their errors. Not a remedy.

## What would prove it wrong

Calibrated rays no better than with discs and an unbiased disc model, or an advantage that disappears with other cameras or marker sizes.

## Open

- Why ringgrid finds only 61 to 86 % of the visible markers in e06: steep views, the image edge, or the diameter range?
- The baselines `discocal`, ChArUco and PuzzleBoard on the same poses.
- The remaining error under defocus. It acts like $1.1\,\sigma\nabla\sigma$; can it be corrected from the measured blur?
- Discs with an exact model and chessboard corners: a pilot of the baselines puts them close to the joint fit. If that holds, two rims are one way among several, and this claim shrinks to
  "model the lens inside the detector".
- The repaired photometric fit under defocus.
- A check for real images, where the truth is unknown: calibrations from two estimators or two ring sizes must agree.
- Read before claiming anything: Bu et al. 2021 (concentric grids with lens distortion) and He et al. 2013; only their abstracts were checked.
