# C2: How can a detector avoid the hidden errors?

**Answer so far.** By modelling perspective and lens where the point is measured, with the lens from a first calibration. **The ring itself is not needed**: disc centroids with the exact
model of a projected disc do as well as the joint fit of both rims in sharp images, and better under defocus. Small-window corners hardly have the pull, but four times the noise.
[e09](../experiments/e09-baselines/README.md), ray error RMS in px, same region of every image, medians of 12 calibrations (strong, defocus: 6):

| | mild, sharp | mild, defocus | strong, sharp | strong, defocus |
|---|---:|---:|---:|---:|
| rings, joint fit with lens | 0.0014 | 0.0077 | 0.0012 | 0.0106 |
| **rings, photometric with lens, repaired** | **0.0007** | **0.0014** | **0.0005** | **0.0022** |
| discs, exact model | 0.0016 | 0.0041 | 0.0015 | 0.0023 |
| ChArUco, default corners | 0.0025 | 0.0064 | 0.0032 | 0.0060 |

The repaired photometric centres have the lowest median everywhere. They are clearly better than corners; against discs the difference is certain in two of four cells. Differences this small will not show
in a real camera. What a ring adds to a disc is its ID, so that a partly visible board can be used.

## The joint fit in detail

With both rims fitted together and the calibrated lens, the ray error in sharp rendered images is
1 to 2 times that of purely random centre errors of the same size; under defocus 0.008 px remain.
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

The photometric rows are from before the repair (ringgrid 0.21.0).
So the procedure is: detect, calibrate, detect again with that lens, calibrate again. The joint fit is ringgrid's default centre.
The loop itself is known for concentric circles ([Wei 2024](../literature.md#is-the-claim-new)); what we add is the measured effect on the rays and why the reprojection error cannot show it.

A second implementation confirms the strong, sharp column and extends it to other cameras and ring sizes: [e08](../experiments/e08-replication/README.md).

In e06 about 1 centre in 10,000 under the strong lens, without a lens model, is 2 to 3 px off although its ID is right. That was a detector fault, not a hidden bias; it is repaired (`4460c282`).

## Why

- **Joint fit** ([joint rims](../../docs/studies/joint-rims.md)): the homography supplies only the perspective offset of each rim, and the rims are
  followed through the lens. Without a lens model a small part of the distortion pull is left.
- **Photometric fit:** it used to replace the lens around a marker by the best homography, which cannot hold the quadratic part of the distortion, so a fifth of the
  pull survived even with the true lens. Since `e57df4b8` the model bends with the lens. Its rays are then better than those of the joint fit in 11 of 13 sequences
  ([e08](../experiments/e08-replication/README.md#after-the-repair-of-the-photometric-centres)). The table above is from before.
- **Extrapolation** $c_0 = c_i + k\,(c_i - c_o)$, $k = r_i^2/(r_o^2 - r_i^2)$: cancels perspective and distortion to fourth order on exact contours
  ([e05](../experiments/e05-hidden-bias/README.md)), but fitted ellipses of blurred rims are off by about 0.1 px, and it amplifies their errors. Not a remedy.

## What would prove it wrong

A bias that survives the exact model of the lens, or an order of the methods that changes with the camera or the marker size. The first version of this claim, that rings avoid the errors and other targets do not, **was** proved wrong by
[e09](../experiments/e09-baselines/README.md).

## Open

- Why ringgrid reports only 59 to 82 % of the visible markers: the image edge is one cause; a position test before the lens is known was another (repaired, `b5e9ee01`).
- The published disc methods themselves (`discocal`; its licence is non-commercial, so only as an external program) and OpenCV's corners.
- The remaining error of the joint fit under defocus acts like $1.1\,\sigma\nabla\sigma$; the photometric fit hardly has it.
- A check for real images, where the truth is unknown ([C1](c1-hidden-bias.md)).
- Read before claiming anything: Bu et al. 2021 (concentric grids with lens distortion) and He et al. 2013; only their abstracts were checked.
