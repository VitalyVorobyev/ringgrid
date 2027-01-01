# e05: Which centre biases does a calibration hide?

Claim: C1, C2
Status: diagnostic
Commit: 732a2fe8

## Question

If all centres of a calibration are off by a given field, how much of it shows in the reprojection error, and how much ends up in the camera?

## Method

Exact correspondences, no images. 1280×960 px, f = 1200 px, two lenses (k1 −0.10 and −0.35), a planar lattice seen in 16 poses with up to 45° of
tilt, ring radius 16 to 27 px in the image. One bias field at a time is added to the true projections; then f, principal point, k1, k2, p1, p2 and all poses are
fitted from the true camera as start. 40 independent pose sets per lens; the table gives medians.

- *Perspective, distortion*: centroid of the projected disc minus the projected centre, integrated numerically.
- *Two rims*: the same for radii 3.2 and 4.8 mm, extrapolated to radius zero.
- *Defocus*: 1.24 σ∇σ for a thin lens focused at the mean distance, blur 3 px at 20 % off focus.
- *Code*: a random shift fixed to each marker. *White*: independent noise.

*Ray error*: angle between estimated and true viewing rays over the whole sensor, after the best common rotation, times f. *Hidden*: share of the squared bias
missing from the residuals.

## Result

Bias at its natural size, px:

| Lens | Field | Bias RMS | Reprojection RMS | Hidden | Ray error RMS |
|---|---|---:|---:|---:|---:|
| mild | perspective | 0.134 | 0.004 | 99.9 % | 0.167 |
| mild | distortion | 0.037 | 0.004 | 99.2 % | 0.078 |
| mild | defocus | 0.024 | 0.001 | 99.7 % | 0.084 |
| strong | perspective | 0.137 | 0.007 | 99.7 % | 0.259 |
| strong | distortion | 0.126 | 0.013 | 98.9 % | 0.305 |
| strong | defocus | 0.027 | 0.004 | 98.1 % | 0.113 |
| both | two rims | < 0.0001 | < 0.0001 | | < 0.0001 |

Every field scaled to 0.05 px RMS:

| Field | Reprojection RMS, mild / strong | Ray error RMS, mild / strong |
|---|---:|---:|
| perspective | 0.001 / 0.003 | 0.065 / 0.099 |
| distortion | 0.005 / 0.005 | 0.104 / 0.122 |
| defocus | 0.003 / 0.007 | 0.176 / 0.216 |
| code | 0.050 / 0.050 | 0.006 / 0.008 |
| white noise | 0.050 / 0.050 | 0.006 / 0.006 |

The first-order prediction agrees with the full calibration to 0.3 %. The tests confirm the closed form of the distortion pull for k1 and k2, and that the two-rim
remainder falls with the fourth power of the radius.

Other pose ranges, strong lens, 10 pose sets each, fields scaled to 0.05 px (hidden share / ray error RMS in px):

| Poses | perspective | distortion | defocus | white noise |
|---|---:|---:|---:|---:|
| tilt 0-45, depth 0.75-1.25 | 99.7 % / 0.091 | 98.8 % / 0.117 | 98.1 % / 0.201 | 0.9 % / 0.007 |
| tilt 0-15, depth 0.75-1.25 | 99.9 % / 0.238 | 99.9 % / 0.161 | 99.0 % / 0.842 | 0.8 % / 0.017 |
| tilt 0-60, depth 0.75-1.25 | 99.5 % / 0.075 | 98.2 % / 0.094 | 98.3 % / 0.125 | 0.9 % / 0.006 |
| tilt 0-45, one depth | 99.8 % / 0.090 | 99.1 % / 0.118 | 98.5 % / 0.270 | 0.8 % / 0.005 |
| tilt 0-45, depth 0.5-2 | 99.3 % / 0.099 | 97.9 % / 0.134 | 97.7 % / 0.136 | 0.8 % / 0.007 |

No range exposes the biases. Small tilts make them more harmful.

Larger discs, distortion pull at its natural size, strong lens, 6 pose sets each:

| Mean radius | Depth range | Bias RMS | Reprojection RMS | Hidden | Ray error RMS |
|---:|---|---:|---:|---:|---:|
| 20 px | 0.75-1.25 | 0.13 | 0.014 | 98.8 % | 0.32 |
| 20 px | 0.5-2.0 | 0.13 | 0.019 | 97.6 % | 0.36 |
| 40 px | 0.75-1.25 | 0.52 | 0.056 | 98.8 % | 1.27 |
| 40 px | 0.5-2.0 | 0.51 | 0.076 | 97.7 % | 1.45 |
| 60 px | 0.75-1.25 | 1.16 | 0.126 | 98.8 % | 2.88 |
| 60 px | 0.5-2.0 | 1.14 | 0.171 | 97.7 % | 3.28 |

Hidden is a share of the squared bias, so 98 % still leaves a seventh of the amplitude. With large discs the reprojection error therefore
rises visibly, but it stays far below the ray error.

## Limits

- It shows what a given bias does, not that a detector has it. That is [e06](../e06-image-calibration/README.md).
- The defocus coefficient 1.24 is not that of photometric centres, as first assumed. In [e06](../e06-image-calibration/README.md) it is about 1.1 for the joint fit of both rims and 0 for
  photometric centres. Some markers here reach a blur of 6 to 16 px, so the natural size of this field is too large; its shape is what counts.
- One sensor size, focal length, board; the lens model of the fit is the true one.
- Calibrations start at the true camera, so failed starts are not covered.

## Reproduce

About two minutes:

```sh
.venv/bin/python research/experiments/e05-hidden-bias/hidden_bias.py
.venv/bin/python research/experiments/e05-hidden-bias/pose_range.py
.venv/bin/python research/experiments/e05-hidden-bias/ring_size.py
.venv/bin/python -m pytest -q research/experiments/e05-hidden-bias
```
