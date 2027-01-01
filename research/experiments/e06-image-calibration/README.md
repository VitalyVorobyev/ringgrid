# e06: Do real ring centres carry the hidden biases into a calibration?

Claim: C1, C2
Status: diagnostic
Commit: 732a2fe8

## Question

e05 shows that a planar calibration hides the centre biases of perspective, lens distortion and defocus. Do the estimators of ringgrid
have these biases, and which estimator avoids them?

## Method

Images are ray-traced. Every pixel averages rays through the lens distortion, and for defocus also through a thin lens with a Gaussian-weighted
aperture. Camera, lenses and poses are those of e05 (1280×960 px, f = 1200 px, 16 poses with up to 45° of tilt). The board has 31×28 coded
rings in ringgrid's standard proportions, scaled to an outer edge of 4.8 mm (20 px on average in the image).

- *Sharp*: uniform blur σ 0.8 px. *Defocus*: the same, plus the thin lens focused at the nominal distance. The aperture of each sequence is set so that its worst visible
  marker has 3 px. Noise σ 1.5, grey levels 80 and 180, 8 bit.
- 12 sequences per lens and condition. Medians over sequences; intervals are paired bootstraps over sequences.
- Detector: Python binding 0.21.0, diameter range 22 to 64 px for every image, markers matched by ID.
- Calibration as in e05: unweighted, no outlier rejection, started at the true camera.

Arms, all from the same images: (a) centre of the outer ellipse; (b) the two ellipse centres extrapolated to radius zero; (c) `ProjectiveCenter` without a lens model;
(d) the same with the lens calibrated from (c); (e) `Photometric` without a lens model; (f) the same with the lens calibrated from (e); (g) and (h) true centres plus white noise with
the RMS of (c) and of (d). The ellipses of (a) and (b) come from run (c), so they are in image pixels. Centres with a lens model are `center`, which is also in image pixels.

## Result

Markers common to all arms, px. *Radial* is the mean signed error away from the image centre.

| Lens, blur | Arm | Centre RMS | Radial | Reprojection RMS | Hidden | Ray error RMS | p95 | Focal error | Ray error minus (c), 95 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mild, sharp | (a) | 0.1538 | −0.0000 | 0.1125 | 47 % | 0.1007 | 0.1474 | −0.275 | +0.085 [+0.069, +0.091] |
| mild, sharp | (b) | 0.0956 | −0.0038 | 0.0699 | 45 % | 0.0131 | 0.0182 | +0.057 | −0.003 [−0.006, +0.005] |
| mild, sharp | (c) | 0.0061 | +0.0001 | 0.0058 | 8 % | 0.0162 | 0.0210 | −0.050 |  |
| mild, sharp | (d) | 0.0059 | +0.0005 | 0.0058 | 3 % | 0.0011 | 0.0018 | −0.003 | −0.014 [−0.016, −0.013] |
| mild, sharp | (e) | 0.0224 | −0.0187 | 0.0041 | 97 % | 0.0296 | 0.0409 | +0.089 | +0.014 [+0.012, +0.014] |
| mild, sharp | (f) | 0.0057 | −0.0036 | 0.0039 | 54 % | 0.0102 | 0.0140 | +0.031 | −0.006 [−0.008, −0.004] |
| mild, sharp | (g) | 0.0061 | +0.0000 | 0.0061 | 1 % | 0.0007 | 0.0012 | −0.001 | −0.015 [−0.017, −0.014] |
| mild, sharp | (h) | 0.0058 | +0.0000 | 0.0058 | 1 % | 0.0006 | 0.0009 | +0.000 | −0.015 [−0.017, −0.014] |
| mild, defocus | (a) | 0.1674 | +0.0007 | 0.1359 | 35 % | 0.0604 | 0.1071 | −0.125 | +0.040 [+0.016, +0.051] |
| mild, defocus | (b) | 0.1222 | −0.0011 | 0.0994 | 35 % | 0.0503 | 0.0779 | −0.121 | +0.027 [+0.021, +0.046] |
| mild, defocus | (c) | 0.0090 | +0.0004 | 0.0086 | 8 % | 0.0216 | 0.0281 | −0.067 |  |
| mild, defocus | (d) | 0.0089 | +0.0009 | 0.0086 | 7 % | 0.0080 | 0.0110 | −0.025 | −0.014 [−0.015, −0.013] |
| mild, defocus | (e) | 0.0227 | −0.0186 | 0.0063 | 92 % | 0.0301 | 0.0420 | +0.090 | +0.008 [+0.007, +0.010] |
| mild, defocus | (f) | 0.0075 | −0.0036 | 0.0062 | 31 % | 0.0115 | 0.0157 | +0.034 | −0.011 [−0.012, −0.009] |
| mild, defocus | (g) | 0.0090 | −0.0000 | 0.0089 | 1 % | 0.0016 | 0.0024 | +0.002 | −0.021 [−0.023, −0.019] |
| mild, defocus | (h) | 0.0089 | −0.0000 | 0.0089 | 1 % | 0.0012 | 0.0018 | −0.000 | −0.020 [−0.023, −0.019] |
| strong, sharp | (a) | 0.1631 | −0.0573 | 0.1129 | 51 % | 0.0561 | 0.0948 | +0.168 | +0.017 [−0.003, +0.034] |
| strong, sharp | (b) | 0.1040 | −0.0389 | 0.0709 | 50 % | 0.0138 | 0.0227 | +0.058 | −0.025 [−0.029, −0.021] |
| strong, sharp | (c) | 0.0098 | −0.0051 | 0.0060 | 55 % | 0.0411 | 0.0642 | −0.086 |  |
| strong, sharp | (d) | 0.0060 | +0.0011 | 0.0058 | 6 % | 0.0017 | 0.0027 | −0.006 | −0.040 [−0.043, −0.036] |
| strong, sharp | (e) | 0.0743 | −0.0635 | 0.0064 | 99 % | 0.1081 | 0.1398 | +0.327 | +0.067 [+0.062, +0.077] |
| strong, sharp | (f) | 0.0162 | −0.0135 | 0.0041 | 94 % | 0.0432 | 0.0592 | +0.129 | +0.002 [−0.003, +0.005] |
| strong, sharp | (g) | 0.0098 | +0.0001 | 0.0097 | 1 % | 0.0024 | 0.0042 | −0.001 | −0.038 [−0.043, −0.033] |
| strong, sharp | (h) | 0.0060 | −0.0000 | 0.0060 | 1 % | 0.0015 | 0.0024 | +0.001 | −0.040 [−0.043, −0.037] |
| strong, defocus | (a) | 0.1693 | −0.0540 | 0.1294 | 41 % | 0.0437 | 0.0714 | +0.190 | −0.001 [−0.015, +0.051] |
| strong, defocus | (b) | 0.1204 | −0.0383 | 0.0925 | 40 % | 0.0274 | 0.0511 | +0.077 | −0.017 [−0.030, −0.006] |
| strong, defocus | (c) | 0.0113 | −0.0052 | 0.0084 | 46 % | 0.0463 | 0.0690 | −0.098 |  |
| strong, defocus | (d) | 0.0087 | +0.0014 | 0.0083 | 8 % | 0.0076 | 0.0103 | −0.023 | −0.038 [−0.039, −0.036] |
| strong, defocus | (e) | 0.0745 | −0.0637 | 0.0079 | 99 % | 0.1097 | 0.1389 | +0.340 | +0.064 [+0.056, +0.070] |
| strong, defocus | (f) | 0.0167 | −0.0134 | 0.0060 | 87 % | 0.0446 | 0.0610 | +0.134 | −0.002 [−0.006, +0.002] |
| strong, defocus | (g) | 0.0113 | +0.0001 | 0.0112 | 1 % | 0.0024 | 0.0035 | +0.003 | −0.044 [−0.045, −0.042] |
| strong, defocus | (h) | 0.0086 | −0.0000 | 0.0086 | 1 % | 0.0021 | 0.0036 | +0.003 | −0.044 [−0.046, −0.041] |

`sequences.csv` has every sequence, also for each arm on its own markers; `differences.csv` has all paired differences. On own markers the picture is the same.

- **Without a lens model both estimators carry a hidden error.** Photometric centres are pulled by 0.019 px (mild) and 0.064 px (strong) towards the image centre. 92 to 99 %
  of the squared error is hidden, and the focal length is too long in all 48 sequences. (c) has only 0.006 to 0.011 px of centre error but 14 to 24 times the ray error of white noise (g), with the focal length too
  short in all 48.
- **(d) is best in every cell.** In sharp images its ray error is 1.1 (strong) to 1.9 times (mild) that of white noise of the same size (h), under defocus 3.7 to 6.8 times (0.008 px). A small bias remains: the focal length is too short in
  43 of 48 sequences.
- **(f) keeps a fifth of the distortion pull**, and under the strong lens its rays are no better than those of (c). This is the estimator, not the calibrated lens: with the true lens the result is the same (next table). The photometric fit replaces the lens around a marker by
  the best homography, which cannot hold the quadratic part of the distortion. A geometric model of that step, without images, predicts radial errors of −0.016 and −0.056 px without a lens model and −0.003 and −0.011 px with one;
  measured are −0.019, −0.064, −0.004 and −0.014.
- **(b) is no remedy on the returned ellipses.** Their centres are about 0.1 px from the exact ones, and the inner ellipse has a radial error of −0.046 px under the strong lens where the exact value is −0.017 (a check on two sequences, its script is not kept),
  so the extrapolation leaves −0.04 px. Its calibration is still far better than that of (a) in sharp images.

With the lens of the calibration against the true lens, own markers:

| Lens, blur | Arm | Radial, calibrated / true lens | Ray error RMS, calibrated / true lens | Largest change of ray error in a sequence |
|---|---|---:|---:|---:|
| mild, sharp | (d) | +0.0005 / +0.0005 | 0.0010 / 0.0010 | 0.0039 |
| mild, sharp | (f) | −0.0036 / −0.0036 | 0.0100 / 0.0100 | 0.0002 |
| mild, defocus | (d) | +0.0010 / +0.0010 | 0.0076 / 0.0077 | 0.0008 |
| mild, defocus | (f) | −0.0036 / −0.0036 | 0.0106 / 0.0107 | 0.0004 |
| strong, sharp | (d) | +0.0011 / +0.0011 | 0.0019 / 0.0019 | 0.0003 |
| strong, sharp | (f) | −0.0139 / −0.0139 | 0.0414 / 0.0414 | 0.0001 |
| strong, defocus | (d) | +0.0015 / +0.0015 | 0.0069 / 0.0071 | 0.0007 |
| strong, defocus | (f) | −0.0139 / −0.0139 | 0.0421 / 0.0422 | 0.0004 |

### Blur gradient

Coefficient k of the shift k σ∇σ (positive towards the blurrier side) that defocus adds to a centre, from the same poses sharp and defocused:

| Lens | (c) | (d) | (e) | (f) |
|---|---:|---:|---:|---:|
| mild | 1.09 [0.95, 1.27] | 1.17 [1.04, 1.32] | −0.01 [−0.23, 0.23] | 0.06 [0.01, 0.12] |
| strong | 0.50 [0.42, 0.67] | 1.06 [0.88, 1.23] | 0.05 [−1.44, 0.94] | −0.02 [−0.05, 0.01] |

- e05 used 1.24 and called it a photometric coefficient. It fits the *projective* centre: for the apertures used here e05 predicts a centre error of 0.002 px, a ray error of 0.007 (mild) and 0.008 px (strong) and a focal error of −0.021 and −0.024 px,
  and (d) has 0.008, 0.008, −0.025 and −0.023. So 0.002 px of hidden error costs four times as much in the rays.
- The photometric centre has almost none of it. The [centre precision study](../../../docs/studies/center-precision.md) gives −1.2 to −1.7 at these blurs, towards the *sharper* side. Its blur
  spreads the same light from every board point. A tilted diffuse plane is foreshortened differently from each point of the aperture, and this moves a defocused marker by +σ∇σ relative to that study. A test confirms the +1 for the ink centroid
  (measured 0.99). That this explains the whole difference for the photometric fit was not tested.

### Wrong outputs

No wrong ID, no duplicate and no marker without an ID in any run. A centre more than 1 px off counts as a wrong position:

| Lens, blur | (a) | (b) | (c) | (d) | (e) | (f) | Markers of (c) | Share of visible markers found, (c) / (d) / (e) / (f) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mild, sharp | 1 | 1 | 0 | 0 | 0 | 0 | 69,303 | 75 / 82 / 75 / 85 % |
| mild, defocus | 6 | 2 | 0 | 0 | 0 | 0 | 70,627 | 76 / 83 / 77 / 86 % |
| strong, sharp | 10 | 10 | 8 | 0 | 0 | 0 | 63,667 | 61 / 70 / 62 / 77 % |
| strong, defocus | 9 | 9 | 5 | 0 | 0 | 0 | 64,585 | 62 / 71 / 63 / 79 % |

The 13 wrong positions of (c) are off by 2.3 to 3.1 px and have the right ID. They stay in the calibrations on own markers, where they raise the median centre RMS of (c) under the strong lens from 0.010 to 0.033 px in sharp images.
In 4 of the 12 strong, sharp sequences they are also among the common markers; the medians hide this. The fitted outline follows the outer edge on one side and cuts through the code band on the other.

## Limits

- The strong, sharp case is confirmed by a second implementation ([e08](../e08-replication/README.md)); the other three were not repeated.
- Synthetic images, one sensor, one focal length, one board and one marker size. The lens model of the calibration is the true one.
- The defocus is milder than in e05, where the same poses would reach blurs of 7 to 16 px. Its bias here is 0.002 px, in e05 0.024 to 0.027 px.
- The finite number of aperture samples adds noise. Two noise-free views rendered with 8 and with 16 samples per pixel axis differ by 0.005 to 0.007 px RMS per centre, but by at most 0.0003 px in the radial mean.
- The common markers leave out parts of the image that only the arms with a lens model reach. Why a quarter to a third of the visible markers is missing was not studied.
- (d) and (f) use one pass of detect, calibrate, detect.

## Reproduce

About an hour with four workers on a busy machine and 0.6 GB in `tools/out/e06`; every step takes `--reps first:end`, `--lens`, `--cond`, and `render` and `detect` skip what exists.

```sh
run=research/experiments/e06-image-calibration/run.py
.venv/bin/python $run render
.venv/bin/python $run detect
.venv/bin/python $run report    # sequences.csv, differences.csv, wrong.csv, blur_gradient.csv
.venv/bin/python $run control   # true_lens.csv
.venv/bin/python $run model     # the geometric model of the photometric pull
.venv/bin/python -m pytest -q research/experiments/e06-image-calibration
```
