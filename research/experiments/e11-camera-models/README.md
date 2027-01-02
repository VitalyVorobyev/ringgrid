# e11: Does the hiding of a bias depend on the camera model?

Claim: C1
Status: diagnostic
Commit: 4d7c014e

## Question

[e05](../e05-hidden-bias/README.md) shows with one camera model that a calibration hides the centre biases of perspective, lens distortion and defocus, and that they harm the
rays far more than noise. Is this also true for a tilted sensor, and for a lens model with more or fewer parameters?

## Answer

**No. The effect is general over these cameras: no tilted sensor and no richer lens model exposes a bias.** All 90 cells of A, B and C hold (15 cases, 2 lenses, 3 biases).

| | Lowest hidden share | Ray error, times white noise | Ranking wrong |
|---|---:|---:|---:|
| A baseline of e05 | 98.1 % | 10 to 33 | 40 of 40 |
| B tilted sensor, tilt fitted or known | 96.5 % | 10 to 38 | 480 of 480 |
| C k3 added | 98.1 % | 9 to 27 | 40 of 40 |
| C k4 to k6 added | 98.1 % | 8 to 27 | 40 of 40 |
| D principal point known, or one focal length | 98.1 % | 10 to 30 | 80 of 80 |
| D k2 left out | 97.9 % | 10 to 32 | 20 of 20 mild, 14 of 20 strong |

Medians over 20 sequences. Ranking counts calibrations; all cases share the same 20 pose sequences per lens, so they are not independent.

- **Tilt** exposes a little of the defocus bias, no more: under the strong lens its hidden share falls from 98.1 % to 96.5 % at 10° about both axes. Knowing the tilt does not help.
- **A richer lens model hides no more and no less** (within 0.1 %), and the biases do the same harm. Only noise does more: k4 to k6 raise its ray error from 0.006 to 0.011 px under the strong lens, which is why the ratio falls.
- **Fewer parameters do not help either.** Without k2 the error of the model is far larger than the bias, but the bias adds the same ray error as with the right model.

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

## Result

Hidden share / ray error RMS in px / ratio to white noise, every field at 0.05 px RMS. *Condition*: of the camera Jacobian with scaled columns, poses eliminated. The other tilts, the intervals and the verdicts are in `cases.csv`, the ranking in `ranking.csv`.

| Lens | Case | Perspective | Distortion | Defocus | White noise, px | Condition |
|---|---|---:|---:|---:|---:|---:|
| mild | A baseline | 99.9 % / 0.060 / 10 | 99.2 % / 0.101 / 16 | 99.8 % / 0.176 / 28 | 0.0062 | 13 |
| mild | B 2°, two axes, tilt free | 99.9 % / 0.060 / 10 | 99.2 % / 0.101 / 17 | 99.7 % / 0.175 / 30 | 0.0059 | 610 |
| mild | B 5°, two axes, tilt free | 99.9 % / 0.057 / 13 | 99.2 % / 0.099 / 22 | 99.5 % / 0.167 / 38 | 0.0044 | 701 |
| mild | B 10°, one axis, tilt free | 99.9 % / 0.055 / 10 | 99.1 % / 0.098 / 17 | 99.3 % / 0.171 / 30 | 0.0056 | 788 |
| mild | B 10°, one axis, tilt known | 99.9 % / 0.055 / 10 | 99.1 % / 0.098 / 17 | 99.3 % / 0.171 / 30 | 0.0058 | 14 |
| mild | B 10°, two axes, tilt free | 99.9 % / 0.049 / 11 | 99.1 % / 0.096 / 22 | 98.7 % / 0.162 / 37 | 0.0044 | 857 |
| mild | B 10°, two axes, tilt known | 99.9 % / 0.048 / 11 | 99.1 % / 0.093 / 20 | 98.3 % / 0.156 / 34 | 0.0046 | 14 |
| mild | C k3 added | 99.9 % / 0.060 / 9 | 99.2 % / 0.101 / 16 | 99.8 % / 0.176 / 27 | 0.0065 | 41 |
| mild | C k4 to k6 added | 99.9 % / 0.060 / 9 | 99.1 % / 0.101 / 15 | 99.8 % / 0.176 / 27 | 0.0066 | 3·10⁷ |
| mild | D principal point known | 99.9 % / 0.060 / 10 | 99.1 % / 0.099 / 16 | 99.8 % / 0.176 / 29 | 0.0061 | 13 |
| mild | D one focal length | 99.9 % / 0.060 / 10 | 99.2 % / 0.101 / 16 | 99.8 % / 0.176 / 28 | 0.0062 | 7 |
| mild | D k2 left out | 99.9 % / 0.060 / 10 | 99.2 % / 0.101 / 18 | 99.8 % / 0.176 / 31 | 0.0057 | 12 |
| strong | A baseline | 99.7 % / 0.093 / 14 | 98.9 % / 0.119 / 19 | 98.1 % / 0.209 / 32 | 0.0064 | 14 |
| strong | B 2°, two axes, tilt free | 99.7 % / 0.091 / 13 | 99.0 % / 0.118 / 17 | 98.2 % / 0.209 / 31 | 0.0068 | 42 |
| strong | B 5°, two axes, tilt free | 99.7 % / 0.083 / 12 | 98.9 % / 0.115 / 16 | 98.1 % / 0.203 / 28 | 0.0072 | 48 |
| strong | B 10°, one axis, tilt free | 99.8 % / 0.082 / 10 | 98.9 % / 0.116 / 15 | 97.7 % / 0.204 / 26 | 0.0078 | 57 |
| strong | B 10°, one axis, tilt known | 99.7 % / 0.082 / 11 | 98.9 % / 0.116 / 16 | 97.6 % / 0.206 / 28 | 0.0073 | 14 |
| strong | B 10°, two axes, tilt free | 99.8 % / 0.071 / 11 | 98.8 % / 0.108 / 17 | 96.7 % / 0.181 / 28 | 0.0064 | 65 |
| strong | B 10°, two axes, tilt known | 99.8 % / 0.071 / 10 | 98.8 % / 0.107 / 15 | 96.5 % / 0.177 / 25 | 0.0070 | 15 |
| strong | C k3 added | 99.7 % / 0.093 / 12 | 98.9 % / 0.119 / 15 | 98.1 % / 0.209 / 27 | 0.0078 | 38 |
| strong | C k4 to k6 added | 99.7 % / 0.093 / 8 | 98.9 % / 0.119 / 11 | 98.1 % / 0.209 / 19 | 0.0113 | 2·10⁵ |
| strong | D principal point known | 99.7 % / 0.092 / 13 | 98.9 % / 0.116 / 17 | 98.1 % / 0.208 / 30 | 0.0069 | 13 |
| strong | D one focal length | 99.7 % / 0.093 / 13 | 98.9 % / 0.119 / 17 | 98.1 % / 0.210 / 30 | 0.0069 | 8 |
| strong | D k2 left out | 99.6 % / 0.093 / 14 | 98.9 % / 0.118 / 18 | 97.9 % / 0.211 / 32 | 0.0065 | 12 |

- **Case A** repeats the 40 sequences it shares with e05 to 5·10⁻⁶, the rounding of its table.
- **Closest to a limit:** the ratio for perspective at 10° about two axes, tilt fitted, mild lens: 11, interval 5.1 to 13.9. The ratio intervals are wide because each sequence has one draw of white noise. The lowest end of a hidden interval is 95.5 %.
- **Ranking**, medians: biased points have 0.0041 (mild) and 0.0044 px (strong) reprojection error, unbiased ones 0.0058 px. Their ray errors are 0.008 to 0.009 and 0.033 to 0.038 px against 0.0005 to 0.0010 px.
- **First order against the full calibration.** For the biases they agree within 0.5 % in every sequence, except with a fitted tilt of 10° about two axes under the mild lens (2.6 %). For white noise they differ by up to 9 % with a fitted tilt and by more than that with k4 to k6, where the parameters move too far for a linear prediction. The prediction is linear in the rays too; this was changed after a pilot of one sequence, before the main run.
- **k2 left out.** The model alone gives 0.060 px reprojection and 0.15 px ray error (mild), 0.58 and 2.8 px (strong). Against that the two point sets of the ranking differ by 0.0001 px or less in median reprojection error, so it says almost nothing.

### What the data barely determine

Nothing is regularised; weak parameters are left weak.

- **Tilt and principal point.** With 0.05 px noise and the tilt fitted, the principal point has a standard error of 1.7 to 2.9 px and the tilt 0.08 to 0.14° under the mild lens; with the tilt known the principal point has 0.02 px. Under the strong lens it is 0.13 to 0.20 px and 0.006 to 0.009°.
  Only the lens distortion tells the two apart. The rays hardly notice: their median error from white noise differs by at most 13 % between tilt fitted and known, in either direction. A bias moves this pair too: defocus at 10° about two axes, mild lens, shifts the principal point by 5 px and the tilt by 0.2°.
- **k4 to k6.** For a lens with k1 and k2 only, k1 to k6 together are exactly degenerate (a common factor cancels; there is a test), so k3 is left out of this case. What remains is still almost degenerate, above all for the mild lens: the last step of some calibrations would still move the rays, by up to 0.0017 px for white noise, 0.0003 px
  for a bias and 0.004 px in the ranking. A least-squares solver that does not square the condition, tried on 4 sequences per lens with the distortion pull and with white noise (script not kept), gives the same ray errors within 2 %. It ends at values such as k4 = −38: the fitted lens then has a pole inside the image that the numerator almost cancels. The ray error is taken on a grid and can miss it.

## Limits

- Exact points with added fields, no images. Whether a detector has these biases behind a tilted sensor is not shown.
- The defocus field is that of e05, a camera focused on a plane at constant depth. A real tilted sensor also tilts the plane in focus. On paper the blur then stays affine in the image of each view, so the argument of [C1](../../questions/c1-hidden-bias.md#why) still holds; not run.
- In C the true lens has only k1 and k2. A lens that needs k3 to k6 was not tried, nor were thin-prism terms, fisheye models or several cameras.
- Known parameters are known exactly. One sensor size, focal length and board. Calibrations start at the true camera.

## Reproduce

About 20 minutes with two workers on a busy machine, 2 MB in `tools/out/e11`:

```sh
.venv/bin/python research/experiments/e11-camera-models/camera_models.py run
.venv/bin/python -m pytest -q research/experiments/e11-camera-models
```

`report` instead of `run` makes the tables again.
