# ADR-022: Photometric centre refinement under defocus blur

**Context.** Edge-based centres degrade under blur: on synthetic 33 px markers at contrast 80 the
projective RMS grows from 0.019 px at blur 0.8 to 0.165 px at blur 3.0. Blurred code sectors move each
ray's edge point by an amount that depends on the neighbouring sector's bit. Evidence:
[centre precision](../studies/center-precision.md).

**Decision.** `CircleRefinementMethod::Photometric` (opt-in) re-fits every marker that has a board cell
and a homography, as the pipeline's last stage, with a model of the blurred printed pattern; the final
homography is then refit.

- **One model, chosen per cell** from the target definition: the coded marker on a cell with an ID, the
  filled footprint elsewhere ([ADR-030](030-sparse-coded-targets.md)), plus neighbours and origin dots
  in reach. A marker whose ID is not its cell's is not fitted.
- **Plain markers keep the homography's rotation.** A plain annulus looks the same rotated; with the
  local 2×2 matrix fully free, the solver creeps along that flat valley and drags the centre.
- **A known lens bends the marker.** The marker's local map is a homography plus a fixed remainder with
  the second- and third-order terms of the lens there, and no new free parameter. With the homography
  alone the centre was pulled towards the image centre by an amount that grows with the squared marker
  size and that a calibration hides.
- **Print radii are estimated per image**, because boards are not printed at nominal stroke width. The
  consensus is an unweighted mean after an outlier cut: precision weights favour thick-stroke fits.
- **The covariance is a sandwich with a fitted noise autocovariance.** Under noise correlated over ~1 px
  the inverse Fisher information gives only 0.29–0.38× the true scatter.
- **A rejected fit keeps the previous centre**, and `center_source` says which estimator produced each
  centre. Gates: convergence, shift, σ, contrast, residual, saturation.

**Rejected.**

- Iterated ray sampling with a sub-pixel edge: keeps the code-dependent shift.
- Rendering plus convolution: ten times slower, for a bias already below 0.03 px at blur 4 px.
- Quadratic paper level by default: costs precision on clean markers; a cubic retry covers glare halos.
- On by default: about 2.5–6 ms per fit at a 20 px outer radius, 10–26 ms at 45 px.
- Separate models per target kind: one derived pattern covers all.
- Isotropic PSF only: it is a special case of the anisotropic one.
- Tapered-ACF covariance: ill-conditioned. Cross-product HAC: 0.74 of the scatter on correlated noise.
- Holding a plain marker's rotation by more iterations, a looser convergence test or a stiff prior:
  slower, or accepts centres still moving.
- A blur gradient per marker (two more parameters): removes about 90 % of the synthetic bias, but the
  calibrated residual of six tilted-focus cameras does not move; calibration absorbs 92 % of the bias.
- A second pass with the gradient fixed: leaves 0.46 of the one-σ bias against 0.50 for the simple law,
  at 2.1–2.3× the time.
- Print radii pooled over captures: no centre gain, equal or larger blur drift on sharp real controls.
- The projectively corrected ink moment: same gradient bias as the fit (−0.029 vs −0.028 px), more blur
  drift, fewer markers. Kept as a `study` comparator.

**Consequences.**

- The covariance does not contain a bias common to the whole marker
  ([ADR-029](029-photometric-confidence-error-model.md)). On coded markers under anisotropic or disc
  PSFs it is conservative (1.4–2.1× the scatter).
- The blur covariance is valid for differences between markers of one image: with estimated print radii
  all markers share a further σ offset it does not include.
- On an unanchored plain board, undetected neighbours and origin dots are not modelled.
