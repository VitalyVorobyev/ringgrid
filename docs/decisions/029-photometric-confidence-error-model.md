# ADR-029: Error model and confidence of a photometric centre

**Context.** Consumers weight photometric centres by their reported error and cut them by confidence. The fit's
covariance alone is not enough. Sharp centres on real captures scatter 2.5× (coded) and 1.6× (plain) more than
it states, by about 0.0017 R per axis, with no identified cause. A blur gradient moves the centre towards the
sharper side, common to the whole marker and so invisible to the covariance. Evidence:
[centre precision](../studies/center-precision.md).

**Decision.**

1. **Covariance floor.** `cov` includes `(center_floor_rel · R)²` per axis (default 0.0015, `R` the outer
   radius). Set it to 0 for synthetic images or a precision target.
2. **The blur-gradient error is reported, not applied**: `systematic_px` is `b = κ(σ/R) σ ∇σ`, with `∇σ` from
   the neighbouring fits (`None` with fewer than 4). `error_cov()` is `cov + b bᵀ`; weight by it.
3. **`κ` is a conservative envelope** over target kinds and PSF forms, measured against the stage's own σ.
   With it the total has χ²/dof ≤ 1.78 on all 206 synthetic gradient cells.
4. **Fits with σ > 0.25 R are rejected** (`TooBlurred`): there σ itself is misestimated (+18 to +41 % at
   0.375 R) and centres are 0.3–0.7 px off at a stated 0.16 px.
5. **Confidence uses the predicted precision** `1/(1 + σ_eff / 0.03 px)`, `σ_eff` from `error_cov()`, times
   evidence, outer fit and border distance. Rim coverage, inner agreement and edge sharpness describe the edge
   sampler and are left out. The factor reaches the default `min_confidence` at a ~1 px predicted error.

**Rejected.**

- Correct the centre by `b`: `κ` differs by 2× and more between PSF forms and target kinds, and a calibration
  absorbs most of the bias anyway.
- Release centres beyond 0.25 R with an inflated covariance: the inflation would be invented.
- A capture-wide σ² field for `∇σ`: no gain on synthetic linear gradients; on the real capture a worse χ²/dof for
  coded markers above σ 3 px (5.4 / 15 against 4.9 / 11).
- Fix the floor at its source: it is neither in the fit nor in the print (under 6 % is shared by one marker
  across six cameras).
- Inflate the covariance by a fitted factor: does not change the ranking, and would tune to one display.
- Fit `κ` and the bias coefficient together: worse held-out ranking, dominated by a few large errors.
- A 0.1 px precision scale: the factor sits at 0.93–0.99 for nearly every centre and ranks nothing.
- The squared fall-off `1/(1 + (σ/s)²)`: ranks alike (AUC 0.922 vs 0.917) but drops 5.3 % of the real rtv3d
  centres (σ ≈ 0.1–0.2 px) at the default floor, against 0.24 %.
- Model display or lens geometry in the confidence: not a property of a centre estimate.

**Consequences.**

- Near the limit (σ/R 0.2–0.25) the real bias is 1.3–5× the bound (ALGO-026); consumers can cut σ/R > 0.2.
- On filled-footprint cells ([ADR-030](030-sparse-coded-targets.md)) `systematic_px` alone understates the bias.
- A `TooBlurred` marker keeps its edge-fitted centre and may then fall below `min_confidence` (2 % of coded and
  12 % of plain markers on the focus-gradient capture).
- `b` varies smoothly over the image, so errors of neighbouring markers are correlated.
