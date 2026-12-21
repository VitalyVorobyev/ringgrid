# Math Appendix

The geometry behind the detector: ellipse fitting, robust estimation,
homographies, the projective centre of a ring, and the division distortion
model.

## Conics

A conic is the zero set of

```text
A x² + B xy + C y² + D x + E y + F = 0,
```

or in homogeneous coordinates `pᵀ Q p = 0` with `p = (x, y, 1)ᵀ` and the
symmetric matrix

```text
    ⎡ A    B/2  D/2 ⎤
Q = ⎢ B/2  C    E/2 ⎥
    ⎣ D/2  E/2  F   ⎦
```

It is an ellipse when `B² − 4AC < 0`. The detector reports ellipses in
geometric form `(cx, cy, a, b, angle)`: centre, semi-axes and the rotation of
the `a` axis. Under a homography `H` (points `p' = H p`) a conic maps to
`Q' = H⁻ᵀ Q H⁻¹`, so a circle on the board images as a conic, an ellipse for
any view that keeps the circle in front of the camera.

## Direct ellipse fit

For edge points `(xᵢ, yᵢ)`, the direct least-squares fit of Fitzgibbon, Pilu
and Fisher minimises the algebraic error `‖D a‖²`, where row `i` of the design
matrix `D` is `(xᵢ², xᵢyᵢ, yᵢ², xᵢ, yᵢ, 1)` and `a = (A, B, C, D, E, F)`,
subject to the ellipse constraint `4AC − B² = 1`:

```text
minimise  aᵀ S a   subject to  aᵀ C₀ a = 1,      S = Dᵀ D
```

with `C₀` the 6 × 6 matrix holding the constraint's quadratic form. The
solution is the generalised eigenvector `S a = λ C₀ a` with the one positive
eigenvalue; the constraint makes the result an ellipse whatever the data.

The implementation uses the numerically stable block form of Halíř and
Flusser: with `a = (a₁, a₂)`, `a₁ = (A, B, C)`, and `S` split into 3 × 3
blocks, `a₂ = −S₂₂⁻¹ S₂₁ a₁` and

```text
(S₁₁ − S₁₂ S₂₂⁻¹ S₂₁) a₁ = λ C₁ a₁,     C₁ = ⎡ 0  0  2 ⎤
                                             ⎢ 0 −1  0 ⎥
                                             ⎣ 2  0  0 ⎦
```

a 3 × 3 problem. Points are first shifted to their centroid and scaled to a
mean distance of √2; the conic is transformed back afterwards. At least six
points are required.

The fit residual of a point is its **Sampson distance**, the algebraic error
divided by the conic's gradient magnitude:

```text
d(p) = |pᵀ Q p| / ‖∇(pᵀ Q p)‖,    ∇ = (2Ax + By + D,  Bx + 2Cy + E)
```

a first-order approximation of the geometric distance, in pixels.

## RANSAC

The edge points of a ring include outliers (code-band edges, neighbouring
rings, glare). RANSAC repeats: draw a minimal sample (6 points for an
ellipse, 4 correspondences for a homography), fit a model, count the points
within a threshold. The model with the most inliers is refit to all its
inliers.

To find, with probability `p`, at least one all-inlier sample when a share `w`
of the data are inliers and a sample has `m` elements, it takes

```text
k = ⌈ log(1 − p) / log(1 − wᵐ) ⌉
```

iterations. The detector uses `p = 0.9999` and re-computes `k` from the best
inlier share found so far, so clean data stops early:

| inlier share `w` | ellipse (`m` = 6) | homography (`m` = 4) |
|---|---:|---:|
| 0.9 | 13 | 9 |
| 0.7 | 74 | 34 |
| 0.5 | 585 | 143 |
| 0.3 | 12 630 | 1 133 |

Ellipse RANSAC runs at least 20 and at most `max_iters` (200) iterations with
a 1.5 px Sampson threshold; the board homography at least 50 and at most 2000
iterations with a 5 px reprojection threshold, and stops as soon as more than
90 % of the correspondences are inliers. Both use fixed seeds, so results are
deterministic.

## Homography (DLT)

A homography `H` maps board points `b = (X, Y, 1)ᵀ` (mm) to image points
`x ∼ H b`. Each correspondence gives two linear equations in the nine entries
`h` of `H`, from `x × (H b) = 0`:

```text
⎡ 0ᵀ     −bᵀ     y·bᵀ ⎤
⎣ bᵀ      0ᵀ    −x·bᵀ ⎦ h = 0
```

Stacking `N ≥ 4` correspondences gives a `2N × 9` system `A h = 0`, solved as
the eigenvector of `AᵀA` with the smallest eigenvalue. Both point sets are
first Hartley-normalised (centroid to the origin, mean distance √2), which
makes the system well conditioned; `H` is then denormalised and scaled to
`H₃₃ = 1`. Exactly four correspondences are solved directly.

The error of a correspondence is its reprojection error in the image,
`‖x − π(H b)‖` with `π` the perspective division. The final homography is
refit from every identified marker.

## Projective centre recovery

**The bias.** The centre of an imaged circle is not the centre of its image
ellipse: perspective maps the circle's centre to a point offset towards the
vanishing line. The offset grows with tilt and with the marker's size in the
image, so the ellipse centre is a biased estimate of the projected centre.

**Two concentric circles fix it.** On the board, with the marker centre at the
origin, the inner and outer circles of radii `r₁ < r₂` are

```text
C₁ = diag(1, 1, −r₁²),    C₂ = diag(1, 1, −r₂²).
```

Their pencil `C₂ − λ C₁ = diag(1 − λ, 1 − λ, λ r₁² − r₂²)` is degenerate at:

- `λ = 1` (double): `diag(0, 0, r₁² − r₂²)`, the line at infinity counted
  twice;
- `λ = r₂² / r₁²`: `∝ diag(1, 1, 0)`, i.e. `x² + y² = 0`, the pair of
  isotropic lines through the centre. Its null vector is `(0, 0, 1)`: the
  centre.

In the image both conics map by `Qᵢ = H⁻ᵀ Cᵢ H⁻¹`, so
`Q₂ − λ Q₁ = H⁻ᵀ (C₂ − λ C₁) H⁻¹`: the pencil's eigenvalues are unchanged,
and the null vector of `Q₂ − λ Q₁` at the distinct eigenvalue is `H (0,0,1)ᵀ`,
the **projected centre**. No camera intrinsics are needed. Equivalently, the
projected centre is the pole of the vanishing line with respect to both
conics, so `Q₁ p` and `Q₂ p` are the same line.

**In practice** the fitted conics are noisy and scaled arbitrarily. The
detector normalises each to unit Frobenius norm, computes the eigenvalues of
`Q₂ Q₁⁻¹` (in general complex under noise), and for each eigenvalue forms
candidate centres as null vectors of `Q₂ − λ Q₁` (and the equivalent
`Q₁⁻¹ u` form). Each candidate is scored by

- how far `Q₁ p` and `Q₂ p` are from parallel,
  `‖Q₁p × Q₂p‖ / (‖Q₁p‖ ‖Q₂p‖)`;
- penalties for imaginary parts;
- with `use_expected_ratio`, the distance of `λ` from the value the target's
  radius ratio `k = r₁ / r₂` predicts, `min(|λ − k²|, |λ − 1/k²|)`, weighted by
  `ratio_penalty_weight`.

Candidates from the best-separated eigenvalue are preferred, then the lowest
score. The correction is rejected — the marker keeps its ellipse centre — when
the eigenvalues are not separated (`min_eig_separation`), the residual exceeds
`max_selected_residual` (0.25), or the centre moves more than
`max_correction_shift_px` (by default the marker's nominal diameter).

For measured ellipses the detector first balances the brightness at 32 pairs
of opposite points on each rim. Two translation updates use the local slope
of each edge. Samples are taken on the paper side to reduce interference
from the code band. Both rims need sufficient support in two dimensions.
If either update is unreliable, the solver uses the original ellipses.

With balanced rims, the detector blends the conic solution toward the
midpoint of the two adjusted ellipse centres as the edge width grows
relative to the hole. This reduces sensitivity to unequal edge errors.
This seed can retain perspective bias because the two ellipse centres
move in the same direction under tilt.

**Joint fit after board detection.** The default estimator uses the board
homography to compute the vanishing line `l = H⁻ᵀ (0,0,1)ᵀ`. For each measured
ellipse with centre `e` and axis matrix `A = R diag(a,b)`, its pole is

```text
p = e − A Aᵀ l.xy / (l · [e,1]).
```

Holding the axes and this offset fixed, the detector solves for one physical
centre `p` using 48 opposing sample pairs per rim. It samples along the
ellipse normals on the paper side. A shared illumination gradient accounts
for brightness differences across the patch. The fit reduces its influence
when the estimated ramp is small relative to the edge slopes.

In the presence of a smooth residual
warp it also corrects the displacement common to opposite samples using
local curvature estimated from board residuals. The board supplies geometry.
The pixels of each ring determine its centre.

The fit runs in the homography's frame and samples the original image
through the pixel mapper when needed. Missing geometry, insufficient edge
support or an unstable solution leaves the seed in place. The detector
refits the homography after centre updates. Reported ellipses keep their
original fits. The optional [photometric fit](photometric.md) starts from
the same seed and fits the printed pattern over the entire patch.

## Division distortion model

Self-undistort models lens distortion with one parameter `λ` about the image
centre `c`:

```text
x_u = c + (x_d − c) / (1 + λ r²),     r = ‖x_d − c‖.
```

`λ < 0` undoes barrel distortion, `λ > 0` pincushion, `λ = 0` is the
identity. The forward map (undistorted → distorted) has no closed form and is
computed by fixed-point iteration,

```text
x_d ← c + (x_u − c) · (1 + λ ‖x_d − c‖²),
```

starting from `x_d = x_u`; it converges in a few iterations for the small `λ`
of real lenses (`|λ| r² ≪ 1`). The detector searches `λ` in `lambda_range`
(±8 × 10⁻⁷ by default, enough for `|λ| r²` up to about 0.16 at 450 px from the
centre). λ is per pixel², so it depends on the image resolution.

The radial-tangential model of `CameraModel` (Brown–Conrady) works on
normalised coordinates `(x, y) = ((u − cx)/fx, (v − cy)/fy)`:

```text
x_d = x (1 + k₁r² + k₂r⁴ + k₃r⁶) + 2p₁xy + p₂(r² + 2x²)
y_d = y (1 + k₁r² + k₂r⁴ + k₃r⁶) + p₁(r² + 2y²) + 2p₂xy
```

and is inverted by fixed-point iteration.
