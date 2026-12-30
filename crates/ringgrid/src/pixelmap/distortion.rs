use super::PixelMapper;
use serde::{Deserialize, Serialize};

/// Single-parameter division distortion model.
///
/// Maps distorted (observed) pixel coordinates to undistorted coordinates:
///
/// ```text
/// x_u = cx + (x_d - cx) / (1 + λ · r²)
/// y_u = cy + (y_d - cy) / (1 + λ · r²)
/// ```
///
/// where `r² = (x_d - cx)² + (y_d - cy)²`.
///
/// - `λ < 0` → barrel distortion (most common in wide-angle lenses)
/// - `λ > 0` → pincushion distortion
/// - `λ = 0` → identity (no distortion)
///
/// The model is defined for `|λ| · r² < 1`. There the barrel denominator
/// reaches zero, or the pincushion map folds back onto points it already
/// covers; points beyond map to `None`.
///
/// Implements [`PixelMapper`] for use with
/// [`Detector::detect_with_mapper`](crate::Detector::detect_with_mapper).
/// Also used internally by the self-undistort estimator.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DivisionModel {
    /// Distortion parameter.
    pub lambda: f64,
    /// Distortion center x (pixels).
    pub cx: f64,
    /// Distortion center y (pixels).
    pub cy: f64,
}

impl DivisionModel {
    /// Create a division model with explicit parameters.
    #[must_use]
    pub fn new(lambda: f64, cx: f64, cy: f64) -> Self {
        Self { lambda, cx, cy }
    }

    /// Create a division model centered on the image.
    #[must_use]
    pub fn centered(lambda: f64, width: u32, height: u32) -> Self {
        Self {
            lambda,
            cx: width as f64 / 2.0,
            cy: height as f64 / 2.0,
        }
    }

    /// Identity model (zero distortion) centered on the image.
    #[must_use]
    pub fn identity(width: u32, height: u32) -> Self {
        Self::centered(0.0, width, height)
    }

    /// Undistort a single point; `None` outside the model's domain,
    /// `|λ| · r² < 1`.
    pub fn undistort_point(&self, distorted_xy: [f64; 2]) -> Option<[f64; 2]> {
        let dx = distorted_xy[0] - self.cx;
        let dy = distorted_xy[1] - self.cy;
        let bend = self.lambda * (dx * dx + dy * dy);
        // Also `None` for a NaN.
        if bend.is_nan() || bend.abs() >= 1.0 {
            return None;
        }
        let scale = 1.0 / (1.0 + bend);
        Some([self.cx + dx * scale, self.cy + dy * scale])
    }

    /// Distort a point (inverse mapping: undistorted → distorted).
    ///
    /// `None` where no distorted point maps to it: beyond radius
    /// `1 / (2·√λ)` for pincushion distortion (`λ > 0`).
    pub fn distort_point(&self, undistorted_xy: [f64; 2]) -> Option<[f64; 2]> {
        let ux = undistorted_xy[0] - self.cx;
        let uy = undistorted_xy[1] - self.cy;
        // `r_d = r_u · (1 + λ r_d²)`: the root that is `r_u` at `λ = 0`.
        let discriminant = 1.0 - 4.0 * self.lambda * (ux * ux + uy * uy);
        if !(0.0..f64::INFINITY).contains(&discriminant) {
            return None;
        }
        let scale = 2.0 / (1.0 + discriminant.sqrt());
        Some([self.cx + ux * scale, self.cy + uy * scale])
    }

    /// Undistort a batch of points; `None` when any of them is outside the
    /// model's domain.
    pub fn undistort_points(&self, points: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
        points.iter().map(|p| self.undistort_point(*p)).collect()
    }
}

impl PixelMapper for DivisionModel {
    fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.undistort_point(image_xy)
    }

    fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
        self.distort_point(working_xy)
    }
}

/// Brown-Conrady radial-tangential distortion coefficients.
///
/// The distortion model applied to normalized (pinhole) coordinates `(x, y)`:
///
/// ```text
/// r² = x² + y²
/// x_d = x · (1 + k1·r² + k2·r⁴ + k3·r⁶) + 2·p1·x·y + p2·(r² + 2·x²)
/// y_d = y · (1 + k1·r² + k2·r⁴ + k3·r⁶) + p1·(r² + 2·y²) + 2·p2·x·y
/// ```
///
/// Used as a component of [`CameraModel`](super::CameraModel). In JSON a
/// coefficient that is left out is zero, and one this model does not have
/// (`k4`, for example) is an error.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct RadialTangentialDistortion {
    /// Radial coefficient k1.
    pub k1: f64,
    /// Radial coefficient k2.
    pub k2: f64,
    /// Tangential coefficient p1.
    pub p1: f64,
    /// Tangential coefficient p2.
    pub p2: f64,
    /// Radial coefficient k3.
    pub k3: f64,
}

impl Default for RadialTangentialDistortion {
    fn default() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }
}

impl RadialTangentialDistortion {
    /// Apply the distortion formula to normalized coordinates.
    ///
    /// This is the formula alone. It has a value everywhere, also beyond the
    /// radius where a strong barrel lens folds back and the value is the
    /// image of a nearer point; [`CameraModel`](super::CameraModel) returns
    /// `None` there.
    pub fn distort_normalized(self, normalized_xy: [f64; 2]) -> [f64; 2] {
        let x = normalized_xy[0];
        let y = normalized_xy[1];
        let r2 = x * x + y * y;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
        let x_tan = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let y_tan = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        [x * radial + x_tan, y * radial + y_tan]
    }

    /// Jacobian of [`distort_normalized`](Self::distort_normalized),
    /// `[[a, b], [b, c]]` as `[a, b, c]`: the distortion is a gradient field,
    /// so it is symmetric.
    fn jacobian(&self, [x, y]: [f64; 2]) -> [f64; 3] {
        let s = x * x + y * y;
        let radial = 1.0 + s * (self.k1 + s * (self.k2 + s * self.k3));
        let slope = 2.0 * (self.k1 + s * (2.0 * self.k2 + s * 3.0 * self.k3));
        [
            radial + x * x * slope + 2.0 * self.p1 * y + 6.0 * self.p2 * x,
            x * y * slope + 2.0 * self.p1 * x + 2.0 * self.p2 * y,
            radial + y * y * slope + 6.0 * self.p1 * y + 2.0 * self.p2 * x,
        ]
    }

    /// Whether the lens is still one-to-one at a normalized undistorted point:
    /// the distorted radius grows all the way from the centre out to it, and
    /// the map does not flip there. False for a NaN.
    pub(super) fn is_before_fold(&self, xy: [f64; 2]) -> bool {
        let s = xy[0] * xy[0] + xy[1] * xy[1];
        // Every eigenvalue of the Jacobian, here and nearer to the centre, is
        // at least 1 minus this bound. It settles every point of an ordinary
        // lens; mapping is per sample, so it has to be cheap.
        let bound = s * (3.0 * self.k1.abs() + s * (5.0 * self.k2.abs() + s * 7.0 * self.k3.abs()))
            + 8.0 * (self.p1.abs() + self.p2.abs()) * s.sqrt();
        if bound < 1.0 {
            return true;
        }
        // d(r_d)/dr as a polynomial in s = r², over [0, s]: positive at the
        // end and at every stationary point in between.
        let growth = |s: f64| 1.0 + s * (3.0 * self.k1 + s * (5.0 * self.k2 + s * 7.0 * self.k3));
        let grows_throughout = growth(s) > 0.0
            && quadratic_roots(21.0 * self.k3, 10.0 * self.k2, 3.0 * self.k1)
                .into_iter()
                .filter(|root| (0.0..s).contains(root))
                .all(|root| growth(root) > 0.0);
        let [a, b, c] = self.jacobian(xy);
        grows_throughout && a > 0.0 && a * c - b * b > 0.0
    }

    /// Undistorted point whose distortion is `distorted_xy` (normalized
    /// coordinates), on the near side of the fold; `None` when there is none.
    ///
    /// Fixed-point iteration first: it converges to machine precision for an
    /// ordinary lens. Its result counts only once it re-distorts onto the
    /// input to `tolerance`; where the iteration is slow (near the fold) or
    /// diverges (strong pincushion), Newton steps finish the job.
    pub(super) fn undistort_normalized(
        &self,
        distorted_xy: [f64; 2],
        cfg: UndistortConfig,
        tolerance: f64,
    ) -> Option<[f64; 2]> {
        let residual_at = |p: [f64; 2]| {
            let d = self.distort_normalized(p);
            [distorted_xy[0] - d[0], distorted_xy[1] - d[1]]
        };
        let norm = |v: [f64; 2]| (v[0] * v[0] + v[1] * v[1]).sqrt();

        let mut p = self.fixed_point_inverse(distorted_xy, cfg);
        // Newton needs a start on the near side. The centre is, unless a
        // coefficient is not finite.
        for _ in 0..START_MAX_HALVINGS {
            if self.is_before_fold(p) {
                break;
            }
            p = [0.5 * p[0], 0.5 * p[1]];
        }
        if !self.is_before_fold(p) {
            p = [0.0; 2];
        }
        let mut residual = residual_at(p);
        for _ in 0..NEWTON_MAX_STEPS {
            if norm(residual) <= tolerance {
                return Some(p);
            }
            let [a, b, c] = self.jacobian(p);
            let det = a * c - b * b;
            let mut step = [
                (c * residual[0] - b * residual[1]) / det,
                (a * residual[1] - b * residual[0]) / det,
            ];
            // Halve a step that crosses the fold or overshoots. Beyond the
            // largest image radius no step helps for long: there is no
            // solution.
            let mut halvings = 0;
            (p, residual) = loop {
                let next = [p[0] + step[0], p[1] + step[1]];
                let next_residual = residual_at(next);
                if self.is_before_fold(next) && norm(next_residual) < norm(residual) {
                    break (next, next_residual);
                }
                halvings += 1;
                if halvings > NEWTON_MAX_HALVINGS {
                    return None;
                }
                step = [0.5 * step[0], 0.5 * step[1]];
            };
        }
        (norm(residual) <= tolerance).then_some(p)
    }

    /// Fixed-point iterate of the inverse, or the starting point when the
    /// iteration diverges. Not checked to be a solution.
    fn fixed_point_inverse(&self, xd: [f64; 2], cfg: UndistortConfig) -> [f64; 2] {
        let [mut x, mut y] = xd;
        for _ in 0..cfg.max_iters.max(1) {
            let r2 = x * x + y * y;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6;
            let dx_tan = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
            let dy_tan = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
            let x_next = (xd[0] - dx_tan) / radial;
            let y_next = (xd[1] - dy_tan) / radial;
            if !x_next.is_finite() || !y_next.is_finite() {
                return xd;
            }
            let (dx, dy) = (x_next - x, y_next - y);
            (x, y) = (x_next, y_next);
            if (dx * dx + dy * dy).sqrt() <= cfg.eps.max(0.0) {
                break;
            }
        }
        [x, y]
    }
}

/// Newton steps of the distortion inverse. They converge quadratically, at
/// worst (at the fold itself, a double root) by one bit each.
const NEWTON_MAX_STEPS: usize = 40;
const NEWTON_MAX_HALVINGS: usize = 8;
const START_MAX_HALVINGS: usize = 10;

/// Real roots of `a·s² + b·s + c`, lower-degree cases included; NaN where a
/// root does not exist.
fn quadratic_roots(a: f64, b: f64, c: f64) -> [f64; 2] {
    // The numerically stable pair: neither subtracts nearly equal numbers.
    let q = -0.5 * (b + (b * b - 4.0 * a * c).sqrt().copysign(b));
    [q / a, c / q]
}

/// Settings of the iterative undistortion
/// ([`CameraModel::undistort_pixel_with`](super::CameraModel::undistort_pixel_with)).
///
/// They control the fixed-point iteration, which settles ordinary lenses. A
/// point it leaves unsolved is finished with Newton steps, so a low iteration
/// limit costs time, not accuracy.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct UndistortConfig {
    /// Maximum fixed-point iterations; at least one is run.
    pub max_iters: usize,
    /// Stop when the update of the normalized coordinates is below this norm.
    pub eps: f64,
}

impl Default for UndistortConfig {
    fn default() -> Self {
        Self {
            max_iters: 15,
            eps: 1e-12,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIRECTIONS: [f64; 5] = [0.0, 0.7, 2.0, 3.9, 5.5];

    /// Image → working → image returns to the start over the whole domain
    /// `|λ|·r² < 1`, for barrel and pincushion lenses.
    #[test]
    fn division_model_round_trips_over_its_whole_domain() {
        for lambda in [-5e-7, -2e-6, -1e-5, 5e-7, 1e-5] {
            let model = DivisionModel::new(lambda, 960.0, 540.0);
            let r_max = 1.0 / f64::sqrt(lambda.abs());
            for angle in DIRECTIONS {
                for r in [0.0, 0.1, 0.5, 0.78, 0.95, 0.999]
                    .map(|f| f * r_max)
                    .into_iter()
                    .chain((lambda.abs() <= 5e-7).then_some(1100.0))
                {
                    let image = [960.0 + r * angle.cos(), 540.0 + r * angle.sin()];
                    let working = model.image_to_working_pixel(image).expect("in domain");
                    let back = model.working_to_image_pixel(working).expect("maps back");
                    let err = (back[0] - image[0]).hypot(back[1] - image[1]);
                    assert!(err < 1e-7, "λ = {lambda:e}, r = {r}: {err} px");
                }
            }
        }
    }

    /// Outside the domain there is no point to return: the pincushion map has
    /// folded back, the barrel denominator is zero or negative.
    #[test]
    fn division_model_maps_nothing_outside_its_domain() {
        for lambda in [-5e-7, 5e-7] {
            let model = DivisionModel::new(lambda, 0.0, 0.0);
            let r_max = 1.0 / f64::sqrt(5e-7);
            for angle in DIRECTIONS {
                let at = |r: f64| [r * angle.cos(), r * angle.sin()];
                assert!(model.image_to_working_pixel(at(0.9999 * r_max)).is_some());
                for f in [1.0001, 1.1, 3.0] {
                    assert_eq!(
                        model.image_to_working_pixel(at(f * r_max)),
                        None,
                        "λ = {lambda:e}, {f} of the domain radius"
                    );
                }
            }
        }
        // Pincushion: the farthest working point is at 1 / (2·sqrt(λ)).
        let model = DivisionModel::new(5e-7, 0.0, 0.0);
        let edge = 0.5 / f64::sqrt(5e-7);
        assert!(model.working_to_image_pixel([0.9999 * edge, 0.0]).is_some());
        assert_eq!(model.working_to_image_pixel([1.0001 * edge, 0.0]), None);
        assert_eq!(model.image_to_working_pixel([f64::NAN, 0.0]), None);
    }
}
