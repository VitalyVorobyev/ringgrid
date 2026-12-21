//! Fit one physical centre to the two rim intensity profiles, in the
//! homography's pixel frame. The board supplies perspective, not position.
use super::edge_sample::DistortionAwareSampler;
use crate::conic::Ellipse;
use nalgebra::{Matrix2, Vector2, Vector3};

const PAIRS: usize = 48;
type Point = Vector2<f64>;

/// Coefficients of dx², dx dy and dy² in the local pixel displacement.
pub(crate) type Curvature = [Point; 3];

/// Geometry shared by all rings in one view.
pub(crate) struct View {
    line: Vector3<f64>,
    directions: [Point; PAIRS],
}

impl View {
    pub(crate) fn new(h: [[f64; 3]; 3]) -> Option<Self> {
        let map = nalgebra::Matrix3::from_fn(|r, c| h[r][c]);
        // H^-T (0,0,1) is the line at infinity of the target plane.
        let line = map.try_inverse()?.row(2).transpose();
        if !line.iter().all(|v| v.is_finite()) {
            return None;
        }
        let directions = std::array::from_fn(|i| {
            let (s, c) = (std::f64::consts::PI * i as f64 / PAIRS as f64).sin_cos();
            Point::new(c, s)
        });
        Some(Self { line, directions })
    }

    /// The pole of the plane's vanishing line is the physical centre.
    /// For an ellipse with centre e and shape S = A Aᵀ, this pole is
    /// e − S l.xy / (l · [e,1]). Evaluate the small offset at the fitted e.
    fn rim(
        &self,
        ellipse: &Ellipse,
        polarity: f64,
        offset: f64,
        warp: Curvature,
    ) -> Option<[Pair; PAIRS]> {
        let (s, c) = ellipse.angle.sin_cos();
        let axes = Matrix2::new(c * ellipse.a, -s * ellipse.b, s * ellipse.a, c * ellipse.b);
        let normals = axes.try_inverse()?.transpose();
        let denom = self.line.dot(&Vector3::new(ellipse.cx, ellipse.cy, 1.));
        let shift = axes * (axes.transpose() * self.line.xy()) / denom;
        if !shift.norm().is_finite() || shift.norm() > 0.2 * ellipse.b {
            return None;
        }
        Some(self.directions.map(|t| {
            let r = axes * t;
            let n = (normals * t).normalize();
            // The even part of the local warp moves both sides the same way.
            let delta = warp[0] * r.x.powi(2) + warp[1] * (r.x * r.y) + warp[2] * r.y.powi(2);
            let v = r + polarity * offset * n;
            Pair {
                shift: shift + delta,
                near: v - 0.5 * n,
                far: v + 0.5 * n,
                normal: n,
            }
        }))
    }

    pub(crate) fn fit(
        &self,
        sampler: DistortionAwareSampler<'_>,
        inner: &Ellipse,
        outer: &Ellipse,
        seed: [f64; 2],
        width: f64,
        warp: Curvature,
    ) -> Option<[f64; 2]> {
        if !width.is_finite() || width <= 0. || inner.b <= 0. || outer.b <= inner.b {
            return None;
        }
        let offset = super::rim_balance::paper_offset(width, inner.b);
        let hole = self.rim(inner, -1., offset, warp)?;
        let outside = self.rim(outer, 1., offset, warp)?;
        let start = Point::from(seed);
        let mut center = start;
        for iteration in 0..5 {
            let mut h = Matrix2::zeros();
            let mut rhs = Point::zeros();
            let mut cross = Matrix2::zeros();
            let mut plane = Matrix2::zeros();
            let mut slope = Point::zeros();
            for (rim, polarity) in [(&hole, -1.), (&outside, 1.)] {
                let mut count = 0;
                for pair in rim {
                    if let Some((j, error)) = pair.linearize(sampler, center, polarity) {
                        h += j * j.transpose();
                        rhs += j * error;
                        let v = pair.near + pair.far;
                        cross += j * v.transpose();
                        plane += v * v.transpose();
                        slope += v * error;
                        count += 1;
                    }
                }
                // Do not turn a failed joint fit into a single-edge estimate.
                if count < PAIRS / 2 {
                    return None;
                }
            }
            // A local illumination ramp contributes the projected separation
            // of each pair times a common 2D intensity gradient. Eliminate
            // the gradient from the normal equations by Schur complement.
            let inverse = plane.try_inverse()?;
            let eliminate = cross * inverse;
            let reduced = h - eliminate * cross.transpose();
            let joint = reduced.try_inverse()? * (rhs - eliminate * slope);
            let residual = slope - cross.transpose() * joint;
            // With weak illumination changes a free gradient fits edge
            // noise. Shrink its contribution until the estimated brightness
            // difference has the energy of a 0.1 px translation.
            let energy = residual.dot(&(inverse * residual));
            let weight = (energy / (0.01 * h.trace())).clamp(0., 1.);
            h -= weight * eliminate * cross.transpose();
            rhs -= weight * eliminate * slope;
            if h.determinant() <= 0.01 * h.trace().powi(2) {
                return None;
            }
            let step = h.try_inverse()? * rhs;
            let size = step.norm();
            let limit = (0.2 * inner.b).min(0.5 * width);
            center += step * (limit / size).min(1.0);
            let distance = (center - start).norm();
            if !distance.is_finite() || distance > (0.5 * inner.b).min(width) {
                return None;
            }
            if iteration >= 1 && size < 0.05 {
                return Some(center.into());
            }
        }
        None
    }
}

struct Pair {
    shift: Point,
    near: Point,
    far: Point,
    normal: Point,
}

impl Pair {
    /// Opposing samples should have equal intensities. Translating their
    /// common centre changes the difference by the sum of the signed slopes.
    fn linearize(
        &self,
        sampler: DistortionAwareSampler<'_>,
        center: Point,
        polarity: f64,
    ) -> Option<(Point, f64)> {
        let sample = |q: Point| {
            sampler
                .sample_checked(q.x as f32, q.y as f32)
                .map(f64::from)
        };
        let p = center + self.shift;
        let (a0, a1) = (sample(p + self.near)?, sample(p + self.far)?);
        let (b0, b1) = (sample(p - self.near)?, sample(p - self.far)?);
        if ((a1 - a0) * polarity).min((b1 - b0) * polarity) <= 0. {
            return None;
        }
        Some((
            self.normal * ((a1 - a0) + (b1 - b0)),
            0.5 * ((b0 + b1) - (a0 + a1)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    const X: f64 = 32.31;
    const Y: f64 = 32.60;
    const Q: f64 = 0.70;
    const K: f64 = 0.006;

    // (x,y) -> (X,Y) + (x,Q*y)/(1+K*y). Complete the square in
    // the inverse image of x²+y²=radius² to obtain the exact ellipses.
    fn projected(radius: f64) -> Ellipse {
        let d = 1. - (K * radius).powi(2);
        Ellipse {
            cx: X,
            cy: Y - Q * K * radius.powi(2) / d,
            a: radius / d.sqrt(),
            b: Q * radius / d,
            angle: 0.,
        }
    }

    fn view() -> View {
        View::new([[1., X * K, X], [0., Q + Y * K, Y], [0., K, 1.]]).unwrap()
    }

    #[test]
    fn both_poles_recover_the_same_point_under_perspective() {
        assert!(View::new([[0.; 3]; 3]).is_none());
        let view = view();
        assert!(Y - (projected(9.).cy + projected(18.).cy) / 2. > 0.5);
        for r in [9., 18.] {
            let e = projected(r);
            let pair = view.rim(&e, 1., 0., Curvature::default()).unwrap()[0].shift;
            assert!((Point::from(e.center()) - pair - Point::new(X, Y)).norm() < 1e-10);
        }
    }

    #[test]
    fn displaced_seed_recovers_only_with_two_visible_rims() {
        let (inner, outer) = (projected(9.), projected(18.));
        let solve = |hole: bool| {
            let img = GrayImage::from_fn(66, 66, |x, y| {
                let edge = |e: Ellipse| {
                    let dist = ((x as f64 - e.cx) / e.a).hypot((y as f64 - e.cy) / e.b) - 1.;
                    1. / (1. + (1.6 * dist * e.b).exp())
                };
                let ink = edge(outer) - if hole { edge(inner) } else { 0. };
                Luma([(240. - 220. * ink).round() as u8])
            });
            view().fit(
                DistortionAwareSampler::new(&img, None),
                &inner,
                &outer,
                [X + 0.5, Y - 1.4],
                3.,
                Curvature::default(),
            )
        };
        let [x, y] = solve(true).unwrap();
        assert!((x - X).hypot(y - Y) < 0.04, "{x}, {y}");
        assert!(solve(false).is_none());
    }
}
