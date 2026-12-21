//! Translate each fitted ellipse by balancing opposite points on its rim.
//! Sampling the paper side reduces interference from the code band.
use super::edge_sample::DistortionAwareSampler;
use crate::conic::Ellipse;
use nalgebra::{Matrix2, Vector2};

const PAIRS: usize = 32;

/// One pair of radial secants, and the normal that maps a translation
/// to the corresponding radial displacement.
struct Pair {
    near: Vector2<f64>,
    far: Vector2<f64>,
    normal: Vector2<f64>,
}

fn balanced(
    sampler: DistortionAwareSampler<'_>,
    rim: &Ellipse,
    offset: f64,
    polarity: f64,
) -> Option<Ellipse> {
    let (s, c) = rim.angle.sin_cos();
    let rotate = Matrix2::new(c, -s, s, c);
    let start = Vector2::new(rim.cx, rim.cy);
    let pairs: [_; PAIRS] = std::array::from_fn(|i| {
        let (st, ct) = (std::f64::consts::PI * i as f64 / PAIRS as f64).sin_cos();
        let r = rotate * Vector2::new(rim.a * ct, rim.b * st);
        let dir = r.normalize();
        let v = r + polarity * offset * dir;
        let n = rotate * Vector2::new(ct / rim.a, st / rim.b);
        Pair {
            near: v - 0.5 * dir,
            far: v + 0.5 * dir,
            normal: n / n.dot(&dir),
        }
    });
    let mut center = start;
    for _ in 0..2 {
        let mut h = Matrix2::zeros();
        let mut rhs = Vector2::zeros();
        let mut count = 0;
        let sample = |d: Vector2<f64>| {
            let p = center + d;
            sampler
                .sample_checked(p.x as f32, p.y as f32)
                .map(f64::from)
        };
        for pair in &pairs {
            let (Some(a1), Some(b1), Some(a0), Some(b0)) = (
                sample(pair.far),
                sample(-pair.far),
                sample(pair.near),
                sample(-pair.near),
            ) else {
                continue;
            };
            if ((a1 - a0) * polarity).min((b1 - b0) * polarity) <= 0.0 {
                continue;
            }
            // The gradients add because the two radial directions oppose.
            let j = pair.normal * ((a1 - a0) + (b1 - b0));
            h += j * j.transpose();
            rhs += j * (0.5 * ((b1 + b0) - (a1 + a0)));
            count += 1;
        }
        // Reject incomplete contours and nearly one-dimensional support.
        if count < PAIRS / 2 || h.determinant() <= 0.01 * h.trace().powi(2) {
            return None;
        }
        center += h.try_inverse()? * rhs;
        // A translation outside the local edge region can follow another edge.
        if (center - start).norm_squared() > (0.20 * rim.b).min(1.25).powi(2) {
            return None;
        }
    }
    Some(Ellipse {
        cx: center.x,
        cy: center.y,
        ..*rim
    })
}

/// Width is the full ramp, roughly 2.5 sigma. Stay within a quarter
/// of the hole radius and leave half a pixel for the secant.
pub(super) fn paper_offset(width: f64, hole_minor: f64) -> f64 {
    (0.45 * width - 0.55).clamp(0.0, 0.25 * hole_minor)
}

/// The two translations must both be supported by image evidence.
/// On a sharp, nearly circular ring the original fit is already precise.
/// Increase the influence of balancing with edge width and foreshortening.
pub(crate) fn refine(
    sampler: DistortionAwareSampler<'_>,
    inner: &Ellipse,
    outer: &Ellipse,
    width_px: Option<f32>,
) -> Option<(Ellipse, Ellipse, f64)> {
    let width = f64::from(width_px?);
    let weight = ((width - 1.8) / 1.5)
        .max((outer.aspect_ratio() - 1.0) * 8.0)
        .clamp(0.25, 1.0);
    let offset = paper_offset(width, inner.b);
    let update = |rim: &Ellipse, polarity| {
        let fit = balanced(sampler, rim, offset, polarity)?;
        Some(Ellipse {
            cx: rim.cx + weight * (fit.cx - rim.cx),
            cy: rim.cy + weight * (fit.cy - rim.cy),
            ..*rim
        })
    };
    let inner = update(inner, -1.0)?;
    let outer = update(outer, 1.0)?;
    // Opposite biases in the two edges tend to cancel in the midpoint.
    // Regularize the extrapolation as the ramp spans more of the hole.
    let blend = ((width / inner.mean_axis() - 0.1) * 2.0).clamp(0.25, 1.0);
    Some((inner, outer, blend))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn circle(r: f64) -> Ellipse {
        Ellipse {
            cx: 33.0,
            cy: 32.0,
            a: r,
            b: r,
            angle: 0.0,
        }
    }

    #[test]
    fn finds_both_edges_of_a_blurred_annulus_from_a_displaced_seed() {
        let gray = GrayImage::from_fn(64, 64, |x, y| {
            let r = (f64::from(x) - 32.35).hypot(f64::from(y) - 32.4);
            let edge = |d: f64| 1.0 / (1.0 + (-d).exp());
            Luma([(240.0 - 210.0 * (edge(r - 10.0) - edge(r - 20.0))).round() as u8])
        });
        let sampler = DistortionAwareSampler::new(&gray, None);
        let (inner, outer, _) = refine(sampler, &circle(10.0), &circle(20.0), Some(4.0)).unwrap();
        for rim in [inner, outer] {
            let err = (rim.cx - 32.35).hypot(rim.cy - 32.4);
            assert!(err < 0.03, "{err}");
        }
    }

    #[test]
    fn missing_or_flat_edges_keep_the_conic_solution() {
        let gray = GrayImage::new(64, 64);
        let sampler = DistortionAwareSampler::new(&gray, None);
        for width in [None, Some(3.0)] {
            assert!(refine(sampler, &circle(10.0), &circle(20.0), width).is_none());
        }
    }
}
