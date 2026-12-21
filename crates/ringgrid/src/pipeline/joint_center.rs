//! Final projective centre fit on the retained detections. No labels,
//! eligibility decisions or confidence values depend on this pass.
use super::{BoardFrameKind, DetectConfig, DetectionFrame, GrayImage, PipelineResult, frame_xy_mm};
use crate::detector::{CenterSource, MarkerRecord};
use crate::homography::homography_project_rows;
use crate::parallel::map_ordered;
use crate::pixelmap::PixelMapper;
use crate::ring::{
    edge_sample::DistortionAwareSampler,
    joint::{Curvature, View},
};
use nalgebra::{SMatrix, SVector, Vector2};

fn position(marker: &MarkerRecord, frame: DetectionFrame) -> Option<[f64; 2]> {
    match frame {
        DetectionFrame::Working => marker.center_mapped,
        DetectionFrame::Image => Some(marker.center),
    }
}

pub(super) fn refine(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    result: &mut PipelineResult,
) {
    let Some(view) = result.homography.and_then(View::new) else {
        return;
    };
    let model = result
        .self_undistort
        .as_ref()
        .filter(|s| s.applied)
        .map(|s| s.model);
    let mapper = match result.homography_frame {
        DetectionFrame::Image => None,
        DetectionFrame::Working => {
            let Some(m) = mapper.or(model.as_ref().map(|m| m as &dyn PixelMapper)) else {
                return;
            };
            Some(m)
        }
    };
    let sampler = DistortionAwareSampler::new(gray, mapper);
    let warp = Warp::estimate(result, config);
    let updates = map_ordered(&result.markers, |m| {
        if !matches!(m.center_source, CenterSource::ProjectiveCenter) {
            return None;
        }
        let outer = m.ellipse_outer.as_ref()?;
        let seed = position(m, result.homography_frame)?;
        let curvature = warp
            .as_ref()
            .and_then(|w| w.at(seed, outer.a))
            .unwrap_or_default();
        let p = view.fit(
            sampler,
            m.ellipse_inner.as_ref()?,
            outer,
            seed,
            f64::from(m.fit.outer_edge_width_px?),
            curvature,
        )?;
        if let Some(limit) = config.advanced.projective_center.max_correction_shift_px
            && (p[0] - outer.cx).hypot(p[1] - outer.cy) > limit
        {
            return None;
        }
        // Convert only a complete solution. Mapping failure preserves both
        // the previous image centre and the corresponding working centre.
        let image = match mapper {
            None => p,
            Some(map) => map.working_to_image_pixel(p)?,
        };
        image.iter().all(|v| v.is_finite()).then_some((image, p))
    });
    let mut fitted = 0;
    for (m, update) in result.markers.iter_mut().zip(updates) {
        if let Some((image, p)) = update {
            m.center = image;
            m.center_mapped = mapper.map(|_| p);
            fitted += 1;
        }
    }
    tracing::debug!(
        fitted,
        retained = result.markers.len(),
        "joint rim refinement"
    );
    if fitted > 0 {
        super::finalize::refit_final_homography(result, config);
    }
}

/// Cubic displacement from projected board positions to the measured
/// positions in the same frame. Only its local quadratic terms affect
/// the fit. Neither the predicted position nor a smoothed grid centre
/// replaces any individual measurement.
struct Warp {
    center: Vector2<f64>,
    scale: f64,
    coeff: SMatrix<f64, 2, 10>,
}
impl Warp {
    fn estimate(result: &PipelineResult, config: &DetectConfig) -> Option<Self> {
        let h = result.homography?;
        let points: Vec<_> = result
            .markers
            .iter()
            .filter_map(|m| {
                let xy = match (result.board_frame, m.grid_coord) {
                    (Some(BoardFrameKind::RelativeCanonical), Some([i, j])) => {
                        frame_xy_mm(&config.target, projective_grid::Coord::new(i, j))
                    }
                    _ => m.board_xy_mm?,
                };
                let p = Vector2::from(homography_project_rows(&h, xy)?);
                let at = Vector2::from(position(m, result.homography_frame)?);
                Some((p, at - p))
            })
            .collect();
        Self::fit(&points)
    }

    fn fit(points: &[(Vector2<f64>, Vector2<f64>)]) -> Option<Self> {
        // Ten monomials per coordinate. Avoid extrapolating from small or
        // near-collinear patches and regularize poorly observed higher modes.
        if points.len() < 18 {
            return None;
        }
        let center = points.iter().map(|(p, _)| p).sum::<Vector2<f64>>() / points.len() as f64;
        let scale = points
            .iter()
            .map(|(p, _)| (p - center).norm())
            .fold(0., f64::max);
        if scale < 10. {
            return None;
        }
        let mut hess = SMatrix::<f64, 10, 10>::zeros();
        let mut rhs = SMatrix::<f64, 10, 2>::zeros();
        for (p, d) in points {
            let v = (p - center) / scale;
            let (x, y) = (v.x, v.y);
            let a = SVector::<f64, 10>::from_row_slice(&[
                1.,
                x,
                y,
                x * x,
                x * y,
                y * y,
                x * x * x,
                x * x * y,
                x * y * y,
                y * y * y,
            ]);
            hess += a * a.transpose();
            rhs += a * d.transpose();
        }
        let spread = hess.fixed_view::<2, 2>(1, 1);
        if spread.determinant() <= 0.01 * spread.trace().powi(2) {
            return None;
        }
        hess += 0.001 * SMatrix::<f64, 10, 10>::identity();
        let coeff = hess.cholesky()?.solve(&rhs).transpose();
        Some(Self {
            center,
            scale,
            coeff,
        })
    }

    /// Half the directional second derivative in pixels. Opposite points
    /// share this displacement. The constant and linear terms cancel.
    fn at(&self, p: [f64; 2], radius: f64) -> Option<Curvature> {
        let t = (Vector2::from(p) - self.center) / self.scale;
        if t.norm() > 1.1 {
            return None;
        }
        let (x, y) = (t.x, t.y);
        let c = self.coeff / self.scale.powi(2);
        let terms = [
            c.column(3) + c.column(6) * (3. * x) + c.column(7) * y,
            c.column(4) + c.column(7) * (2. * x) + c.column(8) * (2. * y),
            c.column(5) + c.column(8) * x + c.column(9) * (3. * y),
        ];
        // Outside this range a small local warp is not a good approximation.
        (terms.iter().all(|v| v.norm() * radius < 0.05)).then_some(terms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warp_extracts_only_local_curvature() {
        let mut points = Vec::new();
        for y in -3..=3 {
            for x in -3..=3 {
                let (x, y) = (20. * x as f64, 20. * y as f64);
                points.push((
                    Vector2::new(x, y),
                    Vector2::new(1. + 0.01 * x + 0.0002 * x * y, 0.000002 * y * y * y),
                ));
            }
        }
        assert!(Warp::fit(&points[..17]).is_none());
        let warp = Warp::fit(&points).unwrap();
        let [xx, xy, yy] = warp.at([10., 30.], 16.).unwrap();
        assert!(xx.norm() < 1e-6);
        assert!((xy - Vector2::new(0.0002, 0.)).norm() < 1e-6);
        assert!((yy - Vector2::new(0., 0.00018)).norm() < 1e-6);
        assert!(warp.at([500., 0.], 16.).is_none());
        for (p, _) in &mut points {
            p.y = p.x;
        }
        assert!(Warp::fit(&points).is_none());
    }
}
