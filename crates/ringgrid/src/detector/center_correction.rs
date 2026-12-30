use crate::conic::Conic2D;
use crate::detector::MarkerRecord;

use super::{CircleRefinementMethod, DetectConfig};

pub(crate) fn warn_center_correction_without_intrinsics(config: &DetectConfig, has_mapper: bool) {
    if config.circle_refinement == CircleRefinementMethod::None || has_mapper {
        return;
    }

    tracing::warn!(
        "center correction is running without camera intrinsics/undistortion; \
         lens distortion can still bias corrected centers"
    );
}

/// Apply projective center correction to the provided marker slice.
pub(crate) fn apply_projective_centers(
    gray: &image::GrayImage,
    mapper: Option<&dyn crate::pixelmap::PixelMapper>,
    markers: &mut [MarkerRecord],
    config: &DetectConfig,
) {
    use crate::ring::projective_center::{
        RingCenterProjectiveOptions, ring_center_projective_with_debug,
    };

    if !config.circle_refinement.uses_projective_center() {
        return;
    }

    let expected_ratio = if config.advanced.projective_center.use_expected_ratio {
        Some(config.advanced.marker_spec.r_inner_expected as f64)
    } else {
        None
    };
    let opts = RingCenterProjectiveOptions {
        expected_ratio,
        ratio_penalty_weight: config.advanced.projective_center.ratio_penalty_weight,
        ..Default::default()
    };

    // `None` means "auto": a correction jumping further than the nominal marker
    // diameter (2 × nominal radius) is treated as a solver artifact.
    let max_shift_px = config
        .advanced
        .projective_center
        .max_correction_shift_px
        .unwrap_or(f64::from(config.marker_scale().nominal_diameter_px()));

    let sampler = crate::ring::edge_sample::DistortionAwareSampler::new(gray, mapper);
    let corrected = crate::parallel::map_ordered(markers, |m| {
        let (Some(inner), Some(outer)) = (m.ellipse_inner.as_ref(), m.ellipse_outer.as_ref())
        else {
            return Err(Rejected::MissingConics);
        };
        let (inner, outer, blend) =
            crate::ring::rim_balance::refine(sampler, inner, outer, m.fit.outer_edge_width_px)
                .unwrap_or((*inner, *outer, 0.0));
        let q_inner = Conic2D::from_ellipse(&inner).mat;
        let q_outer = Conic2D::from_ellipse(&outer).mat;
        let res = ring_center_projective_with_debug(&q_inner, &q_outer, opts)
            .map_err(|_| Rejected::Solver)?;

        let gates = &config.advanced.projective_center;
        if let Some(max_residual) = gates.max_selected_residual
            && (!res.debug.selected_residual.is_finite()
                || res.debug.selected_residual > max_residual)
        {
            return Err(Rejected::Residual);
        }
        if let Some(min_sep) = gates.min_eig_separation
            && (!res.debug.selected_eig_separation.is_finite()
                || res.debug.selected_eig_separation < min_sep)
        {
            return Err(Rejected::EigSeparation);
        }

        let center = [
            res.center.x + blend * (0.5 * (inner.cx + outer.cx) - res.center.x),
            res.center.y + blend * (0.5 * (inner.cy + outer.cy) - res.center.y),
        ];
        let dx = center[0] - m.center[0];
        let dy = center[1] - m.center[1];
        let shift = (dx * dx + dy * dy).sqrt();
        if !shift.is_finite() || shift > max_shift_px {
            return Err(Rejected::Shift);
        }
        Ok(center)
    });

    let count = |reason| corrected.iter().filter(|c| **c == Err(reason)).count();
    tracing::debug!(
        applied = corrected.iter().filter(|c| c.is_ok()).count(),
        missing_conics = count(Rejected::MissingConics),
        solver_failed = count(Rejected::Solver),
        rejected_shift = count(Rejected::Shift),
        rejected_residual = count(Rejected::Residual),
        rejected_eig_sep = count(Rejected::EigSeparation),
        "projective-center application summary",
    );
    for (m, center) in markers.iter_mut().zip(corrected) {
        if let Ok(center) = center {
            m.center = center;
            m.center_source = crate::detector::CenterSource::ProjectiveCenter;
        }
    }
}

/// Why a marker keeps its centre.
#[derive(Clone, Copy, PartialEq)]
enum Rejected {
    MissingConics,
    Solver,
    Residual,
    EigSeparation,
    Shift,
}
