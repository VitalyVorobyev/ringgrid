use crate::conic::{fit_ellipse_direct, rms_sampson_distance};
use crate::detector::MarkerRecord;
use crate::homography;
use crate::target::TargetLayout;

use super::super::{DivisionModel, PixelMapper};

/// Minimum number of edge points per ring required for conic refit.
const MIN_EDGE_POINTS: usize = 6;

/// Edge point data for a single marker: (outer_points, inner_points).
pub(super) type MarkerEdgeData = (Vec<[f64; 2]>, Vec<[f64; 2]>);

#[derive(Debug, Clone, Copy)]
pub(super) struct HomographySelfError {
    pub mean_error_px: f64,
    pub n_inliers: usize,
}

pub(super) fn collect_marker_edge_data(markers: &[MarkerRecord]) -> Vec<MarkerEdgeData> {
    markers
        .iter()
        .filter_map(|m| {
            let outer = m.edge_points_outer.as_ref()?;
            let inner = m.edge_points_inner.as_ref()?;
            if outer.len() >= MIN_EDGE_POINTS && inner.len() >= MIN_EDGE_POINTS {
                Some((outer.clone(), inner.clone()))
            } else {
                None
            }
        })
        .collect()
}

fn trimmed_mean(values: &mut [f64], trim_fraction: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    let trim = ((n as f64) * trim_fraction.clamp(0.0, 0.49)).floor() as usize;
    if 2 * trim >= n {
        return None;
    }
    let slice = &values[trim..(n - trim)];
    if slice.is_empty() {
        return None;
    }
    Some(slice.iter().sum::<f64>() / slice.len() as f64)
}

/// Largest `|λ|` whose model maps every point of the markers: centres and edge
/// points must be inside the division model's domain, `|λ|·r² < 1`. Beyond it
/// a candidate has no objective value to compare.
pub(super) fn max_feasible_lambda_abs(markers: &[MarkerRecord], image_center: [f64; 2]) -> f64 {
    let max_r2 = markers
        .iter()
        .flat_map(|m| {
            std::iter::once(&m.center)
                .chain(m.edge_points_outer.iter().flatten())
                .chain(m.edge_points_inner.iter().flatten())
        })
        .map(|p| (p[0] - image_center[0]).powi(2) + (p[1] - image_center[1]).powi(2))
        .fold(0.0, f64::max);
    1.0 / max_r2
}

/// Compute a robust projective-conic objective across markers when edge points
/// are undistorted with the given lambda; `f64::MAX` when the model does not
/// map every one of them.
pub(super) fn conic_consistency_objective(
    lambda: f64,
    marker_edge_data: &[MarkerEdgeData],
    image_center: [f64; 2],
    trim_fraction: f64,
) -> f64 {
    let model = DivisionModel::new(lambda, image_center[0], image_center[1]);
    let mut marker_objective = Vec::with_capacity(marker_edge_data.len());

    for (outer_pts, inner_pts) in marker_edge_data {
        // An unmappable point rules the candidate out. Dropping its marker
        // instead would reward a lambda for the markers it cannot explain.
        let (Some(outer_ud), Some(inner_ud)) = (
            model.undistort_points(outer_pts),
            model.undistort_points(inner_pts),
        ) else {
            return f64::MAX;
        };

        let Some(outer_ellipse) = fit_ellipse_direct(&outer_ud) else {
            continue;
        };
        let Some(inner_ellipse) = fit_ellipse_direct(&inner_ud) else {
            continue;
        };

        let rms_outer = rms_sampson_distance(&outer_ellipse, &outer_ud);
        let rms_inner = rms_sampson_distance(&inner_ellipse, &inner_ud);
        if !rms_outer.is_finite() || !rms_inner.is_finite() {
            continue;
        }

        let value = 0.5 * (rms_outer + rms_inner);
        if value.is_finite() {
            marker_objective.push(value);
        }
    }

    if marker_objective.is_empty() {
        return f64::MAX;
    }

    let Some(base) = trimmed_mean(&mut marker_objective, trim_fraction) else {
        return f64::MAX;
    };

    // Mild regularization to avoid unstable large-|lambda| solutions when
    // objective curvature is flat.
    let lambda_reg = 1e-6 * (lambda * 1.0e6).powi(2);
    base + lambda_reg
}

pub(super) fn homography_self_error_px(
    markers: &[MarkerRecord],
    board: &TargetLayout,
    mapper: &dyn PixelMapper,
) -> Option<HomographySelfError> {
    let correspondences = homography::collect_marker_correspondences(
        markers,
        board,
        homography::CorrespondenceDestinationFrame::Working,
        homography::DuplicateIdPolicy::KeepHighestConfidencePerIdSorted,
        |m| {
            mapper
                .image_to_working_pixel(m.center)
                .and_then(|center_w| {
                    (center_w[0].is_finite() && center_w[1].is_finite()).then_some(center_w)
                })
        },
    );
    debug_assert_eq!(
        correspondences.dst_frame,
        homography::CorrespondenceDestinationFrame::Working
    );
    if correspondences.len() < 4 {
        return None;
    }

    let ransac_cfg = crate::conic::RansacConfig {
        max_iters: 1000,
        inlier_threshold: 5.0,
        min_inliers: 8,
        seed: 0,
    };

    let Ok(res) = homography::fit_homography_ransac(
        &correspondences.src_board_mm,
        &correspondences.dst_points,
        &ransac_cfg,
    ) else {
        return None;
    };

    if res.n_inliers == 0 {
        return None;
    }

    let (mean_error_px, n_inliers) =
        homography::mean_finite_masked_inlier_error(&res.errors, &res.inlier_mask)?;
    Some(HomographySelfError {
        mean_error_px,
        n_inliers,
    })
}
