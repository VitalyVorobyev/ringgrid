//! Finalize stage: projective centers → grid labeling → origin anchor → cell
//! identification → completion → final H refit → geometric verify, with a
//! decode-anchored fallback (ID correction + global filter) for views where no
//! grid can be labeled or anchored.

mod common;
mod fallback;
mod grid;
mod join;

use super::time_compat::{Instant, duration_ms};

use image::GrayImage;

use super::axis_ratio_filter::remove_axis_ratio_outliers;
use super::geometric_verify::{annotate_h_reproj_err_px, geometric_verify_filter};
use super::{
    DetectConfig, annotate_neighbor_radius_ratios, apply_projective_centers,
    try_recover_inner_as_outer, warn_center_correction_without_intrinsics,
};
use crate::detector::{CenterSource, MarkerRecord};
use crate::pipeline::marker_cell_coord;
use crate::pipeline::{
    BoardFrameKind, DetectionFrame, PipelineResult, frame_xy_mm, matrix3_to_array,
};
use crate::pixelmap::PixelMapper;
use crate::target::TargetLayout;
use projective_grid::Coord;
use std::collections::HashSet;

pub(super) use join::join_anchored_candidates;

use common::sync_marker_board_correspondence;
use fallback::finalize_unlabeled_result;
use grid::finalize_grid_result;

/// Inner-as-outer recovery (when enabled) followed by the axis-ratio
/// consistency filter, on working-frame markers (centers not yet mapped to
/// the image). Every finalize path runs it before the final H refit and
/// geometric verify, so recovered markers are verified and feed the final
/// homography.
///
/// Both stages key on IDs, marker by marker: recovery keeps a refit only when
/// it decodes or the marker already carries an ID (its identity must survive
/// the refit), and the filter's reference and gate are the markers with one.
/// A marker without an ID — a plain target's, or one on a sparse coded
/// target's uncoded cell — is left to the output contract, which drops an
/// inner-as-outer ring (`meets_output_contract`), and to geometric
/// verification.
fn apply_marker_fixup(
    gray: &GrayImage,
    markers: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    frame: BoardFrameKind,
) {
    let recovery = &config.advanced.inner_as_outer_recovery;
    if recovery.enable {
        annotate_radius_ratios(markers, config);
        try_recover_inner_as_outer(gray, markers, config, mapper);
        sync_marker_board_correspondence(markers, &config.target, frame);
    }
    let removed = remove_axis_ratio_outliers(markers);
    if removed > 0 {
        tracing::info!(removed, "axis-ratio consistency filter removed markers");
    }
}

/// Annotate every marker's `neighbor_radius_ratio`: the recovery trigger, and
/// a diagnostic every finalize path refreshes last on its output markers.
fn annotate_radius_ratios(markers: &mut [MarkerRecord], config: &DetectConfig) {
    let recovery = &config.advanced.inner_as_outer_recovery;
    annotate_neighbor_radius_ratios(markers, recovery.k_neighbors, recovery.ratio_threshold);
}

/// Apply projective-center correction to `fit_markers`.
///
/// Returns the corrected marker list **without** labeling, completion, or
/// final H refit. These post-merge stages are deferred to
/// [`finalize_postmerge`] after all tier outputs have been merged by
/// `merge_multiscale_markers`.
///
/// Called once per scale tier by multi-scale detection.
pub(super) fn finalize_premerge(
    gray: &GrayImage,
    mapper: Option<&dyn PixelMapper>,
    fit_markers: Vec<MarkerRecord>,
    config: &DetectConfig,
) -> Vec<MarkerRecord> {
    let mut corrected_markers = fit_markers;
    let projective_center_start = Instant::now();
    apply_projective_centers(gray, mapper, &mut corrected_markers, config);
    tracing::debug!(
        markers = corrected_markers.len(),
        projective_center_ms = duration_ms(projective_center_start.elapsed()),
        "finalize premerge timing summary"
    );
    corrected_markers
}

/// Grid-first labeling, anchoring, completion, final H refit and geometric
/// verify on the merged marker pool (see `grid.rs`; fallbacks in
/// `fallback.rs`).
///
/// Called once after all tier outputs have been merged by
/// `merge_multiscale_markers`.
pub(super) fn finalize_postmerge(
    gray: &GrayImage,
    merged_markers: Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
) -> PipelineResult {
    let (w, h) = gray.dimensions();
    let image_size = [w, h];
    let homography_frame = if mapper.is_some() {
        DetectionFrame::Working
    } else {
        DetectionFrame::Image
    };

    if !config.advanced.use_global_filter {
        return finalize_unlabeled_result(
            gray,
            merged_markers,
            config,
            mapper,
            homography_frame,
            image_size,
        );
    }

    finalize_grid_result(
        gray,
        merged_markers,
        config,
        mapper,
        homography_frame,
        image_size,
    )
}

/// Refit a finished result's homography and RANSAC statistics from the
/// centres it now carries — for a stage that moves centres after finalize
/// (photometric refinement) — and refresh each marker's `h_reproj_err_px`
/// against the kept homography.
///
/// The refit is finalize's own final-H step ([`common::phase_final_h`]):
/// refit over every labeled marker and keep whichever of the refit and the
/// current homography reprojects the centres better. It runs where finalize
/// ran it: in the homography's frame (working-frame `center_mapped` when that
/// is `Working`) and source plane (a plain target's relative frame, whose
/// assignment-frame positions the public contract cleared from
/// `board_xy_mm`). A result without a homography is left as it is.
pub(super) fn refit_final_homography(result: &mut PipelineResult, config: &DetectConfig) {
    let Some(h) = result.homography else {
        return;
    };
    let mut view = homography_frame_view(result, &config.target);
    let h_current = nalgebra::Matrix3::from_fn(|r, c| h[r][c]);
    let (h_final, ransac) =
        common::phase_final_h(&view, Some(h_current), result.ransac.take(), config);
    annotate_h_reproj_err_px(&mut view, h_final.as_ref());
    for (marker, v) in result.markers.iter_mut().zip(&view) {
        marker.fit.h_reproj_err_px = v.fit.h_reproj_err_px;
    }
    result.homography = h_final.as_ref().map(matrix3_to_array);
    result.ransac = ransac;
}

/// Output contract, on the finished result (after photometric refinement can
/// still correct centres), with the homography refit from the markers kept:
///
/// - When the configuration asks for a centre correction (projective or
///   photometric), every reported marker carries a corrected centre. A marker
///   whose correction failed keeps the outer-ellipse centre, which
///   perspective and blur bias (precision harness, operating range: median
///   error 0.25–1.0 px against 0.12–0.21 px corrected); it is not reported.
/// - Every reported marker has at least `min_confidence`.
/// - No reported marker's outer ring is far smaller than its neighbours'
///   (see [`meets_output_contract`]).
/// - With photometric refinement, every reported marker passes geometric
///   verification on the refined centres (finalize deferred it; see
///   `common::phase_geometric_verify`). Candidates scored before the
///   photometric stage are verified on their unrefined centres — the same
///   gate finalize would have applied.
///
/// Rings dropped here still served as lattice evidence (labeling, anchor
/// votes, homography support) — their position is good to a pixel, their
/// centre not to calibration accuracy.
///
/// Returns each input marker's index in the output (`None` when dropped).
pub(super) fn apply_output_contract(
    result: &mut PipelineResult,
    config: &DetectConfig,
) -> Vec<Option<usize>> {
    let verified = deferred_verification(result, config);
    let before = result.markers.len();
    let mut n_kept = 0usize;
    let new_index: Vec<Option<usize>> = result
        .markers
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let keep = meets_output_contract(m, config) && verified.as_ref().is_none_or(|v| v[i]);
            keep.then(|| {
                n_kept += 1;
                n_kept - 1
            })
        })
        .collect();
    let mut kept = new_index.iter();
    result
        .markers
        .retain(|_| kept.next().is_some_and(Option::is_some));
    if result.markers.len() == before {
        return new_index;
    }
    tracing::info!(
        n_dropped = before - result.markers.len(),
        "markers failing the output contract (uncorrected centre, below min_confidence, inner-as-outer or unverified) not reported"
    );
    if result
        .markers
        .iter()
        .any(|m| m.grid_coord.is_some() || m.id.is_some())
    {
        refit_final_homography(result, config);
    } else {
        result.homography = None;
        result.ransac = None;
        result.board_frame = None;
    }
    new_index
}

/// The output contract's per-marker terms ([`apply_output_contract`] also
/// applies a deferred geometric verification):
///
/// - a corrected centre when the configuration asks for one;
/// - at least `min_confidence`;
/// - an outer ring not far smaller than its neighbours': below the
///   inner-as-outer `ratio_threshold` of their median radius, the outer fit
///   took an inner edge (recovery could not refit it), and the two conics then
///   belong to different rings, so the centre is not trusted (rtv3d: both such
///   rings reported on main were > 2 px off their lattice position).
pub(super) fn meets_output_contract(m: &MarkerRecord, config: &DetectConfig) -> bool {
    let ratio_threshold = config.advanced.inner_as_outer_recovery.ratio_threshold;
    (!config.circle_refinement.uses_projective_center()
        || m.center_source != CenterSource::OuterEllipse)
        && m.confidence >= config.min_confidence
        && m.fit
            .neighbor_radius_ratio
            .is_none_or(|r| r >= ratio_threshold)
}

/// Which markers pass the geometric verification finalize deferred for a
/// photometric configuration (`None`: not deferred). The gate itself is
/// [`geometric_verify_filter`], run in the homography's frame on copies of the
/// markers; it judges by cell, so a marker survives when its cell does.
///
/// The homography it judges against is the one that best fits the
/// photometric centres ([`common::phase_final_h`] over them alone, when there
/// are enough). A homography fitted to every centre leans toward an
/// edge-fitted centre a pixel or two off — on a view of a few dozen rings,
/// to under the 2 px floor (precision harness: a projective centre 2.4 px off
/// sat 1.9 px from it) — while the photometric centres agree with theirs to
/// hundredths of a pixel.
fn deferred_verification(result: &PipelineResult, config: &DetectConfig) -> Option<Vec<bool>> {
    if !(config.advanced.geometric_verify && config.circle_refinement.uses_photometric()) {
        return None;
    }
    let target = &config.target;
    let mut view = homography_frame_view(result, target);
    let cells: Vec<Option<Coord>> = view.iter().map(|m| marker_cell_coord(m, target)).collect();
    let photometric: Vec<MarkerRecord> = view
        .iter()
        .zip(&result.markers)
        .filter(|(_, m)| m.center_source.photometric().is_some())
        .map(|(v, _)| v.clone())
        .collect();
    let h_current = result
        .homography
        .map(|h| nalgebra::Matrix3::from_fn(|r, c| h[r][c]));
    let (h, _) = common::phase_final_h(&photometric, h_current, None, config);
    geometric_verify_filter(&mut view, h.as_ref(), target);
    let kept: HashSet<Coord> = view
        .iter()
        .filter_map(|m| marker_cell_coord(m, target))
        .collect();
    Some(
        cells
            .iter()
            .map(|c| c.is_none_or(|c| kept.contains(&c)))
            .collect(),
    )
}

/// Correspondence-only copies of a result's markers, index-aligned, as
/// finalize saw them when it fitted the homography: centre in the
/// homography's frame, position in its source plane. A marker without a
/// centre in that frame carries no label and so takes no part.
fn homography_frame_view(result: &PipelineResult, target: &TargetLayout) -> Vec<MarkerRecord> {
    let working = result.homography_frame == DetectionFrame::Working;
    let relative = result.board_frame == Some(BoardFrameKind::RelativeCanonical);
    result
        .markers
        .iter()
        .map(|m| {
            let center = if working {
                m.center_mapped
            } else {
                Some(m.center)
            };
            let board_xy_mm = match (relative, m.grid_coord) {
                (true, Some(c)) => Some(frame_xy_mm(target, Coord::new(c[0], c[1]))),
                _ => m.board_xy_mm,
            };
            MarkerRecord {
                id: center.and(m.id),
                grid_coord: center.and(m.grid_coord),
                center: center.unwrap_or(m.center),
                board_xy_mm,
                confidence: m.confidence,
                // The geometric verification's shape test reads the ellipse,
                // its unconfirmed-ring test the decode.
                ellipse_outer: m.ellipse_outer,
                decode: m.decode.clone(),
                completed: m.completed,
                ..MarkerRecord::default()
            }
        })
        .collect()
}

/// Single-scale finalize: [`finalize_premerge`] followed directly by
/// [`finalize_postmerge`] (there is no tier merge in between).
pub(super) fn run(
    gray: &GrayImage,
    fit_markers: Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
) -> PipelineResult {
    let total_start = Instant::now();
    let markers_in = fit_markers.len();

    warn_center_correction_without_intrinsics(config, mapper.is_some());

    let premerge_start = Instant::now();
    let corrected_markers = finalize_premerge(gray, mapper, fit_markers, config);
    let premerge_elapsed = premerge_start.elapsed();

    let tail_start = Instant::now();
    let result = finalize_postmerge(gray, corrected_markers, config, mapper);
    tracing::info!(
        markers_in,
        markers_out = result.markers.len(),
        premerge_ms = duration_ms(premerge_elapsed),
        tail_ms = duration_ms(tail_start.elapsed()),
        total_ms = duration_ms(total_start.elapsed()),
        "finalize stage timing summary"
    );
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OffsetMapper;

    impl PixelMapper for OffsetMapper {
        fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some([image_xy[0] + 5.0, image_xy[1] + 7.0])
        }

        fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some([working_xy[0] - 5.0, working_xy[1] - 7.0])
        }
    }

    struct RejectingMapper;

    impl PixelMapper for RejectingMapper {
        fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some(image_xy)
        }

        fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
            if working_xy[0] > 50.0 {
                None
            } else {
                Some([working_xy[0], working_xy[1]])
            }
        }
    }

    fn marker(center: [f64; 2]) -> MarkerRecord {
        MarkerRecord {
            confidence: 1.0,
            center,
            ..MarkerRecord::default()
        }
    }

    fn marker_with_id(id: usize, center: [f64; 2]) -> MarkerRecord {
        MarkerRecord {
            id: Some(id),
            confidence: 1.0,
            center,
            ..MarkerRecord::default()
        }
    }

    fn no_global_filter_config() -> DetectConfig {
        let mut config = DetectConfig::default();
        config.circle_refinement = crate::CircleRefinementMethod::None;
        config.advanced.use_global_filter = false;
        config
    }

    #[test]
    fn no_mapper_keeps_image_space_centers() {
        let img = GrayImage::new(100, 80);
        let markers = vec![marker([12.0, 22.0])];
        let (result, _) = run(&img, markers, &no_global_filter_config(), None).split(1);

        assert_eq!(result.homography_frame, DetectionFrame::Image);
        assert_eq!(result.detected_markers.len(), 1);
        assert_eq!(result.detected_markers[0].center, [12.0, 22.0]);
        assert!(result.detected_markers[0].center_mapped.is_none());
        assert!(result.detected_markers[0].board_xy_mm.is_none());
    }

    #[test]
    fn no_mapper_populates_board_xy_for_valid_id() {
        let img = GrayImage::new(100, 80);
        let config = no_global_filter_config();
        let expected = config.target.xy_mm_of_id(0).expect("board marker 0");
        let markers = vec![marker_with_id(0, [12.0, 22.0])];
        let (result, _) = run(&img, markers, &config, None).split(1);

        assert_eq!(result.detected_markers.len(), 1);
        assert_eq!(result.detected_markers[0].id, Some(0));
        assert_eq!(
            result.detected_markers[0].board_xy_mm,
            Some([expected[0] as f64, expected[1] as f64])
        );
    }

    #[test]
    fn mapper_outputs_image_center_and_preserves_mapped_center() {
        let img = GrayImage::new(100, 80);
        let config = no_global_filter_config();
        let expected = config.target.xy_mm_of_id(1).expect("board marker 1");
        let markers = vec![marker_with_id(1, [20.0, 30.0])];
        let mapper = OffsetMapper;
        let (result, _) = run(&img, markers, &config, Some(&mapper)).split(1);

        assert_eq!(result.homography_frame, DetectionFrame::Working);
        assert_eq!(result.detected_markers.len(), 1);
        assert_eq!(result.detected_markers[0].center, [15.0, 23.0]);
        assert_eq!(result.detected_markers[0].center_mapped, Some([20.0, 30.0]));
        assert_eq!(result.detected_markers[0].id, Some(1));
        assert_eq!(
            result.detected_markers[0].board_xy_mm,
            Some([expected[0] as f64, expected[1] as f64])
        );
    }

    #[test]
    fn mapper_drops_unmappable_centers() {
        let img = GrayImage::new(100, 80);
        let markers = vec![marker([10.0, 10.0]), marker([60.0, 10.0])];
        let mapper = RejectingMapper;
        let (result, _) = run(&img, markers, &no_global_filter_config(), Some(&mapper)).split(1);

        assert_eq!(result.detected_markers.len(), 1);
        assert_eq!(result.detected_markers[0].center, [10.0, 10.0]);
        assert_eq!(result.detected_markers[0].center_mapped, Some([10.0, 10.0]));
        assert!(result.detected_markers[0].board_xy_mm.is_none());
    }

    #[test]
    fn invalid_id_is_cleared_and_board_xy_is_none() {
        let img = GrayImage::new(100, 80);
        let config = no_global_filter_config();
        let invalid_id = config.target.max_marker_id().expect("coded target") + 1;
        let markers = vec![marker_with_id(invalid_id, [12.0, 22.0])];
        let (result, _) = run(&img, markers, &config, None).split(1);

        assert_eq!(result.detected_markers.len(), 1);
        assert_eq!(result.detected_markers[0].id, None);
        assert!(result.detected_markers[0].board_xy_mm.is_none());
    }

    #[test]
    fn serialization_omits_none_board_xy_and_includes_finite_when_present() {
        let img = GrayImage::new(100, 80);
        let config = no_global_filter_config();
        let markers = vec![marker([12.0, 22.0]), marker_with_id(0, [20.0, 30.0])];
        let (result, _) = run(&img, markers, &config, None).split(1);
        let json = serde_json::to_value(&result).expect("serialize detection result");
        let detected = json
            .get("detected_markers")
            .and_then(|v| v.as_array())
            .expect("detected markers array");

        assert!(detected[0].get("board_xy_mm").is_none());
        let board_xy = detected[1]
            .get("board_xy_mm")
            .and_then(|v| v.as_array())
            .expect("board_xy_mm must be present for valid id");
        assert_eq!(board_xy.len(), 2);
        assert!(
            board_xy
                .iter()
                .all(|v| v.as_f64().is_some_and(|x| x.is_finite()))
        );
    }
}
