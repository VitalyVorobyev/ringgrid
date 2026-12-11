//! Helpers shared by the grid-first path and its fallbacks.

use crate::detector::MarkerRecord;
use crate::homography::RansacStats;
use crate::pipeline::geometric_verify::{
    GeometricVerifyStats, annotate_h_reproj_err_px, geometric_verify_filter,
};
use crate::pipeline::{DetectConfig, compute_h_stats, mean_reproj_error_px, refit_homography};
use crate::pixelmap::PixelMapper;
use crate::target::TargetLayout;
use projective_grid::Coord;

/// Run the geometric verification gate, or — when it is disabled — only annotate
/// the reprojection diagnostic so opt-out callers can filter on it themselves.
/// Returns the gate stats (empty when disabled).
///
/// With photometric refinement the gate is deferred to the output contract
/// ([`super::apply_output_contract`]), which runs it on the refined centres:
/// an edge-fitted centre of a blurred, eccentric ring is biased by 2–3 px,
/// beyond the 2 px global floor, while its photometric centre is not.
pub(super) fn phase_geometric_verify(
    markers: &mut Vec<MarkerRecord>,
    final_h: Option<&nalgebra::Matrix3<f64>>,
    config: &DetectConfig,
) -> GeometricVerifyStats {
    if config.advanced.geometric_verify && !config.circle_refinement.uses_photometric() {
        geometric_verify_filter(markers, final_h, &config.target)
    } else {
        annotate_h_reproj_err_px(markers, final_h);
        GeometricVerifyStats::default()
    }
}

/// Final homography: with at least ten labeled markers, refit over all of
/// them and keep whichever of the refit and `h_current` reprojects better;
/// stats are recomputed for the kept homography.
pub(super) fn phase_final_h(
    final_markers: &[MarkerRecord],
    h_current: Option<nalgebra::Matrix3<f64>>,
    mut ransac_stats: Option<RansacStats>,
    config: &DetectConfig,
) -> (Option<nalgebra::Matrix3<f64>>, Option<RansacStats>) {
    let final_h_matrix = if final_markers.len() >= 10 {
        let h_refit = refit_homography(
            final_markers,
            &config.advanced.ransac_homography,
            &config.target,
        )
        .map(|(h, _)| h);
        match (h_current, h_refit) {
            (Some(h_cur), Some(h_new)) => {
                let cur_err = mean_reproj_error_px(&h_cur, final_markers, &config.target);
                let new_err = mean_reproj_error_px(&h_new, final_markers, &config.target);
                if new_err.is_finite() && (new_err < cur_err || !cur_err.is_finite()) {
                    Some(h_new)
                } else {
                    Some(h_cur)
                }
            }
            (None, Some(h_new)) => Some(h_new),
            (Some(h_cur), None) => Some(h_cur),
            (None, None) => None,
        }
    } else {
        h_current
    };

    let final_ransac = final_h_matrix
        .as_ref()
        .and_then(|h| {
            compute_h_stats(
                h,
                final_markers,
                config.advanced.ransac_homography.inlier_threshold,
                &config.target,
            )
        })
        .or_else(|| ransac_stats.take());

    (final_h_matrix, final_ransac)
}

fn drop_unmappable_markers(markers: &mut Vec<MarkerRecord>, mapper: &dyn PixelMapper) -> usize {
    let before = markers.len();
    markers.retain(|m| {
        mapper
            .working_to_image_pixel(m.center)
            .map(|p| p[0].is_finite() && p[1].is_finite())
            .unwrap_or(false)
    });
    before.saturating_sub(markers.len())
}

pub(super) fn drop_unmappable_markers_with_warning(
    markers: &mut Vec<MarkerRecord>,
    mapper: Option<&dyn PixelMapper>,
) {
    let Some(mapper) = mapper else {
        return;
    };
    let dropped = drop_unmappable_markers(markers, mapper);
    if dropped > 0 {
        tracing::warn!(
            dropped,
            "dropping markers whose mapped centers cannot be converted to image frame"
        );
    }
}

pub(super) fn map_centers_to_image(markers: &mut [MarkerRecord], mapper: &dyn PixelMapper) {
    for marker in markers.iter_mut() {
        let center_mapped = marker.center;
        marker.center_mapped = Some(center_mapped);
        if let Some(center_image) = mapper.working_to_image_pixel(center_mapped) {
            marker.center = center_image;
        }
    }
}

/// Reconcile every marker's label (`grid_coord`, `board_xy_mm`) with its ID,
/// cell by cell. Returns the number of markers whose ID was cleared.
///
/// - A marker with an ID takes that ID's cell and board position (the
///   decode-anchored paths label their markers this way). An ID naming no
///   board cell, or a cell other than the one the marker is labeled with —
///   another coded cell, or a cell that carries no ID — is a contradiction
///   (ADR-023: nothing tells whether the decode or the label is wrong): the
///   marker loses ID and label.
/// - A marker without an ID keeps a label whose cell carries no ID (a plain
///   target's cell, or a sparse coded target's uncoded one; in the relative
///   frame, which only targets without codes reach, no cell carries one). A
///   cell that carries an ID always gives it to the marker labeled with it
///   (`identify_cells`, completion), so an ID-less marker there is
///   inconsistent and loses its label.
pub(super) fn sync_marker_board_correspondence(
    markers: &mut [MarkerRecord],
    target: &TargetLayout,
) -> usize {
    let mut n_cleared_ids = 0usize;
    for marker in markers.iter_mut() {
        let label = marker.grid_coord.map(|c| Coord::new(c[0], c[1]));
        match marker.id {
            Some(id) => match target.coord_of_id(id).zip(target.xy_mm_of_id(id)) {
                Some((c, xy)) if label.is_none_or(|l| l == c) => {
                    marker.grid_coord = Some([c.u, c.v]);
                    marker.board_xy_mm = Some([f64::from(xy[0]), f64::from(xy[1])]);
                }
                _ => {
                    marker.id = None;
                    marker.grid_coord = None;
                    marker.board_xy_mm = None;
                    n_cleared_ids += 1;
                }
            },
            None if label.is_some_and(|c| target.id_of(c).is_none()) => {}
            None => {
                marker.grid_coord = None;
                marker.board_xy_mm = None;
            }
        }
    }
    n_cleared_ids
}

pub(super) fn sync_marker_board_correspondence_with_logging(
    markers: &mut [MarkerRecord],
    target: &TargetLayout,
) {
    let n_cleared_ids = sync_marker_board_correspondence(markers, target);
    tracing::debug!(
        n_cleared_ids,
        n_markers = markers.len(),
        "synchronized marker id/board correspondence"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::layout::sparse_coded_hex;

    fn labeled(target: &TargetLayout, coord: Coord, id: Option<usize>) -> MarkerRecord {
        let xy = target.cell_xy_mm(coord).expect("on board");
        MarkerRecord {
            id,
            grid_coord: Some([coord.u, coord.v]),
            board_xy_mm: Some([f64::from(xy[0]), f64::from(xy[1])]),
            ..MarkerRecord::default()
        }
    }

    fn cells(target: &TargetLayout) -> (Coord, usize, Coord) {
        let coded = target.cells().iter().find(|c| c.id.is_some()).unwrap();
        let plain = target.cells().iter().find(|c| c.id.is_none()).unwrap();
        (coded.coord, coded.id.unwrap(), plain.coord)
    }

    #[test]
    fn sync_keeps_an_id_less_label_on_a_cell_without_an_id() {
        let target = sparse_coded_hex(2);
        let (coded, id, plain) = cells(&target);
        let mut markers = vec![
            labeled(&target, plain, None),
            labeled(&target, coded, Some(id)),
        ];
        let before = markers.clone();
        assert_eq!(sync_marker_board_correspondence(&mut markers, &target), 0);
        for (m, b) in markers.iter().zip(&before) {
            assert_eq!(
                (m.id, m.grid_coord, m.board_xy_mm),
                (b.id, b.grid_coord, b.board_xy_mm)
            );
        }
    }

    #[test]
    fn sync_clears_labels_that_contradict_the_cell() {
        let target = sparse_coded_hex(2);
        let (coded, id, plain) = cells(&target);
        let mut markers = vec![
            // An ID on a cell that carries none.
            labeled(&target, plain, Some(id)),
            // No ID on a cell that carries one.
            labeled(&target, coded, None),
        ];
        assert_eq!(sync_marker_board_correspondence(&mut markers, &target), 1);
        for m in &markers {
            assert_eq!((m.id, m.grid_coord, m.board_xy_mm), (None, None, None));
        }
    }

    #[test]
    fn sync_places_an_unlabeled_decode_at_its_cell() {
        let target = sparse_coded_hex(3);
        let (coded, id, _) = cells(&target);
        let mut markers = vec![MarkerRecord {
            id: Some(id),
            ..MarkerRecord::default()
        }];
        sync_marker_board_correspondence(&mut markers, &target);
        assert_eq!(markers[0].grid_coord, Some([coded.u, coded.v]));
        assert!(markers[0].board_xy_mm.is_some());
    }

    #[test]
    fn sync_leaves_plain_target_labels_alone() {
        // Plain labels may be relative-frame coordinates off the board.
        let target = TargetLayout::rect_24x24();
        let mut markers = vec![MarkerRecord {
            grid_coord: Some([400, -400]),
            board_xy_mm: Some([1.0, 2.0]),
            ..MarkerRecord::default()
        }];
        sync_marker_board_correspondence(&mut markers, &target);
        assert_eq!(markers[0].grid_coord, Some([400, -400]));
        assert_eq!(markers[0].board_xy_mm, Some([1.0, 2.0]));
    }
}
