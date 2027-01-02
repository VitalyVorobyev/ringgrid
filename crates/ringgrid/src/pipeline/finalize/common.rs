//! Helpers shared by the grid-first path and its fallbacks.

use crate::detector::MarkerRecord;
use crate::homography::{RansacStats, homography_project};
use crate::pipeline::geometric_verify::{
    GeometricVerifyStats, annotate_h_reproj_err_px, drop_unconfirmed_border_refits,
    geometric_verify_filter, local_pitch_px,
};
use crate::pipeline::{
    BoardFrameKind, CompletionScope, DetectConfig, apply_projective_centers, complete_with_h,
    compute_h_stats, mean_reproj_error_px, refit_homography,
};
use crate::pixelmap::PixelMapper;
use crate::target::TargetLayout;
use image::GrayImage;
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

/// Complete the cells near the image border, once every other cell is settled
/// and corrected, and keep the refits that decoded neighbours confirm. A board
/// without codes has nothing that could confirm one and is left alone.
pub(super) fn complete_at_border(
    gray: &GrayImage,
    h: &nalgebra::Matrix3<f64>,
    markers: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
) {
    if !config.target.is_coded() {
        return;
    }
    let n_before = markers.len();
    complete_with_h(
        gray,
        h,
        markers,
        &mut Vec::new(),
        config,
        CompletionScope::Border,
        mapper,
    );
    apply_projective_centers(gray, mapper, &mut markers[n_before..], config);
    drop_unconfirmed_border_refits(markers, n_before, &config.target);
}

/// Whether the refit `h_new` puts most rings the detection labeled itself
/// nearer to another cell than to their own (`h_cur` gives the pitch). Many
/// wrongly completed rings pull a refit to a compromise that has the smaller
/// mean error and fits neither them nor the board.
fn leaves_own_rings(
    h_cur: &nalgebra::Matrix3<f64>,
    h_new: &nalgebra::Matrix3<f64>,
    markers: &[MarkerRecord],
    target: &TargetLayout,
) -> bool {
    let spacing_mm = f64::from(target.min_center_spacing_mm());
    let (mut n_own, mut n_left) = (0usize, 0usize);
    for (m, xy) in markers
        .iter()
        .filter(|m| !m.completed)
        .filter_map(|m| Some((m, m.board_xy_mm?)))
    {
        let p = homography_project(h_new, xy[0], xy[1]);
        let off = (p[0] - m.center[0]).hypot(p[1] - m.center[1]);
        n_own += 1;
        n_left += usize::from(off > 0.5 * local_pitch_px(h_cur, xy, spacing_mm));
    }
    2 * n_left > n_own
}

/// Final homography: with at least ten labeled markers, refit over all of
/// them and keep whichever of the refit and `h_current` reprojects better;
/// stats are recomputed for the kept homography. A refit that
/// [`leaves_own_rings`] is not kept.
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
                if leaves_own_rings(&h_cur, &h_new, final_markers, &config.target) {
                    return (Some(h_cur), ransac_stats);
                }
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
/// cell by cell, in the labeling's `frame`. Returns the number of markers
/// whose ID was cleared.
///
/// In the absolute frame (every target with codes; a plain target whose
/// origin resolved):
/// - A marker with an ID takes that ID's cell and board position (the
///   decode-anchored paths label their markers this way). An ID naming no
///   board cell, or a cell other than the one the marker is labeled with —
///   another coded cell, or a cell that carries no ID — is a contradiction
///   (ADR-023: nothing tells whether the decode or the label is wrong): the
///   marker loses ID and label.
/// - A marker without an ID keeps its label only on a board cell that carries
///   no ID (a plain target's cell, a sparse coded target's uncoded one). A
///   label off the board is a labeling error, and a cell that carries an ID
///   always gives it to the marker labeled with it (`identify_cells`,
///   completion), so an ID-less marker there is inconsistent: both lose the
///   label.
///
/// In the relative frame (a plain target whose origin did not resolve)
/// labels are lattice coordinates that may lie off the board and no cell
/// carries an ID: labels are kept, and an ID — which no plain target has —
/// is cleared with its label.
pub(super) fn sync_marker_board_correspondence(
    markers: &mut [MarkerRecord],
    target: &TargetLayout,
    frame: BoardFrameKind,
) -> usize {
    let mut n_cleared_ids = 0usize;
    for marker in markers.iter_mut() {
        let label = marker.grid_coord.map(|c| Coord::new(c[0], c[1]));
        let keep = match (frame, marker.id) {
            (BoardFrameKind::Absolute, Some(id)) => {
                match target.lattice_coord_of_id(id).zip(target.xy_mm_of_id(id)) {
                    Some((c, xy)) if label.is_none_or(|l| l == c) => {
                        marker.grid_coord = Some([c.u, c.v]);
                        marker.board_xy_mm = Some([f64::from(xy[0]), f64::from(xy[1])]);
                        true
                    }
                    _ => false,
                }
            }
            (BoardFrameKind::Absolute, None) => label.is_some_and(|c| {
                target.lattice_cell_xy_mm(c).is_some() && target.lattice_id_of(c).is_none()
            }),
            (BoardFrameKind::RelativeCanonical, id) => id.is_none() && label.is_some(),
        };
        if !keep {
            n_cleared_ids += usize::from(marker.id.is_some());
            marker.id = None;
            marker.grid_coord = None;
            marker.board_xy_mm = None;
        }
    }
    n_cleared_ids
}

pub(super) fn sync_marker_board_correspondence_with_logging(
    markers: &mut [MarkerRecord],
    target: &TargetLayout,
    frame: BoardFrameKind,
) {
    let n_cleared_ids = sync_marker_board_correspondence(markers, target, frame);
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
        let xy = target.lattice_cell_xy_mm(coord).expect("on board");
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
        (
            coded.coord.lattice(),
            coded.id.unwrap(),
            plain.coord.lattice(),
        )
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
        assert_eq!(
            sync_marker_board_correspondence(&mut markers, &target, BoardFrameKind::Absolute),
            0
        );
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
        assert_eq!(
            sync_marker_board_correspondence(&mut markers, &target, BoardFrameKind::Absolute),
            1
        );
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
        sync_marker_board_correspondence(&mut markers, &target, BoardFrameKind::Absolute);
        assert_eq!(markers[0].grid_coord, Some([coded.u, coded.v]));
        assert!(markers[0].board_xy_mm.is_some());
    }

    #[test]
    fn sync_clears_an_id_less_label_off_the_board() {
        // The absolute frame: a label off the board is a labeling error.
        let target = sparse_coded_hex(2);
        let mut markers = vec![MarkerRecord {
            grid_coord: Some([400, -400]),
            board_xy_mm: Some([1.0, 2.0]),
            ..MarkerRecord::default()
        }];
        assert!(target.lattice_cell_xy_mm(Coord::new(400, -400)).is_none());
        assert_eq!(
            sync_marker_board_correspondence(&mut markers, &target, BoardFrameKind::Absolute),
            0
        );
        let m = &markers[0];
        assert_eq!((m.id, m.grid_coord, m.board_xy_mm), (None, None, None));
    }

    #[test]
    fn sync_leaves_relative_frame_labels_alone() {
        // Unanchored plain labels are lattice coordinates, possibly off the
        // board; they are kept. An ID cannot belong there and is cleared.
        let target = TargetLayout::rect_24x24();
        let mut markers = vec![
            MarkerRecord {
                grid_coord: Some([400, -400]),
                board_xy_mm: Some([1.0, 2.0]),
                ..MarkerRecord::default()
            },
            MarkerRecord {
                id: Some(3),
                grid_coord: Some([0, 0]),
                ..MarkerRecord::default()
            },
        ];
        assert_eq!(
            sync_marker_board_correspondence(
                &mut markers,
                &target,
                BoardFrameKind::RelativeCanonical
            ),
            1
        );
        assert_eq!(markers[0].grid_coord, Some([400, -400]));
        assert_eq!(markers[0].board_xy_mm, Some([1.0, 2.0]));
        let m = &markers[1];
        assert_eq!((m.id, m.grid_coord, m.board_xy_mm), (None, None, None));
    }
}
