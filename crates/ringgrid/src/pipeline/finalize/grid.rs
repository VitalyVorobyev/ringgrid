//! Grid-first finalize path, for every target: grid labeling, origin
//! anchoring, cell identification, coordinate-keyed completion, and the
//! board-frame output contract.
//!
//! Every fitted ring — decoded or not — is labeled by the lattice; decoded IDs
//! serve only as origin evidence (dots on plain targets), and each anchored
//! marker is identified by its cell: its `grid_coord` and board position, and
//! the cell's ID when the cell carries one. Views without a labeled grid — or,
//! on a target whose cells carry codes, without an anchored one — go to
//! [`super::fallback`].

use crate::pipeline::time_compat::{Instant, duration_ms};

use std::collections::HashSet;

use image::GrayImage;
use projective_grid::Coord;

use super::common::{
    complete_at_border, drop_unmappable_markers_with_warning, map_centers_to_image, phase_final_h,
    phase_geometric_verify, sync_marker_board_correspondence_with_logging,
};
use super::fallback::{finalize_decode_anchored_fallback, finalize_unlabeled_result};
use super::{annotate_radius_ratios, apply_marker_fixup, meets_output_contract};
use crate::detector::completion::decode_contradicts_cell;
use crate::detector::{DetectionSource, MarkerRecord};
use crate::homography::fit_homography_ransac;
use crate::pipeline::anchor::CoordMap;
use crate::pipeline::{
    CompletionScope, DetectConfig, DetectionFrame, PipelineResult, apply_projective_centers,
    complete_with_h, marker_cell_coord, matrix3_to_array,
};
use crate::pixelmap::PixelMapper;
use crate::target::TargetLayout;

/// Outcome counts of [`identify_cells`].
#[derive(Debug, Default)]
struct IdentifyStats {
    /// Labeled markers whose anchored cell lies off the board (removed).
    n_off_board: usize,
    /// Undecoded markers that took their ID from their anchored cell.
    n_id_from_cell: usize,
    /// Decoded markers whose decode names another board cell than their
    /// anchored one — a cell with another ID, or one without an ID; they
    /// leave the labeling (see [`identify_cells`]).
    n_id_contradicted: usize,
}

/// Remap every labeled marker to its absolute board cell and position, and
/// give it the cell's ID — `None` for a cell that carries none. Markers
/// labeled outside the board are removed: the labeling only reaches them
/// through a lattice error.
///
/// A marker whose own decode names a *different board cell* — whether its
/// anchored cell carries another ID or none (a sparse coded target's plain
/// cell prints no code band) — is not identified with the cell: either the
/// decode is a misread or the label is wrong (a lattice slip under
/// distortion, a ring of a second board labeled into this one), and nothing
/// here tells which. It is returned unlabeled, for the join (its own decode,
/// if a homography agrees) or completion (a refit at its cell) to place it. A
/// decode naming no board cell is a misread and is overridden.
fn identify_cells(
    markers: &mut Vec<MarkerRecord>,
    coord_map: CoordMap,
    target: &TargetLayout,
) -> (IdentifyStats, Vec<MarkerRecord>) {
    let mut stats = IdentifyStats::default();
    let mut contradicted = Vec::new();
    for mut m in std::mem::take(markers) {
        let Some(c) = m.grid_coord else {
            markers.push(m);
            continue;
        };
        let board = coord_map.apply(Coord::new(c[0], c[1]));
        let Some(xy) = target.lattice_cell_xy_mm(board) else {
            stats.n_off_board += 1;
            continue;
        };
        let cell_id = target.lattice_id_of(board);
        if decode_contradicts_cell(&m, cell_id, target) {
            stats.n_id_contradicted += 1;
            m.grid_coord = None;
            m.board_xy_mm = None;
            contradicted.push(m);
            continue;
        }
        if m.id.is_none() && cell_id.is_some() {
            stats.n_id_from_cell += 1;
        }
        m.grid_coord = Some([board.u, board.v]);
        m.board_xy_mm = Some([f64::from(xy[0]), f64::from(xy[1])]);
        m.id = cell_id;
        markers.push(m);
    }
    (stats, contradicted)
}

/// Resolve the board origin and, on success, identify every labeled marker
/// with its absolute board cell and replace the frame homography with the
/// anchored board homography. Returns the markers taken out of the labeling
/// (see [`identify_cells`]), or `None` when the origin is unresolved.
fn phase_anchor(
    gray: &GrayImage,
    markers: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    h_current: &mut nalgebra::Matrix3<f64>,
) -> Option<Vec<MarkerRecord>> {
    let res = crate::pipeline::anchor::resolve_origin(gray, markers, &config.target, mapper)?;
    let (stats, contradicted) = identify_cells(markers, res.coord_map, &config.target);
    tracing::info!(?stats, "grid-first cell identification");
    *h_current = res.h;
    Some(contradicted)
}

/// Let decoded rings the labeler dropped join the anchored grid on the same
/// terms the decode-anchored global filter accepts a decode: a RANSAC
/// homography over every identified marker plus every dropped ring whose
/// decoded cell is still free, at the configured inlier threshold. Dropped
/// rings that are inliers join with their decoded cell, and the RANSAC
/// homography (fit over the whole view, not just the labeled patch, whose
/// homography extrapolates poorly) replaces `h` — unless most identified
/// markers are outliers to it. Identified markers stay regardless — geometric
/// verify judges them. Returns the number joined (none without decoded
/// dropped rings — on a plain target always).
fn join_decoded_unlabeled(
    markers: &mut Vec<MarkerRecord>,
    pool: &mut Vec<MarkerRecord>,
    h: &mut nalgebra::Matrix3<f64>,
    config: &DetectConfig,
) -> usize {
    let target = &config.target;
    let mut present: HashSet<Coord> = markers
        .iter()
        .filter_map(|m| marker_cell_coord(m, target))
        .collect();
    // Pool candidates: decoded onto a free board cell (first claim wins).
    let mut candidates: Vec<(usize, Coord, [f64; 2])> = Vec::new();
    for (i, m) in pool.iter().enumerate() {
        let Some(c) = m.id.and_then(|id| target.lattice_coord_of_id(id)) else {
            continue;
        };
        if let Some(xy) = target.lattice_cell_xy_mm(c).filter(|_| present.insert(c)) {
            candidates.push((i, c, [f64::from(xy[0]), f64::from(xy[1])]));
        }
    }
    if candidates.is_empty() {
        return 0;
    }
    let identified = markers
        .iter()
        .filter_map(|m| Some((m.board_xy_mm?, m.center)));
    let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = identified
        .chain(candidates.iter().map(|&(i, _, xy)| (xy, pool[i].center)))
        .unzip();
    let Ok(fit) = fit_homography_ransac(&src, &dst, &config.advanced.ransac_homography) else {
        return 0;
    };
    // Accept the fit only when the candidates it joins are corroboration in
    // their own right — `min_inliers` of them, as any decode-anchored
    // homography needs — and most identified markers stay inliers. A few
    // misread candidates far from a small anchored patch otherwise bend the
    // fit (precision harness: 15 identified rings plus 2 joined misreads out of
    // 150 candidates on an Extended board bent the homography a lattice row,
    // and completion along it reported 365 wrong IDs).
    let n_identified = src.len() - candidates.len();
    let (identified_mask, candidate_mask) = fit.inlier_mask.split_at(n_identified);
    let n_identified_inliers = identified_mask.iter().filter(|&&inlier| inlier).count();
    let n_candidate_inliers = candidate_mask.iter().filter(|&&inlier| inlier).count();
    if n_candidate_inliers < config.advanced.ransac_homography.min_inliers
        || 2 * n_identified_inliers <= n_identified
    {
        tracing::info!(
            n_identified,
            n_identified_inliers,
            n_candidate_inliers,
            "grid-first: join homography not corroborated; nothing joined"
        );
        return 0;
    }
    *h = fit.h;
    let mut joined: Vec<usize> = Vec::new();
    for (k, &(i, c, xy)) in candidates.iter().enumerate() {
        if fit
            .inlier_mask
            .get(n_identified + k)
            .copied()
            .unwrap_or(false)
        {
            pool[i].grid_coord = Some([c.u, c.v]);
            pool[i].board_xy_mm = Some(xy);
            joined.push(i);
        }
    }
    // Remove back to front so pool indices stay valid.
    joined.sort_unstable();
    for &i in joined.iter().rev() {
        markers.push(pool.swap_remove(i));
    }
    tracing::info!(
        n_candidates = candidates.len(),
        n_joined = joined.len(),
        "grid-first: decoded unlabeled rings joined"
    );
    joined.len()
}

/// Anchor an unresolved labeling once more after its relative completion. The
/// labeler returns one connected component, which can stop short of the
/// origin dots, and dots are verified only next to labeled rings
/// (`pipeline::anchor`); completion grows the patch over the visible board.
/// Only a target without codes gets here unresolved (one with codes falls back
/// before completion). Returns whether the origin is now resolved.
fn reanchor_completed(
    gray: &GrayImage,
    markers: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    h_current: &mut nalgebra::Matrix3<f64>,
) -> bool {
    phase_anchor(gray, markers, config, mapper, h_current).is_some()
}

/// Coordinate-keyed completion plus projective-center correction for the newly
/// refitted markers only (adopted rings were corrected before labeling).
///
/// A board anchored by decoded IDs (a target with coded cells, dense or
/// sparse) grows the identified patch outward first, adopting the rings the
/// labeler dropped before refitting, then sweeps the rest of the board once
/// (a growth stall — a lattice ring with nothing fittable — must not hide the
/// cells beyond it). Every board cell is a target; one that carries an ID
/// gives it to its refit.
///
/// The cells near the image border come last ([`complete_at_border`]).
///
/// A plain target keeps its own completion, deliberately: an anchored one
/// (origin dots) only grows, without the pool and without the sweep; an
/// unanchored one grows in its relative frame. Pool and sweep would change
/// its detections (more cells on partial and oblique views, centres of
/// re-adopted rings moved by up to 0.6 px) without evidence that they are
/// better for precision; that study is ALGO-030 (`docs/backlog.md`).
///
/// A labeled ring the output contract would drop ([`meets_output_contract`]:
/// its projective centre correction failed, its confidence is below
/// `min_confidence`, or its outer ring is far smaller than its neighbours')
/// has its cell offered to completion's refit like a missing one, under the
/// same gates, and is put back unchanged when the refit does not take the
/// cell.
fn phase_grid_completion(
    gray: &GrayImage,
    h_current: &nalgebra::Matrix3<f64>,
    markers: &mut Vec<MarkerRecord>,
    mut unlabeled: Vec<MarkerRecord>,
    config: &DetectConfig,
    anchored: bool,
    mapper: Option<&dyn PixelMapper>,
) -> usize {
    // Offered only once anchored: an unresolved plain labeling re-anchors on
    // the completed patch, which a reshuffled patch can cost (precision
    // harness, plain rect at 60°: anchored before, relative after).
    let unreportable = if anchored {
        take_unreportable_labeled(markers, config)
    } else {
        Vec::new()
    };
    let n_before = markers.len();
    let mut complete = |scope, pool: &mut Vec<MarkerRecord>| {
        complete_with_h(gray, h_current, markers, pool, config, scope, mapper)
    };
    match (anchored, config.target.is_coded()) {
        (true, true) => {
            complete(CompletionScope::BoardPatch, &mut unlabeled);
            complete(CompletionScope::Board, &mut unlabeled);
        }
        // Plain, origin dots: growth only (ALGO-030).
        (true, false) => {
            complete(CompletionScope::BoardPatch, &mut Vec::new());
        }
        (false, _) => {
            complete(CompletionScope::Relative, &mut Vec::new());
        }
    }
    // Refits first (stable: a pool-less run keeps its order), then correct them.
    let added = &mut markers[n_before..];
    added.sort_by_key(|m| m.source != DetectionSource::Completion);
    let n_refit = added
        .iter()
        .take_while(|m| m.source == DetectionSource::Completion)
        .count();
    if n_refit > 0 {
        apply_projective_centers(gray, mapper, &mut added[..n_refit], config);
    }
    if anchored {
        complete_at_border(gray, h_current, markers, config, mapper);
    }
    let n_added = markers.len() - n_before;
    restore_unreportable(markers, unreportable, &config.target);
    n_added
}

/// Remove and return the labeled markers the output contract would drop (see
/// [`phase_grid_completion`]).
fn take_unreportable_labeled(
    markers: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
) -> Vec<MarkerRecord> {
    let (unreportable, kept): (Vec<_>, Vec<_>) = std::mem::take(markers)
        .into_iter()
        .partition(|m| m.grid_coord.is_some() && !meets_output_contract(m, config));
    *markers = kept;
    unreportable
}

/// Put back the unreportable markers whose cell completion left free.
fn restore_unreportable(
    markers: &mut Vec<MarkerRecord>,
    unreportable: Vec<MarkerRecord>,
    target: &TargetLayout,
) {
    let present: HashSet<Coord> = markers
        .iter()
        .filter_map(|m| marker_cell_coord(m, target))
        .collect();
    markers.extend(
        unreportable
            .into_iter()
            .filter(|m| marker_cell_coord(m, target).is_none_or(|c| !present.contains(&c))),
    );
}

/// Frame of a grid labeling: absolute once the board is anchored (decoded
/// IDs or origin dots), else the canonical relative frame (plain targets).
fn labeling_frame(anchored: bool) -> crate::pipeline::BoardFrameKind {
    if anchored {
        crate::pipeline::BoardFrameKind::Absolute
    } else {
        crate::pipeline::BoardFrameKind::RelativeCanonical
    }
}

/// Public board-frame contract: millimeter positions only in the absolute
/// board frame — a wrong millimeter position is worse than none.
fn enforce_frame_contract(markers: &mut [MarkerRecord], frame: crate::pipeline::BoardFrameKind) {
    if frame == crate::pipeline::BoardFrameKind::RelativeCanonical {
        for m in markers.iter_mut() {
            m.board_xy_mm = None;
        }
    }
}

/// Result when no grid can be labeled (or, on a target whose cells carry
/// codes, anchored): such a target falls back to the decode-anchored global
/// filter — its decodes are the evidence that still can anchor it — and a
/// target without codes passes its markers through unlabeled.
fn unlabeled_fallback(
    gray: &GrayImage,
    markers: Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    homography_frame: DetectionFrame,
    image_size: [u32; 2],
) -> PipelineResult {
    let finalize = if config.target.is_coded() {
        finalize_decode_anchored_fallback
    } else {
        finalize_unlabeled_result
    };
    finalize(gray, markers, config, mapper, homography_frame, image_size)
}

/// Grid-first finalize: grid assignment → origin anchor (+ cell
/// identification) → completion → (plain, unresolved: origin anchor on the
/// completed patch) → marker fixup → final H refit → geometric verify.
///
/// `assign_plain_grid` labels every fitted ring and keeps the frame-homography
/// inliers; `resolve_origin` decides whether outputs are absolute board-frame
/// or stay in the canonical relative frame (`board_xy_mm` cleared). A target
/// whose cells carry codes (fully or sparsely) requires the absolute frame —
/// its frame is defined by its codes, and an unanchored view of it is left
/// with no labels rather than relative ones: without an anchor it falls back
/// to the decode-anchored global filter on the unlabeled input.
pub(super) fn finalize_grid_result(
    gray: &GrayImage,
    corrected_markers: Vec<MarkerRecord>,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    homography_frame: DetectionFrame,
    image_size: [u32; 2],
) -> PipelineResult {
    let total_start = Instant::now();
    let markers_in = corrected_markers.len();
    // Labeling drops unlabeled rings in place; keep the input for the
    // decode-anchored fallback when the origin then fails to anchor.
    let fallback_input = config.target.is_coded().then(|| corrected_markers.clone());
    let mut final_markers = corrected_markers;

    let assign_start = Instant::now();
    let Some(assignment) = crate::pipeline::assign::assign_plain_grid(
        &mut final_markers,
        &config.target,
        &config.advanced.ransac_homography,
    ) else {
        return unlabeled_fallback(
            gray,
            final_markers,
            config,
            mapper,
            homography_frame,
            image_size,
        );
    };
    let assign_elapsed = assign_start.elapsed();
    let markers_after_assign = final_markers.len();
    let mut h_current = assignment.h;

    let anchor_start = Instant::now();
    let contradicted = phase_anchor(gray, &mut final_markers, config, mapper, &mut h_current);
    let anchored = contradicted.is_some();
    let anchor_elapsed = anchor_start.elapsed();
    if let (false, Some(input)) = (anchored, fallback_input) {
        tracing::info!("grid-first: origin unresolved; decode-anchored fallback");
        return finalize_decode_anchored_fallback(
            gray,
            input,
            config,
            mapper,
            homography_frame,
            image_size,
        );
    }

    let mut unlabeled = assignment.unlabeled;
    unlabeled.extend(contradicted.into_iter().flatten());
    if anchored {
        join_decoded_unlabeled(&mut final_markers, &mut unlabeled, &mut h_current, config);
    }

    let completion_start = Instant::now();
    let n_completed = phase_grid_completion(
        gray,
        &h_current,
        &mut final_markers,
        unlabeled,
        config,
        anchored,
        mapper,
    );
    let completion_elapsed = completion_start.elapsed();
    let retry_start = Instant::now();
    let anchored =
        anchored || reanchor_completed(gray, &mut final_markers, config, mapper, &mut h_current);
    let anchor_elapsed = anchor_elapsed + retry_start.elapsed();
    let frame = labeling_frame(anchored);
    // ID-keyed recovery + axis-ratio filter, before the final H.
    apply_marker_fixup(gray, &mut final_markers, config, mapper, frame);
    drop_unmappable_markers_with_warning(&mut final_markers, mapper);
    let (final_h_mat, final_ransac) = phase_final_h(
        &final_markers,
        Some(h_current),
        Some(assignment.ransac),
        config,
    );
    // Labels against IDs (see `sync_marker_board_correspondence`).
    sync_marker_board_correspondence_with_logging(&mut final_markers, &config.target, frame);

    // Precision-first geometric verification in the working frame, over all
    // labeled markers including completed ones.
    let geom_stats = phase_geometric_verify(&mut final_markers, final_h_mat.as_ref(), config);
    if let Some(mapper) = mapper {
        map_centers_to_image(&mut final_markers, mapper);
    }
    annotate_radius_ratios(&mut final_markers, config);
    enforce_frame_contract(&mut final_markers, frame);

    let result = PipelineResult {
        markers: final_markers,
        unverified: geom_stats.removed,
        homography_frame,
        image_size,
        homography: final_h_mat.as_ref().map(matrix3_to_array),
        board_frame: Some(frame),
        ransac: final_ransac,
        ..PipelineResult::default()
    };

    tracing::info!(
        markers_in,
        markers_after_assign,
        n_completed,
        n_geom_removed = result.unverified.len(),
        markers_out = result.markers.len(),
        anchored,
        assign_ms = duration_ms(assign_elapsed),
        anchor_ms = duration_ms(anchor_elapsed),
        completion_ms = duration_ms(completion_elapsed),
        total_ms = duration_ms(total_start.elapsed()),
        "finalize(grid) timing summary"
    );

    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marker::DecodeMetrics;
    use crate::target::layout::sparse_coded_hex;
    use projective_grid::expert::lattice::GridTransform;

    fn ring_at(coord: Coord, decoded: Option<usize>) -> MarkerRecord {
        MarkerRecord {
            id: decoded,
            decode: decoded.map(|id| DecodeMetrics {
                observed_word: 0,
                best_id: id,
                rotation: 0.0,
            }),
            grid_coord: Some([coord.u, coord.v]),
            ..MarkerRecord::default()
        }
    }

    /// Identification is per cell: a cell's ID (or none) goes to its ring; a
    /// decode naming another cell — also on a cell without an ID — takes the
    /// ring out of the labeling.
    #[test]
    fn identify_gives_each_ring_its_cells_id_or_none() {
        let target = sparse_coded_hex(2);
        let coded: Vec<&crate::TargetCell> =
            target.cells().iter().filter(|c| c.id.is_some()).collect();
        let plain: Vec<&crate::TargetCell> =
            target.cells().iter().filter(|c| c.id.is_none()).collect();
        let mut markers = vec![
            ring_at(coded[0].coord.lattice(), coded[0].id), // decoded, agrees
            ring_at(coded[1].coord.lattice(), None),        // undecoded coded cell
            ring_at(plain[0].coord.lattice(), None),        // plain cell
            ring_at(plain[1].coord.lattice(), coded[2].id), // decode on a plain cell
            ring_at(coded[3].coord.lattice(), coded[4].id), // decode naming another cell
        ];
        let identity = CoordMap::new(GridTransform::identity(target.lattice_kind()), [0, 0]);
        let (stats, contradicted) = identify_cells(&mut markers, identity, &target);

        assert_eq!(stats.n_id_from_cell, 1);
        assert_eq!(stats.n_id_contradicted, 2);
        assert_eq!(contradicted.len(), 2);
        assert!(contradicted.iter().all(|m| m.grid_coord.is_none()));
        assert_eq!(markers.len(), 3);
        for m in &markers {
            let c = Coord::new(m.grid_coord.unwrap()[0], m.grid_coord.unwrap()[1]);
            assert_eq!(m.id, target.lattice_id_of(c));
            let xy = target.lattice_cell_xy_mm(c).unwrap();
            assert_eq!(m.board_xy_mm, Some([f64::from(xy[0]), f64::from(xy[1])]));
        }
        assert!(markers.iter().any(|m| m.id.is_none()), "plain cell kept");
    }
}
