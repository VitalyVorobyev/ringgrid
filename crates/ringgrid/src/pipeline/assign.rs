//! Plain-target grid assignment.
//!
//! Plain (uncoded) rings carry no IDs, so the coded path's decode → global
//! RANSAC filter cannot label them. Instead, fitted ring centers are labeled
//! with lattice coordinates by `projective_grid::detect_grid` (topological
//! labeling only — its detection facade is `f32`), and the frame homography is
//! then refit in `f64` with ringgrid's homography RANSAC over the labeled
//! correspondences. Labels start in a canonical *relative* frame; resolving
//! them to absolute board cells is `pipeline::anchor`'s job.

use std::collections::HashMap;

use nalgebra::Matrix3;
use projective_grid::{
    Coord, DetectionParams, DetectionRequest, Evidence, GridDimensions, GridEntry, LatticeKind,
    PointFeature, detect_grid, expert::lattice::GridTransform,
};

use crate::conic::RansacConfig;
use crate::detector::MarkerRecord;
use crate::homography::{RansacHomographyResult, RansacStats, fit_homography_ransac};
use crate::target::{LatticeGeometry, TargetLayout};

use super::lattice_basis::{BasisCheck, LabeledRing, check_labeling};
use super::symmetry::{symmetry_key, symmetry_table};

/// Assignment-frame position (mm) of a lattice coordinate.
///
/// The model-plane point scaled by the target's nearest-neighbor spacing, so
/// the relative frame has the board's physical scale: an anchored labeling is
/// congruent to the board cell set (rotation + translation away from
/// `cell_xy_mm`).
pub(crate) fn frame_xy_mm(target: &TargetLayout, coord: Coord) -> [f64; 2] {
    let p = target.lattice_kind().model_point(coord);
    let s = f64::from(target.min_center_spacing_mm());
    [s * f64::from(p.x), s * f64::from(p.y)]
}

/// Successful plain-grid assignment. Labeling counts are traced, not carried.
pub(crate) struct GridAssignment {
    /// Frame-mm → working-px homography fitted in `f64` over labeling inliers.
    pub h: Matrix3<f64>,
    /// RANSAC statistics of the frame homography fit.
    pub ransac: RansacStats,
    /// Input markers the labeling dropped (unlabeled or homography outliers),
    /// labels untouched.
    pub unlabeled: Vec<MarkerRecord>,
}

/// Label plain-ring centers with lattice coordinates and fit the frame
/// homography.
///
/// On success, labeled homography-inlier markers survive with
/// `grid_coord` set (canonical relative frame) and `board_xy_mm` set to the
/// assignment-frame mm position; unlabeled and RANSAC-outlier markers are
/// moved to [`GridAssignment::unlabeled`] — mirroring the coded global filter,
/// which also keeps homography inliers only. A labeling in a sheared basis of
/// the lattice is re-indexed, and one no basis reconciles with the rings'
/// shapes is refused ([`check_labeling`]). On failure (`None`) `markers` is
/// left untouched.
pub(crate) fn assign_plain_grid(
    markers: &mut Vec<MarkerRecord>,
    target: &TargetLayout,
    config: &RansacConfig,
) -> Option<GridAssignment> {
    let features: Vec<PointFeature> = markers
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let x = m.center[0] as f32;
            let y = m.center[1] as f32;
            // Built in projective-grid's own nalgebra, which may differ from ours.
            (x.is_finite() && y.is_finite())
                .then(|| PointFeature::new(i, projective_grid::nalgebra::Point2::new(x, y)))
        })
        .collect();
    let n_input = features.len();
    if n_input < 4 {
        tracing::warn!(n_input, "too few ring centers for plain grid labeling");
        return None;
    }

    // Label-residual gate: the same threshold the f64 frame-homography RANSAC
    // below applies. projective-grid's own default (2 px) is checked against
    // its f32, unnormalized DLT, which on large perspective boards leaves
    // residuals of several px on exact positions and drops correct labels.
    let params = DetectionParams::new(config.inlier_threshold as f32);
    let label = |dimensions: Option<GridDimensions>| {
        let request = DetectionRequest::new(target.lattice_kind(), Evidence::Positions(&features))
            .with_params(params.clone());
        detect_grid(match dimensions {
            Some(d) => request.with_dimensions(d),
            None => request,
        })
    };
    // The finder checks its labeling's (u, v) spans against
    // `GridDimensions` in an axis order of its own choosing: on a frontal,
    // axis-aligned view a sub-pixel shift flips it, and a cols x rows bound
    // then refuses a correct labeling of a non-square board (see
    // calib-targets-rs#159). The labels are only defined up to the lattice
    // symmetry anyway (the anchor resolves the board placement), so a
    // labeling that fits the bound turned a quarter is as valid. Hex axial
    // extents do not map onto GridDimensions' width/height semantics; there
    // the finder works unconstrained.
    let solution = match target.lattice() {
        LatticeGeometry::Rect(r) => label(Some(GridDimensions::new(r.cols, r.rows))).or_else(|e| {
            if r.cols == r.rows {
                Err(e)
            } else {
                label(Some(GridDimensions::new(r.rows, r.cols)))
            }
        }),
        LatticeGeometry::Hex(_) => label(None),
    };
    let solution = match solution {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!(error = %e, "plain grid labeling failed");
            return None;
        }
    };

    let mut entries = solution.grid().entries().to_vec();
    // projective-grid labels are only defined up to its lattice symmetry group
    // *including reflections* (hex labels come out uniformly mirrored; square
    // labels are image-axis normalized, which does not guarantee handedness by
    // construction). The relative frame's orientation is decided here, once,
    // for both lattice families.
    canonicalize_entries(target.lattice_kind(), &mut entries);

    let (mut labeled, mut result) = fit_frame_homography(markers, &entries, target, config)?;
    // The labeler sees positions only; on a strongly foreshortened view it
    // can walk a sheared basis of the lattice, which the homography fits just
    // as well. The rings' shapes decide (see `lattice_basis`).
    let rings: Vec<LabeledRing> = labeled
        .iter()
        .zip(&result.inlier_mask)
        .filter(|(_, inlier)| **inlier)
        .filter_map(|((i, c), _)| {
            Some(LabeledRing {
                coord: *c,
                outer: markers[*i].ellipse_outer?,
            })
        })
        .collect();
    match check_labeling(&rings, &result.h, target) {
        BasisCheck::Consistent => {}
        BasisCheck::Relabel(a) => {
            for e in &mut entries {
                e.coord = a.apply(e.coord);
            }
            canonicalize_entries(target.lattice_kind(), &mut entries);
            (labeled, result) = fit_frame_homography(markers, &entries, target, config)?;
        }
        BasisCheck::Inconsistent => return None,
    }
    let n_labeled = labeled.len();
    // Rejection details moved to projective-grid's opt-in diagnostics API in
    // 0.12. The aggregate count remains derivable from our unique input list.
    let n_rejected = n_input.saturating_sub(n_labeled);

    let ransac = RansacStats::from_ransac(&result, n_labeled, config.inlier_threshold);

    let unlabeled = apply_inlier_labels(markers, &labeled, &result.inlier_mask, target);

    tracing::info!(
        n_input,
        n_labeled,
        n_rejected,
        n_inliers = result.n_inliers,
        mean_err_px = ransac.mean_err_px,
        "plain grid assignment complete"
    );

    Some(GridAssignment {
        h: result.h,
        ransac,
        unlabeled,
    })
}

/// Labels of the entries (`(marker index, coord)`) and the frame homography
/// fitted to them by RANSAC; `None` (logged) with fewer than four labels or
/// when the fit fails.
fn fit_frame_homography(
    markers: &[MarkerRecord],
    entries: &[GridEntry],
    target: &TargetLayout,
    config: &RansacConfig,
) -> Option<(Vec<(usize, Coord)>, RansacHomographyResult)> {
    let labeled: Vec<(usize, Coord)> = entries.iter().map(|e| (e.source_index, e.coord)).collect();
    if labeled.len() < 4 {
        tracing::warn!(
            n_labeled = labeled.len(),
            "too few labeled ring centers for frame homography"
        );
        return None;
    }
    let src: Vec<[f64; 2]> = labeled
        .iter()
        .map(|(_, c)| frame_xy_mm(target, *c))
        .collect();
    let dst: Vec<[f64; 2]> = labeled.iter().map(|(i, _)| markers[*i].center).collect();
    match fit_homography_ransac(&src, &dst, config) {
        Ok(r) => Some((labeled, r)),
        Err(e) => {
            tracing::warn!(error = %e, "frame homography RANSAC failed");
            None
        }
    }
}

/// Keep labeled homography inliers only, writing each survivor's `grid_coord`
/// and assignment-frame `board_xy_mm` in place; all other markers are removed
/// (the coded global filter drops its outliers the same way) and returned.
fn apply_inlier_labels(
    markers: &mut Vec<MarkerRecord>,
    labeled: &[(usize, Coord)],
    inlier_mask: &[bool],
    target: &TargetLayout,
) -> Vec<MarkerRecord> {
    let keep: HashMap<usize, Coord> = labeled
        .iter()
        .enumerate()
        .filter(|(j, _)| inlier_mask.get(*j).copied().unwrap_or(false))
        .map(|(_, (i, c))| (*i, *c))
        .collect();
    let mut dropped = Vec::new();
    for (i, mut m) in std::mem::take(markers).into_iter().enumerate() {
        match keep.get(&i) {
            Some(coord) => {
                m.grid_coord = Some([coord.u, coord.v]);
                m.board_xy_mm = Some(frame_xy_mm(target, *coord));
                markers.push(m);
            }
            None => dropped.push(m),
        }
    }
    dropped
}

/// Canonicalize lattice labels into the relative frame: apply the element of
/// the lattice symmetry group (rotations **and** reflections) that makes the
/// labeling orientation-preserving and, among those, best aligns `+u` with
/// image `+x` and `+v` with image `+y`; then rebase the bounding-box minimum
/// to `(0, 0)`. Exactly equal scores (e.g. a patch imaged at 45°) go to the
/// smallest [`symmetry_key`], never to the symmetry table's order.
///
/// Orientation-preserving means the image-frame step vectors
/// `e_u = p(u+1, v) − p(u, v)` and `e_v = p(u, v+1) − p(u, v)` have the same
/// cross-product sign as the lattice model basis
/// ([`LatticeKind::model_point`], which `frame_xy_mm` and the board cell
/// layout share). An opaque planar target images through an
/// orientation-preserving homography, so this is the only physically valid
/// handedness — and the upstream labeler does not fix it, so it is enforced
/// here rather than assumed.
fn canonicalize_entries(kind: LatticeKind, entries: &mut [GridEntry]) {
    if entries.len() < 2 {
        rebase_entries(entries);
        return;
    }

    let mut best: Option<(f32, GridTransform)> = None;
    for &sym in symmetry_table(kind).iter() {
        let Some(score) = alignment_score(kind, entries, sym) else {
            continue;
        };
        let better = |(s, b): (f32, GridTransform)| {
            score > s || (score == s && symmetry_key(sym) < symmetry_key(b))
        };
        if best.is_none_or(better) {
            best = Some((score, sym));
        }
    }

    if let Some((_, sym)) = best {
        for e in entries.iter_mut() {
            e.coord = sym.apply(e.coord);
        }
    }
    rebase_entries(entries);
}

/// How well relabeling `entries` by `sym` aligns `+u` with image `+x` and
/// `+v` with image `+y`: the sum of the two direction cosines (at most 2).
/// `None` when the relabeled patch has no `+u` or no `+v` neighbour pair, or
/// its labeling mirrors the board (see [`canonicalize_entries`]).
fn alignment_score(kind: LatticeKind, entries: &[GridEntry], sym: GridTransform) -> Option<f32> {
    let model_cross = {
        let o = kind.model_point(Coord::new(0, 0));
        let pu = kind.model_point(Coord::new(1, 0)) - o;
        let pv = kind.model_point(Coord::new(0, 1)) - o;
        pu.x * pv.y - pu.y * pv.x
    };
    let pos_by_coord: HashMap<(i32, i32), (f32, f32)> = entries
        .iter()
        .map(|e| {
            let c = sym.apply(e.coord);
            ((c.u, c.v), (e.image_position.x, e.image_position.y))
        })
        .collect();
    let mut keys: Vec<(i32, i32)> = pos_by_coord.keys().copied().collect();
    keys.sort_unstable();
    let mut u_step = (0.0f32, 0.0f32);
    let mut v_step = (0.0f32, 0.0f32);
    let (mut nu, mut nv) = (0u32, 0u32);
    for &(u, v) in &keys {
        let (x, y) = pos_by_coord[&(u, v)];
        if let Some(&(xn, yn)) = pos_by_coord.get(&(u + 1, v)) {
            u_step = (u_step.0 + xn - x, u_step.1 + yn - y);
            nu += 1;
        }
        if let Some(&(xn, yn)) = pos_by_coord.get(&(u, v + 1)) {
            v_step = (v_step.0 + xn - x, v_step.1 + yn - y);
            nv += 1;
        }
    }
    if nu == 0 || nv == 0 {
        return None;
    }
    // Orientation gate: reject transforms whose labeling mirrors the board.
    if (u_step.0 * v_step.1 - u_step.1 * v_step.0) * model_cross <= 0.0 {
        return None;
    }
    let norm = |(x, y): (f32, f32), n: u32| {
        let (x, y) = (x / n as f32, y / n as f32);
        let len = (x * x + y * y).sqrt().max(1e-6);
        (x / len, y / len)
    };
    let (ux, _) = norm(u_step, nu);
    let (_, vy) = norm(v_step, nv);
    Some(ux + vy)
}

/// Shift entry coordinates so the bounding-box minimum is `(0, 0)`. Lattice
/// translations are automorphisms for both families, so this is always safe.
fn rebase_entries(entries: &mut [GridEntry]) {
    let Some(first) = entries.first() else { return };
    let mut min = first.coord;
    for e in entries.iter() {
        min.u = min.u.min(e.coord.u);
        min.v = min.v.min(e.coord.v);
    }
    if min.u != 0 || min.v != 0 {
        for e in entries.iter_mut() {
            e.coord.u -= min.u;
            e.coord.v -= min.v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{HexGeometry, RectGeometry, RingGeometry};

    fn rect_target(rows: usize, cols: usize, pitch_mm: f32) -> TargetLayout {
        TargetLayout::new(
            "test_rect",
            LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm,
            }),
            RingGeometry {
                outer_radius_mm: 0.35 * pitch_mm,
                inner_radius_mm: 0.175 * pitch_mm,
            },
            crate::target::MarkerCoding::Plain,
            None,
        )
        .expect("valid rect target")
    }

    fn marker_at(center: [f64; 2]) -> MarkerRecord {
        MarkerRecord {
            confidence: 1.0,
            center,
            ..MarkerRecord::default()
        }
    }

    #[test]
    fn frame_xy_matches_rect_cell_geometry() {
        let target = rect_target(4, 5, 14.0);
        let xy = frame_xy_mm(&target, Coord::new(3, 2));
        assert!((xy[0] - 42.0).abs() < 1e-9);
        assert!((xy[1] - 28.0).abs() < 1e-9);
    }

    #[test]
    fn frame_xy_matches_hex_cell_spacing() {
        let hex = TargetLayout::default_hex();
        // Two axially adjacent cells must sit one nearest-neighbor spacing apart.
        let a = frame_xy_mm(&hex, Coord::new(0, 0));
        let b = frame_xy_mm(&hex, Coord::new(1, 0));
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        assert!((d - f64::from(hex.min_center_spacing_mm())).abs() < 1e-4);
    }

    #[test]
    fn assign_labels_full_rect_grid_and_fits_h() {
        let target = rect_target(5, 6, 10.0);
        // Synthetic image positions: affine map of the cell grid.
        let (s, tx, ty) = (7.0f64, 40.0f64, 60.0f64);
        let mut markers: Vec<MarkerRecord> = target
            .cells()
            .iter()
            .map(|cell| {
                marker_at([
                    s * f64::from(cell.xy_mm[0]) + tx,
                    s * f64::from(cell.xy_mm[1]) + ty,
                ])
            })
            .collect();
        let n = markers.len();

        let assignment = assign_plain_grid(&mut markers, &target, &RansacConfig::default())
            .expect("assignment must succeed on a clean grid");

        assert_eq!(markers.len(), n, "no clean marker may be dropped");
        assert!(markers.iter().all(|m| m.grid_coord.is_some()));
        assert!(assignment.ransac.mean_err_px < 0.1);

        // Labels must be a canonical relabeling: the frame H must map each
        // marker's frame position onto its center.
        for m in &markers {
            let xy = m.board_xy_mm.expect("frame xy set");
            let p = crate::homography::homography_project(&assignment.h, xy[0], xy[1]);
            let err = ((p[0] - m.center[0]).powi(2) + (p[1] - m.center[1]).powi(2)).sqrt();
            assert!(err < 0.5, "frame reprojection error {err} too large");
        }

        // Canonical frame: coords non-negative, +u aligned with image +x.
        let mut by_coord: HashMap<(i32, i32), [f64; 2]> = HashMap::new();
        for m in &markers {
            let c = m.grid_coord.unwrap();
            assert!(c[0] >= 0 && c[1] >= 0);
            by_coord.insert((c[0], c[1]), m.center);
        }
        let a = by_coord[&(0, 0)];
        let b = by_coord[&(1, 0)];
        assert!(b[0] > a[0], "+u must point toward image +x");
    }

    #[test]
    fn assign_returns_none_and_keeps_markers_when_too_few() {
        let target = rect_target(5, 6, 10.0);
        let mut markers = vec![marker_at([10.0, 10.0]), marker_at([20.0, 10.0])];
        assert!(assign_plain_grid(&mut markers, &target, &RansacConfig::default()).is_none());
        assert_eq!(markers.len(), 2, "failure must leave markers untouched");
        assert!(markers.iter().all(|m| m.grid_coord.is_none()));
    }

    #[test]
    fn hex_positions_label_and_canonicalize() {
        let hex = TargetLayout::new(
            "test_hex",
            LatticeGeometry::Hex(HexGeometry {
                rows: 7,
                long_row_cols: 7,
                pitch_mm: 8.0,
            }),
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 2.4,
            },
            crate::target::MarkerCoding::Plain,
            None,
        )
        .expect("valid hex target");

        let (s, tx, ty) = (5.0f64, 30.0f64, 30.0f64);
        let mut markers: Vec<MarkerRecord> = hex
            .cells()
            .iter()
            .map(|cell| {
                marker_at([
                    s * f64::from(cell.xy_mm[0]) + tx,
                    s * f64::from(cell.xy_mm[1]) + ty,
                ])
            })
            .collect();
        let n = markers.len();

        let assignment = assign_plain_grid(&mut markers, &hex, &RansacConfig::default())
            .expect("hex assignment must succeed on a clean grid");
        // Upstream hex labeling is topological-only: interior nodes recover,
        // convex-hull boundary slivers may drop (documented recall floor 3n/5,
        // zero wrong labels). Ringgrid's completion stage recovers the rest.
        assert!(
            markers.len() >= (n * 3) / 5,
            "labeled only {}/{n} hex cells",
            markers.len()
        );
        assert!(assignment.ransac.mean_err_px < 0.5);

        // Zero wrong labels: the frame H must reproject every kept marker.
        for m in &markers {
            let xy = m.board_xy_mm.expect("frame xy set");
            let p = crate::homography::homography_project(&assignment.h, xy[0], xy[1]);
            let err = ((p[0] - m.center[0]).powi(2) + (p[1] - m.center[1]).powi(2)).sqrt();
            assert!(err < 0.5, "hex frame reprojection error {err} too large");
        }

        // Canonical frame: rebased to (0, 0) and +u aligned with image +x.
        let min_u = markers
            .iter()
            .map(|m| m.grid_coord.unwrap()[0])
            .min()
            .unwrap();
        let min_v = markers
            .iter()
            .map(|m| m.grid_coord.unwrap()[1])
            .min()
            .unwrap();
        assert_eq!((min_u, min_v), (0, 0));
    }

    /// The relative frame may differ from the board by a rotation and a
    /// translation only — never a reflection. Upstream hex labels come out
    /// mirrored, and a mirrored labeling is self-consistent (its frame H
    /// reprojects perfectly), so this checks the handedness directly: the
    /// frame homography of a rotated, similarity-imaged board must keep a
    /// positive linear determinant, like the board→image map that made it.
    #[test]
    fn relative_frame_preserves_orientation_for_both_lattices() {
        let hex = TargetLayout::new(
            "test_hex",
            LatticeGeometry::Hex(HexGeometry {
                rows: 9,
                long_row_cols: 9,
                pitch_mm: 8.0,
            }),
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 2.4,
            },
            crate::target::MarkerCoding::Plain,
            None,
        )
        .expect("valid hex target");
        for target in [hex, rect_target(8, 8, 14.0)] {
            for deg in [0.0f64, 17.0, 45.0, 90.0, 150.0, -110.0] {
                let (sin, cos) = deg.to_radians().sin_cos();
                let mut markers: Vec<MarkerRecord> = target
                    .cells()
                    .iter()
                    .map(|cell| {
                        let (x, y) = (f64::from(cell.xy_mm[0]), f64::from(cell.xy_mm[1]));
                        marker_at([
                            4.0 * (cos * x - sin * y) + 500.0,
                            4.0 * (sin * x + cos * y) + 500.0,
                        ])
                    })
                    .collect();
                let assignment = assign_plain_grid(&mut markers, &target, &RansacConfig::default())
                    .expect("assignment must succeed on a clean grid");
                let h = assignment.h;
                let det = h[(0, 0)] * h[(1, 1)] - h[(0, 1)] * h[(1, 0)];
                assert!(
                    det > 0.0,
                    "{:?} @ {deg}°: relative frame is mirrored (det {det})",
                    target.lattice_kind()
                );
            }
        }
    }

    /// A rect patch imaged at exactly 45° is aligned equally well by two
    /// rotations (`+u` at 45° or at −45° from image `+x`): the exact tie goes
    /// to the smaller symmetry key, whatever the symmetry table's order.
    #[test]
    fn canonicalize_tie_is_independent_of_symmetry_order() {
        use crate::pipeline::symmetry::{assert_order_independent, symmetry_table};
        let kind = LatticeKind::Square;
        // p(u, v) = 10·(u − v, u + v): the unit lattice rotated by 45° and
        // scaled by 10·√2, in exact (integer) image coordinates.
        let entries: Vec<GridEntry> = (0..3)
            .flat_map(|u| (0..4).map(move |v| (u, v)))
            .enumerate()
            .map(|(i, (u, v))| {
                let p = nalgebra::Point2::new(10.0 * (u - v) as f32, 10.0 * (u + v) as f32);
                GridEntry::new(Coord::new(u, v), i, p, None)
            })
            .collect();
        let scores: Vec<f32> = symmetry_table(kind)
            .iter()
            .filter_map(|&g| alignment_score(kind, &entries, g))
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(
            scores.iter().filter(|&&s| s == max).count(),
            2,
            "two symmetries must tie exactly at the max score {max}: {scores:?}"
        );
        assert_order_independent("canonicalize_entries", || {
            let mut e = entries.clone();
            canonicalize_entries(kind, &mut e);
            e.iter().map(|e| e.coord).collect::<Vec<_>>()
        });
    }
}
