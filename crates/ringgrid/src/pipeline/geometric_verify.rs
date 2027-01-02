//! Final precision-first geometric verification gate.
//!
//! After the final homography, each decoded marker is checked against the
//! target lattice — via its neighbor-midpoint prediction (second differences,
//! so distortion-robust), its final-H reprojection residual and, for a ring
//! whose code did not decode, the local homography of its decoded neighbours —
//! and removed when geometrically inconsistent. Only trusted board
//! correspondences reach the output, which is what sensor calibration needs.
//! See [`geometric_verify_filter`].

use std::collections::{HashMap, HashSet};

use nalgebra::Matrix3;
use projective_grid::{Coord, LatticeKind, expert::lattice::predict_grid_position};

use super::stats::median_f64;
use crate::detector::MarkerRecord;
use crate::homography::{estimate_homography_dlt, homography_project};
use crate::ring::MAD_TO_SIGMA;
use crate::target::TargetLayout;

/// The lattice cell coordinate a marker is labeled with: the explicit grid
/// label when present (every grid-labeled or completed marker, with or
/// without an ID), else derived from its ID (the decode-anchored paths before
/// board sync). The single source of truth for cell-keyed stages (grid maps,
/// completion seeds, geometric verify).
pub(crate) fn marker_cell_coord(m: &MarkerRecord, target: &TargetLayout) -> Option<Coord> {
    if let Some(c) = m.grid_coord {
        return Some(Coord::new(c[0], c[1]));
    }
    m.id.and_then(|id| target.lattice_coord_of_id(id))
}

/// Marker centers by lattice cell, for `projective_grid`'s lattice predictor.
///
/// The points are in the `nalgebra` that crate is written in
/// (`projective_grid::nalgebra`), which Cargo may resolve to another version
/// than this crate's own.
pub(crate) type GridMap = HashMap<Coord, projective_grid::nalgebra::Point2<f32>>;

/// Build a lattice grid map from labeled markers, mapping cell coordinate → center.
pub(crate) fn build_grid_map(markers: &[MarkerRecord], target: &TargetLayout) -> GridMap {
    markers
        .iter()
        .filter_map(|m| {
            let coord = marker_cell_coord(m, target)?;
            let center =
                projective_grid::nalgebra::Point2::new(m.center[0] as f32, m.center[1] as f32);
            Some((coord, center))
        })
        .collect()
}

/// Minimum residual samples before the adaptive MAD term is trusted; below this
/// the threshold falls back to its floor alone.
const MIN_SAMPLES: usize = 8;
/// The field the local lattice-midpoint test takes second differences of:
/// each labeled marker's deviation from its cell's projection through
/// `final_h`, or its centre when there is no homography.
///
/// The midpoint of two neighbours is the image of the cell between them only
/// under an affine map. Under perspective the gap grows with the square of
/// the pitch in pixels — 2–3 px for 56 px rings at 30° tilt (precision
/// harness), the residual of every correct marker there — and only the
/// scatter of blur-biased centres had kept the threshold above it. The
/// deviation field takes out the homography's own curvature and leaves what
/// it cannot explain: lens distortion's (smooth), centre noise, and the
/// ~1-pitch jump of a mis-celled marker.
fn local_test_field(
    markers: &[MarkerRecord],
    final_h: Option<&Matrix3<f64>>,
    target: &TargetLayout,
) -> GridMap {
    let Some(h) = final_h else {
        return build_grid_map(markers, target);
    };
    markers
        .iter()
        .filter_map(|m| {
            let coord = marker_cell_coord(m, target)?;
            let [x, y] = m.board_xy_mm?;
            let p = homography_project(h, x, y);
            let (dx, dy) = (m.center[0] - p[0], m.center[1] - p[1]);
            (dx.is_finite() && dy.is_finite()).then(|| {
                (
                    coord,
                    projective_grid::nalgebra::Point2::new(dx as f32, dy as f32),
                )
            })
        })
        .collect()
}

/// The smaller image distance `h` maps a board step of `spacing_mm` along
/// either board axis to, at `xy`: a cell pitch in pixels there.
pub(super) fn local_pitch_px(h: &Matrix3<f64>, xy: [f64; 2], spacing_mm: f64) -> f64 {
    let o = homography_project(h, xy[0], xy[1]);
    let px = homography_project(h, xy[0] + spacing_mm, xy[1]);
    let py = homography_project(h, xy[0], xy[1] + spacing_mm);
    (px[0] - o[0])
        .hypot(px[1] - o[1])
        .min((py[0] - o[0]).hypot(py[1] - o[1]))
}

/// Distance (px) between a cell's field value and the mean midpoint of its
/// opposite neighbour pairs: half the field's second difference across it.
fn midpoint_residual(grid: &GridMap, idx: Coord, kind: LatticeKind) -> Option<f64> {
    let pred = predict_grid_position(grid, idx, kind)?.position;
    let pos = grid[&idx];
    Some(f64::from((pos.x - pred.x).hypot(pos.y - pred.y)))
}

/// The one-sided counterpart of [`midpoint_residual`] for a cell with no
/// opposite neighbour pair: its field value against `2 f(c + d) − f(c + 2d)`
/// averaged over the lattice directions `d` with both cells present, halved.
/// Halving matches the midpoint residual in both what it measures (half the
/// second difference: a smooth field's curvature) and its noise (`√6 σ / 2`
/// vs `√1.5 σ`), so the two share a threshold; a marker a cell off still
/// deviates by half a pitch, tens of times the threshold. Without it a
/// mislabel at a corner of the visible patch faces only the global test,
/// which lens distortion loosens to tens of pixels without a camera model.
fn chain_residual(grid: &GridMap, idx: Coord, kind: LatticeKind) -> Option<f64> {
    let (mut sx, mut sy, mut n) = (0.0f32, 0.0f32, 0usize);
    for off in kind.neighbour_offsets() {
        let near = Coord::new(idx.u + off.u, idx.v + off.v);
        let far = Coord::new(idx.u + 2 * off.u, idx.v + 2 * off.v);
        if let (Some(a), Some(b)) = (grid.get(&near), grid.get(&far)) {
            sx += 2.0 * a.x - b.x;
            sy += 2.0 * a.y - b.y;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let pos = grid[&idx];
    let n = n as f32;
    Some(0.5 * f64::from((pos.x - sx / n).hypot(pos.y - sy / n)))
}

/// Floor (px) for the local lattice-midpoint residual threshold. An order of
/// magnitude below the ~1-pitch residual of a mis-celled marker, several times
/// the sub-pixel center-estimation noise of a true marker.
const FLOOR_LOCAL_PX: f64 = 2.0;
/// MAD multiplier (~4σ, one-sided) for the local lattice-midpoint test.
const K_LOCAL: f64 = 4.0;
/// Floor (px) for the global final-H residual threshold, the same as the local
/// floor: on a homography that fits (median residual well under a pixel) a
/// ring 2–8 px off its cell's projection is not that cell's ring — a ring of a
/// second board in view that happens to lie near a hidden cell passes every
/// other test (precision harness: a 10 px floor let such rings through; 2 px
/// removed them, and lens distortion still raises the threshold through the
/// MAD term).
const FLOOR_GLOBAL_PX: f64 = 2.0;
/// MAD multiplier for the global final-H residual test. Looser than the local
/// multiplier so legitimately distorted peripheral markers survive.
const K_GLOBAL: f64 = 5.0;
/// Floor and MAD multiplier of the ellipse-shape test (see
/// [`shape_outliers`]). Precision harness, operating range (104k correct,
/// 46 wrong-centre markers; 7.1k correct under uncorrected distortion): a
/// floor of 0.12 with 6 robust sigmas flags 38 of 46 wrong centres and 0.5 %
/// of correct markers (0 % under distortion).
const FLOOR_SHAPE: f64 = 0.12;
const K_SHAPE: f64 = 6.0;
/// Lattice radius (steps, `LatticeGeometry::cell_distance`) of the
/// code-confirmed neighbourhood that judges an unconfirmed ring, the
/// neighbours it needs, and the largest distance (px) it allows between the
/// ring and its cell's image under their local homography (see
/// [`unconfirmed_outliers`]). Coded synthetic sweep (one 13×14 hex target,
/// tilts 20/35/50°, six seeds, five entry points, uncorrected lens
/// distortion): every reported ring that did not decode was more than 1 px off
/// (38 of 38; 44 of 44 with projective-grid 0.15, which labels more of them).
/// At 2 px the test removes every such ring 2–3 px off (issue #130) and no
/// correct one; four-tier within 1 px 99.05 % → 99.63 % on 0.15. Precision
/// harness: it flags none of 17,566 correct undecoded markers.
///
/// 2 px rather than the 1.5 px that separates the synthetic sweep best
/// (99.88 %): the rtv3d captures show an e-reader display whose
/// pixel snapping offsets every marker from the nominal board (an
/// 8-neighbour homography leaves decoded markers at p95 1.1 px), and there
/// 1.5 px removed 236 rings (median 1.46 px from their photometric centres,
/// 83 within 1 px) against 142 at 2 px (median 1.57 px, 46 within 1 px).
const UNCONFIRMED_RADIUS: i32 = 3;
const UNCONFIRMED_MIN_SUPPORT: usize = 8;
const UNCONFIRMED_MAX_PX: f64 = 2.0;
/// Limit of the same test for a refit near the image border, which must pass
/// it ([`drop_unconfirmed_border_refits`]). On one half of the rtv3d tiles,
/// 1 px let 2 of 77 refits through that were more than 1 px from their
/// photometric centres, 0.7 px none of 66; on the other half none of 58. In
/// rendered views with their lens model every correct refit is within 0.35 px.
const BORDER_REFIT_MAX_PX: f64 = 0.7;

/// Outcome of [`geometric_verify_filter`].
#[derive(Debug, Default, Clone)]
pub(super) struct GeometricVerifyStats {
    /// Number of decoded markers inspected by the gate.
    pub(super) n_decoded_checked: usize,
    /// Markers flagged by the local lattice-midpoint test (reason tally; may overlap
    /// with `n_removed_global`).
    pub(super) n_removed_local: usize,
    /// Markers flagged by the global final-H residual test (reason tally).
    pub(super) n_removed_global: usize,
    /// Undecoded markers flagged by their code-confirmed neighbourhood
    /// ([`unconfirmed_outliers`]; reason tally).
    pub(super) n_removed_unconfirmed: usize,
    /// The markers removed (union of all tests), in input order.
    pub(super) removed: Vec<MarkerRecord>,
    /// Local residual threshold used (px).
    pub(super) t_local_px: f64,
    /// Global residual threshold used (px); `None` when no final homography.
    pub(super) t_global_px: Option<f64>,
}

/// Robust adaptive threshold: `max(floor, median + k · 1.4826 · MAD)`.
///
/// Returns `floor` when fewer than [`MIN_SAMPLES`] finite values are available
/// (MAD unreliable). The MAD term only ever *raises* the threshold, so the floor
/// dominates in low-scatter regimes (clean boards) while distorted boards
/// auto-loosen — keeping the gate recall-safe in both.
fn adaptive_threshold(values: &[f64], floor: f64, k: f64) -> f64 {
    let finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < MIN_SAMPLES {
        return floor;
    }
    let Some(median) = median_f64(finite.clone()) else {
        return floor;
    };
    let deviations: Vec<f64> = finite.iter().map(|v| (v - median).abs()).collect();
    let mad = median_f64(deviations).unwrap_or(0.0);
    floor.max(median + k * MAD_TO_SIGMA * mad)
}

/// How far from its cell's place under `h` a completed ring may sit, px,
/// given the threshold over all rings (`t_all`) and over those the detection
/// labeled itself (`t_own`). Lens distortion is largest at the patch's edge,
/// where completion adds rings, so completed rings share `t_all`; but many
/// wrong ones raise it, and a wrong ring sits on a neighbour's place. Above
/// `t_own` a completed ring therefore has to be nearer its own cell than the
/// next: a wrong ring cannot loosen the test that has to catch it.
fn completed_limit_px(
    h: &Matrix3<f64>,
    xy: [f64; 2],
    spacing_mm: f64,
    t_all: f64,
    t_own: f64,
) -> f64 {
    t_all.min(t_own.max(0.5 * local_pitch_px(h, xy, spacing_mm)))
}

/// Populate [`FitMetrics::h_reproj_err_px`](crate::diagnostics::FitMetrics) for every labeled
/// marker as the working-frame distance between its center and its board/frame
/// position projected through `final_h`. The **sole writer** of that diagnostic.
///
/// Runs whether or not the hard gate is enabled, so callers that opt out of
/// rejection (`geometric_verify = false`) still receive the residual for their
/// own filtering. The value is `None` for markers without a cell label (decoded
/// id or grid coordinate) and for every marker when there is no `final_h`.
pub(super) fn annotate_h_reproj_err_px(
    markers: &mut [MarkerRecord],
    final_h: Option<&Matrix3<f64>>,
) {
    let Some(h) = final_h else {
        for m in markers.iter_mut() {
            m.fit.h_reproj_err_px = None;
        }
        return;
    };
    for m in markers.iter_mut() {
        let has_label = m.id.is_some() || m.grid_coord.is_some();
        let (true, Some(board_xy)) = (has_label, m.board_xy_mm) else {
            m.fit.h_reproj_err_px = None;
            continue;
        };
        let (x, y) = (board_xy[0], board_xy[1]);
        let pw = h[(0, 0)] * x + h[(0, 1)] * y + h[(0, 2)];
        let ph = h[(1, 0)] * x + h[(1, 1)] * y + h[(1, 2)];
        let pz = h[(2, 0)] * x + h[(2, 1)] * y + h[(2, 2)];
        if pz.abs() <= 1e-15 {
            m.fit.h_reproj_err_px = None;
            continue;
        }
        let dx = pw / pz - m.center[0];
        let dy = ph / pz - m.center[1];
        m.fit.h_reproj_err_px = Some((dx * dx + dy * dy).sqrt() as f32);
    }
}

/// Final precision-first geometric verification gate.
///
/// Runs in the working frame (where `final_h` was fit), after completion and the
/// final H refit, over **all** decoded markers including completed ones. Removes
/// markers the target lattice judges geometrically inconsistent via three
/// complementary tests, rejecting on their union:
///
/// 1. **Local lattice-midpoint** (distortion-robust primary): each marker's
///    deviation from `final_h` vs the midpoint of its lattice neighbors'
///    deviations ([`local_test_field`]; the centres themselves without a
///    homography). A second difference, so it sees only the curvature of smooth
///    lens distortion while a wrong-cell marker sits ~1 pitch away.
/// 2. **Global final-H reprojection** (gross-blunder backstop): each marker's
///    center vs its board position projected through `final_h`. Catches boundary
///    markers that lack a complete neighbor pair for the local test.
/// 3. **Unconfirmed rings vs their code-confirmed neighbourhood**: an
///    undecoded marker's center vs its cell's image under a homography fitted
///    to the decoded markers around it ([`unconfirmed_outliers`]).
///
/// Delegates to [`annotate_h_reproj_err_px`] to populate
/// [`FitMetrics::h_reproj_err_px`](crate::diagnostics::FitMetrics) before reading it for the
/// global test, so the diagnostic is identical whether or not the gate runs.
pub(super) fn geometric_verify_filter(
    markers: &mut Vec<MarkerRecord>,
    final_h: Option<&Matrix3<f64>>,
    target: &TargetLayout,
) -> GeometricVerifyStats {
    let n_decoded_checked = markers
        .iter()
        .filter(|m| marker_cell_coord(m, target).is_some())
        .count();

    // Annotation is the sole writer of h_reproj_err_px and runs even when the
    // gate is disabled; here the global backstop just consumes those residuals.
    annotate_h_reproj_err_px(markers, final_h);
    let (flagged_global_coords, t_global) = global_flags(markers, final_h, target);
    let (flagged_coords, t_local) =
        local_flags(markers, final_h, target, &flagged_global_coords, t_global);
    let rejected: HashSet<Coord> = flagged_global_coords
        .union(&flagged_coords)
        .copied()
        .collect();
    let flagged_unconfirmed = unconfirmed_outliers(markers, target, &rejected);

    // --- Reject = union, single retain pass ---
    let mut n_removed_local = 0usize;
    let mut n_removed_global = 0usize;
    let mut n_removed_unconfirmed = 0usize;
    let mut index = 0usize;
    let is_bad = |m: &mut MarkerRecord| {
        let unconfirmed_bad = flagged_unconfirmed.contains(&index);
        index += 1;
        let Some(coord) = marker_cell_coord(m, target) else {
            return false;
        };
        let local_bad = flagged_coords.contains(&coord);
        let global_bad = flagged_global_coords.contains(&coord);
        if local_bad {
            n_removed_local += 1;
        }
        if global_bad {
            n_removed_global += 1;
        }
        if unconfirmed_bad {
            n_removed_unconfirmed += 1;
        }
        local_bad || global_bad || unconfirmed_bad
    };
    let removed: Vec<MarkerRecord> = markers.extract_if(.., is_bad).collect();

    let stats = GeometricVerifyStats {
        n_decoded_checked,
        n_removed_local,
        n_removed_global,
        n_removed_unconfirmed,
        removed,
        t_local_px: t_local,
        t_global_px: t_global,
    };
    if !stats.removed.is_empty() {
        tracing::info!(
            n_decoded_checked = stats.n_decoded_checked,
            n_removed_total = stats.removed.len(),
            n_removed_local = stats.n_removed_local,
            n_removed_global = stats.n_removed_global,
            n_removed_unconfirmed = stats.n_removed_unconfirmed,
            t_local_px = stats.t_local_px,
            t_global_px = stats.t_global_px,
            "geometric verification removed lattice-inconsistent markers"
        );
    }
    stats
}

/// The global final-H residual test (reading the annotated
/// `h_reproj_err_px`) and the ellipse-shape test: the cells they flag and the
/// residual threshold (`None` without a homography).
fn global_flags(
    markers: &[MarkerRecord],
    final_h: Option<&Matrix3<f64>>,
    target: &TargetLayout,
) -> (HashSet<Coord>, Option<f64>) {
    let mut t_global: Option<f64> = None;
    let mut flagged_global_coords: HashSet<Coord> = HashSet::new();
    if let Some(h) = final_h {
        let judged: Vec<(&MarkerRecord, Coord, f64)> = markers
            .iter()
            .filter_map(|m| {
                Some((
                    m,
                    marker_cell_coord(m, target)?,
                    f64::from(m.fit.h_reproj_err_px?),
                ))
            })
            .collect();
        let threshold = |own_only: bool| {
            let residuals: Vec<f64> = judged
                .iter()
                .filter(|(m, ..)| !(own_only && m.completed))
                .map(|(.., r)| *r)
                .collect();
            adaptive_threshold(&residuals, FLOOR_GLOBAL_PX, K_GLOBAL)
        };
        let (t_all, t_own) = (threshold(false), threshold(true));
        let spacing_mm = f64::from(target.min_center_spacing_mm());
        flagged_global_coords = judged
            .iter()
            .filter(|(m, _, r)| {
                let limit = match m.board_xy_mm {
                    Some(xy) if m.completed => completed_limit_px(h, xy, spacing_mm, t_all, t_own),
                    _ => t_all,
                };
                *r > limit
            })
            .map(|(_, c, _)| *c)
            .collect();
        t_global = Some(t_all);
    }
    if let Some(h) = final_h {
        flagged_global_coords.extend(shape_outliers(markers, h, target));
    }

    (flagged_global_coords, t_global)
}

/// The local tests (second differences of [`local_test_field`]) on the
/// markers the global tests keep, plus the markers no test can vouch for:
/// the cells they flag and the local threshold.
fn local_flags(
    markers: &[MarkerRecord],
    final_h: Option<&Matrix3<f64>>,
    target: &TargetLayout,
    flagged_global_coords: &HashSet<Coord>,
    t_global: Option<f64>,
) -> (HashSet<Coord>, f64) {
    // --- Local lattice-midpoint test (second differences) ---
    // A marker the global test rejects is no evidence for its neighbours'
    // positions: a ring 10 px off would push each neighbour's prediction by
    // half that.
    let mut grid = local_test_field(markers, final_h, target);
    grid.retain(|c, _| !flagged_global_coords.contains(c));
    let lattice_kind = target.lattice_kind();
    let local_by_coord: Vec<(Coord, f64)> = grid
        .keys()
        .filter_map(|&idx| Some((idx, midpoint_residual(&grid, idx, lattice_kind)?)))
        .collect();
    let local_residuals: Vec<f64> = local_by_coord.iter().map(|(_, r)| *r).collect();
    let t_local = adaptive_threshold(&local_residuals, FLOOR_LOCAL_PX, K_LOCAL);
    // A marker without an opposite neighbour pair (a corner of the visible
    // patch) is tested one-sided, against the same threshold.
    let boundary_by_coord: Vec<(Coord, f64)> = grid
        .keys()
        .filter(|&&idx| predict_grid_position(&grid, idx, lattice_kind).is_none())
        .filter_map(|&idx| Some((idx, chain_residual(&grid, idx, lattice_kind)?)))
        .collect();
    let mut flagged_coords: HashSet<Coord> = local_by_coord
        .iter()
        .chain(&boundary_by_coord)
        .filter(|(_, r)| *r > t_local)
        .map(|(c, _)| *c)
        .collect();
    // A marker neither local test reaches (no labeled neighbours) is vouched
    // for by the global test alone; where lens distortion has loosened that
    // to half a pitch, it could not tell this cell from the next.
    if let (Some(h), Some(tg)) = (final_h, t_global) {
        let examined: HashSet<Coord> = local_by_coord
            .iter()
            .chain(&boundary_by_coord)
            .map(|(c, _)| *c)
            .collect();
        let spacing_mm = f64::from(target.min_center_spacing_mm());
        flagged_coords.extend(markers.iter().filter_map(|m| {
            let c = marker_cell_coord(m, target)?;
            let xy = m.board_xy_mm?;
            (!examined.contains(&c) && tg >= 0.5 * local_pitch_px(h, xy, spacing_mm)).then_some(c)
        }));
    }

    (flagged_coords, t_local)
}

/// Whether `m`'s own code band decoded to the ID it carries: a decode is an
/// exact codeword match at this ring, so it confirms that the fitted ellipse
/// is this cell's marker.
fn code_confirmed(m: &MarkerRecord) -> bool {
    m.decode.as_ref().is_some_and(|d| m.id == Some(d.best_id))
}

/// Unconfirmed rings vs their code-confirmed neighbourhood: the indices of
/// labeled markers without a decode whose centre lies more than
/// [`UNCONFIRMED_MAX_PX`] from their cell's image under a homography fitted
/// (Hartley-normalized DLT, board mm → working-frame px) to the
/// code-confirmed markers within [`UNCONFIRMED_RADIUS`] lattice steps,
/// judged only when at least [`UNCONFIRMED_MIN_SUPPORT`] of them surround it.
/// Code-confirmed markers in `rejected` cells (flagged by the other tests)
/// lend no support.
///
/// A ring labeled from the lattice without decoding (it takes its cell's ID)
/// or refit by completion has nothing of its own to say that the fitted
/// ellipse is its marker's; under strong uncorrected distortion at the image
/// edge such rings sit 2–3 px off, next to each other, so the
/// second-difference tests (which compare a ring with its neighbours, other
/// unconfirmed rings among them) pass them and distortion loosens the global
/// test. A decoded ring is confirmed, and over a few cells smooth lens
/// distortion is close to projective, so confirmed neighbours predict where an
/// unconfirmed ring must be. The test only interpolates from a confirmed
/// neighbourhood: where few rings decode (blur, low contrast — undecoded
/// markers there are almost all correct) it judges nothing. Decoded markers
/// are never judged, and plain targets carry no decodes, so there it is a
/// no-op by construction.
///
/// On a sparse coded target the confirmed markers are the coded cells, `k`
/// lattice steps apart, and the test is unchanged: it judges a ring — on a
/// cell with an ID or without — whenever [`UNCONFIRMED_MIN_SUPPORT`] decoded
/// rings lie within [`UNCONFIRMED_RADIUS`] steps. The neighbourhood (36 hex /
/// 48 rect cells) then holds at most 10 (hex) / 16 (rect) coded cells at
/// `k = 2` — an interior uncoded ring whose neighbours decode is judged — and
/// at most 6 / 8 at `k = 3`, where almost nothing is: those rings are judged
/// by the cell-keyed homography tests alone, the protection a plain target's
/// rings have. The radius is not scaled by `k`: the test rests on distortion
/// being close to projective over a few cells (ADR-030).
///
/// Positions are each marker's `board_xy_mm`, the plane `final_h` and the
/// other tests use (a board-frame cell's millimetre position on coded
/// targets).
fn unconfirmed_outliers(
    markers: &[MarkerRecord],
    target: &TargetLayout,
    rejected: &HashSet<Coord>,
) -> HashSet<usize> {
    let neighbours = ConfirmedNeighbours::new(
        markers
            .iter()
            .filter(|m| marker_cell_coord(m, target).is_some_and(|c| !rejected.contains(&c))),
        target,
    );
    markers
        .iter()
        .enumerate()
        .filter(|(_, m)| m.decode.is_none())
        .filter(|(_, m)| {
            neighbours
                .distance_px(m, target)
                .is_some_and(|d| d > UNCONFIRMED_MAX_PX)
        })
        .map(|(i, _)| i)
        .collect()
}

/// The code-confirmed markers, which predict where a ring near them must be.
struct ConfirmedNeighbours {
    /// Board position and centre by cell.
    confirmed: HashMap<Coord, ([f64; 2], [f64; 2])>,
    /// Lattice offsets within [`UNCONFIRMED_RADIUS`] steps, without the origin.
    ball: Vec<Coord>,
}

impl ConfirmedNeighbours {
    fn new<'a>(markers: impl Iterator<Item = &'a MarkerRecord>, target: &TargetLayout) -> Self {
        let confirmed = markers
            .filter(|m| code_confirmed(m))
            .filter_map(|m| Some((marker_cell_coord(m, target)?, (m.board_xy_mm?, m.center))))
            .collect();
        let lattice = target.lattice();
        let r = UNCONFIRMED_RADIUS;
        let origin = Coord::new(0, 0);
        let ball = (-r..=r)
            .flat_map(|u| (-r..=r).map(move |v| Coord::new(u, v)))
            .filter(|&d| (1..=r).contains(&lattice.cell_distance(d, origin)))
            .collect();
        Self { confirmed, ball }
    }

    /// Distance (px) of `m` from where the homography of its confirmed
    /// neighbours puts its cell; `None` with fewer than
    /// [`UNCONFIRMED_MIN_SUPPORT`] of them.
    fn distance_px(&self, m: &MarkerRecord, target: &TargetLayout) -> Option<f64> {
        let (c, xy) = (marker_cell_coord(m, target)?, m.board_xy_mm?);
        let (src, dst): (Vec<_>, Vec<_>) = self
            .ball
            .iter()
            .filter_map(|d| {
                self.confirmed
                    .get(&Coord::new(c.u + d.u, c.v + d.v))
                    .copied()
            })
            .unzip();
        if src.len() < UNCONFIRMED_MIN_SUPPORT {
            return None;
        }
        let h = estimate_homography_dlt(&src, &dst).ok()?;
        let p = homography_project(&h, xy[0], xy[1]);
        Some((m.center[0] - p[0]).hypot(m.center[1] - p[1]))
    }
}

/// Of the refits near the image border, `markers[n_before..]`, keep those that
/// the code-confirmed markers before them confirm: within
/// [`BORDER_REFIT_MAX_PX`] of the neighbours' prediction, with at least
/// [`UNCONFIRMED_MIN_SUPPORT`] neighbours to ask.
///
/// Near the border part of the edge sampler leaves the image, and a fit can be
/// off without its residuals showing it. A decode does not tell either: a ring
/// 2–3 px off still reads its code.
pub(super) fn drop_unconfirmed_border_refits(
    markers: &mut Vec<MarkerRecord>,
    n_before: usize,
    target: &TargetLayout,
) {
    let refits = markers.split_off(n_before);
    let neighbours = ConfirmedNeighbours::new(markers.iter(), target);
    markers.extend(refits.into_iter().filter(|m| {
        neighbours
            .distance_px(m, target)
            .is_some_and(|d| d <= BORDER_REFIT_MAX_PX)
    }));
}

/// Axis ratio (minor / major) of the ellipse `h` maps a small circle at board
/// point `xy` to: the singular-value ratio of its local Jacobian.
fn predicted_axis_ratio(h: &Matrix3<f64>, xy: [f64; 2]) -> Option<f64> {
    let o = homography_project(h, xy[0], xy[1]);
    let px = homography_project(h, xy[0] + 1.0, xy[1]);
    let py = homography_project(h, xy[0], xy[1] + 1.0);
    let (a, b, c, d) = (px[0] - o[0], py[0] - o[0], px[1] - o[1], py[1] - o[1]);
    let t = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let disc = (t * t - 4.0 * det * det).max(0.0).sqrt();
    let (s_max, s_min) = (((t + disc) / 2.0).sqrt(), ((t - disc) / 2.0).sqrt());
    (s_max > 0.0 && s_min.is_finite()).then_some(s_min / s_max)
}

/// Ellipse-shape consistency: a planar target images each marker circle
/// through the homography's local Jacobian, so its outer ellipse's axis ratio
/// is predicted by `h` at its cell. Flags labeled markers whose fitted axis
/// ratio departs from the prediction by more than
/// `max(FLOOR_SHAPE, K_SHAPE · σ)` around the view's median residual (a robust
/// σ absorbs fit noise and blur, the median a common offset). Catches rings
/// whose ellipse is not the whole marker's — cut by the image border or an
/// occluder, merged with a neighbour — whose centres are off.
fn shape_outliers(
    markers: &[MarkerRecord],
    h: &Matrix3<f64>,
    target: &TargetLayout,
) -> HashSet<Coord> {
    let residuals: Vec<(Coord, f64)> = markers
        .iter()
        .filter_map(|m| {
            let e = m.ellipse_outer.as_ref()?;
            let predicted = predicted_axis_ratio(h, m.board_xy_mm?)?;
            Some((marker_cell_coord(m, target)?, e.b / e.a - predicted))
        })
        .filter(|(_, r)| r.is_finite())
        .collect();
    if residuals.len() < MIN_SAMPLES {
        return HashSet::new();
    }
    let values: Vec<f64> = residuals.iter().map(|(_, r)| *r).collect();
    let median = median_f64(values.clone()).unwrap_or(0.0);
    let deviations: Vec<f64> = values.iter().map(|r| (r - median).abs()).collect();
    let mad = median_f64(deviations).unwrap_or(0.0);
    let threshold = FLOOR_SHAPE.max(K_SHAPE * MAD_TO_SIGMA * mad);
    let flagged: HashSet<Coord> = residuals
        .iter()
        .filter(|(_, r)| (r - median).abs() > threshold)
        .map(|(c, _)| *c)
        .collect();
    if !flagged.is_empty() {
        tracing::info!(n = flagged.len(), threshold, "ellipse-shape outliers");
    }
    flagged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DetectConfig;
    use crate::detector::DetectionSource;
    use crate::marker::DecodeMetrics;

    fn affine_h(s: f64, tx: f64, ty: f64) -> Matrix3<f64> {
        Matrix3::new(s, 0.0, tx, 0.0, s, ty, 0.0, 0.0, 1.0)
    }

    fn project(h: &Matrix3<f64>, xy: [f64; 2]) -> [f64; 2] {
        let pw = h[(0, 0)] * xy[0] + h[(0, 1)] * xy[1] + h[(0, 2)];
        let ph = h[(1, 0)] * xy[0] + h[(1, 1)] * xy[1] + h[(1, 2)];
        let pz = h[(2, 0)] * xy[0] + h[(2, 1)] * xy[1] + h[(2, 2)];
        [pw / pz, ph / pz]
    }

    fn board() -> TargetLayout {
        DetectConfig::default().target
    }

    fn lattice_ids(board: &TargetLayout) -> Vec<usize> {
        (0..=board.max_marker_id().expect("coded board"))
            .filter(|&id| {
                board.lattice_coord_of_id(id).is_some() && board.xy_mm_of_id(id).is_some()
            })
            .collect()
    }

    fn marker_at(board: &TargetLayout, id: usize, center: [f64; 2]) -> MarkerRecord {
        let xy = board.xy_mm_of_id(id).expect("board xy");
        MarkerRecord {
            id: Some(id),
            confidence: 1.0,
            center,
            board_xy_mm: Some([xy[0] as f64, xy[1] as f64]),
            ..MarkerRecord::default()
        }
    }

    /// Full clean lattice mapped through `h` (true markers, zero residual).
    fn clean_lattice(board: &TargetLayout, h: &Matrix3<f64>) -> Vec<MarkerRecord> {
        lattice_ids(board)
            .into_iter()
            .map(|id| {
                let xy = board.xy_mm_of_id(id).unwrap();
                let center = project(h, [xy[0] as f64, xy[1] as f64]);
                marker_at(board, id, center)
            })
            .collect()
    }

    fn centroid(markers: &[MarkerRecord]) -> [f64; 2] {
        let n = markers.len().max(1) as f64;
        let (sx, sy) = markers.iter().fold((0.0, 0.0), |(ax, ay), m| {
            (ax + m.center[0], ay + m.center[1])
        });
        [sx / n, sy / n]
    }

    /// Completed rings that all sit on their neighbours, more of them than of
    /// the rings the detection labeled: a threshold over all rings (the shift
    /// itself) would pass every one.
    #[test]
    fn wrongly_completed_rings_do_not_loosen_their_own_test() {
        let board = board();
        let h = affine_h(4.0, 50.0, 50.0);
        let pitch_px = 4.0 * f64::from(board.min_center_spacing_mm());
        let mut markers = clean_lattice(&board, &h);
        let n_own = markers.len() * 2 / 5;
        for m in &mut markers[n_own..] {
            m.completed = true;
            m.center[0] += pitch_px;
        }
        geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(markers.iter().filter(|m| m.completed).count(), 0);
        assert_eq!(markers.len(), n_own);
    }

    /// Board id whose center is nearest the lattice centroid — deep interior, so
    /// all six hex neighbors exist with complete opposite pairs.
    fn most_interior_id(board: &TargetLayout, h: &Matrix3<f64>) -> usize {
        let markers = clean_lattice(board, h);
        let c = centroid(&markers);
        markers
            .iter()
            .min_by(|a, b| {
                let da = (a.center[0] - c[0]).powi(2) + (a.center[1] - c[1]).powi(2);
                let db = (b.center[0] - c[0]).powi(2) + (b.center[1] - c[1]).powi(2);
                da.total_cmp(&db)
            })
            .and_then(|m| m.id)
            .expect("interior id")
    }

    #[test]
    fn clean_lattice_has_no_removals() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let mut markers = clean_lattice(&board, &h);
        let n = markers.len();
        assert!(n > 20, "test board should expose a full lattice");
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(stats.removed.len(), 0, "clean lattice must not be filtered");
        assert_eq!(markers.len(), n);
        assert!(markers.iter().all(|m| m.fit.h_reproj_err_px.is_some()));
    }

    #[test]
    fn smoothly_distorted_lattice_survives() {
        // Radial cubic distortion δ = k·ρ³ on true-marker centers; the homography
        // stays the clean affine, so the *global* residual grows to a few px at
        // the periphery (what a fixed small gate would wrongly reject) while the
        // *local* midpoint residual stays sub-pixel. Nothing must be removed.
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let mut markers = clean_lattice(&board, &h);
        let c = centroid(&markers);
        let k_dist = 3.2e-8;
        for m in markers.iter_mut() {
            let dx = m.center[0] - c[0];
            let dy = m.center[1] - c[1];
            let rho = (dx * dx + dy * dy).sqrt();
            if rho > 1e-9 {
                let delta = k_dist * rho.powi(3);
                m.center[0] += delta * dx / rho;
                m.center[1] += delta * dy / rho;
            }
        }
        let n = markers.len();
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(
            stats.removed.len(),
            0,
            "distorted true markers must survive"
        );
        assert_eq!(markers.len(), n);
        // The distortion is real: some peripheral marker carries a global residual
        // a fixed 1px gate would have rejected, yet it survived.
        let max_err = markers
            .iter()
            .filter_map(|m| m.fit.h_reproj_err_px)
            .fold(0.0f32, f32::max);
        assert!(
            (1.5..8.0).contains(&max_err),
            "expected a meaningful but sub-floor peripheral residual, got {max_err}"
        );
    }

    #[test]
    fn strong_perspective_lattice_survives_and_miscelled_marker_does_not() {
        // A large pitch in pixels under a strong perspective: the neighbour
        // midpoint misses the true cell image by more than the local floor, so
        // a test on the centres themselves would flag correct markers.
        let board = board();
        let h = Matrix3::new(14.0, 0.0, 400.0, 0.0, 14.0, 400.0, 2.5e-3, 1.5e-3, 1.0);
        let markers = clean_lattice(&board, &h);
        let raw = build_grid_map(&markers, &board);
        let worst_midpoint_gap = raw
            .iter()
            .filter_map(|(&c, p)| {
                let pred = predict_grid_position(&raw, c, board.lattice_kind())?.position;
                Some((p.x - pred.x).hypot(p.y - pred.y))
            })
            .fold(0.0f32, f32::max);
        assert!(
            f64::from(worst_midpoint_gap) > 2.0 * FLOOR_LOCAL_PX,
            "the scene must defeat an affine midpoint (gap {worst_midpoint_gap})"
        );
        let mut clean = markers.clone();
        let stats = geometric_verify_filter(&mut clean, Some(&h), &board);
        assert_eq!(stats.removed.len(), 0, "true markers must survive");

        // Label the interior marker with its neighbour's cell: ~1 pitch off.
        let target = most_interior_id(&board, &h);
        let tc = board.lattice_coord_of_id(target).unwrap();
        let neighbour = board
            .lattice_id_of(Coord::new(tc.u + 1, tc.v))
            .expect("interior neighbour");
        let mut miscelled: Vec<MarkerRecord> = markers
            .into_iter()
            .filter(|m| m.id != Some(neighbour))
            .collect();
        for m in miscelled.iter_mut().filter(|m| m.id == Some(target)) {
            *m = marker_at(&board, neighbour, m.center);
        }
        geometric_verify_filter(&mut miscelled, Some(&h), &board);
        assert!(
            !miscelled.iter().any(|m| m.id == Some(neighbour)),
            "a marker labeled one cell off must be removed"
        );
    }

    #[test]
    fn displaced_interior_marker_is_removed_locally() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let target = most_interior_id(&board, &h);
        let far = *lattice_ids(&board)
            .iter()
            .max_by(|&&a, &&b| {
                let bt = board.xy_mm_of_id(target).unwrap();
                let ba = board.xy_mm_of_id(a).unwrap();
                let bb = board.xy_mm_of_id(b).unwrap();
                let da = (ba[0] - bt[0]).powi(2) + (ba[1] - bt[1]).powi(2);
                let db = (bb[0] - bt[0]).powi(2) + (bb[1] - bt[1]).powi(2);
                da.total_cmp(&db)
            })
            .unwrap();

        let mut markers = clean_lattice(&board, &h);
        for m in markers.iter_mut() {
            if m.id == Some(target) {
                m.center[0] += 30.0;
                m.center[1] += 30.0;
            }
        }
        let n = markers.len();
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);

        assert!(
            !markers.iter().any(|m| m.id == Some(target)),
            "displaced marker must be removed"
        );
        assert!(
            markers.iter().any(|m| m.id == Some(far)),
            "a far marker must be retained"
        );
        assert!(!stats.removed.is_empty());
        // Local, not a global cascade: at most the target plus its six neighbors.
        assert!(
            stats.removed.len() <= 7,
            "removed {} — cascade too large",
            stats.removed.len()
        );
        assert!(markers.len() >= n - 7);
        // The gate removes; it never manufactures an id:None blob.
        assert!(markers.iter().all(|m| m.id.is_some()));
    }

    #[test]
    fn boundary_blunder_removed_by_global_backstop() {
        // Two markers only ⇒ neither has a complete opposite hex pair, so the
        // local test cannot flag them. A gross global-H residual must still be
        // caught by the backstop.
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let ids = lattice_ids(&board);
        let (a, b) = (ids[0], ids[1]);
        let bxy_a = board.xy_mm_of_id(a).unwrap();
        let bxy_b = board.xy_mm_of_id(b).unwrap();
        let bad = marker_at(&board, a, {
            let p = project(&h, [bxy_a[0] as f64, bxy_a[1] as f64]);
            [p[0] + 20.0, p[1]] // 20px ≫ 2px global floor
        });
        let good = marker_at(&board, b, project(&h, [bxy_b[0] as f64, bxy_b[1] as f64]));
        let mut markers = vec![bad, good];
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);

        assert_eq!(
            stats.n_removed_local, 0,
            "no complete pair ⇒ local cannot flag"
        );
        assert_eq!(stats.n_removed_global, 1);
        assert_eq!(stats.removed.len(), 1);
        assert!(!markers.iter().any(|m| m.id == Some(a)));
        assert!(markers.iter().any(|m| m.id == Some(b)));
    }

    /// A clean lattice through `h` with the six neighbours of the most
    /// interior cell removed: that cell keeps no labeled neighbour.
    fn lattice_with_isolated_cell(
        board: &TargetLayout,
        h: &Matrix3<f64>,
    ) -> (Vec<MarkerRecord>, usize) {
        let isolated = most_interior_id(board, h);
        let c = board.lattice_coord_of_id(isolated).unwrap();
        let neighbours: HashSet<usize> = board
            .lattice_kind()
            .neighbour_offsets()
            .iter()
            .filter_map(|o| board.lattice_id_of(Coord::new(c.u + o.u, c.v + o.v)))
            .collect();
        let markers = clean_lattice(board, h)
            .into_iter()
            .filter(|m| !m.id.is_some_and(|id| neighbours.contains(&id)))
            .collect();
        (markers, isolated)
    }

    #[test]
    fn isolated_marker_needs_a_global_test_that_can_tell_cells_apart() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        // Clean view: the global test (2 px) vouches for it.
        let (mut markers, isolated) = lattice_with_isolated_cell(&board, &h);
        geometric_verify_filter(&mut markers, Some(&h), &board);
        assert!(markers.iter().any(|m| m.id == Some(isolated)));

        // Strong uncorrected distortion loosens the global threshold past
        // half a pitch: nothing can tell its cell from the next.
        let (mut markers, isolated) = lattice_with_isolated_cell(&board, &h);
        let c = centroid(&markers);
        for m in markers.iter_mut() {
            let (dx, dy) = (m.center[0] - c[0], m.center[1] - c[1]);
            let rho = dx.hypot(dy);
            let delta = 2.0e-6 * rho.powi(3);
            if rho > 1e-9 {
                m.center[0] += delta * dx / rho;
                m.center[1] += delta * dy / rho;
            }
        }
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert!(
            stats.t_global_px.is_some_and(|t| t > 20.0),
            "the scene must loosen the global test: {:?}",
            stats.t_global_px
        );
        assert!(!markers.iter().any(|m| m.id == Some(isolated)));
    }

    #[test]
    fn chain_residual_measures_a_corner_like_a_midpoint() {
        // The corner of a wedge (two lattice directions, two cells each) has
        // no opposite pair; its one-sided residual is ~0 on a clean lattice
        // and half a pitch when the ring beyond it holds its label.
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let corner = board
            .lattice_coord_of_id(most_interior_id(&board, &h))
            .unwrap();
        let offsets = board.lattice_kind().neighbour_offsets();
        let (d1, d2) = (offsets[0], offsets[1]);
        let cell = |k1: i32, k2: i32| {
            Coord::new(
                corner.u + k1 * d1.u + k2 * d2.u,
                corner.v + k1 * d1.v + k2 * d2.v,
            )
        };
        let px = |coord: Coord| {
            let xy = board.lattice_cell_xy_mm(coord).unwrap();
            let p = project(&h, [xy[0] as f64, xy[1] as f64]);
            projective_grid::nalgebra::Point2::new(p[0] as f32, p[1] as f32)
        };
        let mut grid: GridMap = [cell(1, 0), cell(2, 0), cell(0, 1), cell(0, 2), cell(0, 0)]
            .into_iter()
            .map(|c| (c, px(c)))
            .collect();
        let kind = board.lattice_kind();
        assert!(predict_grid_position(&grid, corner, kind).is_none());
        assert!(chain_residual(&grid, corner, kind).unwrap() < 1e-3);

        grid.insert(corner, px(cell(-1, 0)));
        let pitch = f64::from((px(cell(1, 0)) - px(corner)).norm());
        let r = chain_residual(&grid, corner, kind).unwrap();
        assert!(
            (r - 0.5 * pitch).abs() < 0.2 * pitch,
            "{r} vs pitch {pitch}"
        );
    }

    #[test]
    fn no_homography_runs_local_only_without_panic() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let mut markers = clean_lattice(&board, &h);
        let n = markers.len();
        let stats = geometric_verify_filter(&mut markers, None, &board);
        assert!(stats.t_global_px.is_none());
        assert_eq!(
            stats.removed.len(),
            0,
            "clean lattice, no H ⇒ nothing removed"
        );
        assert_eq!(markers.len(), n);
        assert!(markers.iter().all(|m| m.fit.h_reproj_err_px.is_none()));
    }

    #[test]
    fn completion_marker_is_verified() {
        // Regression: the old topology filter ran *before* completion and never
        // saw completed markers. The gate runs after, so an off-lattice
        // completion is rejected like any other.
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let target = most_interior_id(&board, &h);
        let mut markers = clean_lattice(&board, &h);
        for m in markers.iter_mut() {
            if m.id == Some(target) {
                m.source = DetectionSource::Completion;
                m.center[0] += 30.0;
                m.center[1] += 30.0;
            }
        }
        geometric_verify_filter(&mut markers, Some(&h), &board);
        assert!(
            !markers.iter().any(|m| m.id == Some(target)),
            "off-lattice completion marker must be removed"
        );
    }

    #[test]
    fn removals_are_deterministic() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let target = most_interior_id(&board, &h);
        let build = || {
            let mut markers = clean_lattice(&board, &h);
            for m in markers.iter_mut() {
                if m.id == Some(target) {
                    m.center[0] += 30.0;
                    m.center[1] += 30.0;
                }
            }
            geometric_verify_filter(&mut markers, Some(&h), &board);
            markers.iter().filter_map(|m| m.id).collect::<Vec<_>>()
        };
        assert_eq!(build(), build(), "gate output must be order-independent");
    }

    #[test]
    fn adaptive_threshold_falls_back_to_floor_when_sparse() {
        assert_eq!(adaptive_threshold(&[], 2.0, 4.0), 2.0);
        assert_eq!(adaptive_threshold(&[1.0, 1.0, 1.0], 2.0, 4.0), 2.0);
    }

    #[test]
    fn adaptive_threshold_floor_dominates_zero_scatter() {
        // 8 identical samples ⇒ MAD = 0 ⇒ max(floor, median).
        let vals = [5.0f64; 8];
        assert_eq!(adaptive_threshold(&vals, 2.0, 4.0), 5.0);
    }

    #[test]
    fn adaptive_threshold_uses_median_plus_k_mad() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        // median = 5.5, MAD = 2.5 ⇒ 5.5 + 1·1.4826·2.5 = 9.2065
        let got = adaptive_threshold(&vals, 0.0, 1.0);
        assert!((got - 9.2065).abs() < 1e-3, "got {got}");
    }

    #[test]
    fn annotate_populates_diagnostic_without_rejecting() {
        // Opt-out path (geometric_verify = false): annotation runs independently
        // of rejection, so callers still get h_reproj_err_px for their own filter.
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let mut markers = clean_lattice(&board, &h);
        let n = markers.len();
        annotate_h_reproj_err_px(&mut markers, Some(&h));
        assert_eq!(markers.len(), n, "annotation must not remove markers");
        assert!(
            markers.iter().all(|m| m.fit.h_reproj_err_px.is_some()),
            "every decoded marker receives a reprojection residual"
        );
    }

    #[test]
    fn annotate_clears_diagnostic_without_homography() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let mut markers = clean_lattice(&board, &h);
        for m in markers.iter_mut() {
            m.fit.h_reproj_err_px = Some(3.0); // stale value from a prior frame
        }
        annotate_h_reproj_err_px(&mut markers, None);
        assert!(markers.iter().all(|m| m.fit.h_reproj_err_px.is_none()));
    }

    /// The whole board under a perspective homography and smooth radial
    /// lens distortion, every marker decoded except those `undecoded` keeps,
    /// with the frame's homography (which the distortion leaves several
    /// pixels off at the periphery).
    fn distorted_view(
        board: &TargetLayout,
        undecoded: impl Fn(usize) -> bool,
    ) -> (Vec<MarkerRecord>, Matrix3<f64>) {
        let h = Matrix3::new(5.0, 0.4, 640.0, -0.3, 5.0, 480.0, 6e-4, 3e-4, 1.0);
        let mut markers = clean_lattice(board, &h);
        let c = centroid(&markers);
        for m in markers.iter_mut() {
            let (dx, dy) = (m.center[0] - c[0], m.center[1] - c[1]);
            let rho = dx.hypot(dy);
            let delta = 4.0e-8 * rho.powi(3);
            if rho > 1e-9 {
                m.center[0] += delta * dx / rho;
                m.center[1] += delta * dy / rho;
            }
            let id = m.id.unwrap();
            if !undecoded(id) {
                m.decode = Some(DecodeMetrics {
                    observed_word: 0,
                    best_id: id,
                    rotation: 0.0,
                });
            }
        }
        (markers, h)
    }

    fn shift(markers: &mut [MarkerRecord], id: usize, px: f64) {
        let m = markers.iter_mut().find(|m| m.id == Some(id)).unwrap();
        m.center[0] += px * 0.6;
        m.center[1] += px * 0.8;
    }

    #[test]
    fn off_centre_unconfirmed_ring_is_removed_by_its_confirmed_neighbours() {
        let board = board();
        let interior = most_interior_id(&board, &affine_h(5.0, 0.0, 0.0));
        // Every seventh marker undecoded, on its true position, plus the
        // interior one, displaced.
        let undecoded = |id: usize| id.is_multiple_of(7) || id == interior;
        let (mut markers, h) = distorted_view(&board, undecoded);
        let max_global = {
            let mut probe = markers.clone();
            annotate_h_reproj_err_px(&mut probe, Some(&h));
            probe
                .iter()
                .filter_map(|m| m.fit.h_reproj_err_px)
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_global > 3.0,
            "the distortion must be real: {max_global}"
        );
        shift(&mut markers, interior, 2.5);
        let n_undecoded = markers.iter().filter(|m| m.decode.is_none()).count();
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);

        assert_eq!(stats.n_removed_unconfirmed, 1, "{stats:?}");
        assert_eq!(stats.removed.len(), 1, "{stats:?}");
        assert!(!markers.iter().any(|m| m.id == Some(interior)));
        assert_eq!(
            markers.iter().filter(|m| m.decode.is_none()).count(),
            n_undecoded - 1,
            "undecoded rings on their cells are kept"
        );
    }

    #[test]
    fn unconfirmed_ring_is_not_judged_without_enough_confirmed_neighbours() {
        // 2.4 px: beyond this test's 2 px. (The local test's 2 px floor may
        // flag it too; only this test's tally is checked.)
        let board = board();
        let interior = most_interior_id(&board, &affine_h(5.0, 0.0, 0.0));

        // A field that does decode judges it ...
        let (mut markers, h) = distorted_view(&board, |id| id == interior);
        shift(&mut markers, interior, 2.4);
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(stats.n_removed_unconfirmed, 1, "{stats:?}");

        // ... a blurred one, where few rings decode, does not: every ninth
        // decodes, fewer than eight within three steps of any cell.
        let (mut markers, h) = distorted_view(&board, |id| !id.is_multiple_of(9));
        assert!(markers.iter().filter(|m| m.decode.is_some()).count() >= 8);
        shift(&mut markers, interior, 2.4);
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(stats.n_removed_unconfirmed, 0, "{stats:?}");
    }

    #[test]
    fn decoded_markers_are_never_judged_by_their_neighbourhood() {
        let board = board();
        let interior = most_interior_id(&board, &affine_h(5.0, 0.0, 0.0));
        let (mut markers, h) = distorted_view(&board, |_| false);
        shift(&mut markers, interior, 1.8);
        let n = markers.len();
        let stats = geometric_verify_filter(&mut markers, Some(&h), &board);
        assert_eq!(stats.n_removed_unconfirmed, 0, "{stats:?}");
        assert_eq!(markers.len(), n, "{stats:?}");
    }

    /// A refit at the image border stays only when decoded neighbours put its
    /// cell where it lies.
    #[test]
    fn border_refits_need_confirmation() {
        let board = board();
        let h = affine_h(5.0, 100.0, 100.0);
        let kept = |off: f64, n_decoded: usize| {
            let refit = most_interior_id(&board, &h);
            let (near, _) = distorted_view(&board, |_| false);
            let mut markers = clean_lattice(&board, &h);
            let at = markers.iter().position(|m| m.id == Some(refit)).unwrap();
            let last = markers.len() - 1;
            markers.swap(at, last);
            let c = markers[last].center;
            markers[..last].sort_by(|a, b| {
                let d = |m: &MarkerRecord| (m.center[0] - c[0]).hypot(m.center[1] - c[1]);
                d(a).total_cmp(&d(b))
            });
            for m in &mut markers[..n_decoded] {
                m.decode = near.iter().find(|n| n.id == m.id).unwrap().decode.clone();
            }
            shift(&mut markers, refit, off);
            drop_unconfirmed_border_refits(&mut markers, last, &board);
            markers.len() == last + 1
        };
        assert!(kept(0.0, 30));
        assert!(kept(0.5, 30));
        assert!(!kept(1.0, 30), "off its neighbours");
        assert!(!kept(0.0, 7), "too few to ask");
    }
}
