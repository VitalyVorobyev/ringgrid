/// Neighbor count for the completion-seed expected radius: wider than the
/// hex valence (6) so the median stays robust when the immediate ring around
/// a missing cell is itself sparse or mis-fitted.
const EXPECTED_RADIUS_K_NEIGHBORS: usize = 12;

use image::GrayImage;
use projective_grid::{Coord, expert::lattice::predict_grid_position};

use crate::pipeline::{GridMap, marker_cell_coord};
use crate::target::TargetLayout;
use std::collections::HashSet;

use crate::conic::Ellipse;
use crate::detector::MarkerRecord;
use crate::detector::id_correction::{affine_to_image, fit_local_affine};
use crate::detector::marker_build::DetectionSource;
use crate::homography::homography_project as project;
use crate::ring::edge_sample::{DistortionAwareSampler, EdgeSampleResult};

use super::{
    CompletionConfig, DetectConfig, OuterFitCandidate,
    fit_outer_candidate_from_prior_for_completion,
    marker_build::{fit_support_score, marker_from_outer_fit},
    median_neighbor_outer_radius_px,
    outer_fit::max_outer_edge_radius_px,
};

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct CompletionStats {
    pub n_candidates_total: usize,
    pub n_in_image: usize,
    pub n_attempted: usize,
    pub n_added: usize,
    pub n_failed_fit: usize,
    pub n_failed_gate: usize,
    /// Refits that landed on a ring already labeled with another cell.
    pub n_ring_taken: usize,
    /// Number of accepted completion markers whose re-decoded ID did not match
    /// the expected board ID (decode mismatch accepted).
    pub n_decode_mismatch: usize,
    /// Cells filled by adopting an already-fitted unlabeled ring instead of
    /// refitting (see [`complete_with_h`]'s `unlabeled` pool).
    pub n_adopted: usize,
}

struct CandidateQuality {
    arc_cov: f32,
    fit_confidence: f32,
    mean_axis: f32,
    scale_ok: bool,
    reproj_err: f32,
    max_angular_gap_outer: f64,
    /// Coefficient of variation (std_dev / mean) of per-ray outer radii.
    /// Set to 0.0 when fewer than 2 rays are available or the mean is degenerate.
    radii_cv: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum CompletionGateRejectReason {
    ArcCoverageLow,
    FitConfidenceLow,
    ReprojectionTooHigh,
    ScaleOutOfRange,
    PerfectDecodeRequired,
    DecodeOnUncodedCell,
    AngularGapTooLarge,
    RadiiScatterTooHigh,
}

impl CompletionGateRejectReason {
    const fn code(self) -> &'static str {
        match self {
            Self::ArcCoverageLow => "arc_coverage_low",
            Self::FitConfidenceLow => "fit_confidence_low",
            Self::ReprojectionTooHigh => "reprojection_too_high",
            Self::ScaleOutOfRange => "scale_out_of_range",
            Self::PerfectDecodeRequired => "perfect_decode_required",
            Self::DecodeOnUncodedCell => "decode_on_uncoded_cell",
            Self::AngularGapTooLarge => "angular_gap_too_large",
            Self::RadiiScatterTooHigh => "radii_scatter_too_high",
        }
    }
}

impl std::fmt::Display for CompletionGateRejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum CompletionGateRejectContext {
    ArcCoverageLow {
        observed_arc_coverage: f32,
        min_required_arc_coverage: f32,
    },
    FitConfidenceLow {
        observed_fit_confidence: f32,
        min_required_fit_confidence: f32,
    },
    ReprojectionTooHigh {
        observed_reproj_error_px: f32,
        max_allowed_reproj_error_px: f32,
    },
    ScaleOutOfRange {
        observed_mean_axis_px: f32,
        expected_radius_px: f32,
        min_allowed_axis_px: f32,
        max_allowed_axis_px: f32,
    },
    AngularGapTooLarge {
        observed_gap_rad: f64,
        max_allowed_gap_rad: f64,
    },
    RadiiScatterTooHigh {
        observed_radii_cv: f32,
        max_allowed_radii_cv: f32,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CompletionGateReject {
    reason: CompletionGateRejectReason,
    context: CompletionGateRejectContext,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
enum CompletionDecodeNoticeReason {
    DecodeMismatchAccepted,
}

impl CompletionDecodeNoticeReason {
    const fn code(self) -> &'static str {
        match self {
            Self::DecodeMismatchAccepted => "decode_mismatch_accepted",
        }
    }
}

impl std::fmt::Display for CompletionDecodeNoticeReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct CompletionDecodeNotice {
    reason: CompletionDecodeNoticeReason,
    expected_id: usize,
    observed_id: usize,
}

/// The board cell a completion attempt targets: its lattice coordinate, plus
/// its codebook ID when the cell carries one.
#[derive(Debug, Clone, Copy)]
struct CompletionCell {
    coord: Coord,
    id: Option<usize>,
}

impl std::fmt::Display for CompletionCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.id {
            Some(id) => write!(f, "id={id}"),
            None => write!(f, "cell=({},{})", self.coord.u, self.coord.v),
        }
    }
}

/// Upper bound on patch-growth rounds; each round can extend the labeled
/// patch by one lattice ring.
const MAX_GROWTH_ROUNDS: usize = 32;

/// Which cells completion visits and in which frame it places them.
///
/// On an anchored board every cell is a completion target, keyed by its
/// lattice coordinate; a cell that carries a codebook ID gives it to its
/// refit, a cell that carries none gives only its coordinate. A fully coded
/// target is the case where every cell carries an ID, a plain target the case
/// where none does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompletionScope {
    /// Anchored board: every board cell, board frame, one pass. Seeds far
    /// from the labeled patch come from the homography's extrapolation, so
    /// every refit here needs local support ([`has_local_support`]). Finalize
    /// sweeps only boards anchored by decoded IDs; an anchored plain target
    /// stops at [`BoardPatch`](Self::BoardPatch) growth (ALGO-030).
    Board,
    /// Anchored board: board cells next to the labeled patch
    /// ([`next_to_patch`]), in rounds, board frame. Growing outward
    /// keeps every seed next to labeled neighbours: a one-pass sweep in board
    /// order seeds the cells far from the patch by extrapolating from the
    /// refits just made, and under strong perspective that chain lands on the
    /// neighbouring ring (synthetic plain rect, 12 px rings at 30° tilt: 327
    /// refits one column off, which the final homography then absorbed).
    BoardPatch,
    /// Board anchored by decoded IDs: the cells whose rings are completely
    /// visible but too near the image border for the other scopes, whose edge
    /// sampler must fit into the image's pixel range. Swept once, last, so
    /// that a refit here cannot shift the seed of any other; the caller keeps
    /// only what the decoded neighbours confirm.
    Border,
    /// Unanchored plain labeling: grow the labeled patch in the relative
    /// assignment frame, like [`BoardPatch`](Self::BoardPatch). The grid labeler may
    /// recover only an interior core (hex boundary cells in particular), and
    /// the physical board is the only ring source in view, so the quality
    /// gates plus the downstream geometric verify keep growth precise. No
    /// cell carries an ID in the relative frame.
    Relative,
}

impl CompletionScope {
    /// Position (mm) of a cell in this scope's frame: board millimeters, or the
    /// relative assignment frame. `None` for a coordinate off the board.
    fn cell_xy(self, target: &TargetLayout, coord: Coord) -> Option<[f64; 2]> {
        match self {
            Self::Board | Self::BoardPatch | Self::Border => target
                .lattice_cell_xy_mm(coord)
                .map(|xy| [f64::from(xy[0]), f64::from(xy[1])]),
            Self::Relative => Some(crate::pipeline::frame_xy_mm(target, coord)),
        }
    }

    /// The completion cell at `coord`: on the board, with the board cell's ID
    /// (if it carries one); anywhere in the relative frame, without.
    fn cell(self, target: &TargetLayout, coord: Coord) -> Option<CompletionCell> {
        match self {
            Self::Board | Self::BoardPatch | Self::Border => {
                target.lattice_cell_xy_mm(coord).map(|_| CompletionCell {
                    coord,
                    id: target.lattice_id_of(coord),
                })
            }
            Self::Relative => Some(CompletionCell { coord, id: None }),
        }
    }

    /// Cells to try in one round: every board cell, or the cells next to the
    /// labeled patch ([`next_to_patch`]). `None` when there is nothing to grow
    /// from.
    fn candidates(
        self,
        target: &TargetLayout,
        present: &HashSet<Coord>,
    ) -> Option<Vec<CompletionCell>> {
        match self {
            Self::Board | Self::Border => Some(
                target
                    .cells()
                    .iter()
                    .map(|cell| CompletionCell {
                        coord: cell.coord.lattice(),
                        id: cell.id,
                    })
                    .collect(),
            ),
            Self::BoardPatch | Self::Relative => {
                let steps = PATCH_EDGE_GAPS * typical_gap(present, target);
                Some(
                    grown_bbox(present)?
                        .filter(|&coord| next_to_patch(coord, present, target, steps))
                        .filter_map(|coord| self.cell(target, coord))
                        .collect(),
                )
            }
        }
    }

    /// The board-cell sweep has a fixed candidate set, so one pass covers it.
    fn max_rounds(self) -> usize {
        match self {
            Self::Board | Self::Border => 1,
            Self::BoardPatch | Self::Relative => MAX_GROWTH_ROUNDS,
        }
    }

    /// Whether a refit at `cell` needs labeled rings nearby
    /// ([`has_local_support`]). A refit takes the label of the cell its seed
    /// predicts; with no labeled ring nearby that prediction is an
    /// extrapolation, which uncorrected lens distortion shifts by a whole
    /// cell at the periphery (precision harness, hex at lambda 0.20 / 0.25:
    /// refits sitting exactly on the neighbouring ring, labeled with this
    /// cell's ID). The board sweep seeds by extrapolation by construction, so
    /// every refit there needs support; patch growth keeps seeds next to the
    /// patch, and there only a cell carrying an ID needs it — an ID-less
    /// cell's label is verified by geometric verification (and, unanchored,
    /// by the anchor), as on plain targets, where the gate cost a third of the
    /// distorted-view recall.
    fn needs_local_support(self, cell: CompletionCell) -> bool {
        matches!(self, Self::Board | Self::Border) || cell.id.is_some()
    }

    /// Whether this scope tries a ring of `r_expected` px expected at `seed`.
    fn covers(
        self,
        seed: [f64; 2],
        r_expected: f32,
        margin: f32,
        sampler: DistortionAwareSampler<'_>,
    ) -> bool {
        let interior = is_sampler_in_range(seed, r_expected, margin, sampler.image_size());
        if self != Self::Border {
            return interior;
        }
        !interior
            && is_center_in_bounds(seed, margin, sampler)
            && is_outline_in_image(&expected_outline(seed, r_expected), sampler)
    }
}

/// Coordinates of the present set's bounding box expanded by one lattice ring.
fn grown_bbox(present: &HashSet<Coord>) -> Option<impl Iterator<Item = Coord>> {
    let (min, max) = coord_bbox(present.iter().copied())?;
    Some(
        ((min.v - 1)..=(max.v + 1))
            .flat_map(move |v| ((min.u - 1)..=(max.u + 1)).map(move |u| Coord::new(u, v))),
    )
}

/// How near a cell has to be to labeled rings to count as the patch's edge, in
/// multiples of the patch's [`typical_gap`], and how many rings it takes.
const PATCH_EDGE_GAPS: i32 = 2;
const PATCH_EDGE_MIN_RINGS: usize = 3;

/// Typical distance, in lattice steps, from a labeled ring to the nearest
/// other one: 1 in a solid patch, more where only scattered decodes hold their
/// cells (median, searched up to `MAX_GAP`).
fn typical_gap(present: &HashSet<Coord>, target: &TargetLayout) -> i32 {
    const MAX_GAP: i32 = 8;
    let lattice = target.lattice();
    let mut gaps: Vec<i32> = present
        .iter()
        .map(|&c| {
            (1..MAX_GAP)
                .find(|&r| {
                    (-r..=r).any(|du| {
                        (-r..=r).any(|dv| {
                            let other = Coord::new(c.u + du, c.v + dv);
                            lattice.cell_distance(c, other) == r && present.contains(&other)
                        })
                    })
                })
                .unwrap_or(MAX_GAP)
        })
        .collect();
    gaps.sort_unstable();
    gaps.get(gaps.len() / 2).copied().unwrap_or(1)
}

/// Whether `coord` lies at the edge of the labeled patch (or in a gap of it):
/// at least [`PATCH_EDGE_MIN_RINGS`] labeled rings within `steps`, so that its
/// seed is predicted from rings next to it. The patch's bounding box is no
/// substitute: a slanted or broken patch leaves cells in it that are many steps
/// from any labeled ring. Their seeds extrapolate, drift onto a neighbouring
/// ring, and each such refit seeds the next.
fn next_to_patch(
    coord: Coord,
    present: &HashSet<Coord>,
    target: &TargetLayout,
    steps: i32,
) -> bool {
    (-steps..=steps)
        .flat_map(|du| (-steps..=steps).map(move |dv| Coord::new(coord.u + du, coord.v + dv)))
        .filter(|&c| target.lattice().cell_distance(c, coord) <= steps && present.contains(&c))
        .take(PATCH_EDGE_MIN_RINGS)
        .count()
        == PATCH_EDGE_MIN_RINGS
}

/// Whether a labeled ring already sits at `center`. Rings never overlap, so
/// two centres closer than one outer radius are the same ring, and a ring has
/// one cell.
fn ring_is_labeled(center: [f64; 2], radius_px: f64, markers: &[MarkerRecord]) -> bool {
    markers
        .iter()
        .any(|m| (m.center[0] - center[0]).hypot(m.center[1] - center[1]) < radius_px)
}

fn radii_coefficient_of_variation(radii: &[f32]) -> f32 {
    if radii.len() < 2 {
        return 0.0;
    }
    let mean = radii.iter().sum::<f32>() / radii.len() as f32;
    if mean < 1.0 {
        return 0.0;
    }
    let variance = radii.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / radii.len() as f32;
    variance.sqrt() / mean
}

/// Local-affine seed from the nearest labeled markers, positioned in the
/// scope's frame via their lattice cell.
fn local_affine_seed(
    target_xy: [f64; 2],
    markers: &[MarkerRecord],
    target: &TargetLayout,
    scope: CompletionScope,
) -> Option<[f64; 2]> {
    local_affine_seed_from_neighbors(
        target_xy,
        markers.iter().filter_map(|marker| {
            let coord = marker_cell_coord(marker, target)?;
            Some((scope.cell_xy(target, coord)?, marker.center))
        }),
    )
}

/// Local-affine completion seed from the nearest labeled neighbors.
fn local_affine_seed_from_neighbors(
    target_board_xy: [f64; 2],
    neighbor_source: impl Iterator<Item = ([f64; 2], [f64; 2])>,
) -> Option<[f64; 2]> {
    const MAX_NEIGHBORS: usize = 4;

    let mut neighbors: Vec<([f64; 2], [f64; 2], f64)> = neighbor_source
        .filter_map(|(board_xy, center)| {
            if !(center[0].is_finite() && center[1].is_finite()) {
                return None;
            }
            let dx = board_xy[0] - target_board_xy[0];
            let dy = board_xy[1] - target_board_xy[1];
            let d2 = dx * dx + dy * dy;
            d2.is_finite().then_some((board_xy, center, d2))
        })
        .collect();
    if neighbors.len() < 3 {
        return None;
    }

    neighbors.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    neighbors.truncate(MAX_NEIGHBORS);

    let board_pts: Vec<[f64; 2]> = neighbors.iter().map(|(board_xy, _, _)| *board_xy).collect();
    let image_pts: Vec<[f64; 2]> = neighbors.iter().map(|(_, center, _)| *center).collect();
    let affine = fit_local_affine(&board_pts, &image_pts)?;
    let seed = affine_to_image(&affine, target_board_xy);
    (seed[0].is_finite() && seed[1].is_finite()).then_some(seed)
}

/// Image-space seed for a missing cell: lattice prediction from labeled
/// neighbors, else a local-affine fit, else the homography projection.
fn completion_seed(
    coord: Coord,
    cell_xy: [f64; 2],
    h: &nalgebra::Matrix3<f64>,
    markers: &[MarkerRecord],
    grid: &GridMap,
    target: &TargetLayout,
    scope: CompletionScope,
) -> [f64; 2] {
    predict_grid_position(grid, coord, target.lattice_kind())
        .map(|p| [f64::from(p.position.x), f64::from(p.position.y)])
        .or_else(|| local_affine_seed(cell_xy, markers, target, scope))
        .unwrap_or_else(|| project(h, cell_xy[0], cell_xy[1]))
}

/// Labeled rings within this many nearest-neighbour spacings of a cell
/// count as its local support.
const LOCAL_SUPPORT_SPACINGS: f64 = 3.05;
/// Fewest labeled rings near a cell for a completion refit there.
const MIN_LOCAL_SUPPORT: usize = 3;

/// Whether at least [`MIN_LOCAL_SUPPORT`] labeled rings of the detection
/// itself (not earlier refits: a chain of refits extrapolates as surely as a
/// homography) lie within [`LOCAL_SUPPORT_SPACINGS`] lattice spacings of the
/// cell (board frame of `scope`), so its predicted position interpolates.
fn has_local_support(
    cell_xy: [f64; 2],
    markers: &[MarkerRecord],
    target: &TargetLayout,
    scope: CompletionScope,
) -> bool {
    let reach = LOCAL_SUPPORT_SPACINGS * f64::from(target.min_center_spacing_mm());
    markers
        .iter()
        .filter(|m| m.source != DetectionSource::Completion)
        .filter_map(|m| scope.cell_xy(target, marker_cell_coord(m, target)?))
        .filter(|xy| (xy[0] - cell_xy[0]).hypot(xy[1] - cell_xy[1]) <= reach)
        .take(MIN_LOCAL_SUPPORT)
        .count()
        >= MIN_LOCAL_SUPPORT
}

fn compute_candidate_quality(
    edge: &EdgeSampleResult,
    outer: &Ellipse,
    outer_ransac: Option<&crate::conic::RansacResult>,
    projected_center: [f64; 2],
    r_expected: f32,
) -> CandidateQuality {
    let center = outer.center();
    let arc_cov = edge.n_good_rays as f32 / edge.n_total_rays.max(1) as f32;
    let fit_confidence = fit_support_score(edge, outer_ransac);
    let mean_axis = ((outer.a + outer.b) * 0.5) as f32;
    let scale_ok = mean_axis.is_finite()
        && mean_axis >= (r_expected * 0.75)
        && mean_axis <= (r_expected * 1.33);
    let reproj_err = {
        let dx = center[0] - projected_center[0];
        let dy = center[1] - projected_center[1];
        (dx * dx + dy * dy).sqrt() as f32
    };
    let max_angular_gap_outer = super::outer_fit::max_angular_gap(center, &edge.outer_points);
    let radii_cv = radii_coefficient_of_variation(&edge.outer_radii);
    CandidateQuality {
        arc_cov,
        fit_confidence,
        mean_axis,
        scale_ok,
        reproj_err,
        max_angular_gap_outer,
        radii_cv,
    }
}

fn check_decode_gate(
    decode_result: Option<&crate::marker::decode::DecodeResult>,
    expected_id: usize,
) -> Option<CompletionDecodeNotice> {
    if let Some(d) = decode_result
        && d.id != expected_id
    {
        return Some(CompletionDecodeNotice {
            reason: CompletionDecodeNoticeReason::DecodeMismatchAccepted,
            expected_id,
            observed_id: d.id,
        });
    }
    None
}

/// The decode terms of a refit's acceptance, by what its cell carries. A
/// cell with an ID needs the refit's own decode when `require_perfect_decode`
/// is set (every accepted decode is an exact codeword match; one naming
/// another cell is accepted with a notice, see [`check_decode_gate`]). A cell
/// without one prints no code band — a plain target's ring, or a sparse coded
/// target's filled footprint, which reads as `LowContrast` — so a refit there
/// that decodes to one of the target's codewords is a coded ring, not this
/// cell's: rejected.
fn decode_gate_reject(
    cell: CompletionCell,
    cand: &OuterFitCandidate,
    params: &CompletionConfig,
) -> Option<CompletionGateRejectReason> {
    match (cell.id, &cand.decode_result) {
        (Some(_), None) if params.require_perfect_decode => {
            Some(CompletionGateRejectReason::PerfectDecodeRequired)
        }
        (None, Some(_)) => Some(CompletionGateRejectReason::DecodeOnUncodedCell),
        _ => None,
    }
}

fn check_quality_gates(
    quality: &CandidateQuality,
    params: &CompletionConfig,
    r_expected: f32,
    max_angular_gap_rad: f64,
) -> Result<(), CompletionGateReject> {
    if quality.arc_cov < params.min_arc_coverage {
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::ArcCoverageLow,
            context: CompletionGateRejectContext::ArcCoverageLow {
                observed_arc_coverage: quality.arc_cov,
                min_required_arc_coverage: params.min_arc_coverage,
            },
        });
    }
    if quality.radii_cv > params.max_radii_std_ratio {
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::RadiiScatterTooHigh,
            context: CompletionGateRejectContext::RadiiScatterTooHigh {
                observed_radii_cv: quality.radii_cv,
                max_allowed_radii_cv: params.max_radii_std_ratio,
            },
        });
    }
    if quality.fit_confidence < params.min_fit_confidence {
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::FitConfidenceLow,
            context: CompletionGateRejectContext::FitConfidenceLow {
                observed_fit_confidence: quality.fit_confidence,
                min_required_fit_confidence: params.min_fit_confidence,
            },
        });
    }
    if (quality.reproj_err as f64) > (params.reproj_gate_px as f64) {
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::ReprojectionTooHigh,
            context: CompletionGateRejectContext::ReprojectionTooHigh {
                observed_reproj_error_px: quality.reproj_err,
                max_allowed_reproj_error_px: params.reproj_gate_px,
            },
        });
    }
    if !quality.scale_ok {
        let min_allowed_axis_px = r_expected * 0.75;
        let max_allowed_axis_px = r_expected * 1.33;
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::ScaleOutOfRange,
            context: CompletionGateRejectContext::ScaleOutOfRange {
                observed_mean_axis_px: quality.mean_axis,
                expected_radius_px: r_expected,
                min_allowed_axis_px,
                max_allowed_axis_px,
            },
        });
    }
    if quality.max_angular_gap_outer > max_angular_gap_rad {
        return Err(CompletionGateReject {
            reason: CompletionGateRejectReason::AngularGapTooLarge,
            context: CompletionGateRejectContext::AngularGapTooLarge {
                observed_gap_rad: quality.max_angular_gap_outer,
                max_allowed_gap_rad: max_angular_gap_rad,
            },
        });
    }
    Ok(())
}

/// Evaluate the quality gates for a completion candidate.
///
/// Returns `Ok(quality)` if all gates pass, or `Err(())` if the candidate
/// should be rejected (with appropriate stats and tracing already applied).
fn evaluate_completion_candidate(
    target_cell: CompletionCell,
    cand: &OuterFitCandidate,
    projected_center: [f64; 2],
    r_expected: f32,
    config: &DetectConfig,
    stats: &mut CompletionStats,
) -> Result<CandidateQuality, ()> {
    let params = &config.advanced.completion;
    let quality = compute_candidate_quality(
        &cand.edge,
        &cand.outer,
        cand.outer_ransac.as_ref(),
        projected_center,
        r_expected,
    );

    if let Err(reject) = check_quality_gates(
        &quality,
        params,
        r_expected,
        config.advanced.outer_fit.max_angular_gap_rad,
    ) {
        tracing::trace!(
            "Completion {} gate_reject={} context={:?}",
            target_cell,
            reject.reason,
            reject.context
        );
        stats.n_failed_gate += 1;
        return Err(());
    }

    if let Some(reason) = decode_gate_reject(target_cell, cand, params) {
        tracing::trace!("Completion {} gate_reject={}", target_cell, reason.code());
        stats.n_failed_gate += 1;
        return Err(());
    }

    Ok(quality)
}

/// Build the final `MarkerRecord` for an accepted completion candidate.
///
/// Only a decode that agrees with the target cell's ID is attributed to the
/// marker.
fn assemble_completion_marker(
    gray: &GrayImage,
    target_cell: CompletionCell,
    mut cand: OuterFitCandidate,
    config: &DetectConfig,
    mapper: Option<&dyn crate::pixelmap::PixelMapper>,
) -> MarkerRecord {
    let marker_id = target_cell.id;
    cand.decode_result = cand.decode_result.filter(|d| marker_id == Some(d.id));
    let marker = marker_from_outer_fit(gray, cand, config, mapper);
    MarkerRecord {
        id: marker_id,
        grid_coord: Some([target_cell.coord.u, target_cell.coord.v]),
        source: DetectionSource::Completion,
        completed: true,
        ..marker
    }
}

/// Whether the edge sampler of a ring expected at `seed` stays, with `margin`
/// pixels to spare, within the image's pixel range (in the working frame).
fn is_sampler_in_range(seed: [f64; 2], r_expected: f32, margin: f32, (w, h): (u32, u32)) -> bool {
    let reach = f64::from(max_outer_edge_radius_px(r_expected)) + f64::from(margin);
    (reach..f64::from(w) - reach).contains(&seed[0])
        && (reach..f64::from(h) - reach).contains(&seed[1])
}

/// Whether the working-frame point `center` is at least `margin` pixels away
/// from every edge of the image (in image coordinates).
fn is_center_in_bounds(center: [f64; 2], margin: f32, sampler: DistortionAwareSampler<'_>) -> bool {
    let (w, h) = sampler.image_size();
    sampler
        .working_to_image_xy([center[0] as f32, center[1] as f32])
        .is_some_and(|[x, y]| {
            (margin..w as f32 - margin).contains(&x) && (margin..h as f32 - margin).contains(&y)
        })
}

/// Whether the working-frame `outline` lies completely in the image.
fn is_outline_in_image(outline: &Ellipse, sampler: DistortionAwareSampler<'_>) -> bool {
    const POINTS: usize = 64;
    outline
        .sample_points(POINTS)
        .iter()
        .all(|p| sampler.sample_checked(p[0] as f32, p[1] as f32).is_some())
}

/// The ring expected at `seed`, a circle of `r_expected` px.
fn expected_outline(seed: [f64; 2], r_expected: f32) -> Ellipse {
    let r = f64::from(r_expected);
    Ellipse {
        cx: seed[0],
        cy: seed[1],
        a: r,
        b: r,
        angle: 0.0,
    }
}

/// Expected outer radius (px) of the ring at `seed`: the median of the
/// nearest fitted rings' outer radii, else the scale prior's nominal radius.
fn expected_outer_radius_px(
    seed: [f64; 2],
    markers: &[MarkerRecord],
    config: &DetectConfig,
) -> f32 {
    median_neighbor_outer_radius_px(seed, markers, EXPECTED_RADIUS_K_NEIGHBORS, None, 1)
        .map(|r| r as f32)
        .unwrap_or(config.marker_scale().nominal_outer_radius_px())
}

/// Attempt to fit and validate a single completion marker at a projected
/// center, for a ring expected at `r_expected` px.
fn try_complete_marker(
    gray: &GrayImage,
    target_cell: CompletionCell,
    projected_center: [f64; 2],
    r_expected: f32,
    config: &DetectConfig,
    mapper: Option<&dyn crate::pixelmap::PixelMapper>,
    stats: &mut CompletionStats,
) -> Option<MarkerRecord> {
    let cand = match fit_outer_candidate_from_prior_for_completion(
        gray,
        [projected_center[0] as f32, projected_center[1] as f32],
        r_expected,
        config,
        mapper,
    ) {
        Ok(v) => v,
        Err(_) => {
            stats.n_failed_fit += 1;
            return None;
        }
    };

    let quality = match evaluate_completion_candidate(
        target_cell,
        &cand,
        projected_center,
        r_expected,
        config,
        stats,
    ) {
        Ok(q) => q,
        Err(()) => return None,
    };

    if let Some(id) = target_cell.id
        && let Some(notice) = check_decode_gate(cand.decode_result.as_ref(), id)
    {
        tracing::info!(
            "Completion id={} {} expected={} observed={}",
            id,
            notice.reason,
            notice.expected_id,
            notice.observed_id
        );
        stats.n_decode_mismatch += 1;
    }

    tracing::debug!(
        "Completion added {} reproj_err={:.2}px",
        target_cell,
        quality.reproj_err
    );

    Some(assemble_completion_marker(
        gray,
        target_cell,
        cand,
        config,
        mapper,
    ))
}

/// H-guided completion at missing cells.
///
/// Visits the cells of `scope` that no marker is labeled with yet, seeds each
/// from its labeled neighbors (or `h`), and keeps conservative fits that pass
/// the quality gates. For the growing scopes the visited set grows round by
/// round with the labeled patch. Each cell is attempted at most once;
/// completed markers carry their cell's `grid_coord`, frame `board_xy_mm`,
/// and its ID when the cell carries one.
///
/// `unlabeled` holds already-fitted rings the labeling stage could not place.
/// Before refitting a cell, the pool ring nearest the cell's seed is adopted
/// instead when within `reproj_gate_px` — the gate a refit center must pass.
pub(crate) fn complete_with_h(
    gray: &GrayImage,
    h: &nalgebra::Matrix3<f64>,
    markers: &mut Vec<MarkerRecord>,
    unlabeled: &mut Vec<MarkerRecord>,
    config: &DetectConfig,
    scope: CompletionScope,
    mapper: Option<&dyn crate::pixelmap::PixelMapper>,
) -> CompletionStats {
    let params = &config.advanced.completion;
    if !params.enable {
        return CompletionStats::default();
    }
    let target = &config.target;

    let mut present: HashSet<Coord> = markers
        .iter()
        .filter_map(|m| marker_cell_coord(m, target))
        .collect();
    if present.is_empty() {
        return CompletionStats::default();
    }

    let sampler = DistortionAwareSampler::new(gray, mapper);

    let mut stats = CompletionStats::default();
    let mut tried: HashSet<Coord> = HashSet::new();
    let mut capped = false;

    for _round in 0..scope.max_rounds() {
        let Some(candidates) = scope.candidates(target, &present) else {
            break;
        };
        // Predictions improve as the patch grows; rebuild the map per round.
        let grid = crate::pipeline::build_grid_map(markers, target);
        let mut added_this_round = 0usize;

        for cell in candidates {
            if present.contains(&cell.coord) || tried.contains(&cell.coord) {
                continue;
            }
            stats.n_candidates_total += 1;
            let Some(cell_xy) = scope.cell_xy(target, cell.coord) else {
                continue;
            };
            let seed = completion_seed(cell.coord, cell_xy, h, markers, &grid, target, scope);
            if let Some(marker) = adopt_nearest(unlabeled, seed, params.reproj_gate_px, |m| {
                !decode_contradicts_cell(m, cell.id, target)
            }) {
                markers.push(adopt_into(marker, cell, cell_xy, &mut stats));
                present.insert(cell.coord);
                added_this_round += 1;
                continue;
            }
            let r_expected = expected_outer_radius_px(seed, markers, config);
            if !scope.covers(seed, r_expected, params.image_margin_px, sampler) {
                continue;
            }
            if scope.needs_local_support(cell)
                && !has_local_support(cell_xy, markers, target, scope)
            {
                continue;
            }
            stats.n_in_image += 1;

            if params
                .max_attempts
                .is_some_and(|max| stats.n_attempted >= max)
            {
                capped = true;
                break;
            }
            stats.n_attempted += 1;
            tried.insert(cell.coord);

            let Some(mut marker) =
                try_complete_marker(gray, cell, seed, r_expected, config, mapper, &mut stats)
            else {
                continue;
            };
            // The border cuts the fitted ring: its hidden part is a guess.
            if scope == CompletionScope::Border
                && !marker
                    .ellipse_outer
                    .as_ref()
                    .is_some_and(|e| is_outline_in_image(e, sampler))
            {
                stats.n_failed_gate += 1;
                continue;
            }
            if ring_is_labeled(marker.center, f64::from(r_expected), markers) {
                stats.n_ring_taken += 1;
                continue;
            }
            marker.board_xy_mm = Some(cell_xy);
            markers.push(marker);
            present.insert(cell.coord);
            stats.n_added += 1;
            added_this_round += 1;
        }

        if capped || added_this_round == 0 {
            break;
        }
    }

    tracing::info!(
        ?scope,
        n_adopted = stats.n_adopted,
        n_added = stats.n_added,
        n_attempted = stats.n_attempted,
        n_in_image = stats.n_in_image,
        n_ring_taken = stats.n_ring_taken,
        "completion summary"
    );

    stats
}

/// Label an adopted pool ring with its cell (and the cell's ID, counting a
/// contradicting decode in `n_decode_mismatch`). The ring keeps its fit,
/// source and center correction.
fn adopt_into(
    marker: MarkerRecord,
    cell: CompletionCell,
    cell_xy: [f64; 2],
    stats: &mut CompletionStats,
) -> MarkerRecord {
    if marker.id.is_some() && marker.id != cell.id {
        stats.n_decode_mismatch += 1;
    }
    stats.n_adopted += 1;
    MarkerRecord {
        id: cell.id,
        grid_coord: Some([cell.coord.u, cell.coord.v]),
        board_xy_mm: Some(cell_xy),
        completed: true,
        ..marker
    }
}

/// Whether a marker's own decode names a board cell other than the one with
/// `cell_id`: then either the decode is a misread or the marker is not this
/// cell's ring (a lattice slip, a ring of a second board in view), and the
/// marker must not take the cell's ID. A decode naming no board cell is a
/// misread of this target and contradicts nothing.
pub(crate) fn decode_contradicts_cell(
    marker: &MarkerRecord,
    cell_id: Option<usize>,
    target: &TargetLayout,
) -> bool {
    marker
        .id
        .is_some_and(|id| Some(id) != cell_id && target.lattice_coord_of_id(id).is_some())
}

/// Remove and return the pool ring nearest `seed` when it lies within
/// `gate_px` or within half its own outer radius of it, and `admissible`
/// accepts it. Rings never overlap, so a neighboring cell's center is at least
/// two outer radii away: a ring within half a radius is unambiguously this
/// cell's, at any marker scale (a fixed pixel gate is far tighter than the
/// lattice prediction error on large markers).
fn adopt_nearest(
    pool: &mut Vec<MarkerRecord>,
    seed: [f64; 2],
    gate_px: f32,
    admissible: impl Fn(&MarkerRecord) -> bool,
) -> Option<MarkerRecord> {
    let (i, d) = pool
        .iter()
        .enumerate()
        .map(|(i, m)| (i, (m.center[0] - seed[0]).hypot(m.center[1] - seed[1])))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    let half_radius = pool[i]
        .ellipse_outer
        .as_ref()
        .map_or(0.0, |e| 0.25 * (e.a + e.b));
    (d <= f64::from(gate_px).max(half_radius) && admissible(&pool[i])).then(|| pool.swap_remove(i))
}

/// Inclusive coordinate bounding box of a coordinate set.
pub(crate) fn coord_bbox(coords: impl Iterator<Item = Coord>) -> Option<(Coord, Coord)> {
    let mut it = coords;
    let first = it.next()?;
    let (mut min, mut max) = (first, first);
    for c in it {
        min.u = min.u.min(c.u);
        min.v = min.v.min(c.v);
        max.u = max.u.max(c.u);
        max.v = max.v.max(c.v);
    }
    Some((min, max))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conic::Ellipse;
    use crate::detector::marker_build::FitMetrics;

    #[test]
    fn radii_cv_is_zero_for_degenerate_or_uniform_inputs() {
        // Fewer than 2 samples → 0.
        assert_eq!(radii_coefficient_of_variation(&[5.0]), 0.0);
        // Uniform radii → zero scatter.
        assert_eq!(radii_coefficient_of_variation(&[10.0, 10.0, 10.0]), 0.0);
        // Sub-pixel mean is treated as degenerate → 0.
        assert_eq!(radii_coefficient_of_variation(&[0.5, 0.5]), 0.0);
    }

    #[test]
    fn radii_cv_matches_std_over_mean() {
        // mean = 10, variance = 4, std = 2 → cv = 0.2.
        let cv = radii_coefficient_of_variation(&[8.0, 12.0]);
        assert!((cv - 0.2).abs() < 1e-6, "cv = {cv}");
    }

    #[test]
    fn coord_bbox_spans_all_coordinates() {
        let coords = [Coord::new(1, 2), Coord::new(3, 1), Coord::new(0, 5)];
        let (min, max) = coord_bbox(coords.into_iter()).expect("non-empty");
        assert_eq!((min.u, min.v), (0, 1));
        assert_eq!((max.u, max.v), (3, 5));
    }

    #[test]
    fn coord_bbox_of_empty_is_none() {
        assert!(coord_bbox(std::iter::empty()).is_none());
    }

    #[test]
    fn center_in_bounds_respects_the_margin() {
        let img = GrayImage::new(100, 100);
        let inside = |c| is_center_in_bounds(c, 10.0, DistortionAwareSampler::new(&img, None));
        assert!(inside([50.0, 50.0]));
        assert!(!inside([5.0, 50.0]));
        assert!(!inside([50.0, 95.0]));
        assert!(!inside([f64::NAN, 50.0]));
    }

    /// With a lens model, seeds are in undistorted coordinates: a ring there
    /// can lie beyond the image's size and still be visible.
    #[test]
    fn bounds_are_those_of_the_image_not_of_the_working_frame() {
        let img = GrayImage::new(200, 200);
        let lens = crate::pixelmap::DivisionModel::new(-1e-5, 100.0, 100.0);
        let to_working = |x, y| {
            use crate::pixelmap::PixelMapper;
            lens.image_to_working_pixel([x, y]).unwrap()
        };
        let at = |c: [f64; 2], mapper| {
            let sampler = DistortionAwareSampler::new(&img, mapper);
            is_center_in_bounds(c, 10.0, sampler)
                && is_outline_in_image(&expected_outline(c, 12.0), sampler)
        };
        let near_corner = to_working(15.0, 15.0);
        assert!(near_corner[0] < 12.0, "{near_corner:?}");
        assert!(at(near_corner, Some(&lens)));
        assert!(!at(near_corner, None));
        let cut = expected_outline(to_working(6.0, 100.0), 12.0);
        let sampler = DistortionAwareSampler::new(&img, Some(&lens));
        assert!(!is_outline_in_image(&cut, sampler));
        assert!(at([13.0, 100.0], None));
        assert!(!at([11.0, 100.0], None));
    }

    #[test]
    fn completion_gate_reason_serialization_is_stable() {
        let reason = CompletionGateRejectReason::ScaleOutOfRange;
        assert_eq!(reason.to_string(), "scale_out_of_range");
        let json = serde_json::to_string(&reason).expect("serialize completion gate reason");
        assert_eq!(json, "\"scale_out_of_range\"");
    }

    #[test]
    fn completion_quality_gate_reports_typed_arc_coverage_context() {
        let quality = CandidateQuality {
            arc_cov: 0.2,
            fit_confidence: 0.9,
            mean_axis: 20.0,
            scale_ok: true,
            reproj_err: 0.5,
            max_angular_gap_outer: 0.1,
            radii_cv: 0.0,
        };
        let params = CompletionConfig::default();
        let reject = check_quality_gates(&quality, &params, 20.0, std::f64::consts::FRAC_PI_2)
            .expect_err("expected gate fail");
        assert_eq!(reject.reason, CompletionGateRejectReason::ArcCoverageLow);
        match reject.context {
            CompletionGateRejectContext::ArcCoverageLow {
                observed_arc_coverage,
                min_required_arc_coverage,
            } => {
                assert!(observed_arc_coverage < min_required_arc_coverage);
            }
            other => panic!("unexpected completion gate context: {other:?}"),
        }
    }

    fn marker_with_id(id: usize, center: [f64; 2]) -> MarkerRecord {
        MarkerRecord {
            id: Some(id),
            confidence: 1.0,
            center,
            ellipse_outer: Some(Ellipse {
                cx: center[0],
                cy: center[1],
                a: 10.0,
                b: 10.0,
                angle: 0.0,
            }),
            fit: FitMetrics::default(),
            source: DetectionSource::FitDecoded,
            ..MarkerRecord::default()
        }
    }

    /// The bounding box of a slanted patch has corners far from every labeled
    /// ring; those cells wait until the patch has grown to them.
    #[test]
    fn a_patch_grows_from_its_edge_not_across_its_bounding_box() {
        let target = TargetLayout::plain_rect(10.0, 30, 30, 4.0, 2.0, crate::OriginDots::None)
            .expect("plain board");
        let slanted: HashSet<Coord> = (0..20)
            .flat_map(|i| [Coord::new(i, i), Coord::new(i + 1, i)])
            .collect();
        let cells = CompletionScope::Relative
            .candidates(&target, &slanted)
            .expect("patch");
        assert!(!cells.is_empty());
        for cell in cells {
            let nearest = slanted
                .iter()
                .map(|&c| target.lattice().cell_distance(c, cell.coord))
                .min();
            assert!(nearest <= Some(PATCH_EDGE_GAPS), "{:?}", cell.coord);
        }
    }

    /// Where only decodes on scattered cells are labeled, "next to" is measured
    /// in their spacing: the cells between them are interpolated, not
    /// extrapolated.
    #[test]
    fn scattered_labels_still_grow() {
        let target = TargetLayout::plain_rect(10.0, 30, 30, 4.0, 2.0, crate::OriginDots::None)
            .expect("plain board");
        let scattered: HashSet<Coord> = (0..3)
            .flat_map(|i| (0..3).map(move |j| Coord::new(4 * i, 4 * j)))
            .collect();
        assert_eq!(typical_gap(&scattered, &target), 4);
        let cells = CompletionScope::Relative
            .candidates(&target, &scattered)
            .expect("patch");
        assert!(cells.iter().any(|c| c.coord == Coord::new(2, 2)));
    }

    #[test]
    fn a_labeled_ring_takes_no_second_cell() {
        let markers = [marker_with_id(0, [100.0, 100.0])];
        assert!(ring_is_labeled([103.0, 100.0], 10.0, &markers));
        assert!(!ring_is_labeled([125.0, 100.0], 10.0, &markers));
    }

    /// On an anchored board every cell is a target, with the cell's ID when
    /// it carries one; the relative frame has none.
    #[test]
    fn board_scopes_visit_every_cell_with_its_id() {
        let target = crate::target::layout::sparse_coded_hex(2);
        let all = CompletionScope::Board
            .candidates(&target, &HashSet::new())
            .expect("board sweep");
        assert_eq!(all.len(), target.n_cells());
        assert!(all.iter().all(|c| c.id == target.lattice_id_of(c.coord)));
        assert_eq!(
            all.iter().filter(|c| c.id.is_some()).count(),
            target.n_coded_cells()
        );

        // Three rings in a triangle, the smallest patch that grows.
        let c = target.cells()[100].coord.lattice();
        let seed: HashSet<Coord> = [(0, 0), (1, 0), (0, 1)]
            .map(|(du, dv)| Coord::new(c.u + du, c.v + dv))
            .into_iter()
            .collect();
        let grown = CompletionScope::BoardPatch
            .candidates(&target, &seed)
            .expect("patch");
        assert!(
            grown
                .iter()
                .all(|c| target.lattice_cell_xy_mm(c.coord).is_some())
        );
        assert!(grown.iter().all(|c| c.id == target.lattice_id_of(c.coord)));
        assert!(grown.iter().any(|c| c.id.is_none()));
        assert!(grown.iter().any(|c| c.id.is_some()));

        let relative = CompletionScope::Relative
            .candidates(&target, &seed)
            .expect("relative");
        // The triangle and the nine cells around it.
        assert_eq!(relative.len(), 12);
        assert!(relative.iter().all(|c| c.id.is_none()));
    }

    #[test]
    fn local_support_is_needed_by_coded_cells_and_by_the_sweep() {
        let coded = CompletionCell {
            coord: Coord::new(0, 0),
            id: Some(3),
        };
        let plain = CompletionCell {
            coord: Coord::new(1, 0),
            id: None,
        };
        assert!(CompletionScope::Board.needs_local_support(coded));
        assert!(CompletionScope::Board.needs_local_support(plain));
        assert!(CompletionScope::BoardPatch.needs_local_support(coded));
        assert!(!CompletionScope::BoardPatch.needs_local_support(plain));
        assert!(!CompletionScope::Relative.needs_local_support(plain));
    }

    fn candidate(decoded: Option<usize>) -> OuterFitCandidate {
        OuterFitCandidate {
            edge: EdgeSampleResult {
                outer_points: Vec::new(),
                outer_radii: Vec::new(),
                n_good_rays: 0,
                n_total_rays: 0,
            },
            outer: Ellipse {
                cx: 0.0,
                cy: 0.0,
                a: 10.0,
                b: 10.0,
                angle: 0.0,
            },
            outer_ransac: None,
            decode_result: decoded.map(|id| crate::marker::decode::DecodeResult {
                id,
                raw_word: 0,
                rotation: 0.0,
            }),
            score: 1.0,
        }
    }

    #[test]
    fn decode_gate_follows_what_the_cell_carries() {
        let coded = CompletionCell {
            coord: Coord::new(0, 0),
            id: Some(3),
        };
        let plain = CompletionCell {
            coord: Coord::new(1, 0),
            id: None,
        };
        let lenient = CompletionConfig::default();
        let strict = CompletionConfig {
            require_perfect_decode: true,
            ..CompletionConfig::default()
        };
        // A coded cell needs its refit's decode only when asked to.
        assert_eq!(decode_gate_reject(coded, &candidate(None), &lenient), None);
        assert_eq!(
            decode_gate_reject(coded, &candidate(None), &strict),
            Some(CompletionGateRejectReason::PerfectDecodeRequired)
        );
        assert_eq!(
            decode_gate_reject(coded, &candidate(Some(3)), &strict),
            None
        );
        // A cell without an ID never takes a ring that decodes.
        for params in [&lenient, &strict] {
            assert_eq!(decode_gate_reject(plain, &candidate(None), params), None);
            assert_eq!(
                decode_gate_reject(plain, &candidate(Some(3)), params),
                Some(CompletionGateRejectReason::DecodeOnUncodedCell)
            );
        }
    }

    #[test]
    fn a_decoded_ring_contradicts_a_cell_without_an_id() {
        let target = crate::target::layout::sparse_coded_hex(2);
        let coded = target.cells().iter().find(|c| c.id.is_some()).unwrap();
        let ring = MarkerRecord {
            id: coded.id,
            ..MarkerRecord::default()
        };
        assert!(decode_contradicts_cell(&ring, None, &target));
        assert!(!decode_contradicts_cell(&ring, coded.id, &target));
        assert!(!decode_contradicts_cell(
            &MarkerRecord::default(),
            None,
            &target
        ));
    }

    #[test]
    fn local_affine_completion_seed_uses_nearest_decoded_neighbors() {
        let board = crate::TargetLayout::default_hex();
        let target_id = 16usize;
        let neighbor_ids = [0usize, 1usize, 14usize, 15usize];
        let affine = [[2.0, 0.1, 5.0], [-0.2, 1.5, 7.0]];
        let markers: Vec<MarkerRecord> = neighbor_ids
            .iter()
            .map(|&id| {
                let board_xy = board.xy_mm_of_id(id).expect("board xy");
                let center =
                    affine_to_image(&affine, [f64::from(board_xy[0]), f64::from(board_xy[1])]);
                marker_with_id(id, center)
            })
            .collect();

        let target_board_xy = board.xy_mm_of_id(target_id).expect("target board xy");
        let seed = local_affine_seed(
            [f64::from(target_board_xy[0]), f64::from(target_board_xy[1])],
            &markers,
            &board,
            CompletionScope::Board,
        )
        .expect("local affine seed");
        let expected = affine_to_image(
            &affine,
            [f64::from(target_board_xy[0]), f64::from(target_board_xy[1])],
        );
        assert!((seed[0] - expected[0]).abs() < 1e-6);
        assert!((seed[1] - expected[1]).abs() < 1e-6);
    }

    #[test]
    fn completion_seed_falls_back_to_h_with_fewer_than_three_neighbors() {
        let board = crate::TargetLayout::default_hex();
        let target_id = 16usize;
        let markers = vec![
            marker_with_id(0, [11.0, 7.0]),
            marker_with_id(1, [19.0, 7.5]),
        ];
        let h = nalgebra::Matrix3::new(1.0, 0.0, 3.0, 0.0, 1.0, -4.0, 0.0, 0.0, 1.0);
        let target_board_xy = board.xy_mm_of_id(target_id).expect("target board xy");
        let hex_grid = crate::pipeline::build_grid_map(&markers, &board);
        let target_xy = [f64::from(target_board_xy[0]), f64::from(target_board_xy[1])];
        let coord = board.lattice_coord_of_id(target_id).expect("target coord");
        let seed = completion_seed(
            coord,
            target_xy,
            &h,
            &markers,
            &hex_grid,
            &board,
            CompletionScope::Board,
        );
        let expected = project(&h, target_xy[0], target_xy[1]);
        assert!((seed[0] - expected[0]).abs() < 1e-9);
        assert!((seed[1] - expected[1]).abs() < 1e-9);
    }
}
