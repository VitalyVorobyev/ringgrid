use crate::conic::Ellipse;
use crate::detector::{
    CenterSource, DetectionSource, FitMetrics, MarkerRecord, PhotometricCenter, PhotometricMetrics,
};
use crate::marker::DecodeMetrics;
use crate::proposal::Proposal;
use crate::target::GridCoord;
use std::cmp::Ordering;

/// Coordinate frame used by serialized detection outputs.
///
/// - `Image` — raw distorted pixel coordinates.
/// - `Working` — undistorted coordinates produced by a [`PixelMapper`](crate::PixelMapper).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DetectionFrame {
    /// Raw image pixel coordinates.
    #[default]
    Image,
    /// Working-frame (undistorted) pixel coordinates.
    Working,
}

/// A detected marker: refined geometry plus the board cell it identifies.
///
/// On an anchored board a marker is identified by its **cell** —
/// [`grid_coord`](Self::grid_coord) and [`board_xy_mm`](Self::board_xy_mm) —
/// and [`id`](Self::id) is an attribute the cell may or may not carry: every
/// cell of a fully coded target carries one, no cell of a plain target does,
/// and on a sparse coded target
/// ([`code_period`](crate::CodedRingSpec::code_period) above 1) only the
/// coded cells do.
///
/// This is the slim, stable primary output. Algorithm internals (fit metrics,
/// decode metrics, raw edge sample points, stage provenance) live in the
/// separate opt-in [`MarkerDiagnostics`] channel — request them via
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics).
///
/// The `center` field is always in image-pixel coordinates, regardless of
/// whether a [`PixelMapper`](crate::PixelMapper) was used. When a mapper is
/// active, `center_mapped` provides the working-frame (undistorted)
/// coordinates. `board_xy_mm` provides the marker's cell position on the board
/// in millimeters, in the absolute board frame only. Ellipses are in the
/// working frame when a mapper is active.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct DetectedMarker {
    /// Codebook ID of the marker's cell, when the cell carries one.
    ///
    /// On an anchored board this is the cell's ID whether or not the ring's
    /// own code band decoded (a decode naming another cell keeps the ring out
    /// of the output); `None` on a cell without an ID — every cell of a plain
    /// target, the uncoded cells of a sparse coded one. Consumers key on
    /// [`grid_coord`](Self::grid_coord), which every identified marker has.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<usize>,
    /// Lattice cell coordinate of this marker's ring (see [`GridCoord`] for
    /// the convention per lattice), when it was identified. Serialized as
    /// `[u, v]`.
    ///
    /// The frame is given by [`DetectionResult::board_frame`]: the board frame
    /// when [`Absolute`](BoardFrameKind::Absolute) (every cell, with or
    /// without an ID; pass it to
    /// [`TargetLayout::cell_xy_mm`](crate::TargetLayout::cell_xy_mm) or
    /// [`TargetLayout::id_of`](crate::TargetLayout::id_of)), a canonical
    /// relative frame when [`RelativeCanonical`](BoardFrameKind::RelativeCanonical)
    /// (plain targets whose origin was not resolved).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_coord: Option<GridCoord>,
    /// How far this marker's centre can be trusted, in [0, 1]. Markers below
    /// [`DetectConfig::min_confidence`](crate::DetectConfig::min_confidence) are not reported.
    ///
    /// One formula for every [`DetectionSource`], a product of factors in
    /// [0, 1]:
    ///
    /// - evidence that the ring is a marker: 1 when its own code band
    ///   decoded, otherwise arc coverage × RANSAC inlier ratio;
    /// - the outer fit's RANSAC inlier ratio and an RMS-residual penalty;
    /// - distance to the image border, 1 from two outer radii on;
    /// - for a centre from the edge fits, rim coverage (the largest angular
    ///   gap), inner-edge agreement and outer-edge sharpness; for a
    ///   [`CenterSource::Photometric`] centre, its predicted error
    ///   ([`center_error_cov`](Self::center_error_cov)) instead of these
    ///   three.
    pub confidence: f32,
    /// Marker center in raw image pixel coordinates.
    ///
    /// This field is always image-space, independent of mapper usage.
    pub center: [f64; 2],
    /// Marker center in mapper working coordinates, when a mapper is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_mapped: Option<[f64; 2]>,
    /// Centre of the marker's cell on the physical board, in millimeters
    /// `[x_mm, y_mm]`.
    ///
    /// Present for every marker identified in the absolute board frame — a
    /// cell with an ID or without one; absent in the relative frame (a wrong
    /// millimeter position is worse than none).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_xy_mm: Option<[f64; 2]>,
    /// Outer ellipse parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ellipse_outer: Option<Ellipse>,
    /// Inner ellipse parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ellipse_inner: Option<Ellipse>,
    /// Estimator that produced [`center`](Self::center). A
    /// [`CenterSource::Photometric`] centre carries its error model and the
    /// blur the fit measured ([`photometric`](Self::photometric)).
    #[serde(default)]
    pub center_source: CenterSource,
}

impl DetectedMarker {
    /// The photometric fit's report on [`center`](Self::center) — covariance,
    /// blur-gradient displacement, measured blur — when the centre is
    /// photometric; `None` otherwise. Shorthand for
    /// [`CenterSource::photometric`].
    pub fn photometric(&self) -> Option<&PhotometricCenter> {
        self.center_source.photometric()
    }

    /// Total error covariance of [`center`](Self::center) in image px²
    /// (row-major 2×2), when the estimator provides one — currently the
    /// photometric fit: [`PhotometricCenter::error_cov`]. This is the
    /// covariance to weight centres by.
    pub fn center_error_cov(&self) -> Option<[[f64; 2]; 2]> {
        self.photometric().map(PhotometricCenter::error_cov)
    }
}

/// Detailed per-marker algorithm internals.
///
/// This is the opt-in diagnostics counterpart to [`DetectedMarker`]. Each
/// `MarkerDiagnostics` is positionally aligned 1:1 with the corresponding
/// [`DetectedMarker`] in [`DetectionResult::detected_markers`]: the
/// `MarkerDiagnostics` at index `i` in [`DetectionDiagnostics::markers`]
/// describes the `DetectedMarker` at index `i`.
///
/// Returned only via
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MarkerDiagnostics {
    /// Fit quality metrics (edge sampling and ellipse fit).
    pub fit: FitMetrics,
    /// Decode metrics, when the marker's own code band decoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode: Option<DecodeMetrics>,
    /// Pipeline stage that produced this marker.
    pub source: DetectionSource,
    /// Every sub-pixel outer edge point the ellipse fit was given, RANSAC
    /// outliers included. Like the ellipses, in working-frame coordinates
    /// when a mapper is active and in image pixels otherwise.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_outer: Option<Vec<[f64; 2]>>,
    /// Every sub-pixel inner edge point sampled, in the same frame as
    /// [`edge_points_outer`](Self::edge_points_outer); present (possibly
    /// empty) also when no inner ellipse was accepted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_inner: Option<Vec<[f64; 2]>>,
    /// Photometric fit summary, when the photometric stage ran on this marker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub photometric: Option<PhotometricMetrics>,
}

/// Reference frame of grid-labeled outputs (`grid_coord`, `board_xy_mm`, and
/// the homography's source plane): [`BoardFrame::kind`].
///
/// A target whose cells carry codes — every cell, or a sparse sublattice — is
/// always `Absolute`: decoded IDs anchor the board, and every labeled marker,
/// on a cell with an ID or without, is identified by its board cell; a view
/// its codes cannot anchor is reported without labels. A plain target is
/// `Absolute` only when the origin fiducials resolved the board origin and
/// orientation; otherwise labeling is only known up to the board's rotational
/// symmetry and a lattice translation, and outputs stay in a canonical
/// relative frame (`board_xy_mm` is omitted — a wrong millimeter position is
/// worse than none).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BoardFrameKind {
    /// Outputs are absolute board-frame values.
    Absolute,
    /// Origin unresolved: `grid_coord` is in a canonical relative frame
    /// (non-negative, `+u` ≈ image `+x`); `board_xy_mm` is absent.
    RelativeCanonical,
}

impl BoardFrameKind {
    /// `true` when outputs are anchored to the physical board origin.
    pub fn origin_resolved(self) -> bool {
        matches!(self, Self::Absolute)
    }
}

/// The board frame of a result whose markers were labeled with lattice
/// cells: which frame the labels are in, and whether every target cell was
/// found.
///
/// [`DetectionResult::board_frame`] is `None` when nothing was labeled, so a
/// completeness flag exists only alongside the frame it was counted in.
///
/// Serialized as `{"kind": "absolute", "complete": true}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct BoardFrame {
    /// Reference frame of `grid_coord` / `board_xy_mm` / `homography`.
    pub kind: BoardFrameKind,
    /// Whether every target cell was detected: the labeled markers number at
    /// least [`TargetLayout::n_cells`](crate::TargetLayout::n_cells).
    ///
    /// This is the success criterion for plain (uncoded) targets without
    /// origin dots, whose orientation can only be resolved from a
    /// fully-detected board: gate on it when a partial board is not
    /// acceptable.
    pub complete: bool,
}

/// Detection result for a single image.
///
/// Returned by [`Detector::detect`](crate::Detector::detect) and
/// [`Detector::detect_with_mapper`](crate::Detector::detect_with_mapper).
/// Contains detected markers, frame metadata, and an optional
/// board-to-image homography. Serializable to JSON via `serde`.
///
/// Algorithm internals and RANSAC statistics are not part of this type; obtain
/// them through the opt-in [`DetectionDiagnostics`] channel via
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct DetectionResult {
    /// Detected markers. Their [`center`](DetectedMarker::center) is always in
    /// image pixels.
    pub detected_markers: Vec<DetectedMarker>,
    /// Coordinate frame of `homography` output.
    pub homography_frame: DetectionFrame,
    /// Image dimensions [width, height].
    pub image_size: [u32; 2],
    /// Fitted board-to-output-frame homography (3x3, row-major), if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub homography: Option<[[f64; 3]; 3]>,
    /// Reference frame of `grid_coord` / `board_xy_mm` / `homography` outputs
    /// and whether the board was found complete.
    ///
    /// `None` when no grid assignment took place (no markers labeled);
    /// completeness is then undefined.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_frame: Option<BoardFrame>,
    /// Estimated self-undistort division model, if self-undistort was run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub self_undistort: Option<crate::pixelmap::SelfUndistortResult>,
}

/// Opt-in detection diagnostics for debugging and tuning.
///
/// Returned alongside a [`DetectionResult`] by
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics).
/// Carries per-marker algorithm internals and homography RANSAC statistics.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct DetectionDiagnostics {
    /// Per-marker algorithm internals.
    ///
    /// Positionally aligned 1:1 with
    /// [`DetectionResult::detected_markers`]: `markers[i]` describes the
    /// `DetectedMarker` at the same index `i`.
    pub markers: Vec<MarkerDiagnostics>,
    /// Homography RANSAC statistics, if a homography was fitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ransac: Option<crate::homography::RansacStats>,
    /// Per-stage timing of the detection call, if measured.
    ///
    /// Populated by single-pass, multi-scale and adaptive detection; see
    /// [`StageTimings`] for what the stage fields mean when a call runs
    /// several scale tiers or adaptive candidates.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<StageTimings>,
    /// Printed radii of the markers estimated by the photometric stage, in
    /// board millimetres from the centre out: hole edge, inner-ring outer
    /// edge, outer-ring inner edge, outer edge. A plain marker is one filled
    /// annulus without a code band; its three outer entries are then all the
    /// outer edge. On a sparse coded target these are the coded marker's
    /// radii; its cells without a code were fitted with their filled
    /// footprint (hole edge to outer edge). Where too few coded markers were
    /// in view for their consensus, only the hole edge is estimated (from the
    /// cells without a code) and the code-band edges are nominal. `None` when
    /// the stage did not run or kept the target's nominal radii.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub photometric_print_radii_mm: Option<[f64; 4]>,
}

/// Timing for the major detection stages, in milliseconds.
///
/// Returned inside [`DetectionDiagnostics`] from
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics)
/// in every detection mode.
///
/// [`total_ms`](Self::total_ms) is always the wall-clock time of the whole
/// call. The stage fields are the time spent in each stage, **summed over
/// every pass** of the call. Fixed-scale detection runs its passes and stages
/// one after another, so they add up to `total_ms` less a small overhead: one
/// pass without lens handling, two with a pixel mapper or an applied
/// self-undistort model. The proposal stage runs in the first pass only (the
/// second is seeded with the rings of the first), and the self-undistort
/// estimate between the passes is part of `total_ms` alone.
///
/// Multi-scale and adaptive detection run the proposal, fit/decode and
/// finalize stages once per scale tier (and adaptive candidate). Each of those
/// fields is the stage's time **summed over every tier and candidate** — the
/// work done, independent of how it was scheduled. With the `parallel` cargo
/// feature the tiers and candidates run concurrently, so the summed stage
/// times can exceed `total_ms`; without it they run one after another and
/// their sum stays below `total_ms`. The photometric stage runs once per call
/// in either case.
///
/// Timing uses a platform-portable clock and is therefore available on native
/// and WASM targets alike.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct StageTimings {
    /// Proposal stage (center detection), in milliseconds.
    pub proposal_ms: f64,
    /// Fit + decode stage (outer/inner ellipse fit, codebook decode, dedup),
    /// in milliseconds.
    pub fit_decode_ms: f64,
    /// Finalize stage (center correction, grid labeling and anchoring,
    /// completion, final H refit, geometric verify), in milliseconds.
    pub finalize_ms: f64,
    /// Photometric centre refinement stage (including the final homography
    /// refit it triggers), in milliseconds; `0.0` when the stage did not run.
    #[serde(default)]
    pub photometric_ms: f64,
    /// End-to-end wall-clock for the whole detection call, in milliseconds.
    pub total_ms: f64,
}

impl StageTimings {
    /// Add `other`'s proposal, fit/decode and finalize time to `self` (these
    /// are summed over passes, tiers and adaptive candidates).
    pub(crate) fn add_stages(&mut self, other: &StageTimings) {
        self.proposal_ms += other.proposal_ms;
        self.fit_decode_ms += other.fit_decode_ms;
        self.finalize_ms += other.finalize_ms;
    }
}

impl DetectionResult {
    /// Construct an empty result for an image with the provided dimensions.
    #[must_use]
    pub fn empty(width: u32, height: u32) -> Self {
        Self {
            detected_markers: Vec::new(),
            homography_frame: DetectionFrame::Image,
            image_size: [width, height],
            homography: None,
            board_frame: None,
            self_undistort: None,
        }
    }
}

/// Internal pipeline result threaded through the detection stages.
///
/// Carries the rich [`MarkerRecord`] working markers and the homography RANSAC
/// statistics. Converted into the public `(DetectionResult, DetectionDiagnostics)`
/// pair at the [`Detector::detect`](crate::Detector::detect) boundary via
/// [`PipelineResult::split`].
#[derive(Debug, Clone, Default)]
pub(crate) struct PipelineResult {
    /// Rich working markers; `center` is in image pixels.
    pub markers: Vec<MarkerRecord>,
    /// Rings that the verification in finalize removed from `markers`, never
    /// reported. A second pass with a lens model is seeded with them too:
    /// without the lens, good rings fail that test.
    pub unverified: Vec<MarkerRecord>,
    /// Coordinate frame of `homography` output.
    pub homography_frame: DetectionFrame,
    /// Image dimensions [width, height].
    pub image_size: [u32; 2],
    /// Fitted board-to-output-frame homography (3x3, row-major), if available.
    pub homography: Option<[[f64; 3]; 3]>,
    /// Reference frame of grid-labeled outputs; `None` when nothing was labeled.
    pub board_frame: Option<BoardFrameKind>,
    /// Homography RANSAC statistics, if a homography was fitted.
    pub ransac: Option<crate::homography::RansacStats>,
    /// Estimated self-undistort division model, if self-undistort was run.
    pub self_undistort: Option<crate::pixelmap::SelfUndistortResult>,
    /// Per-stage timing. `total_ms` is set last, on the finished result.
    pub timings: Option<StageTimings>,
    /// Printed radii estimated by the photometric stage (board mm).
    pub photometric_print_radii_mm: Option<[f64; 4]>,
}

impl PipelineResult {
    /// Split a finished pipeline result into the public slim
    /// [`DetectionResult`] plus its [`DetectionDiagnostics`] counterpart,
    /// judging board completeness against the target's `n_cells`: the one
    /// place [`BoardFrame::complete`] is computed.
    ///
    /// The two `Vec`s remain positionally aligned 1:1.
    pub(crate) fn split(self, n_cells: usize) -> (DetectionResult, DetectionDiagnostics) {
        let n_labeled = self
            .markers
            .iter()
            .filter(|m| m.grid_coord.is_some())
            .count();
        let board_frame = self.board_frame.map(|kind| BoardFrame {
            kind,
            complete: n_labeled >= n_cells,
        });
        let mut detected_markers = Vec::with_capacity(self.markers.len());
        let mut diagnostics = Vec::with_capacity(self.markers.len());
        for record in self.markers {
            let (marker, diag) = split_marker_record(record);
            detected_markers.push(marker);
            diagnostics.push(diag);
        }

        let result = DetectionResult {
            detected_markers,
            homography_frame: self.homography_frame,
            image_size: self.image_size,
            homography: self.homography,
            board_frame,
            self_undistort: self.self_undistort,
        };
        let diag = DetectionDiagnostics {
            markers: diagnostics,
            ransac: self.ransac,
            timings: self.timings,
            photometric_print_radii_mm: self.photometric_print_radii_mm,
        };
        (result, diag)
    }
}

/// Split one rich [`MarkerRecord`] into the public slim [`DetectedMarker`] and
/// its [`MarkerDiagnostics`] counterpart. Single source of truth for the
/// field partition.
fn split_marker_record(record: MarkerRecord) -> (DetectedMarker, MarkerDiagnostics) {
    let MarkerRecord {
        id,
        grid_coord,
        confidence,
        // Folded into `confidence`; the split drops it.
        confidence_factors: _,
        center,
        center_mapped,
        board_xy_mm,
        ellipse_outer,
        ellipse_inner,
        edge_points_outer,
        edge_points_inner,
        fit,
        decode,
        source,
        center_source,
        completed: _,
        photometric,
    } = record;

    let marker = DetectedMarker {
        id,
        grid_coord: grid_coord.map(GridCoord::from),
        confidence,
        center,
        center_mapped,
        board_xy_mm,
        ellipse_outer,
        ellipse_inner,
        center_source,
    };
    let diagnostics = MarkerDiagnostics {
        fit,
        decode,
        source,
        edge_points_outer,
        edge_points_inner,
        photometric,
    };
    (marker, diagnostics)
}

/// Build pass-2 seed proposals from every ring pass 1 found, those that failed
/// its geometric verification included. Only positions are handed over: pass 2
/// fits, decodes, labels and verifies them anew, in the lens's frame.
///
/// Ordering is deterministic and confidence-ranked:
/// 1. higher `confidence` first (`NaN`/non-finite treated as `-inf`)
/// 2. decoded IDs before undecoded markers
/// 3. decoded ID ascending
/// 4. center `x` ascending, then `y` ascending
/// 5. original marker index (stable final tie-break)
pub(crate) fn seed_proposals(pass1: &PipelineResult, max_seeds: Option<usize>) -> Vec<Proposal> {
    let mut candidates: Vec<SeedCandidate> = pass1
        .markers
        .iter()
        .chain(&pass1.unverified)
        .enumerate()
        .filter_map(|(source_index, marker)| {
            let x = marker.center[0] as f32;
            let y = marker.center[1] as f32;
            if !(x.is_finite() && y.is_finite()) {
                return None;
            }

            let score = if marker.confidence.is_finite() {
                marker.confidence
            } else {
                f32::NEG_INFINITY
            };

            Some(SeedCandidate {
                proposal: Proposal { x, y, score },
                marker_id: marker.id,
                source_index,
            })
        })
        .collect();

    candidates.sort_by(compare_seed_candidate);

    let max = max_seeds.unwrap_or(candidates.len());
    candidates.truncate(max.min(candidates.len()));
    candidates.into_iter().map(|c| c.proposal).collect()
}

fn compare_seed_candidate(a: &SeedCandidate, b: &SeedCandidate) -> Ordering {
    b.proposal
        .score
        .total_cmp(&a.proposal.score)
        .then_with(|| b.marker_id.is_some().cmp(&a.marker_id.is_some()))
        .then_with(|| match (a.marker_id, b.marker_id) {
            (Some(aid), Some(bid)) => aid.cmp(&bid),
            _ => Ordering::Equal,
        })
        .then_with(|| a.proposal.x.total_cmp(&b.proposal.x))
        .then_with(|| a.proposal.y.total_cmp(&b.proposal.y))
        .then_with(|| a.source_index.cmp(&b.source_index))
}

#[derive(Clone)]
struct SeedCandidate {
    proposal: Proposal,
    marker_id: Option<usize>,
    source_index: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker(id: Option<usize>, confidence: f32, center: [f64; 2]) -> MarkerRecord {
        MarkerRecord {
            id,
            confidence,
            center,
            ..MarkerRecord::default()
        }
    }

    fn seeds(markers: &[MarkerRecord], max_seeds: Option<usize>) -> Vec<Proposal> {
        let pass1 = PipelineResult {
            markers: markers.to_vec(),
            ..PipelineResult::default()
        };
        seed_proposals(&pass1, max_seeds)
    }

    /// Without the lens, good rings fail the first pass's verification.
    #[test]
    fn unverified_rings_seed_the_second_pass() {
        let pass1 = PipelineResult {
            markers: vec![marker(Some(1), 0.5, [10.0, 10.0])],
            unverified: vec![marker(Some(2), 0.7, [20.0, 20.0])],
            ..PipelineResult::default()
        };
        let xs: Vec<f32> = seed_proposals(&pass1, None).iter().map(|p| p.x).collect();
        assert_eq!(xs, [20.0, 10.0]);
    }

    #[test]
    fn seed_proposals_are_confidence_ordered_and_truncated() {
        let markers = vec![
            marker(Some(11), 0.1, [10.0, 10.0]),
            marker(Some(12), 0.8, [20.0, 20.0]),
            marker(Some(13), 0.6, [30.0, 30.0]),
        ];

        let proposals = seeds(&markers, Some(2));
        assert_eq!(proposals.len(), 2);
        assert_eq!(proposals[0].score, 0.8);
        assert_eq!(proposals[1].score, 0.6);
    }

    /// A dropped ring is a hole in the lattice the second pass has to label.
    #[test]
    fn by_default_every_ring_seeds_the_second_pass() {
        let markers: Vec<MarkerRecord> = (0..2000)
            .map(|i| marker(None, 0.5, [f64::from(i), 10.0]))
            .collect();
        let max_seeds = crate::DetectConfig::default()
            .advanced
            .seed_proposals
            .max_seeds;
        assert_eq!(seeds(&markers, max_seeds).len(), markers.len());
    }

    #[test]
    fn seed_proposals_tie_break_is_deterministic() {
        let markers = vec![
            marker(Some(7), 0.8, [20.0, 10.0]),
            marker(None, 0.8, [1.0, 1.0]),
            marker(Some(3), 0.8, [8.0, 8.0]),
            marker(Some(3), 0.8, [4.0, 9.0]),
            marker(Some(2), 0.95, [100.0, 100.0]),
        ];

        let permuted = vec![
            markers[1].clone(),
            markers[3].clone(),
            markers[4].clone(),
            markers[0].clone(),
            markers[2].clone(),
        ];

        let pa = seeds(&markers, None);
        let pb = seeds(&permuted, None);
        assert_eq!(pa.len(), 5);
        let pa_xy_score: Vec<(f32, f32, f32)> = pa.iter().map(|p| (p.x, p.y, p.score)).collect();
        let pb_xy_score: Vec<(f32, f32, f32)> = pb.iter().map(|p| (p.x, p.y, p.score)).collect();
        assert_eq!(pa_xy_score, pb_xy_score);

        let ordered_centers: Vec<[f32; 2]> = pa.iter().map(|p| [p.x, p.y]).collect();
        assert_eq!(
            ordered_centers,
            vec![
                [100.0, 100.0], // highest confidence
                [4.0, 9.0],     // same confidence, lower id then lower x
                [8.0, 8.0],
                [20.0, 10.0],
                [1.0, 1.0], // undecoded marker sorted last in confidence tie
            ]
        );
    }

    #[test]
    fn seed_proposals_skip_non_finite_centers_and_demote_non_finite_confidence() {
        let markers = vec![
            marker(Some(1), 0.7, [10.0, 10.0]),
            marker(Some(2), f32::NAN, [11.0, 11.0]),
            marker(Some(3), 0.9, [f64::NAN, 12.0]),
        ];

        let proposals = seeds(&markers, None);
        assert_eq!(proposals.len(), 2);
        assert_eq!(proposals[0].score, 0.7);
        assert!(proposals[1].score.is_infinite() && proposals[1].score.is_sign_negative());
    }

    #[test]
    fn split_partitions_records_into_aligned_slim_and_diagnostics() {
        let mut record = marker(Some(5), 0.9, [12.0, 34.0]);
        record.source = DetectionSource::Completion;
        record.edge_points_outer = Some(vec![[1.0, 2.0]]);
        record.fit.n_points_outer = 7;

        let pipeline = PipelineResult {
            markers: vec![record],
            image_size: [640, 480],
            ..PipelineResult::default()
        };
        let (result, diagnostics) = pipeline.split(1);

        assert_eq!(result.detected_markers.len(), diagnostics.markers.len());
        assert_eq!(result.detected_markers[0].id, Some(5));
        assert_eq!(result.detected_markers[0].center, [12.0, 34.0]);
        assert_eq!(diagnostics.markers[0].source, DetectionSource::Completion);
        assert_eq!(diagnostics.markers[0].fit.n_points_outer, 7);
        assert_eq!(
            diagnostics.markers[0].edge_points_outer,
            Some(vec![[1.0, 2.0]])
        );
    }

    #[test]
    fn split_judges_completeness_with_the_frame() {
        let labeled = |coord: Option<[i32; 2]>| MarkerRecord {
            grid_coord: coord,
            ..MarkerRecord::default()
        };
        let pipeline = |frame| PipelineResult {
            markers: vec![labeled(Some([0, 0])), labeled(Some([1, 0])), labeled(None)],
            board_frame: frame,
            ..PipelineResult::default()
        };
        // Nothing labeled: no frame, no completeness.
        assert_eq!(pipeline(None).split(2).0.board_frame, None);
        let frame = |n_cells| {
            pipeline(Some(BoardFrameKind::RelativeCanonical))
                .split(n_cells)
                .0
                .board_frame
                .expect("labeled")
        };
        assert!(frame(2).complete, "two labeled of two cells");
        assert!(!frame(3).complete, "two labeled of three cells");
        assert_eq!(frame(2).kind, BoardFrameKind::RelativeCanonical);
    }

    #[test]
    fn result_json_shape() {
        let mut record = marker(Some(5), 0.9, [12.0, 34.0]);
        record.grid_coord = Some([-3, 7]);
        record.center_source = CenterSource::Photometric(PhotometricCenter {
            cov: [[0.01, 0.0], [0.0, 0.02]],
            systematic_px: None,
            blur: crate::BlurEstimate {
                sigma_px: 1.5,
                anisotropy: [0.0, 0.0],
                cov: [[0.0; 3]; 3],
            },
        });
        let mut projective = marker(Some(6), 0.8, [50.0, 34.0]);
        projective.center_source = CenterSource::ProjectiveCenter;
        projective.grid_coord = Some([-2, 7]);
        let pipeline = PipelineResult {
            markers: vec![record, projective],
            board_frame: Some(BoardFrameKind::Absolute),
            ..PipelineResult::default()
        };
        let (result, _) = pipeline.split(2);
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(
            json["board_frame"],
            serde_json::json!({"kind": "absolute", "complete": true})
        );
        assert!(json.get("center_frame").is_none());
        assert!(json.get("board_complete").is_none());
        let m = &json["detected_markers"][0];
        assert_eq!(m["grid_coord"], serde_json::json!([-3, 7]));
        // Every centre source is an object tagged by `kind`; a photometric
        // one carries its report beside the tag.
        let source = &m["center_source"];
        assert_eq!(source["kind"], "photometric");
        assert_eq!(source["cov"], serde_json::json!([[0.01, 0.0], [0.0, 0.02]]));
        assert!(source.get("systematic_px").is_none());
        assert_eq!(source["blur"]["sigma_px"], 1.5);
        for moved in ["center_cov", "center_systematic_px", "blur", "photometric"] {
            assert!(m.get(moved).is_none(), "{moved}");
        }
        assert_eq!(
            json["detected_markers"][1]["center_source"],
            serde_json::json!({"kind": "projective_center"})
        );
        let back: DetectionResult = serde_json::from_value(json).unwrap();
        assert_eq!(
            back.detected_markers[0].grid_coord,
            Some(GridCoord::new(-3, 7))
        );
        assert_eq!(
            back.detected_markers[0].center_error_cov(),
            Some([[0.01, 0.0], [0.0, 0.02]])
        );
        assert_eq!(
            back.detected_markers[0].center_source,
            result.detected_markers[0].center_source
        );
        assert_eq!(
            back.detected_markers[1].center_source,
            CenterSource::ProjectiveCenter
        );
        // A marker without the key reads as an outer-ellipse centre.
        let bare: DetectedMarker =
            serde_json::from_value(serde_json::json!({"confidence": 0.5, "center": [1.0, 2.0]}))
                .unwrap();
        assert_eq!(bare.center_source, CenterSource::OuterEllipse);
    }
}
