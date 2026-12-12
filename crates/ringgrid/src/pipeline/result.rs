use crate::conic::Ellipse;
use crate::detector::{
    CenterSource, DetectionSource, FitMetrics, MarkerRecord, PhotometricMetrics,
};
use crate::marker::DecodeMetrics;
use crate::proposal::Proposal;
use crate::ring::photometric_center::BlurEstimate;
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
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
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
    /// Lattice cell coordinate `[u, v]` of this marker's ring (hex targets use
    /// axial coordinates), when it was identified.
    ///
    /// The frame is given by [`DetectionResult::board_frame`]: the board frame
    /// when `Absolute` (every cell, with or without an ID), a canonical
    /// relative frame when `RelativeCanonical` (plain targets whose origin
    /// was not resolved).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_coord: Option<[i32; 2]>,
    /// How far this marker's centre can be trusted, in [0, 1]: a product of
    /// decode / fit evidence, rim coverage, inner-edge agreement, outer-edge
    /// sharpness and distance to the image border (see the book's
    /// `DetectedMarker` page). Markers below
    /// [`DetectConfig::min_confidence`](crate::DetectConfig::min_confidence) are not reported.
    ///
    /// One formula for every [`DetectionSource`]: the decode score (normalised
    /// Hamming distance, or arc coverage × RANSAC inlier ratio when no ID was
    /// decoded) multiplied by outer angular coverage, RANSAC inlier ratio,
    /// inner-fit quality and an RMS-residual penalty. For a
    /// [`CenterSource::Photometric`] centre, the edge-fit factors (coverage,
    /// inner fit, edge sharpness) are replaced by its predicted centre error,
    /// [`center_error_cov`](Self::center_error_cov).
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
    /// Estimator that produced [`center`](Self::center).
    #[serde(default)]
    pub center_source: CenterSource,
    /// Covariance of [`center`](Self::center) in image pixels² (row-major
    /// 2×2), when the estimator provides one — currently the photometric fit
    /// ([`CenterSource::Photometric`]). It is a sandwich estimate built from
    /// the fit's own residuals that accounts for their spatial correlation
    /// (model misfit, correlated sensor noise); with white residuals it is the
    /// inverse Fisher information of the fit, plus an isotropic floor for
    /// the error the fit cannot see on real images
    /// ([`PhotometricConfig::center_floor_rel`](crate::config::PhotometricConfig::center_floor_rel)).
    /// It is the statistical part of the centre error: it does not contain
    /// the systematic displacement a blur gradient causes, which is
    /// [`center_systematic_px`](Self::center_systematic_px); weight centres
    /// by the total, [`center_error_cov`](Self::center_error_cov).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_cov: Option<[[f64; 2]; 2]>,
    /// Predicted systematic displacement `b` of [`center`](Self::center) in
    /// image pixels that [`center_cov`](Self::center_cov) does not contain:
    /// for a photometric centre under a blur gradient (a tilted board, a
    /// tilted-focus camera), the fit, which uses one blur width per marker,
    /// lands about `|κ| σ |∇σ|` px towards the sharper side, `σ` the fitted
    /// blur ([`blur`](Self::blur)), `∇σ` its gradient across the image from
    /// the neighbouring markers' blur, and `κ` (1.4–3) a function of `σ`
    /// over the marker's outer radius. `b` points along the gradient.
    ///
    /// It is an **uncertainty to add**, not a correction to apply: its size
    /// and sign depend on the PSF's shape (a Gaussian or a geometric-defocus
    /// disc, how the blur varies with depth), which the detector does not
    /// know, and a post-hoc correction by it gains little on real captures.
    /// Its outer product `b bᵀ` enters [`center_error_cov`](Self::center_error_cov).
    /// Because it varies smoothly across the image, the displacement is
    /// correlated between neighbouring markers.
    ///
    /// `None` unless the photometric fit produced the centre and at least
    /// four neighbouring photometric centres spread in two dimensions give a
    /// blur gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center_systematic_px: Option<[f64; 2]>,
    /// The blur the photometric fit measured at this marker: Gaussian edge
    /// width `sigma_px` (including pixel integration), PSF anisotropy and
    /// their covariance, honest for differences between markers of one
    /// image (see [`BlurEstimate`] for the contract and measured accuracy).
    ///
    /// `None` unless the photometric fit produced
    /// [`center`](Self::center) ([`CenterSource::Photometric`]). A fit whose
    /// width exceeds a quarter of the marker's outer radius in pixels, where
    /// the ring's own features blur together and σ is overestimated (+18 …
    /// +41 % at 0.375 of the radius), does not produce the centre.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blur: Option<BlurEstimate>,
}

impl DetectedMarker {
    /// Total error covariance of [`center`](Self::center) in image px²
    /// (row-major 2×2): [`center_cov`](Self::center_cov) plus `b bᵀ` for the
    /// predicted systematic displacement `b`
    /// ([`center_systematic_px`](Self::center_systematic_px)), when there is
    /// one. `None` without a `center_cov`. This is the covariance to weight
    /// centres by; a photometric centre's
    /// [`confidence`](Self::confidence) is computed from it.
    pub fn center_error_cov(&self) -> Option<[[f64; 2]; 2]> {
        self.center_cov
            .map(|cov| crate::detector::center_error_cov(cov, self.center_systematic_px))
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
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MarkerDiagnostics {
    /// Fit quality metrics (edge sampling and ellipse fit).
    pub fit: FitMetrics,
    /// Decode metrics (present if decoding was attempted).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode: Option<DecodeMetrics>,
    /// Pipeline stage that produced this marker.
    pub source: DetectionSource,
    /// Raw sub-pixel outer edge inlier points used for ellipse fitting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_outer: Option<Vec<[f64; 2]>>,
    /// Raw sub-pixel inner edge inlier points used for ellipse fitting.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_inner: Option<Vec<[f64; 2]>>,
    /// Photometric fit summary, when the photometric stage ran on this marker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub photometric: Option<PhotometricMetrics>,
}

/// Reference frame of grid-labeled outputs (`grid_coord`, `board_xy_mm`, and
/// the homography's source plane).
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
pub enum BoardFrame {
    /// Outputs are absolute board-frame values.
    Absolute,
    /// Origin unresolved: `grid_coord` is in a canonical relative frame
    /// (non-negative, `+u` ≈ image `+x`); `board_xy_mm` is absent.
    RelativeCanonical,
}

impl BoardFrame {
    /// `true` when outputs are anchored to the physical board origin.
    pub fn origin_resolved(self) -> bool {
        matches!(self, Self::Absolute)
    }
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
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct DetectionResult {
    /// Detected markers.
    pub detected_markers: Vec<DetectedMarker>,
    /// Coordinate frame of `DetectedMarker.center`.
    pub center_frame: DetectionFrame,
    /// Coordinate frame of `homography` output.
    pub homography_frame: DetectionFrame,
    /// Image dimensions [width, height].
    pub image_size: [u32; 2],
    /// Fitted board-to-output-frame homography (3x3, row-major), if available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub homography: Option<[[f64; 3]; 3]>,
    /// Reference frame of `grid_coord` / `board_xy_mm` / `homography` outputs.
    ///
    /// `None` when no grid assignment took place (no markers labeled).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_frame: Option<BoardFrame>,
    /// Whether every target cell was detected.
    ///
    /// `Some(true)` when grid assignment ran and all `TargetLayout` cells were
    /// labeled, `Some(false)` when some are missing, and `None` when nothing was
    /// labeled (completeness is undefined). This is the success criterion for
    /// plain (uncoded) targets without origin dots, whose orientation can only
    /// be resolved from a fully-detected board: gate on it when a partial
    /// board is not acceptable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_complete: Option<bool>,
    /// Estimated self-undistort division model, if self-undistort was run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub self_undistort: Option<crate::pixelmap::SelfUndistortResult>,
}

/// Opt-in detection diagnostics for debugging and tuning.
///
/// Returned alongside a [`DetectionResult`] by
/// [`Detector::detect_with_diagnostics`](crate::Detector::detect_with_diagnostics).
/// Carries per-marker algorithm internals and homography RANSAC statistics.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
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
/// and from the multi-scale / adaptive entry points.
///
/// [`total_ms`](Self::total_ms) is always the wall-clock time of the whole
/// call. For single-pass detection the stages run one after another, so the
/// stage fields sum to approximately `total_ms` (which additionally captures
/// minor inter-stage overhead).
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
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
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
    /// Add `other`'s proposal, fit/decode and finalize time to `self`
    /// (multi-scale and adaptive runs sum these over tiers and candidates).
    pub(crate) fn add_stages(&mut self, other: &StageTimings) {
        self.proposal_ms += other.proposal_ms;
        self.fit_decode_ms += other.fit_decode_ms;
        self.finalize_ms += other.finalize_ms;
    }
}

impl DetectionResult {
    /// Construct an empty result for an image with the provided dimensions.
    pub fn empty(width: u32, height: u32) -> Self {
        Self {
            detected_markers: Vec::new(),
            center_frame: DetectionFrame::Image,
            homography_frame: DetectionFrame::Image,
            image_size: [width, height],
            homography: None,
            board_frame: None,
            board_complete: None,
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
    /// Rich working markers.
    pub markers: Vec<MarkerRecord>,
    /// Coordinate frame of `MarkerRecord.center`.
    pub center_frame: DetectionFrame,
    /// Coordinate frame of `homography` output.
    pub homography_frame: DetectionFrame,
    /// Image dimensions [width, height].
    pub image_size: [u32; 2],
    /// Fitted board-to-output-frame homography (3x3, row-major), if available.
    pub homography: Option<[[f64; 3]; 3]>,
    /// Reference frame of grid-labeled outputs; `None` when nothing was labeled.
    pub board_frame: Option<BoardFrame>,
    /// Homography RANSAC statistics, if a homography was fitted.
    pub ransac: Option<crate::homography::RansacStats>,
    /// Estimated self-undistort division model, if self-undistort was run.
    pub self_undistort: Option<crate::pixelmap::SelfUndistortResult>,
    /// Per-stage wall-clock timing, populated by single-pass detection.
    pub timings: Option<StageTimings>,
    /// Printed radii estimated by the photometric stage (board mm).
    pub photometric_print_radii_mm: Option<[f64; 4]>,
}

impl PipelineResult {
    /// Split a finished pipeline result into the public slim
    /// [`DetectionResult`] plus its [`DetectionDiagnostics`] counterpart.
    ///
    /// The two `Vec`s remain positionally aligned 1:1.
    pub(crate) fn split(self) -> (DetectionResult, DetectionDiagnostics) {
        let mut detected_markers = Vec::with_capacity(self.markers.len());
        let mut diagnostics = Vec::with_capacity(self.markers.len());
        for record in self.markers {
            let (marker, diag) = split_marker_record(record);
            detected_markers.push(marker);
            diagnostics.push(diag);
        }

        let result = DetectionResult {
            detected_markers,
            center_frame: self.center_frame,
            homography_frame: self.homography_frame,
            image_size: self.image_size,
            homography: self.homography,
            board_frame: self.board_frame,
            // Set by `Detector`'s finish step, which knows the target cell count.
            board_complete: None,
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
        center_cov,
        center_systematic_px,
        blur,
        photometric,
    } = record;

    let marker = DetectedMarker {
        id,
        grid_coord,
        confidence,
        center,
        center_mapped,
        board_xy_mm,
        ellipse_outer,
        ellipse_inner,
        center_source,
        center_cov,
        center_systematic_px,
        blur,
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

/// Build pass-2 seed proposals from pass-1 detection markers.
///
/// Used internally for two-pass / self-undistort seeding.
///
/// Ordering is deterministic and confidence-ranked:
/// 1. higher `confidence` first (`NaN`/non-finite treated as `-inf`)
/// 2. decoded IDs before undecoded markers
/// 3. decoded ID ascending
/// 4. center `x` ascending, then `y` ascending
/// 5. original marker index (stable final tie-break)
pub(crate) fn seed_proposals(markers: &[MarkerRecord], max_seeds: Option<usize>) -> Vec<Proposal> {
    let mut candidates: Vec<SeedCandidate> = markers
        .iter()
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

    #[test]
    fn seed_proposals_are_confidence_ordered_and_truncated() {
        let markers = vec![
            marker(Some(11), 0.1, [10.0, 10.0]),
            marker(Some(12), 0.8, [20.0, 20.0]),
            marker(Some(13), 0.6, [30.0, 30.0]),
        ];

        let proposals = seed_proposals(&markers, Some(2));
        assert_eq!(proposals.len(), 2);
        assert_eq!(proposals[0].score, 0.8);
        assert_eq!(proposals[1].score, 0.6);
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

        let pa = seed_proposals(&markers, None);
        let pb = seed_proposals(&permuted, None);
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

        let proposals = seed_proposals(&markers, None);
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
        let (result, diagnostics) = pipeline.split();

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
}
