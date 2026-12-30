use image::GrayImage;

use crate::conic::{self, Ellipse};
use crate::marker::DecodeMetrics;
use crate::marker::decode::DecodeResult;
use crate::pixelmap::PixelMapper;
use crate::ring::edge_quality::{border_distance_radii, outer_edge_width_px};
use crate::ring::edge_sample::{DistortionAwareSampler, EdgeSampleResult};
use crate::ring::photometric_center::BlurEstimate;

use super::config::{DetectConfig, InnerFitConfig};
use super::inner_fit::{
    InnerFitReason, InnerFitResult, InnerFitStatus, fit_inner_ellipse_from_outer_hint,
};
use super::outer_fit::OuterFitCandidate;

/// Indicates which pipeline stage produced a marker.
///
/// Exposed via [`MarkerDiagnostics::source`](crate::diagnostics::MarkerDiagnostics).
/// Used to separate false-positive sources in post-processing and analysis.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DetectionSource {
    /// Marker was produced by the primary gradient-proposal → fit → decode path.
    #[default]
    FitDecoded,
    /// Marker was produced by the H-guided completion stage at a missing board ID.
    Completion,
    /// Marker was produced by the seeded two-pass path (a pixel mapper or self-undistort).
    /// The proposal seed came from pass-1 results; the fit ran with an active
    /// distortion mapper.
    SeededPass,
}

/// Which estimator produced a marker's reported centre, with what that
/// estimator reports about it.
///
/// Exposed as [`DetectedMarker::center_source`](crate::DetectedMarker::center_source).
/// JSON is an object tagged by `kind`, the same shape for every variant:
/// `{"kind": "projective_center"}`, or for a photometric centre its
/// [`PhotometricCenter`] fields beside the tag,
/// `{"kind": "photometric", "cov": …, "systematic_px": …, "blur": …}`.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CenterSource {
    /// Centre of the fitted outer ellipse: no correction was requested, the
    /// marker has no inner ellipse, or every correction was rejected. Under
    /// perspective this is not the image of the ring centre, and under defocus
    /// blur it inherits the code-dependent bias of the edge points.
    #[default]
    OuterEllipse,
    /// Projective centre recovered from the inner and outer ellipses.
    ProjectiveCenter,
    /// Photometric fit of the blurred marker pattern, with the centre's error
    /// model and the blur the fit measured.
    Photometric(PhotometricCenter),
}

impl CenterSource {
    /// The photometric fit's report, for a [`Photometric`](Self::Photometric)
    /// centre; `None` for every other estimator.
    pub fn photometric(&self) -> Option<&PhotometricCenter> {
        match self {
            Self::Photometric(p) => Some(p),
            _ => None,
        }
    }
}

/// Outcome of the photometric fit of one marker.
///
/// Exposed via [`MarkerDiagnostics::photometric`](crate::diagnostics::MarkerDiagnostics::photometric).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PhotometricStatus {
    /// The fit was accepted and produced the marker's centre.
    Accepted,
    /// Too few usable (in-image, unsaturated) pixels: too few to fit, or a
    /// patch mostly masked as saturated whose centre is too uncertain to
    /// improve on the edge-fitted one.
    InsufficientPixels,
    /// The local board-to-image map or the normal equations were singular.
    Degenerate,
    /// The optimizer did not converge within the iteration budget.
    NotConverged,
    /// The fitted centre moved further than the configured gate.
    ShiftTooLarge,
    /// The fitted blur or contrast is implausible (no marker signal).
    Implausible,
    /// The fitted blur exceeds a quarter of the marker's outer radius in
    /// pixels, beyond which the pattern model mismeasures the blur and the
    /// centre's error (the blur-gradient bias above all) cannot be
    /// predicted; the marker keeps its previous centre.
    TooBlurred,
    /// The pattern model does not explain the pixels: the residual is well
    /// above the image's typical fit residual (glare halo, occlusion, print
    /// defect), so the centre is not trusted.
    PoorFit,
    /// The marker was not fitted because its printed pattern cannot be placed
    /// on the board: a coded marker without a decoded id, a plain marker
    /// without a lattice label, or a result without a board homography.
    NoBoardPosition,
}

/// Photometric fit summary for one marker.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct PhotometricMetrics {
    /// Whether the fit produced the centre, or why not.
    pub status: PhotometricStatus,
    /// Fitted paper-minus-ink contrast at the marker centre (grey levels).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast: Option<f64>,
    /// Robust standard deviation of the pixel residuals (grey levels).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub residual_sigma: Option<f64>,
    /// Pixels in the fit.
    pub n_pixels: usize,
    /// Fraction of the patch excluded as saturated.
    pub masked_fraction: f64,
    /// Distance from the starting centre to the fitted centre (pixels).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_shift_px: Option<f64>,
}

/// What the photometric fit reports with a centre it produced: the centre's
/// error model and the blur it measured.
///
/// The payload of [`CenterSource::Photometric`]; read it with
/// [`DetectedMarker::photometric`](crate::DetectedMarker::photometric).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct PhotometricCenter {
    /// Covariance of the centre in image pixels² (row-major 2×2). It is a
    /// sandwich estimate built from the fit's own residuals that accounts for
    /// their spatial correlation (model misfit, correlated sensor noise);
    /// with white residuals it is the inverse Fisher information of the fit,
    /// plus an isotropic floor for the error the fit cannot see on real
    /// images
    /// ([`PhotometricConfig::center_floor_rel`](crate::config::PhotometricConfig::center_floor_rel)).
    /// It is the statistical part of the centre error: it does not contain
    /// the systematic displacement a blur gradient causes, which is
    /// [`systematic_px`](Self::systematic_px); weight centres by the total,
    /// [`error_cov`](Self::error_cov).
    pub cov: [[f64; 2]; 2],
    /// Predicted systematic displacement `b` of the centre in image pixels
    /// that [`cov`](Self::cov) does not contain: under a blur gradient (a
    /// tilted board, a tilted-focus camera), the fit, which uses one blur
    /// width per marker, lands about `|κ| σ |∇σ|` px towards the sharper
    /// side, `σ` the fitted blur ([`blur`](Self::blur)), `∇σ` its gradient
    /// across the image from the neighbouring markers' blur, and `κ` (1.4–3)
    /// a function of `σ` over the marker's outer radius. `b` points along the
    /// gradient.
    ///
    /// It is an **uncertainty to add**, not a correction to apply: its size
    /// and sign depend on the PSF's shape (a Gaussian or a geometric-defocus
    /// disc, how the blur varies with depth), which the detector does not
    /// know, and a post-hoc correction by it gains little on real captures.
    /// Its outer product `b bᵀ` enters [`error_cov`](Self::error_cov).
    /// Because it varies smoothly across the image, the displacement is
    /// correlated between neighbouring markers.
    ///
    /// `None` unless at least four neighbouring photometric centres spread in
    /// two dimensions give a blur gradient.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub systematic_px: Option<[f64; 2]>,
    /// The blur the fit measured at this marker: Gaussian edge width
    /// `sigma_px` (including pixel integration), PSF anisotropy and their
    /// covariance, honest for differences between markers of one image (see
    /// [`BlurEstimate`] for the contract and measured accuracy). A fit whose
    /// width exceeds a quarter of the marker's outer radius in pixels, where
    /// the ring's own features blur together and σ is overestimated (+18 …
    /// +41 % at 0.375 of the radius), does not produce the centre.
    pub blur: BlurEstimate,
}

impl PhotometricCenter {
    /// Total error covariance of the centre in image px² (row-major 2×2):
    /// [`cov`](Self::cov) plus `b bᵀ` for the predicted systematic
    /// displacement `b` ([`systematic_px`](Self::systematic_px)), when there
    /// is one. This is the covariance to weight centres by; a photometric
    /// centre's [`confidence`](crate::DetectedMarker::confidence) is computed
    /// from it.
    pub fn error_cov(&self) -> [[f64; 2]; 2] {
        center_error_cov(self.cov, self.systematic_px)
    }
}

/// Fit quality metrics for a detected marker.
///
/// Reports the edge sampling and ellipse fit quality. High RANSAC inlier
/// ratios (> 0.8) and low RMS Sampson residuals (< 0.5 px) indicate a
/// precise ellipse fit.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct FitMetrics {
    /// Total number of radial rays cast.
    pub n_angles_total: usize,
    /// Number of rays where the outer ring edge was found.
    pub n_angles_with_outer_edge: usize,
    /// Number of outer edge points used for ellipse fit.
    pub n_points_outer: usize,
    /// Number of inner edge points used for ellipse fit.
    pub n_points_inner: usize,
    /// RANSAC inlier ratio for outer ellipse fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ransac_inlier_ratio_outer: Option<f32>,
    /// RANSAC inlier ratio for inner ellipse fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ransac_inlier_ratio_inner: Option<f32>,
    /// RMS Sampson residual for outer ellipse fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rms_residual_outer: Option<f64>,
    /// RMS Sampson residual for inner ellipse fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rms_residual_inner: Option<f64>,
    /// Maximum angular gap (radians) between consecutive outer edge points.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_angular_gap_outer: Option<f64>,
    /// Maximum angular gap (radians) between consecutive inner edge points.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_angular_gap_inner: Option<f64>,
    /// Inner fit outcome: `"ok"`, `"rejected"`, or `"failed"`. Present on
    /// every detected marker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner_fit_status: Option<InnerFitStatus>,
    /// Inner fit rejection reason code. Present only when `inner_fit_status` is
    /// `"rejected"` or `"failed"`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner_fit_reason: Option<InnerFitReason>,
    /// Ratio of this marker's outer radius to the median outer radius of its
    /// nearest neighbors among the detected markers, decoded or not
    /// ([`InnerAsOuterRecoveryConfig::k_neighbors`](crate::config::InnerAsOuterRecoveryConfig::k_neighbors)
    /// of them). Values well below 1.0 (< 0.75) indicate that the outer fit
    /// locked onto the inner ring. Absent for a marker without neighbors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub neighbor_radius_ratio: Option<f32>,
    /// Theta consistency score from the inner estimate stage. Fraction of theta
    /// samples that agree on the inner edge location. Present when estimation ran,
    /// including when it failed the quality gate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inner_theta_consistency: Option<f32>,
    /// Standard deviation of per-ray outer radii (pixels). High values (> 30% of the
    /// mean outer radius) indicate inner/outer edge contamination — some rays landed
    /// on the inner ring instead of the outer one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub radii_std_outer_px: Option<f32>,
    /// Reprojection error (pixels) between this marker's center and the board position
    /// projected through the final estimated homography. Populated in the finalization
    /// stage when a global homography is available. Absent for markers detected in
    /// no-H mode or when `board_xy_mm` is not available.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub h_reproj_err_px: Option<f32>,
    /// Width (pixels) of the outer edge's intensity ramp — the median
    /// paper-to-ink step across the rim divided by the median peak radial
    /// gradient; about 2.5 σ for a Gaussian blur of σ. A factor of the marker
    /// [`confidence`](crate::DetectedMarker::confidence). Absent when the rim
    /// is mostly outside the image or has no step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer_edge_width_px: Option<f32>,
}

/// Internal rich working marker used while the detection pipeline runs.
///
/// This is the mutable per-marker state threaded through every fit / decode /
/// id-correction / completion / finalization stage. It carries algorithm
/// internals (fit metrics, decode metrics, raw edge sample points, stage
/// provenance) that several stages both read and mutate.
///
/// It is **not** part of the public API. At the [`Detector::detect`](crate::Detector::detect)
/// boundary each `MarkerRecord` is split into the public slim
/// [`DetectedMarker`](crate::DetectedMarker) plus its
/// [`MarkerDiagnostics`](crate::diagnostics::MarkerDiagnostics) counterpart.
///
/// The `center` field is always in image-pixel coordinates, regardless of
/// whether a [`PixelMapper`](crate::PixelMapper) was used. When a mapper is
/// active, `center_mapped` provides the working-frame (undistorted)
/// coordinates. `board_xy_mm` provides board-space marker coordinates in
/// millimeters when the decoded `id` is valid for the active [`TargetLayout`](crate::TargetLayout).
/// Ellipses are in the working frame when a mapper is active.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct MarkerRecord {
    /// Decoded marker ID (codebook index), or None if decoding was rejected.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<usize>,
    /// Lattice cell coordinate `[u, v]` assigned to this marker: by grid
    /// labeling (board-frame once the origin is resolved, see
    /// [`BoardFrameKind`](crate::BoardFrameKind); otherwise the canonical relative
    /// frame), by completion, or — on the decode-anchored paths — from its
    /// ID's cell.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grid_coord: Option<[i32; 2]>,
    /// Combined detection + decode confidence in [0, 1]: [`marker_confidence`].
    pub confidence: f32,
    /// What [`marker_confidence`] combines with the centre's own estimate.
    #[serde(skip)]
    pub confidence_factors: ConfidenceFactors,
    /// Marker center in raw image pixel coordinates.
    ///
    /// This field is always image-space, independent of mapper usage.
    pub center: [f64; 2],
    /// Marker center in mapper working coordinates, when a mapper is active.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_mapped: Option<[f64; 2]>,
    /// Marker center on the physical board in millimeters `[x_mm, y_mm]`.
    ///
    /// Populated for every marker identified with a board cell, with or
    /// without an ID. An unanchored (plain) labeling uses this field
    /// internally for the assignment-frame position and clears it before
    /// output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board_xy_mm: Option<[f64; 2]>,
    /// Outer ellipse parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ellipse_outer: Option<Ellipse>,
    /// Inner ellipse parameters.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ellipse_inner: Option<Ellipse>,
    /// Every outer edge point the ellipse fit was given (working frame).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_outer: Option<Vec<[f64; 2]>>,
    /// Every inner edge point sampled (working frame).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge_points_inner: Option<Vec<[f64; 2]>>,
    /// Fit quality metrics.
    pub fit: FitMetrics,
    /// Decode metrics, when the marker's own code band decoded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decode: Option<DecodeMetrics>,
    /// Pipeline stage that produced this marker.
    pub source: DetectionSource,
    /// The cell label comes from completion (a refit, or a fitted ring it
    /// adopted), not from the detection's own labeling. Such a label is a
    /// prediction from its neighbours, so the final checks do not let completed
    /// rings vouch for each other.
    #[serde(skip)]
    pub completed: bool,
    /// Estimator that produced `center`; a photometric one carries the
    /// centre's error model and measured blur (its `systematic_px` is the
    /// blur-gradient bias, see `photometric_refine::attach_blur_gradient_bias`).
    #[serde(default)]
    pub center_source: CenterSource,
    /// Photometric fit summary, when the photometric stage ran on this marker.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub photometric: Option<PhotometricMetrics>,
}

#[derive(Debug, Clone, Copy)]
struct InnerFitSummary {
    n_points_inner: usize,
    ransac_inlier_ratio_inner: Option<f32>,
    rms_residual_inner: Option<f64>,
    max_angular_gap_inner: Option<f64>,
    inner_fit_status: Option<InnerFitStatus>,
    inner_fit_reason: Option<InnerFitReason>,
    inner_theta_consistency: Option<f32>,
}

impl InnerFitSummary {
    fn from_result(inner: &InnerFitResult) -> Self {
        Self {
            n_points_inner: inner.points_inner.len(),
            ransac_inlier_ratio_inner: inner.ransac_inlier_ratio_inner,
            rms_residual_inner: inner.rms_residual_inner,
            max_angular_gap_inner: inner.max_angular_gap,
            inner_fit_status: Some(inner.status),
            inner_fit_reason: (inner.status != InnerFitStatus::Ok)
                .then_some(inner.reason)
                .flatten(),
            inner_theta_consistency: inner.theta_consistency,
        }
    }
}

fn radii_std(radii: &[f32]) -> Option<f32> {
    if radii.len() < 2 {
        return None;
    }
    let mean = radii.iter().sum::<f32>() / radii.len() as f32;
    let variance = radii.iter().map(|r| (r - mean).powi(2)).sum::<f32>() / radii.len() as f32;
    Some(variance.sqrt())
}

fn fit_metrics_from_outer(
    edge: &EdgeSampleResult,
    outer: &Ellipse,
    outer_ransac: Option<&conic::RansacResult>,
    inner_summary: &InnerFitSummary,
) -> FitMetrics {
    use super::outer_fit::max_angular_gap;
    let gap_outer = if edge.outer_points.is_empty() {
        None
    } else {
        Some(max_angular_gap(outer.center(), &edge.outer_points))
    };
    FitMetrics {
        n_angles_total: edge.n_total_rays,
        n_angles_with_outer_edge: edge.n_good_rays,
        n_points_outer: edge.outer_points.len(),
        n_points_inner: inner_summary.n_points_inner,
        ransac_inlier_ratio_outer: outer_ransac
            .map(|r| r.num_inliers as f32 / edge.outer_points.len().max(1) as f32),
        ransac_inlier_ratio_inner: inner_summary.ransac_inlier_ratio_inner,
        rms_residual_outer: Some(conic::rms_sampson_distance(outer, &edge.outer_points)),
        rms_residual_inner: inner_summary.rms_residual_inner,
        max_angular_gap_outer: gap_outer,
        max_angular_gap_inner: inner_summary.max_angular_gap_inner,
        inner_fit_status: inner_summary.inner_fit_status,
        inner_fit_reason: inner_summary.inner_fit_reason,
        neighbor_radius_ratio: None,
        inner_theta_consistency: inner_summary.inner_theta_consistency,
        radii_std_outer_px: radii_std(&edge.outer_radii),
        h_reproj_err_px: None,
        outer_edge_width_px: None,
    }
}

/// Build fit metrics from outer fit + inner fit result, avoiding repeated
/// field extraction at each call site.
pub(crate) fn fit_metrics_with_inner(
    edge: &EdgeSampleResult,
    outer: &Ellipse,
    outer_ransac: Option<&conic::RansacResult>,
    inner: &InnerFitResult,
) -> FitMetrics {
    let inner_summary = InnerFitSummary::from_result(inner);
    fit_metrics_from_outer(edge, outer, outer_ransac, &inner_summary)
}

pub(crate) fn decode_metrics_from_result(
    decode_result: Option<&DecodeResult>,
) -> Option<DecodeMetrics> {
    decode_result.map(|d| DecodeMetrics {
        observed_word: d.raw_word,
        best_id: d.id,
        rotation: d.rotation,
    })
}

/// Composite fit-quality score: arc coverage × RANSAC inlier ratio, clamped to [0, 1].
///
/// When no RANSAC result is available (direct-fit path), the inlier ratio defaults to 1.0
/// so the score degrades gracefully to pure arc coverage.
pub(crate) fn fit_support_score(
    edge: &EdgeSampleResult,
    outer_ransac: Option<&conic::RansacResult>,
) -> f32 {
    let arc_cov = edge.n_good_rays as f32 / edge.n_total_rays.max(1) as f32;
    let inlier_ratio = outer_ransac
        .map(|r| r.num_inliers as f32 / edge.outer_points.len().max(1) as f32)
        .unwrap_or(1.0);
    (arc_cov * inlier_ratio).clamp(0.0, 1.0)
}

/// Angular gap of the outer edge points (radians) over which the coverage
/// factor falls by `e`: a quarter of the rim unsupported costs ~86 %.
const COVERAGE_GAP_SCALE_RAD: f64 = std::f64::consts::FRAC_PI_4;
/// Outer edge width (px) at which the sharpness factor is one half.
const EDGE_WIDTH_SCALE_PX: f32 = 3.0;
/// Predicted centre error (px, per axis) at which a photometric centre's
/// precision factor `1/(1 + σ/s)` is one half (see [`marker_confidence`]).
/// The factor spans the errors photometric centres have (synthetic
/// confidence study, `tests/blur_gradient.rs`: median 0.013 px, 90th
/// percentile 0.027 px) and, falling only as `1/σ`, reaches the default
/// `min_confidence` (0.03) at a 1 px predicted error — where the edge-fitted
/// confidence drops centres too (ADR-024). A `1/(1 + (σ/s)²)` factor ranks
/// errors the same at this scale but drops 5 % of the rtv3d photometric
/// centres (σ ≈ 0.1–0.2 px) at the default floor (ADR-029).
const PHOTOMETRIC_CENTER_SIGMA_SCALE_PX: f64 = 0.03;
/// Distance to the image border (outer radii) below which the border factor
/// falls linearly to zero.
const BORDER_SCALE_RADII: f32 = 2.0;

/// The factors of a marker's confidence its fits measured when it was built,
/// kept on the record so that [`marker_confidence`] can replace the ones a
/// later centre estimate supersedes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct ConfidenceFactors {
    /// Evidence × outer fit: how much the ring is a whole marker, whatever
    /// estimates its centre.
    fit: f32,
    /// Rim coverage: with `inner_edge`, how well the edge fit pins the centre.
    rim_coverage: f32,
    /// Inner-edge agreement.
    inner_edge: f32,
    /// Distance to the image border.
    border: f32,
}

impl ConfidenceFactors {
    /// The factors of a freshly fitted marker (see [`marker_confidence`]).
    pub(crate) fn measure(
        decode_result: Option<&DecodeResult>,
        edge: &EdgeSampleResult,
        outer_ransac: Option<&conic::RansacResult>,
        inner_fit: &InnerFitResult,
        fit_metrics: &FitMetrics,
        border_radii: f32,
        inner_fit_config: &InnerFitConfig,
    ) -> Self {
        // A decode is an exact codeword match: full evidence.
        let evidence = decode_result
            .map(|_| 1.0)
            .unwrap_or_else(|| fit_support_score(edge, outer_ransac));
        let inlier = outer_ransac
            .map(|r| r.num_inliers as f32 / edge.outer_points.len().max(1) as f32)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        let rms = match fit_metrics.rms_residual_outer {
            Some(rms) if rms > 0.0 && rms.is_finite() => 1.0 / (1.0 + rms as f32 / 2.0),
            _ => 1.0,
        };
        let border = (border_radii / BORDER_SCALE_RADII).min(1.0);
        let gap = fit_metrics
            .max_angular_gap_outer
            .unwrap_or(std::f64::consts::TAU);
        let coverage = (-gap / COVERAGE_GAP_SCALE_RAD).exp() as f32;
        let agreement = fit_metrics.inner_theta_consistency.unwrap_or(0.0);
        let inner = if inner_fit.ellipse_inner.is_some() {
            agreement
        } else {
            agreement * inner_fit_config.miss_confidence_factor
        };
        Self {
            fit: evidence * inlier * rms,
            rim_coverage: coverage,
            inner_edge: inner,
            border,
        }
    }
}

/// Per-marker confidence in `[0, 1]`: how much the marker's centre can be
/// trusted. The product of its [`ConfidenceFactors`], each in `[0, 1]`:
///
/// - **evidence** — 1 for a decoded marker (a decode is an exact codeword
///   match), or, for an undecoded ring, its outer-edge arc coverage × RANSAC
///   inlier ratio;
/// - **outer fit** — RANSAC inlier ratio × `1/(1 + rms/2)` (Sampson RMS, px);
/// - **border** — `min(1, d / 2)`, `d` the centre's distance to the image
///   border in outer radii;
/// - **centre support** — for an edge-fitted centre (outer ellipse or
///   projective centre), rim coverage `exp(−gap / (π/4))` (`gap` the largest
///   angular gap between outer edge points, radians) × inner-edge agreement
///   (the fraction of rays whose inner-edge peak agrees with the inner ring's
///   radius, times `miss_confidence_factor` when no inner ellipse was
///   fitted), × **sharpness** `1/(1 + (w / 3 px)²)`, `w` the outer edge width
///   ([`FitMetrics::outer_edge_width_px`]; 0 when unmeasurable); for an
///   accepted photometric centre, its **precision** `1/(1 + σ / 0.03 px)`
///   from its predicted error `σ = √(tr Σ_total / 2)`, `Σ_total` its total
///   error covariance ([`center_error_cov`]): the centre covariance (noise,
///   residual correlation, the unmodelled floor) plus `b bᵀ`, `b` the
///   blur-gradient displacement it does not correct
///   ([`PhotometricCenter::systematic_px`]).
///
/// Rim coverage, inner-edge agreement, sharpness and border are the
/// predictors of a wrong edge-fitted centre the precision harness measured
/// (centre error beyond 1 px: ROC AUC 0.95 for this product vs 0.89 for the
/// previous confidence); the evidence and outer-fit factors keep ranking
/// duplicate fits and ID votes.
///
/// A photometric fit models the whole blurred pattern — PSF width included —
/// so the edge sampler's rim coverage, inner-edge agreement and edge width
/// say nothing more about its centre than its own error model, which is
/// calibrated against the true error (synthetic confidence study, held-out
/// settings: RMS error / σ = 1.01–1.08 at every blur level, against 1.07–1.45
/// for the covariance alone) and ranks it (centre error beyond 0.05 px: ROC
/// AUC 0.92 for this confidence vs 0.82 for the edge-width-based one of
/// ADR-028), see ADR-029.
pub(crate) fn marker_confidence(marker: &MarkerRecord) -> f32 {
    let f = marker.confidence_factors;
    let supported = match &marker.center_source {
        CenterSource::Photometric(p) => {
            let total = p.error_cov();
            let sigma = (0.5 * (total[0][0] + total[1][1])).max(0.0).sqrt();
            let precision = 1.0 / (1.0 + sigma / PHOTOMETRIC_CENTER_SIGMA_SCALE_PX);
            f.fit * precision as f32
        }
        // The products keep the order of the factors' definition, so an
        // edge-fitted centre's confidence is bit-identical to the single
        // product.
        _ => {
            f.fit
                * f.rim_coverage
                * f.inner_edge
                * sharpness_factor(marker.fit.outer_edge_width_px, EDGE_WIDTH_SCALE_PX)
        }
    };
    (supported * f.border).clamp(0.0, 1.0)
}

/// Total error covariance (px²) of a centre: its statistical covariance
/// `cov` plus the outer product `b bᵀ` of its predicted systematic
/// displacement `b`, when there is one. The single definition behind
/// [`PhotometricCenter::error_cov`] and a photometric centre's confidence.
pub(crate) fn center_error_cov(cov: [[f64; 2]; 2], systematic: Option<[f64; 2]>) -> [[f64; 2]; 2] {
    let b = systematic.unwrap_or([0.0; 2]);
    [
        [cov[0][0] + b[0] * b[0], cov[0][1] + b[0] * b[1]],
        [cov[1][0] + b[1] * b[0], cov[1][1] + b[1] * b[1]],
    ]
}

/// `1/(1 + (w / scale)²)` for an outer edge width `w`; 0 when unmeasurable.
fn sharpness_factor(edge_width_px: Option<f32>, scale_px: f32) -> f32 {
    edge_width_px.map_or(0.0, |w| 1.0 / (1.0 + (w / scale_px).powi(2)))
}

/// Turn an accepted outer-fit candidate into a marker: fit the inner ring from
/// the outer hint, derive fit / decode metrics and the confidence, and
/// assemble the record. Confidence is [`marker_confidence`] for every
/// source (fit-decode, inner-as-outer recovery and completion).
///
/// `cand.decode_result` is the decode attributed to the marker — callers
/// filter or replace it before the call. The record's `id` is that decode's
/// ID and its `center` is the outer-ellipse centre in the working frame;
/// provenance (`source`, `grid_coord`, image-frame centre, a non-decoded
/// `id`) is the caller's to set.
pub(crate) fn marker_from_outer_fit(
    gray: &GrayImage,
    cand: OuterFitCandidate,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
) -> MarkerRecord {
    let OuterFitCandidate {
        edge,
        outer,
        outer_ransac,
        decode_result,
        ..
    } = cand;
    let center = outer.center();
    let sampler = DistortionAwareSampler::new(gray, mapper);
    let edge_width_px = outer_edge_width_px(sampler, &outer);

    let inner = fit_inner_ellipse_from_outer_hint(
        gray,
        &outer,
        edge_width_px,
        &config.advanced.marker_spec,
        mapper,
        &config.advanced.inner_fit,
        false,
    );
    if inner.status != InnerFitStatus::Ok {
        tracing::trace!(
            "inner fit rejected/failed at ({:.1},{:.1}): status={:?}, reason={:?}, context={:?}",
            center[0],
            center[1],
            inner.status,
            inner.reason.map(|reason| reason.code()),
            inner.reason_context
        );
    }

    let mut fit = fit_metrics_with_inner(&edge, &outer, outer_ransac.as_ref(), &inner);
    fit.outer_edge_width_px = edge_width_px;
    let decode = decode_metrics_from_result(decode_result.as_ref());
    let confidence_factors = ConfidenceFactors::measure(
        decode_result.as_ref(),
        &edge,
        outer_ransac.as_ref(),
        &inner,
        &fit,
        border_distance_radii(sampler, center, outer.a),
        &config.advanced.inner_fit,
    );

    let mut marker = MarkerRecord {
        id: decode_result.as_ref().map(|d| d.id),
        confidence_factors,
        center,
        ellipse_outer: Some(outer),
        ellipse_inner: inner.ellipse_inner,
        edge_points_outer: Some(edge.outer_points),
        edge_points_inner: Some(inner.points_inner),
        fit,
        decode,
        ..MarkerRecord::default()
    };
    marker.confidence = marker_confidence(&marker);
    marker
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A large ring whose edge fit barely pins its centre (a third of the rim
    /// unseen, few inner-edge rays agreeing) and whose edge is 3 px wide.
    fn weakly_supported_ring() -> MarkerRecord {
        MarkerRecord {
            confidence_factors: ConfidenceFactors {
                fit: 1.0,
                rim_coverage: 0.02,
                inner_edge: 1.0,
                border: 1.0,
            },
            ellipse_outer: Some(Ellipse {
                cx: 100.0,
                cy: 100.0,
                a: 60.0,
                b: 40.0,
                angle: 0.0,
            }),
            fit: FitMetrics {
                outer_edge_width_px: Some(3.0),
                ..FitMetrics::default()
            },
            ..MarkerRecord::default()
        }
    }

    fn photometric(cov: [[f64; 2]; 2]) -> CenterSource {
        CenterSource::Photometric(PhotometricCenter {
            cov,
            systematic_px: None,
            blur: BlurEstimate {
                sigma_px: 1.0,
                anisotropy: [0.0; 2],
                cov: [[0.0; 3]; 3],
            },
        })
    }

    #[test]
    fn edge_fitted_centre_is_judged_by_its_edge_support() {
        let mut m = weakly_supported_ring();
        let edge_fitted = marker_confidence(&m);
        assert!((edge_fitted - 0.02 * 0.5).abs() < 1e-6, "{edge_fitted}");
        // A projective centre is edge-fitted too.
        m.center_source = CenterSource::ProjectiveCenter;
        assert_eq!(marker_confidence(&m), edge_fitted);
    }

    #[test]
    fn photometric_centre_is_judged_by_its_own_precision() {
        let mut m = weakly_supported_ring();
        m.center_source = photometric([[1e-4, 0.0], [0.0, 1e-4]]); // σ = 0.01 px
        let precise = marker_confidence(&m);
        // Neither rim coverage nor edge width: 1 / (1 + 0.01 / 0.03).
        assert!((precise - 0.75).abs() < 1e-6, "{precise}");
        // An unmeasured edge width does not matter either.
        m.fit.outer_edge_width_px = None;
        assert_eq!(marker_confidence(&m), precise);

        m.center_source = photometric([[0.0036, 0.0], [0.0, 0.0036]]); // σ = 0.06 px
        let imprecise = marker_confidence(&m);
        assert!((imprecise - 1.0 / 3.0).abs() < 1e-6, "{imprecise}");
        // A predicted error of 1 px meets the default `min_confidence`.
        m.center_source = photometric([[1.0, 0.0], [0.0, 1.0]]);
        assert!((marker_confidence(&m) - 0.03).abs() < 1e-3);
    }

    #[test]
    fn photometric_bias_adds_to_the_covariance() {
        let mut m = weakly_supported_ring();
        // A bias of magnitude b spreads b²/2 per axis: σ² = 1e-4 + 0.0008 / 2 = 5e-4.
        let mut centre = photometric([[1e-4, 0.0], [0.0, 1e-4]]);
        if let CenterSource::Photometric(p) = &mut centre {
            p.systematic_px = Some([0.0, 0.0008f64.sqrt()]);
        }
        m.center_source = centre;
        let expected = 1.0 / (1.0 + 5e-4f64.sqrt() / 0.03);
        assert!(
            (f64::from(marker_confidence(&m)) - expected).abs() < 1e-6,
            "{} vs {expected}",
            marker_confidence(&m)
        );
    }
}
