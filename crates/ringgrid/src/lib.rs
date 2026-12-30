//! # ringgrid
//!
//! Pure-Rust detector for ring calibration targets on a hex or rectangular
//! lattice: coded (a 16-sector ID on every cell), sparse coded (IDs on every
//! k-th cell, plain rings between) or plain (anchored by origin dots or by the
//! complete board).
//!
//! ringgrid finds ring markers in grayscale images, fits subpixel ellipses
//! (Fitzgibbon's direct method with RANSAC), decodes IDs against the target's
//! own codewords, labels every ring with its lattice cell and estimates the
//! board-to-image homography. An optional photometric stage refines each
//! centre against a model of the blurred print. No OpenCV dependency — all
//! image processing is in Rust.
//!
//! ## Detection Modes
//!
//! Every mode is configuration ([`DetectConfig`]); the entry points differ
//! only in an optional [`PixelMapper`] input and an optional diagnostics
//! output.
//!
//! - **Scale strategy** — [`DetectConfig::scale`]: [`ScaleMode::Fixed`] (the
//!   default, one pass for a marker-diameter range), [`ScaleMode::Adaptive`]
//!   (robust search for an unknown marker size) or [`ScaleMode::Tiers`] (an
//!   explicit multi-scale tier set).
//! - **External mapper** — [`Detector::detect_with_mapper`]: two-pass pipeline
//!   with a [`PixelMapper`] (e.g. [`CameraModel`]) for distortion-aware detection.
//! - **Self-undistort** — [`DetectConfig::self_undistort`] set to
//!   `Some(`[`config::SelfUndistortConfig`]`)`: estimates a 1-parameter division-model
//!   distortion from detected markers and optionally re-runs detection with
//!   the estimated correction.
//!
//! Lens handling composes with the fixed scale mode only; any combination the
//! pipeline does not implement is a [`DetectError`], never a silently ignored
//! setting.
//!
//! ## Quick Start
//!
//! ```no_run
//! use ringgrid::{Detector, TargetLayout};
//! use std::path::Path;
//!
//! # #[cfg(feature = "fs")] // `from_json_file` needs the `fs` feature
//! # {
//! let target = TargetLayout::from_json_file(Path::new("target.json")).unwrap();
//! let image = image::open("photo.png").unwrap().to_luma8();
//!
//! let detector = Detector::new(target);
//! let result = detector.detect(&image).unwrap();
//!
//! for marker in &result.detected_markers {
//!     if let Some(id) = marker.id {
//!         println!("Marker {id} at ({:.1}, {:.1})", marker.center[0], marker.center[1]);
//!     }
//! }
//! # }
//! ```
//!
//! Targets can also be built in code (no files needed):
//!
//! ```
//! use ringgrid::{Detector, TargetLayout};
//!
//! let target = TargetLayout::default_hex();
//! let detector = Detector::new(target);
//!
//! // An empty image yields a valid result with no detections.
//! let image = image::GrayImage::new(64, 48);
//! let result = detector.detect(&image).unwrap();
//! assert!(result.detected_markers.is_empty());
//! ```
//!
//! ## Coordinate Frames
//!
//! Marker centers ([`DetectedMarker::center`]) are always in image-pixel
//! coordinates, regardless of mapper usage. When a [`PixelMapper`] is active,
//! [`DetectedMarker::center_mapped`] provides the working-frame (undistorted)
//! coordinates, and the homography maps board coordinates to the working frame.
//! [`DetectedMarker::grid_coord`] and [`DetectedMarker::board_xy_mm`] give
//! each labelled marker's lattice cell and board position in millimetres; on
//! cells that carry a code, [`DetectedMarker::id`] gives its ID.
//!
//! See [`DetectionResult::homography_frame`] for the frame of the homography.

// The public API is fully documented; this lint keeps it that way.
#![warn(missing_docs)]

// Lets in-crate tests reuse the integration-test scene support
// (`tests/support/*.rs`), which names this crate `ringgrid::`.
#[cfg(test)]
extern crate self as ringgrid;

mod api;
#[cfg(feature = "cli")]
#[doc(hidden)]
pub mod cli;
mod conic;
mod detector;
pub mod gray;
mod homography;
mod marker;
mod parallel;
mod pipeline;
mod pixelmap;
pub mod proposal;
// Compiles the README snippets as doctests.
#[cfg(doctest)]
mod readme_doctests;
mod ring;
mod target;
mod target_generation;
#[cfg(test)]
pub(crate) mod test_utils;
mod validation;

// ── Public API ──────────────────────────────────────────────────────────

// High-level detector facade. The center-proposal stage on its own
// (`find_ellipse_centers*`, `propose_with_*`, `Proposal*`) is the public
// `proposal` module.
pub use api::{DetectError, Detector};
/// The `image` crate whose types appear in this crate's signatures.
pub use image;
pub use validation::ConfigError;

// Result types — slim, stable primary output of `Detector::detect`.
pub use detector::{CenterSource, PhotometricCenter};
pub use pipeline::{BoardFrame, BoardFrameKind, DetectedMarker, DetectionFrame, DetectionResult};
pub use ring::photometric_center::BlurEstimate;

/// Opt-in diagnostics channel returned by
/// [`Detector::detect_with_diagnostics`]: per-marker fit and decode metrics,
/// homography RANSAC statistics, and pipeline stage timings.
///
/// These types are deliberately not at the crate root: the stable primary
/// output is [`DetectionResult`]; the diagnostics surface may evolve faster
/// between releases.
pub mod diagnostics {
    pub use crate::detector::{
        DetectionSource, FitMetrics, InnerFitReason, InnerFitStatus, PhotometricMetrics,
        PhotometricStatus,
    };
    pub use crate::homography::RansacStats;
    pub use crate::marker::DecodeMetrics;
    pub use crate::pipeline::{DetectionDiagnostics, MarkerDiagnostics, StageTimings};
}

/// Per-pixel photometric fit residuals and covariance diagnostics, for
/// studying where the intensity model fails (`study` feature). Not part of
/// the stable API.
#[cfg(feature = "study")]
#[doc(hidden)]
pub mod photometric_residuals {
    pub use crate::api::PhotometricResiduals;
    pub use crate::detector::photometric_refine::{
        PhotometricResidualMarker, PhotometricStudyOptions, ResidualAutocorrelation,
    };
    pub use crate::ring::photometric_center::PhotometricResidualSample;
}

/// Synthetic photometric-fit scenes for the `photometric_fit` benchmark
/// (`study` feature). Not part of the stable API.
#[cfg(feature = "study")]
#[doc(hidden)]
pub mod photometric_bench {
    pub use crate::ring::photometric_center::fixtures::SyntheticFit;
}

// Configuration: the durable choices of the common path. Per-stage tuning
// lives in the `config` module.
pub use detector::{
    CircleRefinementMethod, DetectConfig, MarkerScalePrior, ScaleMode, ScaleTier, ScaleTiers,
};
pub use marker::CodebookProfile;

/// Per-stage tuning of the detection pipeline: the types of
/// [`DetectConfig::advanced`] ([`AdvancedDetectConfig`](config::AdvancedDetectConfig)
/// and its sections) and of [`DetectConfig::self_undistort`].
///
/// Most callers never need them: [`DetectConfig::from_target`] derives every
/// scale- and target-dependent parameter, and the defaults of the rest are
/// tuned on the regression suite.
///
/// ```
/// use ringgrid::{DetectConfig, TargetLayout};
/// use ringgrid::config::SelfUndistortConfig;
///
/// let mut config = DetectConfig::from_target(TargetLayout::default_hex());
/// config.advanced.completion.enable = false;
/// config.self_undistort = Some(SelfUndistortConfig::default());
/// ```
pub mod config {
    pub use crate::conic::RansacConfig;
    pub use crate::detector::{
        AdvancedDetectConfig, CompletionConfig, IdCorrectionConfig, InnerAsOuterRecoveryConfig,
        InnerFitConfig, OuterFitConfig, PhotometricConfig, ProjectiveCenterConfig,
        ProposalDownscale, SeedProposalConfig,
    };
    pub use crate::marker::{AngularAggregator, DecodeConfig, GradPolarity, MarkerSpecConfig};
    pub use crate::pixelmap::SelfUndistortConfig;
    pub use crate::ring::{EdgeSampleConfig, OuterEstimationConfig};
}

/// Inspection helpers for the embedded 16-sector codebook profiles.
///
/// ```
/// use ringgrid::CodebookProfile;
/// use ringgrid::codebook::{codebook_info, decode_word};
///
/// // The shipped baseline profile: 893 sixteen-bit codewords.
/// let info = codebook_info(CodebookProfile::Base);
/// assert_eq!(info.bits, 16);
/// assert_eq!(info.len, 893);
///
/// // Decoding the exact codeword for marker ID 0 is a perfect match.
/// let word = info.first_codeword.unwrap();
/// let m = decode_word(word, CodebookProfile::Base);
/// assert_eq!(m.id, 0);
/// assert_eq!(m.dist, 0);
/// ```
pub mod codebook {
    pub use crate::marker::{CodebookInfo, CodewordMatch, codebook_info, decode_word};
}

// Geometry — compositional target model, loaded and saved as
// `ringgrid.target.v6` JSON (`TargetLayout::from_json_*` / `to_json_string`).
#[cfg(feature = "schemars")]
pub use target::target_spec_schema;
pub use target::{
    CodedRingSpec, GridCoord, HexGeometry, LatticeGeometry, MarkerCoding, OriginDots,
    OriginFiducials, PageOrientation, PageSize, PageSpec, RectGeometry, RingGeometry,
    TARGET_SCHEMA_VERSION, TargetCell, TargetLayout, TargetLoadError, TargetValidationError,
};

pub use conic::Ellipse;
pub use target_generation::{
    ScreenTargetArtifacts, ScreenTargetError, ScreenTargetMetadata, ScreenTargetOptions,
    TargetArtifacts, TargetGenerationError, TargetRenderOptions,
};

// Camera / distortion
pub use pixelmap::{
    CameraIntrinsics, CameraModel, DivisionModel, LensModel, PixelMapper,
    RadialTangentialDistortion, SelfUndistortResult, UndistortConfig,
};
