//! Public facade guard.
//!
//! This integration test exists purely to pin the set of names re-exported by
//! `crates/ringgrid/src/lib.rs`. It `use`s every type, function, and module
//! that the crate root exports. If a public facade name is ever removed or
//! renamed, this file fails to compile — turning an accidental breaking change
//! into an immediate, local build failure.
//!
//! It is an interim, hand-maintained public-API snapshot guard. The proper
//! tool, `cargo public-api`, does not currently run in this repository because
//! rustdoc fails while processing the `fixed` dependency on the local
//! toolchain (see `API_REVISION.md`). When that is resolved, a real
//! `cargo public-api` snapshot check should supersede this file.
//!
//! When the facade in `lib.rs` changes intentionally, update the imports below
//! to match.

// ── Detector facade ─────────────────────────────────────────────────────────
use ringgrid::{ConfigError, DetectError, Detector};

// ── Proposal stage (standalone ellipse center detection) ────────────────────
use ringgrid::proposal::{
    Proposal, ProposalConfig, ProposalResult, find_ellipse_centers,
    find_ellipse_centers_with_heatmap, propose_with_heatmap_and_marker_scale,
    propose_with_marker_scale,
};

// ── Slim primary result types ───────────────────────────────────────────────
use ringgrid::{BlurEstimate, CenterSource, PhotometricCenter};
use ringgrid::{BoardFrame, BoardFrameKind, DetectedMarker, DetectionFrame, DetectionResult};

// ── Diagnostics channel ─────────────────────────────────────────────────────
use ringgrid::diagnostics::{
    DecodeMetrics, DetectionDiagnostics, DetectionSource, FitMetrics, InnerFitReason,
    InnerFitStatus, MarkerDiagnostics, RansacStats, StageTimings,
};

// ── Configuration (common path) ─────────────────────────────────────────────
use ringgrid::{
    CircleRefinementMethod, CodebookProfile, DetectConfig, MarkerScalePrior, ScaleMode, ScaleTier,
    ScaleTiers,
};

// ── Per-stage tuning ────────────────────────────────────────────────────────
use ringgrid::config::{
    AdvancedDetectConfig, AngularAggregator, CompletionConfig, DecodeConfig, EdgeSampleConfig,
    GradPolarity, IdCorrectionConfig, InnerAsOuterRecoveryConfig, InnerFitConfig, MarkerSpecConfig,
    OuterEstimationConfig, OuterFitConfig, PhotometricConfig, ProjectiveCenterConfig,
    ProposalDownscale, RansacConfig, SeedProposalConfig, SelfUndistortConfig,
};

// ── Codebook diagnostics ────────────────────────────────────────────────────
use ringgrid::codebook::{CodebookInfo, CodewordMatch, codebook_info, decode_word};

// ── Geometry ────────────────────────────────────────────────────────────────
use ringgrid::Ellipse;
use ringgrid::{
    CodedRingSpec, GridCoord, HexGeometry, LatticeGeometry, MarkerCoding, OriginDots,
    OriginFiducials, RectGeometry, RingGeometry, TARGET_SCHEMA_VERSION, TargetCell, TargetLayout,
    TargetLoadError, TargetValidationError,
};
use ringgrid::{
    PageOrientation, PageSize, PageSpec, ScreenTargetArtifacts, ScreenTargetError,
    ScreenTargetMetadata, ScreenTargetOptions, TargetArtifacts, TargetGenerationError,
    TargetRenderOptions,
};

// ── Camera / distortion ─────────────────────────────────────────────────────
use ringgrid::{
    CameraIntrinsics, CameraModel, DivisionModel, PixelMapper, RadialTangentialDistortion,
    SelfUndistortResult, UndistortConfig,
};

/// Reference every imported name once so an unused-import warning cannot mask a
/// missing facade export, and exercise a couple of them at runtime.
#[test]
fn facade_names_resolve() {
    // Types referenced in type position — proves the path still resolves.
    fn _assert_named<T>() {}
    _assert_named::<Detector>();
    _assert_named::<Proposal>();
    _assert_named::<ProposalConfig>();
    _assert_named::<ProposalResult>();
    _assert_named::<BoardFrame>();
    _assert_named::<BoardFrameKind>();
    _assert_named::<PhotometricCenter>();
    _assert_named::<DetectedMarker>();
    _assert_named::<DetectionFrame>();
    _assert_named::<DetectionResult>();
    _assert_named::<DetectionSource>();
    _assert_named::<FitMetrics>();
    _assert_named::<InnerFitReason>();
    _assert_named::<InnerFitStatus>();
    _assert_named::<DecodeMetrics>();
    _assert_named::<DetectionDiagnostics>();
    _assert_named::<MarkerDiagnostics>();
    _assert_named::<RansacStats>();
    _assert_named::<StageTimings>();
    _assert_named::<AdvancedDetectConfig>();
    _assert_named::<CircleRefinementMethod>();
    _assert_named::<CompletionConfig>();
    _assert_named::<DetectConfig>();
    _assert_named::<IdCorrectionConfig>();
    _assert_named::<InnerAsOuterRecoveryConfig>();
    _assert_named::<InnerFitConfig>();
    _assert_named::<MarkerScalePrior>();
    _assert_named::<OuterFitConfig>();
    _assert_named::<ProjectiveCenterConfig>();
    _assert_named::<ProposalDownscale>();
    _assert_named::<ScaleTier>();
    _assert_named::<ScaleTiers>();
    _assert_named::<SeedProposalConfig>();
    _assert_named::<PhotometricConfig>();
    _assert_named::<ScaleMode>();
    _assert_named::<BlurEstimate>();
    _assert_named::<CenterSource>();
    _assert_named::<OriginDots>();
    _assert_named::<ScreenTargetArtifacts>();
    _assert_named::<ScreenTargetError>();
    _assert_named::<ScreenTargetMetadata>();
    _assert_named::<ScreenTargetOptions>();
    let _: &str = TARGET_SCHEMA_VERSION;
    _assert_named::<AngularAggregator>();
    _assert_named::<CodebookProfile>();
    _assert_named::<DecodeConfig>();
    _assert_named::<GradPolarity>();
    _assert_named::<EdgeSampleConfig>();
    _assert_named::<OuterEstimationConfig>();
    _assert_named::<CodebookInfo>();
    _assert_named::<CodewordMatch>();
    _assert_named::<DetectError>();
    _assert_named::<TargetLayout>();
    _assert_named::<TargetCell>();
    _assert_named::<GridCoord>();
    _assert_named::<TargetLoadError>();
    _assert_named::<TargetValidationError>();
    _assert_named::<LatticeGeometry>();
    _assert_named::<HexGeometry>();
    _assert_named::<RectGeometry>();
    _assert_named::<RingGeometry>();
    _assert_named::<MarkerCoding>();
    _assert_named::<CodedRingSpec>();
    _assert_named::<OriginFiducials>();
    _assert_named::<Ellipse>();
    _assert_named::<RansacConfig>();
    _assert_named::<MarkerSpecConfig>();
    _assert_named::<TargetRenderOptions>();
    _assert_named::<TargetArtifacts>();
    _assert_named::<PageSpec>();
    _assert_named::<PageSize>();
    _assert_named::<PageOrientation>();
    _assert_named::<TargetGenerationError>();
    _assert_named::<CameraIntrinsics>();
    _assert_named::<CameraModel>();
    _assert_named::<DivisionModel>();
    _assert_named::<RadialTangentialDistortion>();
    _assert_named::<SelfUndistortConfig>();
    _assert_named::<SelfUndistortResult>();
    _assert_named::<UndistortConfig>();

    // Free functions referenced as values — proves the fn paths still resolve.
    // Each is bound to an explicitly typed `fn` item so the path is checked
    // without relying on type inference.
    let _: fn(
        &image::GrayImage,
        &TargetLayout,
        MarkerScalePrior,
    ) -> Result<ProposalResult, ConfigError> = propose_with_heatmap_and_marker_scale;
    let _: fn(
        &image::GrayImage,
        &TargetLayout,
        MarkerScalePrior,
    ) -> Result<Vec<Proposal>, ConfigError> = propose_with_marker_scale;
    let _: fn(&image::GrayImage, &ProposalConfig) -> Result<Vec<Proposal>, ConfigError> =
        find_ellipse_centers;
    let _: fn(&image::GrayImage, &ProposalConfig) -> Result<ProposalResult, ConfigError> =
        find_ellipse_centers_with_heatmap;

    // Trait used as a bound — proves the trait path still resolves.
    fn _accepts_mapper<M: PixelMapper>(_m: &M) {}

    // Exercise a couple of facade items at runtime.
    let info: CodebookInfo = codebook_info(CodebookProfile::Base);
    assert!(info.len > 0, "base codebook profile must be non-empty");

    let decoded: CodewordMatch = decode_word(0, CodebookProfile::Base);
    assert_eq!(decoded.profile, CodebookProfile::Base);
}
