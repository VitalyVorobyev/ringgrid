//! High-level detection API.
//!
//! [`Detector`] is the primary entry point for detecting ring markers. It
//! wraps a [`DetectConfig`]; the config alone selects the scale strategy
//! ([`ScaleMode`](crate::ScaleMode)) and self-undistort, and the caller's
//! optional [`PixelMapper`] is the only other input.

use image::GrayImage;

use crate::DetectionResult;
use crate::detector::config::{ScaleMode, derive_proposal_config};
#[cfg(feature = "study")]
use crate::detector::photometric_refine::{
    PhotometricResidualMarker, PhotometricStudyOptions, StudySink,
};
use crate::detector::{DetectConfig, MarkerScalePrior};
use crate::pipeline;
use crate::pipeline::{DetectionDiagnostics, Flow};
use crate::pixelmap::PixelMapper;
use crate::proposal::{Proposal, ProposalConfig, ProposalResult};
use crate::proposal::{find_ellipse_centers, find_ellipse_centers_with_heatmap};
use crate::target::TargetLayout;
use crate::validation::ConfigError;

/// Result, diagnostics and per-marker fit residuals of
/// [`Detector::detect_with_photometric_residuals`].
#[cfg(feature = "study")]
pub type PhotometricResiduals = (
    DetectionResult,
    DetectionDiagnostics,
    Vec<PhotometricResidualMarker>,
);

/// Detection-time failures reported by [`Detector`] methods.
///
/// Detection itself does not fail, whatever the image shows. A `Detector`
/// fails only when its configuration holds a value it cannot use or asks for
/// a combination of modes the pipeline does not implement; both are reported
/// instead of being replaced or ignored.
///
/// Supported combinations of [`DetectConfig::scale`] with lens handling:
///
/// | scale mode | no lens handling | pixel mapper | `self_undistort` |
/// |------------|------------------|--------------|------------------|
/// | `Fixed`    | yes              | yes          | yes              |
/// | `Adaptive` | yes              | no           | no               |
/// | `Tiers`    | yes              | no           | no               |
///
/// A pixel mapper together with `self_undistort` is rejected in every mode.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum DetectError {
    /// A configuration value breaks a rule of [`DetectConfig::validate`].
    InvalidConfig(ConfigError),
    /// The config's multi-pass scale mode ([`ScaleMode::Adaptive`] or
    /// [`ScaleMode::Tiers`]) was combined with something that needs the one
    /// scale prior of [`ScaleMode::Fixed`]: a pixel mapper,
    /// [`DetectConfig::self_undistort`] (both run a seeded second pass at
    /// that prior) or [`Detector::propose`] (one proposal pass).
    UnsupportedMode {
        /// The scale mode, as its JSON tag (`"adaptive"` or `"tiers"`).
        scale: &'static str,
        /// What was asked for with it: `"a pixel mapper"`,
        /// `"self-undistort"` or `"proposal generation"`.
        request: &'static str,
    },
    /// A pixel mapper was passed while [`DetectConfig::self_undistort`] is
    /// set: two competing distortion models. Pass the mapper or set
    /// `self_undistort`, not both.
    ConflictingLensModels,
}

impl std::fmt::Display for DetectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(error) => write!(f, "invalid detector configuration: {error}"),
            Self::UnsupportedMode { scale, request } => write!(
                f,
                "unsupported detection mode: scale mode `{scale}` cannot be combined with \
                 {request}; use the `fixed` scale mode"
            ),
            Self::ConflictingLensModels => f.write_str(
                "unsupported detection mode: a pixel mapper and `self_undistort` are two \
                 competing distortion models; pass the mapper or set `self_undistort`, not both",
            ),
        }
    }
}

impl std::error::Error for DetectError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidConfig(error) => Some(error),
            Self::UnsupportedMode { .. } | Self::ConflictingLensModels => None,
        }
    }
}

impl From<ConfigError> for DetectError {
    fn from(error: ConfigError) -> Self {
        Self::InvalidConfig(error)
    }
}

/// Primary detection interface.
///
/// Encapsulates target layout and detection configuration.
/// Create once, detect on many images.
/// Target ownership is single-source: it is stored inside `DetectConfig`.
///
/// Every detection mode is configuration: the scale strategy is
/// [`DetectConfig::scale`] ([`ScaleMode::Fixed`], [`ScaleMode::Adaptive`],
/// [`ScaleMode::Tiers`]) and self-undistort is
/// [`DetectConfig::self_undistort`]. The entry points differ only in their
/// inputs (an optional [`PixelMapper`]) and outputs (optional
/// [`DetectionDiagnostics`]), and each honours every config field.
///
/// # Examples
///
/// ```no_run
/// use ringgrid::{DetectConfig, Detector, ScaleMode, TargetLayout};
/// use image::GrayImage;
/// use std::path::Path;
///
/// # #[cfg(feature = "fs")] // `from_json_file` needs the `fs` feature
/// # {
/// let target = TargetLayout::from_json_file(Path::new("target.json")).unwrap();
/// let image = GrayImage::new(640, 480);
///
/// // Default: one pass configured for 14-66 px markers (reliable for rings of about 30-56 px).
/// let result = Detector::new(target.clone()).detect(&image).unwrap();
/// println!("Found {} markers", result.detected_markers.len());
///
/// // Unknown marker size: adaptive scale search.
/// let config = DetectConfig::from_target(target)
///     .with_scale(ScaleMode::Adaptive { hint_diameter_px: None });
/// let result = Detector::with_config(config).detect(&image).unwrap();
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Detector {
    config: DetectConfig,
}

impl Detector {
    /// Create a detector for a target layout with the default configuration
    /// ([`DetectConfig::from_target`]).
    #[must_use]
    pub fn new(target: impl Into<TargetLayout>) -> Self {
        Self {
            config: DetectConfig::from_target(target),
        }
    }

    /// Create with full config control.
    ///
    /// The config's scale- and target-derived parameters are re-derived, so
    /// a sub-config replaced wholesale (e.g.
    /// `config.advanced.decode = DecodeConfig::default()`) cannot carry
    /// parameters derived for another scale or target into detection. The
    /// values are not checked here: an unusable one is reported by every
    /// detection call, and by [`DetectConfig::validate`].
    #[must_use]
    pub fn with_config(mut config: DetectConfig) -> Self {
        config.rederive();
        Self { config }
    }

    /// Access the current configuration.
    pub fn config(&self) -> &DetectConfig {
        &self.config
    }

    /// Change the configuration in place, then re-derive its scale- and
    /// target-derived parameters (as [`with_config`](Self::with_config)
    /// does).
    ///
    /// ```
    /// use ringgrid::{Detector, ScaleMode, TargetLayout};
    ///
    /// let mut detector = Detector::new(TargetLayout::default_hex());
    /// detector.update_config(|cfg| {
    ///     cfg.set_scale(ScaleMode::Adaptive { hint_diameter_px: None });
    ///     cfg.advanced.completion.enable = false;
    /// });
    /// assert!(!detector.config().advanced.completion.enable);
    /// ```
    pub fn update_config(&mut self, update: impl FnOnce(&mut DetectConfig)) {
        update(&mut self.config);
        self.config.rederive();
    }

    /// Detect markers in a grayscale image.
    ///
    /// Runs the config's scale strategy ([`DetectConfig::scale`]) and, when
    /// [`DetectConfig::self_undistort`] is set, estimates a division-model
    /// lens distortion from a baseline pass and re-runs detection with it if
    /// it helps.
    ///
    /// Returns the slim [`DetectionResult`]. Use
    /// [`detect_with_diagnostics`](Self::detect_with_diagnostics) to also obtain
    /// per-marker algorithm internals and RANSAC statistics.
    ///
    /// # Errors
    ///
    /// [`DetectError::InvalidConfig`] when a config value is unusable;
    /// [`DetectError::UnsupportedMode`] when `self_undistort` is set with a
    /// multi-pass scale mode (see [`DetectError`] for the supported
    /// combinations).
    pub fn detect(&self, image: &GrayImage) -> Result<DetectionResult, DetectError> {
        Ok(self.run(image, None)?.0)
    }

    /// Detect with a custom pixel mapper (two-pass pipeline).
    ///
    /// Pass-1 runs without mapper for seed generation, pass-2 runs with mapper.
    /// Marker centers in the returned result are always image-space.
    /// Mapper-frame centers are exposed via [`DetectedMarker::center_mapped`](crate::DetectedMarker::center_mapped).
    ///
    /// # Errors
    ///
    /// [`DetectError::InvalidConfig`] when a config value is unusable;
    /// [`DetectError::UnsupportedMode`] unless the scale mode is
    /// [`ScaleMode::Fixed`]; [`DetectError::ConflictingLensModels`] when
    /// [`DetectConfig::self_undistort`] is also set.
    pub fn detect_with_mapper(
        &self,
        image: &GrayImage,
        mapper: &dyn PixelMapper,
    ) -> Result<DetectionResult, DetectError> {
        Ok(self.run(image, Some(mapper))?.0)
    }

    /// Detect markers and also return opt-in detection diagnostics.
    ///
    /// With `mapper` `None` it behaves exactly like [`detect`](Self::detect),
    /// with `Some` like [`detect_with_mapper`](Self::detect_with_mapper) —
    /// the returned [`DetectionResult`] is identical — and additionally yields
    /// a [`DetectionDiagnostics`] carrying per-marker fit/decode metrics, raw
    /// edge sample points, stage provenance, homography RANSAC statistics and
    /// stage timings (summed over every pass, tier and adaptive candidate).
    ///
    /// `diagnostics.markers` is positionally aligned 1:1 with
    /// `result.detected_markers`.
    ///
    /// # Errors
    ///
    /// As [`detect`](Self::detect) / [`detect_with_mapper`](Self::detect_with_mapper).
    pub fn detect_with_diagnostics(
        &self,
        image: &GrayImage,
        mapper: Option<&dyn PixelMapper>,
    ) -> Result<(DetectionResult, DetectionDiagnostics), DetectError> {
        self.run(image, mapper)
    }

    /// [`detect_with_diagnostics`](Self::detect_with_diagnostics) (no mapper)
    /// that also returns each photometrically fitted marker's per-pixel
    /// residuals (observed minus model) with the pixel's position in marker
    /// coordinates. For studying where the intensity model fails; the result
    /// and diagnostics are identical to the plain call, which pays nothing for
    /// this. Empty unless `circle_refinement` is `Photometric`. `study`
    /// feature only; not part of the stable API.
    #[cfg(feature = "study")]
    #[doc(hidden)]
    pub fn detect_with_photometric_residuals(
        &self,
        image: &GrayImage,
    ) -> Result<PhotometricResiduals, DetectError> {
        self.photometric_study(image, PhotometricStudyOptions::default(), true)
    }

    /// Run photometric estimator trials and return per-fit summaries.
    /// Set `circle_refinement` to `Photometric` to obtain fit summaries.
    #[cfg(feature = "study")]
    #[doc(hidden)]
    pub fn detect_with_photometric_study(
        &self,
        image: &GrayImage,
        options: PhotometricStudyOptions,
    ) -> Result<PhotometricResiduals, DetectError> {
        self.photometric_study(image, options, false)
    }

    #[cfg(feature = "study")]
    fn photometric_study(
        &self,
        image: &GrayImage,
        options: PhotometricStudyOptions,
        pixels: bool,
    ) -> Result<PhotometricResiduals, DetectError> {
        let mut sink = StudySink {
            options,
            pixels,
            rows: Vec::new(),
        };
        let flow = self.flow(None)?;
        let (result, diagnostics) = self.finish(pipeline::detect_collecting_residuals(
            image,
            &self.config,
            flow,
            &mut sink,
        ));
        Ok((result, diagnostics, sink.rows))
    }

    /// Generate pass-1 center proposals in image coordinates.
    ///
    /// This exposes the detector-backed proposal seeds used by single-pass
    /// detection after spacing-aware post-NMS suppression.
    ///
    /// # Errors
    ///
    /// [`DetectError::InvalidConfig`] when a config value is unusable;
    /// [`DetectError::UnsupportedMode`] unless the scale mode is
    /// [`ScaleMode::Fixed`]: the multi-pass modes have no single proposal
    /// pass.
    pub fn propose(&self, image: &GrayImage) -> Result<Vec<Proposal>, DetectError> {
        self.check_proposal_mode()?;
        Ok(pipeline::proposal_seeds_for_config(image, &self.config))
    }

    /// Generate pass-1 proposals with the vote heatmap in image coordinates.
    ///
    /// The returned heatmap is the post-Gaussian-smoothed vote map used
    /// for thresholding and non-maximum suppression in the proposal stage.
    /// When proposal downscaling is enabled, the heatmap is resampled back into
    /// the original image frame together with the returned proposals.
    ///
    /// # Errors
    ///
    /// As [`propose`](Self::propose).
    pub fn propose_with_heatmap(&self, image: &GrayImage) -> Result<ProposalResult, DetectError> {
        self.check_proposal_mode()?;
        Ok(pipeline::proposal_result_for_config(image, &self.config))
    }

    /// The config is valid and has the one scale prior a proposal pass needs.
    fn check_proposal_mode(&self) -> Result<(), DetectError> {
        self.config.validate()?;
        match self.config.scale() {
            ScaleMode::Fixed(_) => Ok(()),
            scale => Err(DetectError::UnsupportedMode {
                scale: scale.name(),
                request: "proposal generation",
            }),
        }
    }

    /// Run the flow the config and `mapper` select.
    fn run(
        &self,
        image: &GrayImage,
        mapper: Option<&dyn PixelMapper>,
    ) -> Result<(DetectionResult, DetectionDiagnostics), DetectError> {
        let flow = self.flow(mapper)?;
        Ok(self.finish(pipeline::detect(image, &self.config, flow)))
    }

    /// Validate the config, then resolve its scale mode and self-undistort setting, with the
    /// caller's mapper, into the one pipeline flow they select — or the
    /// error saying why the combination is not implemented.
    fn flow<'a>(&'a self, mapper: Option<&'a dyn PixelMapper>) -> Result<Flow<'a>, DetectError> {
        self.config.validate()?;
        let self_undistort = self.config.self_undistort.as_ref();
        if mapper.is_some() && self_undistort.is_some() {
            return Err(DetectError::ConflictingLensModels);
        }
        let unsupported = |scale: &ScaleMode, request| DetectError::UnsupportedMode {
            scale: scale.name(),
            request,
        };
        match (self.config.scale(), mapper, self_undistort) {
            (ScaleMode::Fixed(_), None, None) => Ok(Flow::SinglePass),
            (ScaleMode::Fixed(_), Some(mapper), None) => Ok(Flow::Mapper(mapper)),
            (ScaleMode::Fixed(_), None, Some(su)) => Ok(Flow::SelfUndistort(su)),
            (ScaleMode::Adaptive { hint_diameter_px }, None, None) => {
                Ok(Flow::Adaptive(*hint_diameter_px))
            }
            (ScaleMode::Tiers { tiers }, None, None) => Ok(Flow::Tiers(tiers)),
            (scale, Some(_), _) => Err(unsupported(scale, "a pixel mapper")),
            (scale, None, Some(_)) => Err(unsupported(scale, "self-undistort")),
        }
    }

    /// Convert a finished pipeline result into the public result and
    /// diagnostics; [`PipelineResult::split`](pipeline::PipelineResult::split)
    /// judges board completeness against the target.
    fn finish(
        &self,
        pipeline: pipeline::PipelineResult,
    ) -> (DetectionResult, DetectionDiagnostics) {
        pipeline.split(self.config.target().n_cells())
    }
}

/// Generate pass-1 center proposals using target geometry and an explicit
/// marker-scale prior.
///
/// # Errors
///
/// [`ConfigError`] when `marker_scale` is not a usable range.
pub fn propose_with_marker_scale(
    image: &GrayImage,
    target: &TargetLayout,
    marker_scale: MarkerScalePrior,
) -> Result<Vec<Proposal>, ConfigError> {
    marker_scale.validate("marker_scale.")?;
    let config = derive_proposal_config(target, marker_scale, &ProposalConfig::default());
    find_ellipse_centers(image, &config)
}

/// Generate pass-1 proposals with heatmap using target geometry and an
/// explicit marker-scale prior.
///
/// # Errors
///
/// As [`propose_with_marker_scale`].
pub fn propose_with_heatmap_and_marker_scale(
    image: &GrayImage,
    target: &TargetLayout,
    marker_scale: MarkerScalePrior,
) -> Result<ProposalResult, ConfigError> {
    marker_scale.validate("marker_scale.")?;
    let config = derive_proposal_config(target, marker_scale, &ProposalConfig::default());
    find_ellipse_centers_with_heatmap(image, &config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::config::ScaleTiers;
    use crate::pixelmap::PixelMapper;

    struct IdentityMapper;

    impl PixelMapper for IdentityMapper {
        fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some(image_xy)
        }

        fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some(working_xy)
        }
    }

    #[test]
    fn detector_basic_detect() {
        let det = Detector::with_config(DetectConfig::from_target(TargetLayout::default_hex()));
        let img = GrayImage::new(200, 200);
        let result = det.detect(&img).expect("hex coded target is supported");
        assert!(result.detected_markers.is_empty());
        assert_eq!(result.homography_frame, crate::DetectionFrame::Image);
        assert!(result.self_undistort.is_none());
    }

    fn self_undistort_any() -> Option<crate::config::SelfUndistortConfig> {
        Some(crate::config::SelfUndistortConfig {
            min_markers: 0,
            ..crate::config::SelfUndistortConfig::default()
        })
    }

    #[test]
    fn detector_detect_honors_self_undistort() {
        let mut cfg = DetectConfig::from_target(TargetLayout::default_hex());
        cfg.self_undistort = self_undistort_any();
        let det = Detector::with_config(cfg);
        let img = GrayImage::new(200, 200);
        let result = det.detect(&img).expect("hex coded target is supported");
        assert!(result.self_undistort.is_some());
        let (rich, _) = det.detect_with_diagnostics(&img, None).expect("supported");
        assert!(rich.self_undistort.is_some());
    }

    #[test]
    fn detector_mapper_runs_the_two_pass_pipeline() {
        let det = Detector::new(TargetLayout::default_hex());
        let img = GrayImage::new(200, 200);
        let mapper = IdentityMapper;
        let result = det.detect_with_mapper(&img, &mapper).expect("supported");
        assert_eq!(result.homography_frame, crate::DetectionFrame::Working);
        assert!(result.self_undistort.is_none());
        let (rich, _) = det
            .detect_with_diagnostics(&img, Some(&mapper))
            .expect("supported");
        assert_eq!(rich.homography_frame, crate::DetectionFrame::Working);
    }

    /// Every combination the pipeline does not implement is a typed error
    /// from every entry point that can ask for it, never a silently ignored
    /// setting.
    #[test]
    fn unsupported_mode_combinations_are_typed_errors() {
        let img = GrayImage::new(64, 64);
        let mapper = IdentityMapper;
        let multi_pass = [
            ScaleMode::Adaptive {
                hint_diameter_px: None,
            },
            ScaleMode::Adaptive {
                hint_diameter_px: Some(32.0),
            },
            ScaleMode::Tiers {
                tiers: ScaleTiers::two_tier_standard(),
            },
        ];
        for scale in multi_pass {
            let name = scale.name();
            let mut det = Detector::with_config(
                DetectConfig::from_target(TargetLayout::default_hex()).with_scale(scale),
            );
            let with_mapper = DetectError::UnsupportedMode {
                scale: name,
                request: "a pixel mapper",
            };
            assert_eq!(
                det.detect_with_mapper(&img, &mapper).unwrap_err(),
                with_mapper
            );
            assert_eq!(
                det.detect_with_diagnostics(&img, Some(&mapper))
                    .unwrap_err(),
                with_mapper
            );

            det.update_config(|cfg| cfg.self_undistort = self_undistort_any());
            let with_su = DetectError::UnsupportedMode {
                scale: name,
                request: "self-undistort",
            };
            assert_eq!(det.detect(&img).unwrap_err(), with_su);
            assert_eq!(
                det.detect_with_diagnostics(&img, None).unwrap_err(),
                with_su
            );
            assert_eq!(
                det.detect_with_mapper(&img, &mapper).unwrap_err(),
                DetectError::ConflictingLensModels
            );
            assert!(with_su.to_string().contains("`fixed` scale mode"));
        }

        let mut det = Detector::new(TargetLayout::default_hex());
        det.update_config(|cfg| cfg.self_undistort = self_undistort_any());
        assert_eq!(
            det.detect_with_mapper(&img, &mapper).unwrap_err(),
            DetectError::ConflictingLensModels
        );
        assert_eq!(
            det.detect_with_diagnostics(&img, Some(&mapper))
                .unwrap_err(),
            DetectError::ConflictingLensModels
        );
    }

    #[test]
    fn detector_update_config() {
        let mut det = Detector::with_config(DetectConfig::from_target(TargetLayout::default_hex()));
        det.update_config(|cfg| cfg.advanced.completion.enable = false);
        assert!(!det.config().advanced.completion.enable);
    }

    /// A sub-config replaced wholesale carries its own (default) values in
    /// the derived fields; every way into a `Detector` re-derives them.
    #[test]
    fn replaced_sub_configs_are_rederived_on_entry() {
        use crate::config::{DecodeConfig, MarkerSpecConfig};
        use crate::proposal::ProposalConfig;

        let reference = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::fixed_diameter_px(32.0));
        let derived = |cfg: &DetectConfig| {
            (
                cfg.advanced.decode.code_band_ratio,
                cfg.advanced.marker_spec.r_inner_expected,
                cfg.advanced.proposal.r_min,
                cfg.advanced.proposal.r_max,
                cfg.advanced.proposal.min_distance,
            )
        };
        let mut cfg = reference.clone();
        cfg.advanced.decode = DecodeConfig::default();
        cfg.advanced.marker_spec = MarkerSpecConfig::default();
        cfg.advanced.proposal = ProposalConfig::new(1.0, 2.0, 3.0);
        assert_ne!(
            cfg.advanced.decode.code_band_ratio, reference.advanced.decode.code_band_ratio,
            "the default must differ for the test to mean anything"
        );

        let mut det = Detector::with_config(cfg);
        assert_eq!(derived(det.config()), derived(&reference));

        det.update_config(|cfg| cfg.advanced.decode = DecodeConfig::default());
        assert_eq!(derived(det.config()), derived(&reference));
    }

    fn draw_ring_image(
        w: u32,
        h: u32,
        center: [f32; 2],
        outer_radius: f32,
        inner_radius: f32,
    ) -> GrayImage {
        crate::test_utils::draw_ring_image(w, h, center, outer_radius, inner_radius, 30, 220)
    }

    /// A value detection cannot use is an error from every entry point,
    /// never an empty result or a silently replaced value.
    #[test]
    fn invalid_config_is_reported_by_every_entry_point() {
        type Edit = fn(&mut DetectConfig);
        let cases: [(&str, Edit); 12] = [
            ("min_confidence", |c| c.min_confidence = f32::NAN),
            ("min_confidence", |c| c.min_confidence = 1.5),
            ("advanced.proposal.grad_threshold", |c| {
                c.advanced.proposal.grad_threshold = -0.1;
            }),
            ("scale.tiers", |c| {
                c.set_scale(ScaleMode::Tiers {
                    tiers: ScaleTiers::new(vec![]),
                });
            }),
            ("scale.tiers[1].prior.diameter_max_px", |c| {
                c.set_scale(ScaleMode::Tiers {
                    tiers: ScaleTiers::new(vec![
                        crate::ScaleTier::new(14.0, 42.0),
                        crate::ScaleTier::new(36.0, f32::NAN),
                    ]),
                });
            }),
            ("scale.diameter_min_px", |c| {
                c.set_scale(ScaleMode::Fixed(MarkerScalePrior::new(f32::NAN, 66.0)));
            }),
            ("scale.diameter_min_px", |c| {
                c.set_scale(ScaleMode::Fixed(MarkerScalePrior::new(66.0, 14.0)));
            }),
            ("scale.diameter_min_px", |c| {
                c.set_scale(ScaleMode::fixed_diameter_px(1.0e9));
            }),
            ("scale.hint_diameter_px", |c| {
                c.set_scale(ScaleMode::Adaptive {
                    hint_diameter_px: Some(0.0),
                });
            }),
            ("advanced.edge_sample.n_rays", |c| {
                c.advanced.edge_sample.n_rays = usize::MAX;
            }),
            ("advanced.outer_fit.ransac.max_iters", |c| {
                c.advanced.outer_fit.ransac.max_iters = usize::MAX;
            }),
            ("self_undistort.lambda_range[0]", |c| {
                c.self_undistort = self_undistort_any();
                if let Some(su) = &mut c.self_undistort {
                    su.lambda_range = [1.0e-7, -1.0e-7];
                }
            }),
        ];
        let img = GrayImage::new(64, 64);
        for (field, edit) in cases {
            let mut detector = Detector::new(TargetLayout::default_hex());
            detector.update_config(edit);
            let expected = detector.config().validate().expect_err(field);
            assert!(
                expected.to_string().starts_with(&format!("`{field}`")),
                "{expected}"
            );
            let errors = [
                detector.detect(&img).unwrap_err(),
                detector
                    .detect_with_mapper(&img, &IdentityMapper)
                    .unwrap_err(),
                detector.detect_with_diagnostics(&img, None).unwrap_err(),
                detector.propose(&img).unwrap_err(),
                detector.propose_with_heatmap(&img).unwrap_err(),
            ];
            for error in errors {
                // `Debug` text: a NaN payload never equals itself.
                assert_eq!(
                    format!("{error:?}"),
                    format!("{:?}", DetectError::InvalidConfig(expected.clone()))
                );
            }
        }
    }

    /// An infinite threshold switches a gate off and is legal.
    #[test]
    fn infinite_thresholds_are_legal() {
        let mut config = DetectConfig::from_target(TargetLayout::default_hex());
        config.advanced.inner_fit.max_rms_residual = f64::INFINITY;
        config.advanced.completion.reproj_gate_px = f32::INFINITY;
        config.advanced.max_aspect_ratio = f64::INFINITY;
        config.advanced.inner_fit.min_points = usize::MAX;
        assert_eq!(config.validate(), Ok(()));
        config.advanced.completion.reproj_gate_px = f32::NEG_INFINITY;
        assert!(config.validate().is_err());
    }

    /// Every usable scale prior derives usable proposal radii, on dense and
    /// widely spaced targets alike, and a ring of the expected size is found.
    #[test]
    fn valid_priors_derive_valid_proposal_radii() {
        let img = draw_ring_image(128, 128, [64.0, 64.0], 16.0, 8.0);
        for spacing_mm in [2.05, 3.0, 5.0, 6.0, 10.0, 40.0] {
            let origin_dots = crate::OriginDots::None;
            let target = TargetLayout::plain_hex(spacing_mm, 5, 5, 1.0, 0.6, origin_dots).unwrap();
            for (d_min, d_max) in [(4.0, 4.0), (32.0, 32.0), (14.0, 66.0), (4096.0, 4096.0)] {
                let prior = MarkerScalePrior::new(d_min, d_max);
                let config =
                    DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Fixed(prior));
                assert_eq!(config.validate(), Ok(()), "{spacing_mm} mm, {prior:?}");
            }
            let prior = MarkerScalePrior::from_nominal_diameter_px(32.0);
            let proposals = propose_with_marker_scale(&img, &target, prior).unwrap();
            assert!(
                proposals
                    .iter()
                    .any(|p| (p.x - 64.0).hypot(p.y - 64.0) < 2.0),
                "{spacing_mm} mm: {proposals:?}"
            );
        }
    }

    /// The proposal stage runs one pass at one scale prior.
    #[test]
    fn proposals_need_the_fixed_scale_mode() {
        let img = GrayImage::new(64, 64);
        for scale in [
            ScaleMode::Adaptive {
                hint_diameter_px: None,
            },
            ScaleMode::Tiers {
                tiers: ScaleTiers::two_tier_standard(),
            },
        ] {
            let expected = DetectError::UnsupportedMode {
                scale: scale.name(),
                request: "proposal generation",
            };
            let detector = Detector::with_config(
                DetectConfig::from_target(TargetLayout::default_hex()).with_scale(scale),
            );
            assert_eq!(detector.propose(&img), Err(expected.clone()));
            assert_eq!(detector.propose_with_heatmap(&img), Err(expected));
        }
    }

    /// The standalone proposal functions apply the detector's rules.
    #[test]
    fn standalone_proposals_reject_invalid_configs() {
        let img = GrayImage::new(64, 64);
        for config in [
            ProposalConfig::new(f32::NAN, 10.0, 5.0),
            ProposalConfig::new(10.0, 5.0, 5.0),
            ProposalConfig::new(3.0, 1.0e9, 5.0),
            ProposalConfig::new(3.0, 10.0, -1.0),
        ] {
            assert!(find_ellipse_centers(&img, &config).is_err(), "{config:?}");
            assert!(find_ellipse_centers_with_heatmap(&img, &config).is_err());
        }
        let target = TargetLayout::default_hex();
        let reversed = MarkerScalePrior::new(60.0, 20.0);
        let error = propose_with_marker_scale(&img, &target, reversed).unwrap_err();
        assert_eq!(
            error.to_string(),
            "`marker_scale.diameter_min_px` (60) must not exceed \
             `marker_scale.diameter_max_px` (20)"
        );
        assert!(propose_with_heatmap_and_marker_scale(&img, &target, reversed).is_err());
    }

    #[test]
    fn detector_propose_is_deterministic() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex());
        let det = Detector::with_config(cfg);
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);

        let p1 = det.propose(&img).expect("fixed scale");
        let p2 = det.propose(&img).expect("fixed scale");

        assert!(!p1.is_empty(), "expected at least one proposal");
        assert_eq!(p1.len(), p2.len(), "proposal counts should match");
        for (a, b) in p1.iter().zip(p2.iter()) {
            assert_eq!(a.x.to_bits(), b.x.to_bits());
            assert_eq!(a.y.to_bits(), b.y.to_bits());
            assert_eq!(a.score.to_bits(), b.score.to_bits());
        }
    }

    #[test]
    fn detect_with_diagnostics_result_matches_detect_and_is_aligned() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex());
        let detector = Detector::with_config(cfg);
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);

        let plain = detector.detect(&img).expect("supported");
        let (rich, diagnostics) = detector
            .detect_with_diagnostics(&img, None)
            .expect("supported");

        // detect() must return the exact same slim result as detect_with_diagnostics().
        assert_eq!(plain.detected_markers.len(), rich.detected_markers.len());
        assert_eq!(plain.image_size, rich.image_size);
        assert_eq!(plain.homography_frame, rich.homography_frame);
        for (a, b) in plain
            .detected_markers
            .iter()
            .zip(rich.detected_markers.iter())
        {
            assert_eq!(a.id, b.id);
            assert_eq!(a.center, b.center);
            assert_eq!(a.confidence.to_bits(), b.confidence.to_bits());
        }

        // Diagnostics markers are positionally aligned 1:1 with detected markers.
        assert_eq!(diagnostics.markers.len(), rich.detected_markers.len());
    }

    #[test]
    fn detect_with_diagnostics_populates_single_pass_timings() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex());
        let detector = Detector::with_config(cfg);
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);

        let (_result, diagnostics) = detector
            .detect_with_diagnostics(&img, None)
            .expect("supported");
        let timings = diagnostics
            .timings
            .expect("single-pass detection surfaces stage timings");

        // Each stage is non-negative and the end-to-end total is at least as
        // large as any single stage it contains.
        assert!(timings.proposal_ms >= 0.0);
        assert!(timings.fit_decode_ms >= 0.0);
        assert!(timings.finalize_ms >= 0.0);
        assert!(timings.total_ms >= timings.proposal_ms);
        assert!(timings.total_ms >= timings.fit_decode_ms);
        assert!(timings.total_ms >= timings.finalize_ms);
    }

    /// A two-pass call reports both passes: the proposal stage runs in the
    /// first one only, so its time shows the first pass is counted, and the
    /// passes run one after another, so the stages fit in the total.
    #[test]
    fn two_pass_detection_reports_the_time_of_both_passes() {
        let img = draw_ring_image(256, 256, [128.0, 128.0], 24.0, 12.0);
        let detector = Detector::new(TargetLayout::default_hex());
        let mut su_config = DetectConfig::from_target(TargetLayout::default_hex());
        su_config.self_undistort = self_undistort_any();
        let self_undistort = Detector::with_config(su_config);
        let mapper = IdentityMapper;
        let runs = [
            (
                "mapper",
                detector.detect_with_diagnostics(&img, Some(&mapper)),
            ),
            (
                "self-undistort",
                self_undistort.detect_with_diagnostics(&img, None),
            ),
        ];
        for (name, run) in runs {
            let t = run.expect("supported").1.timings.expect("timings");
            assert!(t.proposal_ms > 0.0, "{name}: {t:?}");
            let stages = t.proposal_ms + t.fit_decode_ms + t.finalize_ms + t.photometric_ms;
            assert!(t.total_ms >= stages, "{name}: {t:?}");
        }
    }

    /// Multi-scale and adaptive detection surface timings too: stages summed
    /// over tiers/candidates, wall-clock total, and a photometric stage that
    /// is exactly zero unless the method asks for it. The summed stages are
    /// not compared with the wall-clock total: with the `parallel` feature
    /// tiers and candidates overlap, so their sum may exceed it.
    #[test]
    fn multiscale_and_adaptive_populate_timings() {
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);
        let modes = [
            ScaleMode::Tiers {
                tiers: ScaleTiers::two_tier_standard(),
            },
            ScaleMode::Adaptive {
                hint_diameter_px: None,
            },
        ];

        for photometric in [false, true] {
            for scale in modes.clone() {
                let mut config =
                    DetectConfig::from_target(TargetLayout::default_hex()).with_scale(scale);
                config.circle_refinement = if photometric {
                    crate::CircleRefinementMethod::Photometric
                } else {
                    crate::CircleRefinementMethod::ProjectiveCenter
                };
                let detector = Detector::with_config(config);
                assert!(detector.detect(&img).is_ok());
                let timings = detector
                    .detect_with_diagnostics(&img, None)
                    .expect("supported")
                    .1
                    .timings;
                let t = timings.expect("multi-scale entry points surface timings");
                // Invariants only. A stage that runs on (nearly) nothing can
                // legitimately measure 0.0 within the clock's resolution
                // (~40 ns ticks on macOS), and this marker-free image gives
                // the photometric stage nothing to do, so no stage time is
                // asserted strictly positive. That the stage ran exactly once
                // per call is checked in `pipeline::run`'s tests.
                let stages = [
                    t.proposal_ms,
                    t.fit_decode_ms,
                    t.finalize_ms,
                    t.photometric_ms,
                ];
                assert!(
                    stages.iter().all(|ms| ms.is_finite() && *ms >= 0.0),
                    "{t:?}"
                );
                assert!(t.total_ms.is_finite() && t.total_ms > 0.0, "{t:?}");
                assert!(t.total_ms + 1e-6 >= t.photometric_ms, "{t:?}");
                if !photometric {
                    assert_eq!(t.photometric_ms, 0.0, "{t:?}");
                }
            }
        }
    }

    #[test]
    fn detector_proposal_methods_consistent() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex());
        let detector = Detector::with_config(cfg);
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);

        let proposals = detector.propose(&img).expect("fixed scale");
        let result = detector.propose_with_heatmap(&img).expect("fixed scale");

        assert_eq!(proposals, result.proposals);
        assert_eq!(
            result.heatmap.len(),
            img.width() as usize * img.height() as usize
        );
    }

    #[test]
    fn size_aware_free_proposal_apis_match_detector_with_marker_hint() {
        let board = TargetLayout::default_hex();
        let detector = Detector::with_config(
            DetectConfig::from_target(board.clone()).with_scale(ScaleMode::fixed_diameter_px(32.0)),
        );
        let img = draw_ring_image(128, 128, [64.0, 64.0], 24.0, 12.0);

        let free = propose_with_marker_scale(
            &img,
            &board,
            MarkerScalePrior::from_nominal_diameter_px(32.0),
        )
        .expect("valid prior");
        let detector_out = detector.propose(&img).expect("fixed scale");
        assert_eq!(free, detector_out);

        let free_diag = propose_with_heatmap_and_marker_scale(
            &img,
            &board,
            MarkerScalePrior::from_nominal_diameter_px(32.0),
        )
        .expect("valid prior");
        let detector_diag = detector.propose_with_heatmap(&img).expect("fixed scale");
        assert_eq!(free_diag.proposals, detector_diag.proposals);
        assert_eq!(free_diag.heatmap, detector_diag.heatmap);
    }

    #[test]
    fn plain_rect_target_detects_without_error() {
        // Every built-in lattice × coding combination runs the pipeline
        // end-to-end. An empty image simply yields an empty result.
        let det = Detector::new(TargetLayout::rect_24x24());
        let img = GrayImage::new(64, 64);
        let result = det.detect(&img).expect("plain rect target must detect");
        assert!(result.detected_markers.is_empty());
        assert!(result.board_frame.is_none(), "nothing labeled ⇒ no frame");
        let tiers =
            DetectConfig::from_target(TargetLayout::rect_24x24()).with_scale(ScaleMode::Tiers {
                tiers: ScaleTiers::single(MarkerScalePrior::default()),
            });
        assert!(Detector::with_config(tiers).detect(&img).is_ok());
    }

    #[test]
    fn detector_proposal_apis_honor_proposal_downscale() {
        let mut cfg = DetectConfig::from_target(TargetLayout::default_hex());
        cfg.advanced.proposal_downscale = crate::config::ProposalDownscale::Factor(4);
        let detector = Detector::with_config(cfg.clone());
        let img = draw_ring_image(101, 98, [50.0, 49.0], 20.0, 10.0);

        let proposals = detector.propose(&img).expect("fixed scale");
        let result = detector.propose_with_heatmap(&img).expect("fixed scale");
        let expected = pipeline::proposal_result_for_config(&img, &cfg);

        assert_eq!(proposals, expected.proposals);
        assert_eq!(result, expected);
        assert_eq!(result.image_size, [101, 98]);
        assert_eq!(result.heatmap.len(), 101 * 98);
    }
}
