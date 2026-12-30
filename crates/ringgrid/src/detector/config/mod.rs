//! Detection configuration: top-level [`DetectConfig`] / [`AdvancedDetectConfig`]
//! plus per-stage and scale-prior config types in submodules.

mod fit;
mod scale;
mod stages;

pub use fit::{InnerFitConfig, OuterFitConfig};
pub use scale::{
    CircleRefinementMethod, MarkerScalePrior, ProposalDownscale, ScaleMode, ScaleTier, ScaleTiers,
};
pub use stages::{
    CompletionConfig, IdCorrectionConfig, InnerAsOuterRecoveryConfig, PhotometricConfig,
    ProjectiveCenterConfig, SeedProposalConfig,
};

use crate::conic::RansacConfig;
use crate::marker::{DecodeConfig, MarkerSpecConfig};
use crate::pixelmap::SelfUndistortConfig;
use crate::ring::{EdgeSampleConfig, OuterEstimationConfig};
use crate::target::{MarkerCoding, TargetLayout};
use crate::validation::{ConfigError, check_fraction, check_range, check_threshold};

use crate::proposal::ProposalConfig;

fn proposal_spacing_ratio_for_target(target: &TargetLayout) -> f32 {
    let outer_diameter_mm = 2.0 * target.ring().outer_radius_mm;
    if !(outer_diameter_mm.is_finite() && outer_diameter_mm > 0.0) {
        return 1.0;
    }

    let spacing_mm = target.min_center_spacing_mm();
    if !(spacing_mm.is_finite() && spacing_mm > 0.0) {
        return 1.0;
    }

    spacing_mm / outer_diameter_mm
}

pub(crate) fn derive_proposal_config(
    target: &TargetLayout,
    marker_scale: MarkerScalePrior,
    base: &ProposalConfig,
) -> ProposalConfig {
    let [d_min, d_max] = marker_scale.diameter_range_px();
    let outer_radius_max_px = d_max * 0.5;
    let spacing_ratio = proposal_spacing_ratio_for_target(target);
    let spacing_min_px = spacing_ratio * d_min;
    let spacing_max_px = spacing_ratio * d_max;

    let nms_radius = (0.16 * d_min).max(4.0);

    let mut proposal = base.clone();
    // The radii grow with the spacing, but on a target with wide gaps the
    // smallest one must stay below the smallest ring's own radius.
    proposal.r_min = (0.15 * spacing_min_px).min(0.35 * d_min).max(2.0);
    proposal.r_max = (0.45 * spacing_max_px)
        .min(1.35 * outer_radius_max_px)
        .max(proposal.r_min);
    proposal.min_distance = nms_radius.max(0.85 * spacing_min_px);

    proposal
}

/// Advanced per-stage tuning parameters for the detection pipeline.
///
/// These fields control the internal behavior of individual pipeline stages
/// (proposal generation, edge sampling, ellipse fitting, decoding, ID
/// correction, completion). Most users never need to touch them — the
/// [`DetectConfig`] constructors derive sensible scale-dependent values.
/// Override individual fields for fine-grained tuning of difficult scenes.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "schemars",
    schemars(
        title = "advanced detector configuration",
        description = "Per-stage tuning parameters of the detection pipeline (proposals, edge sampling, ellipse fitting, decoding, ID correction, completion). Most users never need to change them; several defaults are derived from the target layout and `scale`, see the top-level description."
    )
)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct AdvancedDetectConfig {
    /// Outer edge estimation configuration (anchored on the scale prior).
    pub outer_estimation: OuterEstimationConfig,
    /// Proposal generation configuration.
    pub proposal: ProposalConfig,
    /// Seed-injection controls for multi-pass proposal generation.
    pub seed_proposals: SeedProposalConfig,
    /// Radial edge sampling configuration.
    pub edge_sample: EdgeSampleConfig,
    /// Marker decode configuration.
    pub decode: DecodeConfig,
    /// Marker geometry specification and estimator controls.
    pub marker_spec: MarkerSpecConfig,
    /// Robust inner ellipse fitting controls shared across pipeline stages.
    pub inner_fit: InnerFitConfig,
    /// Robust outer ellipse fitting controls shared across pipeline stages.
    pub outer_fit: OuterFitConfig,
    /// Projective-center recovery controls.
    pub projective_center: ProjectiveCenterConfig,
    /// Photometric centre refinement controls.
    pub photometric: PhotometricConfig,
    /// Homography-guided completion controls.
    pub completion: CompletionConfig,
    /// Minimum semi-axis for a valid outer ellipse.
    /// Derived from the scale prior by [`DetectConfig::set_scale`]; not settable.
    #[serde(skip)]
    pub(crate) min_semi_axis: f64,
    /// Maximum semi-axis for a valid outer ellipse.
    /// Derived from the scale prior by [`DetectConfig::set_scale`]; not settable.
    #[serde(skip)]
    pub(crate) max_semi_axis: f64,
    /// Maximum major/minor axis ratio (`a/b`, dimensionless) of a valid outer ellipse; fits above it are rejected.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1.0)))]
    pub max_aspect_ratio: f64,
    /// Non-maximum-suppression radius (pixels) used to merge duplicate final markers.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub dedup_radius: f64,
    /// Enable global homography filtering (requires board spec).
    pub use_global_filter: bool,
    /// Final precision-first geometric verification gate.
    ///
    /// After the final homography, each labeled marker is checked against its
    /// final-H reprojection residual (a gross-blunder backstop) and, through
    /// its deviation from that homography, against the midpoint of its
    /// lattice neighbors' deviations (a second difference, so perspective
    /// cancels and lens distortion only bends it). Both thresholds adapt to
    /// the observed inlier residual distribution, so the gate stays
    /// recall-safe on clean and lens-distorted boards alike. Markers the
    /// lattice judges geometrically inconsistent are removed, so only trusted
    /// board correspondences reach the output. With photometric refinement the
    /// gate runs after the photometric stage, on the refined centres.
    ///
    /// Disable (`false`) to keep every decoded marker and apply your own
    /// filtering. Default: `true`.
    pub geometric_verify: bool,
    /// RANSAC homography configuration.
    #[serde(deserialize_with = "homography_ransac")]
    pub ransac_homography: RansacConfig,
    /// Structural ID verification and correction using hex neighborhood
    /// consensus; runs only in the decode-anchored fallback (no grid labeled
    /// and anchored), hex coded targets only.
    pub id_correction: IdCorrectionConfig,
    /// Automatic recovery for markers where the inner edge was incorrectly
    /// fitted as the outer ellipse.
    pub inner_as_outer_recovery: InnerAsOuterRecoveryConfig,
    /// Optional image downscaling before proposal generation.
    ///
    /// When markers are large, running proposals on a smaller image is much
    /// faster while proposal coordinates are approximate anyway (downstream
    /// stages refine at full resolution). Default: `Off`.
    pub proposal_downscale: ProposalDownscale,
}

/// Reads `ransac_homography` onto the section's own defaults.
fn homography_ransac<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<RansacConfig, D::Error> {
    RansacConfig::deserialize_onto(
        deserializer,
        AdvancedDetectConfig::default().ransac_homography,
    )
}

impl Default for AdvancedDetectConfig {
    fn default() -> Self {
        Self {
            outer_estimation: OuterEstimationConfig::default(),
            proposal: ProposalConfig::default(),
            seed_proposals: SeedProposalConfig::default(),
            edge_sample: EdgeSampleConfig::default(),
            decode: DecodeConfig::default(),
            marker_spec: MarkerSpecConfig::default(),
            inner_fit: InnerFitConfig::default(),
            outer_fit: OuterFitConfig::default(),
            projective_center: ProjectiveCenterConfig::default(),
            photometric: PhotometricConfig::default(),
            completion: CompletionConfig::default(),
            min_semi_axis: 3.0,
            max_semi_axis: 15.0,
            max_aspect_ratio: 3.0,
            dedup_radius: 6.0,
            use_global_filter: true,
            geometric_verify: true,
            ransac_homography: RansacConfig {
                max_iters: 2000,
                inlier_threshold: 5.0,
                min_inliers: 6,
                seed: 0,
            },
            id_correction: IdCorrectionConfig::default(),
            inner_as_outer_recovery: InnerAsOuterRecoveryConfig::default(),
            proposal_downscale: ProposalDownscale::default(),
        }
    }
}

impl AdvancedDetectConfig {
    /// Check every section; `path` prefixes the names in errors.
    fn validate(&self, path: &str) -> Result<(), ConfigError> {
        let section = |name: &str| format!("{path}{name}.");
        self.outer_estimation
            .validate(&section("outer_estimation"))?;
        self.proposal.validate(&section("proposal"))?;
        self.edge_sample.validate(&section("edge_sample"))?;
        self.decode.validate(&section("decode"))?;
        self.marker_spec.validate(&section("marker_spec"))?;
        self.inner_fit.validate(&section("inner_fit"))?;
        self.outer_fit.validate(&section("outer_fit"))?;
        self.projective_center
            .validate(&section("projective_center"))?;
        self.photometric.validate(&section("photometric"))?;
        self.completion.validate(&section("completion"))?;
        check_range(
            path,
            "max_aspect_ratio",
            self.max_aspect_ratio,
            1.0,
            f64::INFINITY,
        )?;
        check_threshold(path, "dedup_radius", self.dedup_radius)?;
        self.ransac_homography
            .validate(&section("ransac_homography"))?;
        self.id_correction.validate(&section("id_correction"))?;
        self.inner_as_outer_recovery
            .validate(&section("inner_as_outer_recovery"))?;
        self.proposal_downscale.validate(path)
    }
}

/// Top-level detection configuration.
///
/// Holds the durable user choices that shape detection: target layout, scale
/// strategy ([`ScaleMode`]), center-refinement method, and self-undistort
/// policy. All per-stage tuning lives under [`AdvancedDetectConfig`] in the
/// `advanced` field. Every [`Detector`](crate::Detector) entry point honours
/// every field; a combination the pipeline does not implement is rejected
/// with [`DetectError::UnsupportedMode`](crate::DetectError::UnsupportedMode),
/// never ignored.
///
/// Build one with [`DetectConfig::from_target`] (fixed default scale prior)
/// and select the scale strategy with [`DetectConfig::with_scale`] /
/// [`DetectConfig::set_scale`]:
///
/// ```
/// use ringgrid::{DetectConfig, ScaleMode, TargetLayout};
///
/// let config = DetectConfig::from_target(TargetLayout::default_hex())
///     .with_scale(ScaleMode::fixed_diameter_px(32.0));
/// assert_eq!(config.scale(), &ScaleMode::fixed_diameter_px(32.0));
/// ```
///
/// These derive the scale-dependent parameters (proposal radii, edge search
/// windows, validation bounds) from the target geometry and scale prior.
/// Individual fields can be tuned after construction.
///
/// The scale- and target-derived parameters (proposal radii, edge-sampling
/// range, outer search window, expected inner-radius and code-band ratios,
/// ellipse bounds) are not writable: they are re-derived whenever the target
/// ([`DetectConfig::with_target`]) or the scale ([`DetectConfig::set_scale`])
/// changes. They are serialized (read-only, for inspection), and
/// deserialization ignores them and derives them again.
///
/// A `DetectConfig` deserialized from JSON has the default target layout (the
/// target is not serialized) and parameters derived for it. Call
/// [`DetectConfig::with_target`] to attach the real target layout and
/// re-derive all scale- and geometry-coupled parameters. Unknown keys are
/// rejected at every level.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[cfg_attr(
    feature = "schemars",
    schemars(
        title = "ringgrid detector configuration",
        description = "Detector configuration: scale strategy, center refinement, self-undistort controls and per-stage tuning under `advanced`. Every field is optional; omitted fields keep their defaults. The target layout is not part of this object. Defaults are board-dependent: scale- and geometry-coupled values (proposal radii, edge search windows, ellipse bounds, completion ROI, code-band ratio, expected inner radius, codebook profile) are derived from the target layout and the `fixed` scale prior (the default prior for the `adaptive` and `tiers` modes, whose tiers derive their own), and the defaults embedded in this schema are those of the default hex target. Use `DetectConfig::from_target` (or `default_config_json(board_json)` in the WebAssembly package) to obtain the defaults for a specific board."
    )
)]
// `remote = "Self"` turns the derived serde impls into inherent functions so
// that the trait impls below can re-derive the scale- and target-coupled
// parameters after deserializing.
#[serde(remote = "Self", default, deny_unknown_fields)]
#[non_exhaustive]
pub struct DetectConfig {
    /// Target layout: marker cell positions and geometry.
    ///
    /// Not serialized. Private so that changing it always re-derives the
    /// geometry-coupled parameters: read it with [`DetectConfig::target`],
    /// set it with [`DetectConfig::with_target`].
    #[serde(skip)]
    pub(crate) target: TargetLayout,
    /// Scale strategy: `fixed` (one pass for a marker outer-diameter range in working-frame pixels, from which the scale-dependent stage parameters are derived; the default, 14-66 px), `adaptive` (robust search for an unknown size, optionally around `hint_diameter_px`) or `tiers` (an explicit multi-scale tier set). `adaptive` and `tiers` cannot be combined with `self_undistort` or a pixel mapper.
    //
    // Private so that changing it always re-derives the scale-dependent
    // parameters: read it with `scale()`, set it with `set_scale` /
    // `with_scale`.
    scale: ScaleMode,
    /// Center-correction strategy applied after local fits are accepted: `none` keeps the outer-ellipse centers; `projective_center` (the default) recovers unbiased centers from the inner/outer conics; `photometric` runs on top of projective-center correction and fits each marker's pixels with a model of the blurred printed pattern, which is opt-in because it costs milliseconds per marker. With `photometric` the returned homography and its RANSAC statistics are refit from the refined centers.
    pub circle_refinement: CircleRefinementMethod,
    /// Minimum [`DetectedMarker::confidence`](crate::DetectedMarker::confidence) (0 to 1) of a reported marker: the one knob trading recall for centre accuracy. Applied once, to the finished result (after any refinement); markers below it are not reported and the homography is refit from those kept. `0` reports every marker that passed the detector's gates. Rings below it still serve as lattice evidence (labeling, anchoring, homography support).
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_confidence: f32,
    /// Self-undistort: when set, a division-model lens distortion is estimated from a baseline pass and, if it helps, detection re-runs with it. `null` (the default) turns it off. Requires the `fixed` scale mode and no pixel mapper.
    pub self_undistort: Option<SelfUndistortConfig>,
    /// Advanced per-stage tuning parameters.
    pub advanced: AdvancedDetectConfig,
}

impl serde::Serialize for DetectConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, serializer)
    }
}

impl<'de> serde::Deserialize<'de> for DetectConfig {
    /// Deserialize the fields, then derive the scale- and target-coupled
    /// parameters for the (default) target: any value the document carries
    /// for them is discarded.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut config = Self::deserialize(deserializer)?;
        config.rederive();
        Ok(config)
    }
}

impl DetectConfig {
    /// Build a configuration for a target layout with the default scale
    /// strategy ([`ScaleMode::Fixed`] with [`MarkerScalePrior::default`]),
    /// deriving the geometry- and scale-coupled parameters.
    ///
    /// This is the recommended constructor for library users. Chain
    /// [`with_scale`](Self::with_scale) to pick another scale strategy;
    /// individual fields can be overridden as needed.
    #[must_use]
    pub fn from_target(target: impl Into<TargetLayout>) -> Self {
        Self::default().with_target(target)
    }

    /// The scale strategy.
    pub fn scale(&self) -> &ScaleMode {
        &self.scale
    }

    /// Set the scale strategy and re-derive all scale-coupled parameters.
    ///
    /// The scale is kept as given, valid or not; see
    /// [`validate`](Self::validate).
    pub fn set_scale(&mut self, scale: ScaleMode) {
        self.scale = scale;
        apply_marker_scale_prior(self);
    }

    /// [`set_scale`](Self::set_scale) by value, for chaining after a
    /// constructor.
    #[must_use]
    pub fn with_scale(mut self, scale: ScaleMode) -> Self {
        self.set_scale(scale);
        self
    }

    /// The prior this config's own scale-coupled parameters are derived from
    /// (see [`ScaleMode::base_prior`]).
    pub(crate) fn marker_scale(&self) -> MarkerScalePrior {
        self.scale.base_prior()
    }

    /// The target layout.
    pub fn target(&self) -> &TargetLayout {
        &self.target
    }

    /// Attach a target layout and re-derive all scale- and geometry-coupled
    /// parameters.
    ///
    /// The target is not serialized, so a `DetectConfig` deserialized from
    /// JSON carries the default target layout. This is the single entry point
    /// for consumers that load a config from JSON: it sets the real target,
    /// then re-runs the geometry- and scale-prior derivation (proposal radii,
    /// edge search windows, validation bounds) so callers do not duplicate
    /// that logic.
    #[must_use]
    pub fn with_target(mut self, target: impl Into<TargetLayout>) -> Self {
        self.target = target.into();
        self.rederive();
        self
    }

    /// Check that every setting has a value detection can use.
    ///
    /// Every [`Detector`](crate::Detector) call runs this and reports a
    /// violation as
    /// [`DetectError::InvalidConfig`](crate::DetectError::InvalidConfig);
    /// call it to reject a configuration before there is an image.
    ///
    /// Numbers must not be NaN; fractions lie in `[0, 1]`; sizes, distances
    /// and thresholds are not negative; range bounds are in order; a tier
    /// list is not empty. A threshold may be `f64::INFINITY`, which switches
    /// it off. Counts that drive work have generous upper limits, for example
    /// 4096 rays or samples and 100 000 RANSAC iterations, and marker
    /// diameters lie in 4 to 4096 px.
    ///
    /// # Errors
    ///
    /// The first violated rule, naming the field by its JSON path.
    ///
    /// ```
    /// use ringgrid::{DetectConfig, MarkerScalePrior, ScaleMode, TargetLayout};
    ///
    /// let config = DetectConfig::from_target(TargetLayout::default_hex())
    ///     .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(60.0, 20.0)));
    /// let error = config.validate().unwrap_err();
    /// assert_eq!(
    ///     error.to_string(),
    ///     "`scale.diameter_min_px` (60) must not exceed `scale.diameter_max_px` (20)"
    /// );
    /// ```
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.scale.validate("scale.")?;
        check_fraction("", "min_confidence", self.min_confidence)?;
        if let Some(self_undistort) = &self.self_undistort {
            self_undistort.validate("self_undistort.")?;
        }
        self.advanced.validate("advanced.")
    }

    /// Re-derive every scale- and target-coupled parameter. Idempotent; the
    /// one derivation path, run by every constructor, setter,
    /// deserialization and every entry into a [`Detector`](crate::Detector).
    pub(crate) fn rederive(&mut self) {
        apply_target_geometry_priors(self);
        apply_marker_scale_prior(self);
    }

    /// Apply a partial JSON overlay and return the resulting config.
    ///
    /// The overlay is a (possibly partial) `DetectConfig` JSON object; stage
    /// tuning nests under `"advanced"`. It is merged recursively onto this
    /// config's JSON view (objects merge key-by-key, other values replace),
    /// so a deeply nested section like
    /// `{"advanced": {"completion": {"enable": false}}}` overrides only the
    /// named leaves. The result is deserialized and the target re-attached
    /// via [`Self::with_target`], re-deriving all target- and scale-coupled
    /// fields.
    ///
    /// The derived parameters are output-only: a value the overlay gives
    /// one is ignored, like any document value (see [`DetectConfig`]).
    ///
    /// # Errors
    ///
    /// When a key is unknown or a value has the wrong type. Whether the values
    /// are usable is up to [`validate`](Self::validate).
    pub fn with_json_overlay(&self, overlay: serde_json::Value) -> Result<Self, serde_json::Error> {
        let mut merged = serde_json::to_value(self)?;
        merge_json_value(&mut merged, overlay);
        let config: Self = serde_json::from_value(merged)?;
        Ok(config.with_target(self.target.clone()))
    }

    #[cfg(test)]
    fn proposal_spacing_ratio(&self) -> f32 {
        proposal_spacing_ratio_for_target(&self.target)
    }

    #[cfg(test)]
    fn proposal_spacing_min_px(&self) -> f32 {
        let [d_min, _] = self.marker_scale().diameter_range_px();
        self.proposal_spacing_ratio() * d_min
    }

    #[cfg(test)]
    fn proposal_spacing_max_px(&self) -> f32 {
        let [_, d_max] = self.marker_scale().diameter_range_px();
        self.proposal_spacing_ratio() * d_max
    }
}

/// Recursively merge `overlay` into `base`: objects merge key-by-key, all
/// other values replace.
///
/// An internally tagged object (a [`ScaleMode`]) whose overlay names a
/// different `mode` replaces the base object instead: the base variant's
/// fields mean nothing to the new one.
fn merge_json_value(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base_obj), serde_json::Value::Object(overlay_obj))
            if overlay_obj
                .get(SCALE_MODE_TAG)
                .is_none_or(|mode| base_obj.get(SCALE_MODE_TAG) == Some(mode)) =>
        {
            for (key, overlay_value) in overlay_obj {
                match base_obj.get_mut(&key) {
                    Some(base_value) => merge_json_value(base_value, overlay_value),
                    None => {
                        base_obj.insert(key, overlay_value);
                    }
                }
            }
        }
        (base_slot, overlay_value) => *base_slot = overlay_value,
    }
}

/// The tag key of [`ScaleMode`]'s JSON form.
const SCALE_MODE_TAG: &str = "mode";

/// Default [`DetectConfig::min_confidence`].
const DEFAULT_MIN_CONFIDENCE: f32 = 0.03;

impl Default for DetectConfig {
    fn default() -> Self {
        let mut cfg = Self {
            target: TargetLayout::default_hex(),
            scale: ScaleMode::default(),
            circle_refinement: CircleRefinementMethod::default(),
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            self_undistort: None,
            advanced: AdvancedDetectConfig::default(),
        };
        cfg.rederive();
        cfg
    }
}

/// Derive the scale-coupled parameters from the config's base prior
/// ([`ScaleMode::base_prior`]). Total: an invalid prior derives meaningless
/// parameters, which [`DetectConfig::validate`] keeps from being used.
fn apply_marker_scale_prior(config: &mut DetectConfig) {
    let marker_scale = config.marker_scale();
    let [d_min, d_max] = marker_scale.diameter_range_px();
    let outer_radius_min_px = d_min * 0.5;
    let outer_radius_max_px = d_max * 0.5;
    let adv = &mut config.advanced;
    adv.proposal = derive_proposal_config(&config.target, marker_scale, &adv.proposal);

    // Edge sampling range
    adv.edge_sample.r_max = outer_radius_max_px * 2.0;
    adv.edge_sample.r_min = 1.5;
    let desired_halfwidth = ((outer_radius_max_px - outer_radius_min_px) * 0.5).max(2.0);
    let base_halfwidth = OuterEstimationConfig::default().search_halfwidth_px;
    adv.outer_estimation.search_halfwidth_px = desired_halfwidth.max(base_halfwidth);

    // Ellipse validation bounds
    adv.min_semi_axis = (outer_radius_min_px as f64 * 0.3).max(2.0);
    adv.max_semi_axis = (outer_radius_max_px as f64 * 2.5).max(adv.min_semi_axis);

    // `projective_center.max_correction_shift_px` is deliberately NOT derived
    // here: `None` means "auto" and the nominal-diameter fallback is applied at
    // the use site, so explicit config values survive target re-derivation.
}

fn apply_target_geometry_priors(config: &mut DetectConfig) {
    let ring = config.target.ring();
    let outer = ring.outer_radius_mm;
    let inner = ring.inner_radius_mm;
    // Stroked (coded) rings put the detected edges half a stroke width past
    // the centerline radii; plain annuli expose the radii directly.
    let edge_pad = match config.target.coding() {
        MarkerCoding::Coded16(spec) => {
            if !(spec.ring_width_mm.is_finite() && spec.ring_width_mm > 0.0) {
                return;
            }
            0.5 * spec.ring_width_mm
        }
        MarkerCoding::Plain => 0.0,
    };
    if !(outer.is_finite() && inner.is_finite()) || outer <= 0.0 || inner <= 0.0 || inner >= outer {
        return;
    }
    let inner_edge = (inner - edge_pad).max(outer * 0.05);
    let outer_edge = outer + edge_pad;
    if inner_edge > 0.0 && inner_edge < outer_edge {
        let r_inner_expected = (inner_edge / outer_edge).clamp(0.1, 0.95);
        config.advanced.marker_spec.r_inner_expected = r_inner_expected;
        config.advanced.decode.code_band_ratio = (0.5 * (1.0 + r_inner_expected)).clamp(0.2, 0.98);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_config_includes_fit_configs() {
        let cfg = DetectConfig::default();
        assert_eq!(cfg.advanced.inner_fit.min_points, 20);
        assert_eq!(cfg.advanced.inner_fit.ransac.min_inliers, 8);
        assert_eq!(cfg.advanced.outer_fit.min_direct_fit_points, 6);
        assert_eq!(cfg.advanced.outer_fit.ransac.min_inliers, 6);
    }

    #[test]
    fn marker_scale_prior_derives_spacing_aware_proposal_geometry() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex());
        let spacing_ratio =
            cfg.target.min_center_spacing_mm() / (2.0 * cfg.target.ring().outer_radius_mm);
        let [d_min, d_max] = cfg.marker_scale().diameter_range_px();
        let spacing_min_px = spacing_ratio * d_min;
        let spacing_max_px = spacing_ratio * d_max;
        let outer_radius_max_px = 0.5 * d_max;

        assert!((cfg.proposal_spacing_ratio() - spacing_ratio).abs() < 1.0e-6);
        assert!((cfg.proposal_spacing_min_px() - spacing_min_px).abs() < 1.0e-6);
        assert!((cfg.proposal_spacing_max_px() - spacing_max_px).abs() < 1.0e-6);
        assert!((cfg.advanced.proposal.r_min - (0.15 * spacing_min_px).max(2.0)).abs() < 1.0e-6);
        assert!(
            (cfg.advanced.proposal.r_max - (0.45 * spacing_max_px).min(1.35 * outer_radius_max_px))
                .abs()
                < 1.0e-6
        );
        let expected_nms = (0.16 * d_min).max(4.0);
        let expected_min_dist = expected_nms.max(0.85 * spacing_min_px);
        assert!((cfg.advanced.proposal.min_distance - expected_min_dist).abs() < 1.0e-6);
    }

    #[test]
    fn fixed_marker_hint_keeps_spacing_aware_seed_distance() {
        let cfg = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::fixed_diameter_px(32.0));
        assert!((cfg.advanced.proposal.r_min - 6.928203).abs() < 1.0e-5);
        assert!((cfg.advanced.proposal.r_max - 20.784609).abs() < 1.0e-5);
        assert!((cfg.advanced.proposal.min_distance - 39.259_815).abs() < 1.0e-5);
    }

    #[test]
    fn detect_config_json_roundtrip_preserves_effective_config() {
        let target = TargetLayout::default_hex();
        let mut original = DetectConfig::from_target(target.clone())
            .with_scale(ScaleMode::fixed_diameter_px(32.0));
        original.circle_refinement = CircleRefinementMethod::None;
        original.advanced.completion.enable = false;
        original.advanced.id_correction.max_iters = 9;
        original.self_undistort = Some(SelfUndistortConfig::default());

        let json = serde_json::to_string(&original).expect("serialize DetectConfig");
        let deserialized: DetectConfig =
            serde_json::from_str(&json).expect("deserialize DetectConfig");
        // target is #[serde(skip)] — reattach it to re-derive geometry/scale fields.
        let restored = deserialized.with_target(target);

        assert_eq!(restored.circle_refinement, original.circle_refinement);
        assert_eq!(
            restored.advanced.completion.enable,
            original.advanced.completion.enable
        );
        assert_eq!(
            restored.advanced.id_correction.max_iters,
            original.advanced.id_correction.max_iters
        );
        assert_eq!(
            restored.self_undistort.is_some(),
            original.self_undistort.is_some()
        );
        assert_eq!(restored.scale(), original.scale());
        // Scale-derived fields match because with_target re-runs derivation.
        assert!(
            (restored.advanced.proposal.r_min - original.advanced.proposal.r_min).abs() < 1.0e-6
        );
        assert!((restored.advanced.min_semi_axis - original.advanced.min_semi_axis).abs() < 1.0e-9);
        assert!((restored.advanced.max_semi_axis - original.advanced.max_semi_axis).abs() < 1.0e-9);
        assert_eq!(restored.target.n_cells(), original.target.n_cells());
    }

    #[test]
    fn json_overlay_merges_partial_sections() {
        let base = DetectConfig::default();
        let overlay = serde_json::json!({
            "advanced": { "completion": { "enable": false } }
        });
        let merged = base.with_json_overlay(overlay).expect("overlay applies");
        assert!(!merged.advanced.completion.enable);
        // Sibling fields keep their base values.
        assert_eq!(
            merged.advanced.completion.reproj_gate_px,
            base.advanced.completion.reproj_gate_px
        );
        assert_eq!(merged.target.n_cells(), base.target.n_cells());
    }

    /// A document that sets one key of a nested section keeps that section's
    /// own defaults for the others, whichever way it is loaded.
    #[test]
    fn partial_nested_sections_keep_their_own_defaults() {
        let doc = serde_json::json!({ "advanced": {
            "inner_fit": { "ransac": { "max_iters": 77 } },
            "outer_fit": { "ransac": { "max_iters": 77 } },
            "ransac_homography": { "max_iters": 77 },
        } });
        let loaded: DetectConfig = serde_json::from_value(doc.clone()).unwrap();
        let overlaid = DetectConfig::default().with_json_overlay(doc).unwrap();
        let mut expected = DetectConfig::default();
        expected.advanced.inner_fit.ransac.max_iters = 77;
        expected.advanced.outer_fit.ransac.max_iters = 77;
        expected.advanced.ransac_homography.max_iters = 77;
        let json = |config: &DetectConfig| serde_json::to_value(config).unwrap();
        assert_eq!(json(&loaded), json(&expected));
        assert_eq!(json(&overlaid), json(&expected));

        for bad in [
            serde_json::json!({ "max_iter": 77 }),
            serde_json::json!({ "max_iters": null }),
        ] {
            let doc = serde_json::json!({ "advanced": { "ransac_homography": bad } });
            assert!(
                serde_json::from_value::<DetectConfig>(doc.clone()).is_err(),
                "{doc}"
            );
        }
    }

    /// The pre-0.8 `projective_center.max_center_shift_px` spelling is no
    /// longer accepted, and fails loudly rather than being ignored.
    #[test]
    fn json_overlay_rejects_pre_0_8_shift_key() {
        let overlay = serde_json::json!({
            "advanced": { "projective_center": { "max_center_shift_px": 7.5 } }
        });
        let err = DetectConfig::default()
            .with_json_overlay(overlay)
            .expect_err("the pre-0.8 key must be rejected");
        assert!(err.to_string().contains("unknown field"), "{err}");
    }

    /// A derived parameter cannot be set through JSON: an overlay's or a
    /// document's value for it is ignored and the parameter derived again.
    #[test]
    fn derived_params_are_not_settable_from_json() {
        let base = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::fixed_diameter_px(32.0));
        let derived = |cfg: &DetectConfig| {
            let adv = &cfg.advanced;
            [
                adv.proposal.r_min,
                adv.proposal.r_max,
                adv.proposal.min_distance,
                adv.edge_sample.r_min,
                adv.edge_sample.r_max,
                adv.outer_estimation.search_halfwidth_px,
                adv.marker_spec.r_inner_expected,
                adv.decode.code_band_ratio,
            ]
        };
        let edits = serde_json::json!({ "advanced": {
            "proposal": { "r_min": 123.0, "r_max": 123.0, "min_distance": 123.0 },
            "edge_sample": { "r_min": 123.0, "r_max": 123.0 },
            "outer_estimation": { "search_halfwidth_px": 0.5 },
            "marker_spec": { "r_inner_expected": 0.9 },
            "decode": { "code_band_ratio": 0.5 },
        } });
        let overlaid = base.with_json_overlay(edits.clone()).unwrap();
        assert_eq!(derived(&overlaid), derived(&base));

        let mut doc = serde_json::to_value(&base).unwrap();
        merge_json_value(&mut doc, edits);
        let loaded: DetectConfig = serde_json::from_value(doc).unwrap();
        assert_eq!(derived(&loaded), derived(&base));
    }

    /// Every config section rejects unknown keys: a removed or misspelled
    /// key fails loudly instead of being ignored, as a whole document and as
    /// an overlay.
    #[test]
    fn unknown_keys_are_rejected_in_every_section() {
        let defaults = serde_json::to_value(DetectConfig::default()).unwrap();
        let mut paths: Vec<Vec<String>> = vec![vec![]];
        let mut i = 0;
        while i < paths.len() {
            let mut node = &defaults;
            for key in &paths[i] {
                node = &node[key];
            }
            if let Some(obj) = node.as_object() {
                for (key, value) in obj {
                    // `scale` is internally tagged; its forms are covered by
                    // `scale_mode_rejects_foreign_keys`.
                    if value.is_object() && key != "scale" {
                        let mut path = paths[i].clone();
                        path.push(key.clone());
                        paths.push(path);
                    }
                }
            }
            i += 1;
        }
        assert!(paths.len() > 15, "walked {} sections", paths.len());
        for path in paths {
            let mut overlay = serde_json::json!({ "no_such_key": 1 });
            for key in path.iter().rev() {
                overlay = serde_json::json!({ key.as_str(): overlay });
            }
            let err = DetectConfig::default()
                .with_json_overlay(overlay.clone())
                .expect_err("an unknown key must be rejected");
            assert!(err.to_string().contains("unknown field"), "{path:?}: {err}");
            assert!(
                serde_json::from_value::<DetectConfig>(overlay).is_err(),
                "{path:?}"
            );
        }
    }

    /// Each `ScaleMode` JSON form round-trips, both standalone and as the
    /// config's `scale` field.
    #[test]
    fn scale_mode_json_forms_round_trip() {
        let forms = [
            (
                ScaleMode::Fixed(MarkerScalePrior::new(20.0, 40.0)),
                serde_json::json!({"mode": "fixed", "diameter_min_px": 20.0, "diameter_max_px": 40.0}),
            ),
            (
                ScaleMode::Adaptive {
                    hint_diameter_px: None,
                },
                serde_json::json!({"mode": "adaptive", "hint_diameter_px": null}),
            ),
            (
                ScaleMode::Adaptive {
                    hint_diameter_px: Some(32.0),
                },
                serde_json::json!({"mode": "adaptive", "hint_diameter_px": 32.0}),
            ),
            (
                ScaleMode::Tiers {
                    tiers: ScaleTiers::two_tier_standard(),
                },
                serde_json::json!({"mode": "tiers", "tiers": [
                    {"prior": {"diameter_min_px": 12.0, "diameter_max_px": 36.0}},
                    {"prior": {"diameter_min_px": 24.0, "diameter_max_px": 72.0}},
                ]}),
            ),
        ];
        for (mode, json) in forms {
            assert_eq!(serde_json::to_value(&mode).unwrap(), json, "{mode:?}");
            let back: ScaleMode = serde_json::from_value(json.clone()).unwrap();
            assert_eq!(back, mode);

            let config = DetectConfig::default().with_scale(mode.clone());
            let text = serde_json::to_string(&config).unwrap();
            let restored: DetectConfig = serde_json::from_str(&text).unwrap();
            assert_eq!(restored.scale(), &mode);
        }

        // Omitted fields take their defaults.
        let fixed: ScaleMode =
            serde_json::from_value(serde_json::json!({"mode": "fixed"})).unwrap();
        assert_eq!(fixed, ScaleMode::default());
        let adaptive: ScaleMode =
            serde_json::from_value(serde_json::json!({"mode": "adaptive"})).unwrap();
        assert_eq!(
            adaptive,
            ScaleMode::Adaptive {
                hint_diameter_px: None
            }
        );
    }

    /// A key that belongs to another mode, or to no mode, is an error rather
    /// than a silently ignored setting.
    #[test]
    fn scale_mode_rejects_foreign_keys() {
        for json in [
            serde_json::json!({"mode": "adaptive", "diameter_min_px": 20.0}),
            serde_json::json!({"mode": "fixed", "hint_diameter_px": 32.0}),
            serde_json::json!({"mode": "tiers"}),
            serde_json::json!({"mode": "multiscale"}),
            serde_json::json!({"diameter_min_px": 20.0}),
        ] {
            assert!(
                serde_json::from_value::<ScaleMode>(json.clone()).is_err(),
                "{json} must be rejected"
            );
        }
    }

    /// The keys removed in 0.20 are rejected, not silently ignored: an old
    /// config must not quietly change behaviour (`self_undistort.enable:
    /// false` would otherwise turn self-undistort on).
    #[test]
    fn removed_keys_are_rejected() {
        for json in [
            serde_json::json!({"marker_scale": {"diameter_min_px": 20.0, "diameter_max_px": 40.0}}),
            serde_json::json!({"require_complete_board": true}),
            serde_json::json!({"self_undistort": {"enable": false}}),
        ] {
            let err = serde_json::from_value::<DetectConfig>(json.clone())
                .expect_err("removed key must be rejected");
            assert!(err.to_string().contains("unknown field"), "{json}: {err}");
            assert!(DetectConfig::default().with_json_overlay(json).is_err());
        }
    }

    #[test]
    fn self_undistort_is_off_by_default_and_null_in_json() {
        let config = DetectConfig::default();
        assert!(config.self_undistort.is_none());
        let json = serde_json::to_value(&config).unwrap();
        assert_eq!(json["self_undistort"], serde_json::Value::Null);
        let on = config
            .with_json_overlay(serde_json::json!({"self_undistort": {"min_markers": 9}}))
            .unwrap();
        let su = on.self_undistort.as_ref().expect("an object turns it on");
        assert_eq!(su.min_markers, 9);
        assert_eq!(su.max_evals, SelfUndistortConfig::default().max_evals);
        let off = on
            .with_json_overlay(serde_json::json!({"self_undistort": null}))
            .unwrap();
        assert!(off.self_undistort.is_none());
    }

    /// An overlay naming another scale mode replaces the base mode; one
    /// naming the same mode (or none) merges into it.
    #[test]
    fn json_overlay_switches_and_merges_scale_modes() {
        let base = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(20.0, 40.0)));

        let merged = base
            .with_json_overlay(serde_json::json!({"scale": {"diameter_max_px": 80.0}}))
            .unwrap();
        assert_eq!(
            merged.scale(),
            &ScaleMode::Fixed(MarkerScalePrior::new(20.0, 80.0))
        );
        let rederived = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(20.0, 80.0)));
        assert_eq!(
            merged.advanced.proposal.r_max,
            rederived.advanced.proposal.r_max
        );

        let switched = base
            .with_json_overlay(
                serde_json::json!({"scale": {"mode": "adaptive", "hint_diameter_px": 32.0}}),
            )
            .unwrap();
        assert_eq!(
            switched.scale(),
            &ScaleMode::Adaptive {
                hint_diameter_px: Some(32.0)
            }
        );
        // Multi-pass modes derive the config's own parameters from the
        // default prior.
        let default_derived = DetectConfig::from_target(TargetLayout::default_hex());
        assert_eq!(
            switched.advanced.proposal.r_max,
            default_derived.advanced.proposal.r_max
        );

        let back = switched
            .with_json_overlay(
                serde_json::json!({"scale": {"mode": "fixed", "diameter_min_px": 30.0}}),
            )
            .unwrap();
        assert_eq!(
            back.scale(),
            &ScaleMode::Fixed(MarkerScalePrior::new(30.0, 66.0))
        );
    }

    /// `set_scale` re-derives exactly what a fresh config with that scale
    /// has.
    #[test]
    fn set_scale_rederives() {
        let mut config = DetectConfig::from_target(TargetLayout::default_hex());
        config.set_scale(ScaleMode::Fixed(MarkerScalePrior::new(4.0, 50.0)));
        let fresh = DetectConfig::from_target(TargetLayout::default_hex())
            .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(4.0, 50.0)));
        assert_eq!(
            config.advanced.proposal.r_min,
            fresh.advanced.proposal.r_min
        );
        assert_eq!(config.advanced.max_semi_axis, fresh.advanced.max_semi_axis);
    }
}
