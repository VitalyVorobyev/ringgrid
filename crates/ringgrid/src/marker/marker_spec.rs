//! Marker geometry/specification used by the detector.
//!
//! This is the single source of truth for expected inner/outer geometry in
//! normalized coordinates (outer radius == 1.0).

use crate::validation::ConfigError;

/// Expected polarity of the radial intensity derivative `dI/dr` at an edge.
///
/// Used by both inner and outer edge estimators to constrain the search
/// direction. `Auto` tries both polarities and picks the more coherent peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum GradPolarity {
    /// Intensity increases as radius increases (dark → light).
    DarkToLight,
    /// Intensity decreases as radius increases (light → dark).
    LightToDark,
    /// Try both and pick the more coherent peak.
    Auto,
}

/// Aggregation method across theta samples.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum AngularAggregator {
    /// Median across theta responses.
    Median,
    /// Trimmed mean (drops `trim_fraction` on each side).
    TrimmedMean {
        /// Fraction removed from each tail before averaging, 0 to 0.45.
        #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 0.45)))]
        trim_fraction: f32,
    },
}

impl AngularAggregator {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        match *self {
            Self::Median => Ok(()),
            Self::TrimmedMean { trim_fraction } => crate::validation::check_range(
                path,
                "trimmed_mean.trim_fraction",
                f64::from(trim_fraction),
                0.0,
                0.45,
            ),
        }
    }
}

/// Marker spec in outer-normalized radius units.
///
/// NOTE: Defaults are derived from the synthetic renderer in `tools/gen_synth.py`
/// *and* the current edge sampler semantics in `ring::edge_sample::sample_edges`.
///
/// In `gen_synth.py` the default synthetic marker uses:
/// - outer_radius         = pitch_mm * 0.6
/// - inner_radius         = pitch_mm * 0.4
/// - ring_half_thickness  = outer_radius * 0.12
///
/// The edge sampler finds the boundary of the merged dark band under blur, so
/// the expected (inner_edge / outer_edge) ratio in *outer-normalized* units is:
///   r_inner_expected =
///       (inner_radius - ring_half_thickness) / (outer_radius + ring_half_thickness)
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct MarkerSpecConfig {
    /// Expected inner edge radius as a fraction of the outer edge radius (dimensionless).
    /// Derived from the target's ring radii and stroke width (read-only): a value supplied in a config document or overlay is ignored and re-derived.
    #[cfg_attr(feature = "schemars", schemars(extend("readOnly" = true)))]
    pub(crate) r_inner_expected: f32,
    /// Half-width of the inner-edge search window, in outer-normalized radius units (dimensionless), around `r_inner_expected`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub inner_search_halfwidth: f32,
    /// Expected sign of dI/dr at the inner edge.
    pub inner_grad_polarity: GradPolarity,
    /// Number of radii samples per theta.
    ///
    /// Same convention as [`OuterEstimationConfig::radial_samples`](crate::config::OuterEstimationConfig::radial_samples), calibrated
    /// independently for the inner estimation stage.
    #[cfg_attr(feature = "schemars", schemars(range(min = 5, max = crate::validation::MAX_SAMPLES)))]
    pub radial_samples: usize,
    /// Number of theta samples (rays) for inner-scale estimation.
    ///
    /// Unlike the outer estimator (where ray count is set to `edge_sample.n_rays`
    /// at the call site), this value is used directly — the inner scan is not
    /// coupled to the edge-sampling resolution.
    #[cfg_attr(feature = "schemars", schemars(range(min = 8, max = crate::validation::MAX_SAMPLES)))]
    pub theta_samples: usize,
    /// Aggregator across theta.
    ///
    /// Same convention as [`OuterEstimationConfig::aggregator`](crate::config::OuterEstimationConfig::aggregator), applied to the
    /// inner radial profile.
    pub aggregator: AngularAggregator,
    /// Minimum fraction of theta samples required for a valid estimate.
    ///
    /// Same convention as [`OuterEstimationConfig::min_theta_coverage`](crate::config::OuterEstimationConfig::min_theta_coverage), calibrated
    /// independently for the inner estimation stage.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_theta_coverage: f32,
    /// Minimum fraction of theta samples that must agree on the inner edge
    /// location (used as a quality gate).
    ///
    /// Same convention as [`OuterEstimationConfig::min_theta_consistency`](crate::config::OuterEstimationConfig::min_theta_consistency); the
    /// inner estimator uses a more permissive default (0.25) than the outer (0.35)
    /// because the inner edge is less anchored to a scale prior.
    ///
    /// Kept separate from `min_theta_coverage`: "coverage" is about in-bounds
    /// sampling, while "consistency" is about peak agreement.
    #[serde(default = "default_min_theta_consistency")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_theta_consistency: f32,
}

impl Default for MarkerSpecConfig {
    fn default() -> Self {
        // From tools/gen_synth.py (default, non-stress):
        //   outer_radius        = pitch_mm * 0.6
        //   inner_radius        = pitch_mm * 0.4
        //   ring_half_thickness = outer_radius * 0.12 = pitch_mm * 0.072
        // and the edge sampler targets the *boundary* of the merged dark band:
        //   r_inner_edge = inner_radius - ring_half_thickness = pitch_mm * 0.328
        //   r_outer_edge = outer_radius + ring_half_thickness = pitch_mm * 0.672
        // so ratio is 0.328 / 0.672.
        let r_inner_expected = 0.328f32 / 0.672f32;

        Self {
            r_inner_expected,
            // Keep the window reasonably tight; polarity/consistency checks
            // should prevent snapping to code-band edges in difficult cases.
            inner_search_halfwidth: 0.08,
            // For the default synthetic marker, the inner edge is a light→dark transition.
            inner_grad_polarity: GradPolarity::LightToDark,
            radial_samples: 64,
            theta_samples: 96,
            aggregator: AngularAggregator::Median,
            min_theta_coverage: 0.6,
            min_theta_consistency: default_min_theta_consistency(),
        }
    }
}

impl MarkerSpecConfig {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        use crate::validation::{MAX_SAMPLES, check_count, check_fraction};
        check_fraction(path, "inner_search_halfwidth", self.inner_search_halfwidth)?;
        check_count(path, "radial_samples", self.radial_samples, 5, MAX_SAMPLES)?;
        check_count(path, "theta_samples", self.theta_samples, 8, MAX_SAMPLES)?;
        self.aggregator.validate(&format!("{path}aggregator."))?;
        check_fraction(path, "min_theta_coverage", self.min_theta_coverage)?;
        check_fraction(path, "min_theta_consistency", self.min_theta_consistency)?;
        Ok(())
    }
}

impl MarkerSpecConfig {
    /// Return normalized radial search window around `r_inner_expected`.
    pub(crate) fn search_window(&self) -> [f32; 2] {
        [
            self.r_inner_expected - self.inner_search_halfwidth,
            self.r_inner_expected + self.inner_search_halfwidth,
        ]
    }
}

fn default_min_theta_consistency() -> f32 {
    0.25
}
