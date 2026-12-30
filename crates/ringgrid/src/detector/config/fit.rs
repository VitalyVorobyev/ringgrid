//! Inner and outer ellipse fitting configuration.

use crate::conic::RansacConfig;
use crate::validation::ConfigError;

/// Shared default for the maximum angular gap (radians) between consecutive
/// edge points in both inner and outer fits: π/2, i.e. up to a quarter of the
/// ring may be unobserved.
fn default_max_angular_gap_rad() -> f64 {
    std::f64::consts::FRAC_PI_2
}

/// Reads a section's `ransac` onto the section's own defaults.
fn inner_ransac<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<RansacConfig, D::Error> {
    RansacConfig::deserialize_onto(deserializer, InnerFitConfig::default().ransac)
}

/// Reads a section's `ransac` onto the section's own defaults.
fn outer_ransac<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<RansacConfig, D::Error> {
    RansacConfig::deserialize_onto(deserializer, OuterFitConfig::default().ransac)
}

/// Configuration for robust inner ellipse fitting from outer-fit hints.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct InnerFitConfig {
    /// Minimum number of sampled edge points required to attempt an inner ellipse fit.
    pub min_points: usize,
    /// Minimum accepted inlier fraction (0 to 1) when RANSAC is used; fits below it are rejected.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_inlier_ratio: f32,
    /// Maximum accepted RMS Sampson residual (pixels) of the fitted inner ellipse.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub max_rms_residual: f64,
    /// Maximum allowed distance (pixels) between the outer-fit and inner-fit centers.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub max_center_shift_px: f64,
    /// Maximum allowed absolute difference (dimensionless, inner/outer radius ratio) between the recovered scale ratio and the radial hint.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub max_ratio_abs_error: f64,
    /// Local half-width, in radius-sample indices, of the search window around the radial hint.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0, max = crate::validation::MAX_SAMPLES)))]
    pub local_peak_halfwidth_idx: usize,
    /// RANSAC configuration for robust inner ellipse fitting.
    #[serde(deserialize_with = "inner_ransac")]
    pub ransac: RansacConfig,
    /// Confidence multiplier applied when inner ellipse fit fails or is absent.
    ///
    /// Inner fit failure is a reliable signal of poor image quality (heavy blur,
    /// distortion, or edge contamination). Setting this below 1.0 discounts the
    /// decode confidence when the inner ring cannot be fitted, making true markers
    /// in clear regions easier to separate from false detections.
    ///
    /// Default: 0.7 (30 % confidence reduction on inner-fit miss).
    #[serde(default = "InnerFitConfig::default_miss_confidence_factor")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub miss_confidence_factor: f32,
    /// Maximum allowed angular gap (radians) between consecutive inner edge
    /// points. Fits where the largest gap exceeds this are rejected.
    ///
    /// Default: π/2 (90 degrees).
    #[serde(default = "default_max_angular_gap_rad")]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "rad")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub max_angular_gap_rad: f64,
    /// When true, markers are hard-rejected (not just penalized) if the inner
    /// ellipse cannot be fitted. Requires two good ellipses per marker.
    ///
    /// Default: false.
    #[serde(default = "InnerFitConfig::default_require_inner_fit")]
    pub require_inner_fit: bool,
}

impl InnerFitConfig {
    fn default_miss_confidence_factor() -> f32 {
        0.7
    }
    fn default_require_inner_fit() -> bool {
        false
    }
}

impl Default for InnerFitConfig {
    fn default() -> Self {
        Self {
            min_points: 20,
            min_inlier_ratio: 0.5,
            max_rms_residual: 1.0,
            max_center_shift_px: 12.0,
            max_ratio_abs_error: 0.15,
            local_peak_halfwidth_idx: 3,
            ransac: RansacConfig {
                max_iters: 200,
                inlier_threshold: 1.5,
                min_inliers: 8,
                seed: 43,
            },
            miss_confidence_factor: 0.7,
            max_angular_gap_rad: default_max_angular_gap_rad(),
            require_inner_fit: false,
        }
    }
}

impl InnerFitConfig {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        use crate::validation::{MAX_SAMPLES, check_count, check_fraction, check_threshold};
        check_fraction(path, "min_inlier_ratio", self.min_inlier_ratio)?;
        check_threshold(path, "max_rms_residual", self.max_rms_residual)?;
        check_threshold(path, "max_center_shift_px", self.max_center_shift_px)?;
        check_threshold(path, "max_ratio_abs_error", self.max_ratio_abs_error)?;
        check_count(
            path,
            "local_peak_halfwidth_idx",
            self.local_peak_halfwidth_idx,
            0,
            MAX_SAMPLES,
        )?;
        self.ransac.validate(&format!("{path}ransac."))?;
        check_fraction(path, "miss_confidence_factor", self.miss_confidence_factor)?;
        check_threshold(path, "max_angular_gap_rad", self.max_angular_gap_rad)?;
        Ok(())
    }
}

/// Configuration for robust outer ellipse fitting from sampled edge points.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct OuterFitConfig {
    /// Minimum number of sampled edge points required to attempt a direct least-squares ellipse fit (at least 6, which an ellipse fit needs).
    #[cfg_attr(feature = "schemars", schemars(range(min = 6)))]
    pub min_direct_fit_points: usize,
    /// Minimum number of sampled edge points for a RANSAC fit; with fewer, the direct fit is used. A value below `min_direct_fit_points` means `min_direct_fit_points`.
    pub min_ransac_points: usize,
    /// RANSAC configuration for robust outer ellipse fitting.
    #[serde(deserialize_with = "outer_ransac")]
    pub ransac: RansacConfig,
    /// Relative weight of size agreement in outer-hypothesis scoring.
    ///
    /// The score combines decode quality, fit support, size agreement, and
    /// residual quality. This weight controls the size-agreement term and is
    /// normalized with the other terms at runtime.
    ///
    /// Default: `0.15`.
    #[serde(default = "OuterFitConfig::default_size_score_weight")]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub size_score_weight: f32,
    /// Maximum allowed angular gap (radians) between consecutive outer edge
    /// points. Fits where the largest gap exceeds this are rejected.
    ///
    /// Default: π/2 (90 degrees).
    #[serde(default = "default_max_angular_gap_rad")]
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "rad")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub max_angular_gap_rad: f64,
}

impl OuterFitConfig {
    fn default_size_score_weight() -> f32 {
        0.15
    }
}

impl Default for OuterFitConfig {
    fn default() -> Self {
        Self {
            min_direct_fit_points: 6,
            min_ransac_points: 8,
            ransac: RansacConfig {
                max_iters: 200,
                inlier_threshold: 1.5,
                min_inliers: 6,
                seed: 42,
            },
            size_score_weight: Self::default_size_score_weight(),
            max_angular_gap_rad: default_max_angular_gap_rad(),
        }
    }
}

impl OuterFitConfig {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        use crate::validation::{check_count, check_fraction, check_threshold};
        check_count(
            path,
            "min_direct_fit_points",
            self.min_direct_fit_points,
            6,
            usize::MAX,
        )?;
        self.ransac.validate(&format!("{path}ransac."))?;
        check_fraction(path, "size_score_weight", self.size_score_weight)?;
        check_threshold(path, "max_angular_gap_rad", self.max_angular_gap_rad)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inner_fit_config_defaults_are_stable() {
        let core = InnerFitConfig::default();
        assert_eq!(core.min_points, 20);
        assert!((core.min_inlier_ratio - 0.5).abs() < 1e-6);
        assert!((core.max_rms_residual - 1.0).abs() < 1e-9);
        assert!((core.max_center_shift_px - 12.0).abs() < 1e-9);
        assert!((core.max_ratio_abs_error - 0.15).abs() < 1e-9);
        assert_eq!(core.local_peak_halfwidth_idx, 3);
        assert_eq!(core.ransac.max_iters, 200);
        assert!((core.ransac.inlier_threshold - 1.5).abs() < 1e-9);
        assert_eq!(core.ransac.min_inliers, 8);
        assert_eq!(core.ransac.seed, 43);
        assert!((core.miss_confidence_factor - 0.7).abs() < 1e-6);
        assert!(
            (core.max_angular_gap_rad - std::f64::consts::FRAC_PI_2).abs() < 1e-9,
            "inner max_angular_gap_rad"
        );
        assert!(!core.require_inner_fit);
    }

    #[test]
    fn outer_fit_config_defaults_are_stable() {
        let core = OuterFitConfig::default();
        assert_eq!(core.min_direct_fit_points, 6);
        assert_eq!(core.min_ransac_points, 8);
        assert_eq!(core.ransac.max_iters, 200);
        assert!((core.ransac.inlier_threshold - 1.5).abs() < 1e-9);
        assert_eq!(core.ransac.min_inliers, 6);
        assert_eq!(core.ransac.seed, 42);
        assert!((core.size_score_weight - 0.15).abs() < 1e-6);
        assert!(
            (core.max_angular_gap_rad - std::f64::consts::FRAC_PI_2).abs() < 1e-9,
            "outer max_angular_gap_rad"
        );
    }

    #[test]
    fn outer_fit_config_deserialize_missing_size_weight_uses_default() {
        let json = r#"{
            "min_direct_fit_points": 6,
            "min_ransac_points": 8,
            "ransac": {
                "max_iters": 200,
                "inlier_threshold": 1.5,
                "min_inliers": 6,
                "seed": 42
            }
        }"#;
        let cfg: OuterFitConfig = serde_json::from_str(json).expect("deserialize outer fit config");
        assert!((cfg.size_score_weight - 0.15).abs() < 1e-6);
    }
}
