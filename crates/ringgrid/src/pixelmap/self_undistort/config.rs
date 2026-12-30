use serde::{Deserialize, Serialize};

use crate::validation::ConfigError;

/// Configuration for self-undistort estimation.
///
/// Self-undistort is on when
/// [`DetectConfig::self_undistort`](crate::DetectConfig::self_undistort) is
/// `Some`; there is no separate enable flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct SelfUndistortConfig {
    /// Search range `[lambda_min, lambda_max]` for the division-model parameter lambda (units 1/px^2, with radius measured in pixels from the distortion center).
    ///
    /// Only values whose model maps every observed ring point are searched:
    /// `|lambda| < 1 / r^2` for the point farthest from the image center.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "1/px^2")))]
    pub lambda_range: [f64; 2],
    /// Maximum objective evaluations of the 1D lambda optimizer.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = crate::validation::MAX_ITERS)))]
    pub max_evals: usize,
    /// Minimum number of markers with both inner and outer edge points required to run the estimation.
    pub min_markers: usize,
    /// Relative improvement threshold: accept only if
    /// `(baseline - optimum) / baseline > improvement_threshold`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub improvement_threshold: f64,
    /// Minimum absolute objective improvement required to apply the model.
    ///
    /// This prevents applying when the objective is near numerical noise floor.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_abs_improvement: f64,
    /// Trim fraction for robust aggregation of per-marker objective values.
    ///
    /// `0.1` means drop 10% low and 10% high scores before averaging.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 0.49)))]
    pub trim_fraction: f64,
    /// Minimum |lambda| (1/px^2) required for applying the model.
    ///
    /// Very small lambda values are effectively identity and are treated as
    /// "no correction" even if relative improvement is non-zero.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "1/px^2")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub min_lambda_abs: f64,
    /// Reject solutions that land too close to lambda-range boundaries.
    pub reject_range_edge: bool,
    /// Relative margin (fraction of the lambda range width) treated as unstable boundary area.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 0.49)))]
    pub range_edge_margin_frac: f64,
    /// Minimum decoded-ID correspondences needed for homography validation.
    pub validation_min_markers: usize,
    /// Minimum absolute homography self-error improvement (pixels) required.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub validation_abs_improvement_px: f64,
    /// Minimum relative homography self-error improvement required.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub validation_rel_improvement: f64,
}

impl Default for SelfUndistortConfig {
    fn default() -> Self {
        Self {
            lambda_range: [-8e-7, 8e-7],
            max_evals: 40,
            min_markers: 6,
            improvement_threshold: 0.01,
            min_abs_improvement: 1e-4,
            trim_fraction: 0.1,
            min_lambda_abs: 5e-9,
            reject_range_edge: true,
            range_edge_margin_frac: 0.02,
            validation_min_markers: 24,
            validation_abs_improvement_px: 0.05,
            validation_rel_improvement: 0.03,
        }
    }
}

impl SelfUndistortConfig {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        use crate::validation::{
            MAX_ITERS, check_count, check_order, check_range, check_threshold,
        };
        let [lambda_min, lambda_max] = self.lambda_range;
        check_range(path, "lambda_range[0]", lambda_min, -f64::MAX, f64::MAX)?;
        check_range(path, "lambda_range[1]", lambda_max, -f64::MAX, f64::MAX)?;
        check_order(
            path,
            ("lambda_range[0]", lambda_min),
            ("lambda_range[1]", lambda_max),
        )?;
        check_count(path, "max_evals", self.max_evals, 1, MAX_ITERS)?;
        check_threshold(path, "improvement_threshold", self.improvement_threshold)?;
        check_threshold(path, "min_abs_improvement", self.min_abs_improvement)?;
        check_range(path, "trim_fraction", self.trim_fraction, 0.0, 0.49)?;
        check_threshold(path, "min_lambda_abs", self.min_lambda_abs)?;
        check_range(
            path,
            "range_edge_margin_frac",
            self.range_edge_margin_frac,
            0.0,
            0.49,
        )?;
        check_threshold(
            path,
            "validation_abs_improvement_px",
            self.validation_abs_improvement_px,
        )?;
        check_threshold(
            path,
            "validation_rel_improvement",
            self.validation_rel_improvement,
        )?;
        Ok(())
    }
}
