//! Standalone configuration for gradient-voting ellipse center detection.
//!
//! [`ProposalConfig`] is self-contained and knows nothing about ring markers,
//! calibration boards, or any other ringgrid-specific concepts.

use crate::validation::ConfigError;

/// Configuration for ellipse center detection via gradient-based radial
/// symmetry voting.
///
/// # Primary parameters
///
/// The three parameters that most strongly affect recall and performance,
/// set together with [`ProposalConfig::new`]:
///
/// - `r_min` / `r_max` — voting radius range in pixels. Edges cast votes
///   along the gradient direction at distances `[r_min, r_max]` from the edge
///   pixel. The range should bracket the expected radii of the ellipses you
///   are looking for.
/// - `min_distance` — minimum distance in pixels between output proposals.
///   Controls spatial suppression of nearby peaks.
///
/// In a detector configuration
/// ([`AdvancedDetectConfig::proposal`](crate::config::AdvancedDetectConfig::proposal))
/// these three are derived from the target layout and the scale, and are
/// read-only.
///
/// # Secondary parameters
///
/// These have sensible defaults and rarely need tuning:
///
/// - [`grad_threshold`](Self::grad_threshold) — fraction of max gradient
///   magnitude; pixels below this are not used for voting.
/// - [`min_vote_frac`](Self::min_vote_frac) — fraction of the accumulator
///   peak; candidate centers below this are discarded.
/// - [`max_candidates`](Self::max_candidates) — optional hard cap on the
///   number of returned proposals.
/// - [`radius_step`](Self::radius_step) — stride between voting radii; raise
///   it to trade accumulator sensitivity for proposal-stage speed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ProposalConfig {
    /// Minimum voting radius (pixels).
    /// Derived from the `scale` prior and the target layout (read-only): a value supplied in a config document or overlay is ignored and re-derived.
    #[cfg_attr(feature = "schemars", schemars(extend("readOnly" = true, "x-unit" = "px")))]
    pub(crate) r_min: f32,
    /// Maximum voting radius (pixels).
    /// Derived from the `scale` prior and the target layout (read-only): a value supplied in a config document or overlay is ignored and re-derived.
    #[cfg_attr(feature = "schemars", schemars(extend("readOnly" = true, "x-unit" = "px")))]
    pub(crate) r_max: f32,
    /// Minimum distance between output proposals (pixels).
    /// Derived from the `scale` prior and the target layout (read-only): a value supplied in a config document or overlay is ignored and re-derived.
    ///
    /// Internally the module uses a two-step strategy:
    /// 1. NMS peak extraction with a capped radius for efficiency.
    /// 2. Greedy distance suppression at the full `min_distance`.
    #[cfg_attr(feature = "schemars", schemars(extend("readOnly" = true, "x-unit" = "px")))]
    pub(crate) min_distance: f32,
    /// Gradient magnitude threshold as a fraction (0 to 1) of the maximum gradient magnitude.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub grad_threshold: f32,
    /// Minimum accumulator value for a proposal, as a fraction (0 to 1) of the accumulator maximum.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0, max = 1.0)))]
    pub min_vote_frac: f32,
    /// Optional cap on the number of proposals returned, best score first; `null` means no cap.
    #[serde(default)]
    pub max_candidates: Option<usize>,
    /// Step (in pixels) between consecutive voting radii.
    ///
    /// `1` (the default) tests every integer radius in `[r_min, r_max]`. Values
    /// `> 1` subsample the radius set — `2` tests every other radius
    /// (≈ halves proposal voting cost), and so on — trading accumulator
    /// sensitivity for proposal-stage speed. The maximum radius is always
    /// included so the largest features still vote.
    ///
    /// Subsampling is **opt-in**: on the regression suite, `radius_step = 2`
    /// cuts proposal time ~29 % but lowers recall on blurry / low-contrast and
    /// real-world scenes (rtv3d −2.9 %), so the default keeps full coverage.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1), extend("x-unit" = "px")))]
    pub radius_step: u32,
}

impl ProposalConfig {
    /// A standalone configuration for [`find_ellipse_centers`](super::find_ellipse_centers)
    /// voting at radii `[r_min, r_max]` pixels and keeping proposals at least
    /// `min_distance` pixels apart; the secondary parameters take their
    /// defaults. The values are kept as given and checked when used.
    #[must_use]
    pub fn new(r_min: f32, r_max: f32, min_distance: f32) -> Self {
        Self {
            r_min,
            r_max,
            min_distance,
            ..Self::default()
        }
    }

    /// Minimum voting radius (pixels).
    pub fn r_min(&self) -> f32 {
        self.r_min
    }

    /// Maximum voting radius (pixels).
    pub fn r_max(&self) -> f32 {
        self.r_max
    }

    /// Minimum distance between output proposals (pixels).
    pub fn min_distance(&self) -> f32 {
        self.min_distance
    }
}

impl Default for ProposalConfig {
    fn default() -> Self {
        Self {
            r_min: 3.0,
            r_max: 12.0,
            min_distance: 7.0,
            grad_threshold: 0.05,
            min_vote_frac: 0.1,
            max_candidates: None,
            radius_step: 1,
        }
    }
}

impl ProposalConfig {
    /// Check every field; `path` prefixes the names in errors.
    pub(crate) fn validate(&self, path: &str) -> Result<(), ConfigError> {
        use crate::validation::{
            MAX_MARKER_DIAMETER_PX, check_fraction, check_order, check_range, check_threshold,
        };
        let max_radius = f64::from(MAX_MARKER_DIAMETER_PX);
        let (r_min, r_max) = (f64::from(self.r_min), f64::from(self.r_max));
        check_range(path, "r_min", r_min, 0.0, max_radius)?;
        check_range(path, "r_max", r_max, 0.0, max_radius)?;
        check_order(path, ("r_min", r_min), ("r_max", r_max))?;
        check_threshold(path, "min_distance", f64::from(self.min_distance))?;
        check_fraction(path, "grad_threshold", self.grad_threshold)?;
        check_fraction(path, "min_vote_frac", self.min_vote_frac)?;
        check_range(
            path,
            "radius_step",
            f64::from(self.radius_step),
            1.0,
            f64::from(u32::MAX),
        )?;
        Ok(())
    }
}
