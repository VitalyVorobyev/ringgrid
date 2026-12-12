//! Per-stage pipeline configuration: seeding, completion, projective center,
//! ID correction, and inner-as-outer recovery.

/// Seed-injection controls for proposal generation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default)]
#[non_exhaustive]
pub struct SeedProposalConfig {
    /// Maximum number of seeds consumed in one run; `null` means no cap.
    pub max_seeds: Option<usize>,
}

impl Default for SeedProposalConfig {
    fn default() -> Self {
        Self {
            max_seeds: Some(512),
        }
    }
}

/// Configuration for homography-guided completion: attempt local fits for
/// missing IDs at H-projected board locations.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default)]
#[non_exhaustive]
pub struct CompletionConfig {
    /// Enable completion (runs only when a valid homography is available).
    pub enable: bool,
    /// Maximum allowed distance (pixels) between the fitted center and the homography-projected board center.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub reproj_gate_px: f32,
    /// Minimum fit confidence (0 to 1) for a completion candidate to be accepted.
    pub min_fit_confidence: f32,
    /// Minimum arc coverage (fraction of rays, 0 to 1, with both edges found) for a completion candidate to be accepted.
    pub min_arc_coverage: f32,
    /// Optional cap on how many completion fits to attempt (in ID order); `null` means no cap.
    pub max_attempts: Option<usize>,
    /// Skip attempts whose projected center lies closer than this distance (pixels) to the image boundary.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub image_margin_px: f32,
    /// Require a decode (an exact match against one of the target's codewords)
    /// for a completion marker to be accepted.
    ///
    /// When homography prediction accuracy is low (e.g. significant lens distortion
    /// without a calibrated mapper), the H-projected seed can be several pixels off.
    /// Under those conditions, the geometry gates alone are insufficient; requiring a
    /// perfect decode provides an independent quality signal that does not depend on H.
    ///
    /// Default: `false` (backward-compatible). Set to `true` for Scheimpflug / high-
    /// distortion setups where no calibrated camera model is available.
    #[serde(default = "CompletionConfig::default_require_perfect_decode")]
    pub require_perfect_decode: bool,
    /// Maximum allowed coefficient of variation (std_dev / mean) of per-ray outer
    /// radii. High scatter indicates inner/outer edge contamination — rays landing on
    /// the inner ring inflate the apparent outer radius for some angles. Values above
    /// this threshold cause the completion candidate to be rejected.
    ///
    /// The gate is skipped when fewer than 2 rays have valid outer radii or when the
    /// mean outer radius is below 1 px (degenerate fit).
    ///
    /// Default: `0.35` (35% coefficient of variation).
    #[serde(default = "CompletionConfig::default_max_radii_std_ratio")]
    pub max_radii_std_ratio: f32,
}

impl CompletionConfig {
    fn default_require_perfect_decode() -> bool {
        false
    }

    fn default_max_radii_std_ratio() -> f32 {
        0.35
    }
}

impl Default for CompletionConfig {
    fn default() -> Self {
        Self {
            enable: true,
            reproj_gate_px: 3.0,
            min_fit_confidence: 0.45,
            min_arc_coverage: 0.35,
            max_attempts: None,
            image_margin_px: 10.0,
            require_perfect_decode: false,
            max_radii_std_ratio: 0.35,
        }
    }
}

/// Projective-only unbiased center recovery from inner/outer conics.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct ProjectiveCenterConfig {
    /// Use `marker_spec.r_inner_expected` as an eigenvalue prior when selecting the center.
    pub use_expected_ratio: bool,
    /// Weight (dimensionless, negative values are treated as 0) of the eigenvalue-versus-expected-ratio penalty term.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub ratio_penalty_weight: f64,
    /// Maximum allowed shift (pixels) from the pre-correction center.
    ///
    /// Corrections jumping further than this are rejected and the original
    /// center is kept. `None` (JSON `null`) means "auto": the gate uses the nominal marker
    /// diameter derived from the active [`MarkerScalePrior`](super::MarkerScalePrior).
    /// Explicit values are honored as-is and survive target re-derivation.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub max_correction_shift_px: Option<f64>,
    /// Optional maximum accepted projective-selection residual (dimensionless); higher values are less strict, `null` disables the gate.
    pub max_selected_residual: Option<f64>,
    /// Optional minimum eigenvalue separation (dimensionless) required by the selector; low separation indicates unstable conic-pencil eigenpairs. `null` disables the gate.
    pub min_eig_separation: Option<f64>,
}

impl Default for ProjectiveCenterConfig {
    fn default() -> Self {
        Self {
            use_expected_ratio: true,
            ratio_penalty_weight: 1.0,
            max_correction_shift_px: None,
            max_selected_residual: Some(0.25),
            min_eig_separation: Some(1e-6),
        }
    }
}

/// Photometric centre refinement, used when
/// [`CircleRefinementMethod::Photometric`](super::CircleRefinementMethod::Photometric)
/// is selected.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct PhotometricConfig {
    /// Grey level (0 to 255) at or above which a pixel counts as saturated.
    /// Saturated pixels and their 8-neighbours are left out of the fit, so a
    /// glare blob over part of a marker does not bias it. Default: `250`.
    pub saturation_level: u8,
    /// Maximum Levenberg–Marquardt iterations per marker (at least 1).
    /// Default: `30`; fits typically converge in 5 to 10.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1)))]
    pub max_iterations: usize,
    /// Estimate the printed radii of the marker edges from the image instead
    /// of taking them from the target's nominal geometry: the hole and both
    /// code-band edges of coded markers, the inner edge of plain annuli (the
    /// outer edge sets the scale). On a sparse coded target the cells without
    /// a code share the coded markers' hole and outer edge; with too few coded
    /// markers in view for a consensus, the hole edge is estimated from those
    /// cells and the code band keeps its nominal edges.
    ///
    /// Printed boards often differ from the nominal stroke width; a model of
    /// the code band at the wrong radius biases the centre. When enabled, a
    /// first pass fits the radii per marker and their consensus (the mean
    /// after an outlier cut) is used for the final fits. Default: `true`.
    pub estimate_print_radii: bool,
    /// Maximum distance (pixels) between the photometric centre and the
    /// centre it starts from; larger moves are rejected and the marker keeps
    /// its previous centre. The fit is anchored by the board homography and
    /// the printed pattern, so it can also repair a grossly wrong ellipse
    /// centre. `None` (JSON `null`) means "auto": half the marker's outer
    /// radius.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub max_correction_shift_px: Option<f64>,
    /// Per-axis standard deviation of the centre error the fit cannot see,
    /// as a fraction of the marker's outer radius in pixels; added
    /// isotropically (in quadrature) to every photometric
    /// [`DetectedMarker::center_cov`](crate::DetectedMarker::center_cov).
    ///
    /// On real captures sharp photometric centres scatter 1.6–2.6× more
    /// than the fit's covariance states, while on synthetic scenes the
    /// covariance is honest at every blur. The excess is proportional to
    /// the marker's size: ≈ 0.0017 of the outer radius on displayed-target
    /// captures, for coded and plain markers of 8–25 px radius in the same
    /// images. It is not pixel noise and not a placement error of the
    /// target's markers (it does not repeat between cameras); its cause is
    /// not identified, so the value is empirical. It matters only for sharp
    /// markers; on blurred ones the fit's own covariance dominates. Range
    /// `0` (the fit's covariance alone: synthetic images, or a target
    /// measured to be better) to about `0.005`; a negative value is treated
    /// as `0`. Default: `0.0015`.
    #[cfg_attr(feature = "schemars", schemars(range(min = 0.0)))]
    pub center_floor_rel: f64,
}

impl Default for PhotometricConfig {
    fn default() -> Self {
        Self {
            saturation_level: 250,
            max_iterations: 30,
            estimate_print_radii: true,
            max_correction_shift_px: None,
            center_floor_rel: 0.0015,
        }
    }
}

/// Structural ID verification and correction using hex neighborhood consensus.
///
/// Runs only in the decode-anchored fallback — when no grid can be labeled and
/// anchored from the fitted rings — before the global RANSAC filter, and only
/// for hex coded targets. On the main grid-first path IDs come from the
/// anchored grid cell, so this stage does not run. Uses the board's hex lattice
/// geometry to detect wrong IDs (misidentified by
/// the codebook decoder) and recover missing ones. Each marker's correct ID is
/// implied by its decoded neighbors' positions: neighbors vote on the expected
/// board position of the query marker using a local affine transform (or scale
/// estimate when fewer than 3 neighbors are available).
///
/// Markers that cannot be verified or corrected have their IDs cleared
/// (`id = None`) or are removed entirely depending on `remove_unverified`.
/// This keeps wrong IDs away from the fallback's global filter and completion.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default)]
#[non_exhaustive]
pub struct IdCorrectionConfig {
    /// Enable structural ID verification and correction.
    pub enable: bool,
    /// Local-scale staged search multipliers (one per recovery pass, sorted ascending).
    ///
    /// The neighbor gate for pair `(i, j)` in each pass is:
    /// `dist_px(i,j) <= mul * 0.5 * (outer_radius_px_i + outer_radius_px_j)`.
    ///
    /// Multiple multipliers produce a staged sweep from tight to loose. A single-element
    /// Vec produces one pass (equivalent to the old `search_radius_outer_mul`).
    pub auto_search_radius_outer_muls: Vec<f64>,
    /// Neighbor gate for consistency checks: two markers are neighbors when their distance is at most this multiple (dimensionless) of their mean outer radius.
    pub consistency_outer_mul: f64,
    /// Minimum number of local neighbors required to run consistency checks.
    /// Default: 1 (any single neighbor provides enough evidence).
    pub consistency_min_neighbors: usize,
    /// Minimum number of one-hop board-neighbor support edges required for a
    /// non-soft-locked ID to remain assigned. Default: 1.
    pub consistency_min_support_edges: usize,
    /// Maximum allowed fraction (0 to 1) of contradicting neighbor edges in local consistency checks.
    pub consistency_max_contradiction_frac: f32,
    /// When enabled, a marker whose ID is its own decode (every decode is an
    /// exact codeword match) is soft-locked: not overridden during normal
    /// recovery and only cleared on strict structural contradiction.
    pub soft_lock_exact_decode: bool,
    /// Minimum number of independent neighbor votes required to accept a
    /// candidate ID for a marker that already has an id. Default: 2.
    pub min_votes: usize,
    /// Minimum votes to assign an ID to a marker that currently has `id = None`.
    ///
    /// A single high-confidence trusted neighbor is sufficient evidence when
    /// there is no existing wrong ID to protect. Default: 1.
    pub min_votes_recover: usize,
    /// Minimum fraction (0 to 1) of the total weighted votes the winning candidate must receive. Default: 0.55 (slight majority).
    pub min_vote_weight_frac: f32,
    /// H-reprojection gate (pixels) used by rough-homography fallback
    /// assignments. Intentionally loose to tolerate significant distortion.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub h_reproj_gate_px: f64,
    /// Enable rough-homography fallback for unresolved markers.
    pub homography_fallback_enable: bool,
    /// Minimum trusted markers required before attempting homography fallback.
    ///
    /// Acts as a ceiling: the effective floor is
    /// `min(homography_min_trusted, max(8, n_markers / 3))`, so sparse/partial
    /// views (where local voting is weakest) still engage the geometric
    /// fallback once a third of the visible markers are trusted.
    pub homography_min_trusted: usize,
    /// Minimum inliers required for fallback homography RANSAC acceptance.
    pub homography_min_inliers: usize,
    /// Maximum number of iterative correction passes. Default: 5.
    pub max_iters: usize,
    /// When `true`, remove markers that cannot be verified or corrected.
    /// When `false` (default), clear their ID (set to `None`) and keep the
    /// detection so its geometry is available for debugging.
    pub remove_unverified: bool,
    /// Minimum marker confidence (0 to 1) for a weak seed: a marker carrying an
    /// ID without its own decode (e.g. kept by inner-as-outer recovery).
    /// Markers with their own decode are always strong seeds. Default: 0.7.
    pub seed_min_confidence: f32,
}

impl IdCorrectionConfig {
    /// Returns the minimum vote threshold appropriate for a marker at `i`:
    /// `min_votes_recover` if the marker has no current ID, `min_votes` otherwise.
    pub(crate) fn effective_min_votes(&self, has_id: bool) -> usize {
        if has_id {
            self.min_votes
        } else {
            self.min_votes_recover
        }
    }
}

impl Default for IdCorrectionConfig {
    fn default() -> Self {
        Self {
            enable: true,
            auto_search_radius_outer_muls: vec![2.4, 2.9, 3.5, 4.2, 5.0],
            consistency_outer_mul: 3.2,
            consistency_min_neighbors: 1,
            consistency_min_support_edges: 1,
            consistency_max_contradiction_frac: 0.5,
            soft_lock_exact_decode: true,
            min_votes: 2,
            min_votes_recover: 1,
            min_vote_weight_frac: 0.55,
            h_reproj_gate_px: 30.0,
            homography_fallback_enable: true,
            homography_min_trusted: 24,
            homography_min_inliers: 12,
            max_iters: 5,
            remove_unverified: false,
            seed_min_confidence: 0.7,
        }
    }
}

/// Configuration for automatic recovery of markers where the inner edge was
/// incorrectly fitted as the outer ellipse.
///
/// After all markers are finalized, each marker's outer radius is compared to
/// the median outer radius of its k nearest neighbors. A ratio well below 1.0
/// (see `ratio_threshold`) indicates the outer fit locked onto the inner ring
/// edge. When enabled, the detector re-attempts the outer fit for flagged
/// markers using the neighbor median radius as the corrected expected radius.
///
/// The recovery re-fit uses a tight 4 px search window (to exclude the inner
/// ring) combined with relaxed estimation gates (`min_theta_consistency`,
/// `refine_halfwidth_px`) suited to the blurry/soft edges that typically
/// cause inner-as-outer confusion; edge points pass the detector's own
/// contrast-relative depth gate (`edge_sample.min_ring_depth`). A post-fit size gate
/// (`size_gate_tolerance`) prevents the relaxed estimator from re-locking onto
/// the inner ring even under the relaxed thresholds.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default)]
#[non_exhaustive]
pub struct InnerAsOuterRecoveryConfig {
    /// Enable inner-as-outer recovery (default: `true`).
    pub enable: bool,
    /// Neighbor-radius ratio below which a marker is considered anomalous and
    /// a re-fit is attempted.
    ///
    /// Default: `0.75`. Markers with `own_radius / neighbor_median < 0.75` are
    /// flagged. A value of ~0.64 is expected for an inner-as-outer confusion
    /// (inner radius ≈ 0.49 × outer radius → ratio = 0.49 / 0.77 ≈ 0.64 when
    /// inner accounts for the inner/outer ratio of the ring marker geometry).
    pub ratio_threshold: f32,
    /// Number of nearest neighbors used to compute the median outer radius.
    ///
    /// Default: `6` (matching the hex-lattice neighbor count). Self is always
    /// excluded by passing k+1 to the neighbor function.
    pub k_neighbors: usize,
    /// Minimum fraction of angular samples (rays) whose radial peak must agree
    /// with the selected hypothesis radius during the recovery re-estimation.
    ///
    /// Lower than the production default (0.35) because blurry outer edges
    /// scatter per-θ peaks more widely. Default: `0.18`.
    pub min_theta_consistency: f32,
    /// Minimum fraction of angular rays with valid (in-bounds) samples during
    /// the recovery re-estimation. Default: `0.40`.
    pub min_theta_coverage: f32,
    /// Per-ray radius refinement half-width (pixels) during recovery. Wider
    /// than production (1.0 px) to catch the flat-topped derivative peaks that
    /// occur under blur. Default: `2.5`.
    #[cfg_attr(feature = "schemars", schemars(extend("x-unit" = "px")))]
    pub refine_halfwidth_px: f32,
    /// Maximum allowed fractional deviation of the recovered outer radius from
    /// the neighbor-median corrected radius: `|r_recovered - r_corrected| /
    /// r_corrected ≤ size_gate_tolerance`. Prevents the relaxed estimator from
    /// accepting a re-locked inner-ring fit. Default: `0.25`.
    pub size_gate_tolerance: f32,
}

impl Default for InnerAsOuterRecoveryConfig {
    fn default() -> Self {
        Self {
            enable: true,
            ratio_threshold: 0.75,
            k_neighbors: 6,
            min_theta_consistency: 0.18,
            min_theta_coverage: 0.40,
            refine_halfwidth_px: 2.5,
            size_gate_tolerance: 0.25,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_correction_config_defaults_are_stable() {
        let cfg = IdCorrectionConfig::default();
        assert!(cfg.enable);
        assert_eq!(
            cfg.auto_search_radius_outer_muls,
            vec![2.4, 2.9, 3.5, 4.2, 5.0]
        );
        assert!((cfg.consistency_outer_mul - 3.2).abs() < 1e-9);
        assert_eq!(cfg.consistency_min_neighbors, 1);
        assert_eq!(cfg.consistency_min_support_edges, 1);
        assert!((cfg.consistency_max_contradiction_frac - 0.5).abs() < 1e-6);
        assert!(cfg.soft_lock_exact_decode);
        assert_eq!(cfg.min_votes, 2);
        assert_eq!(cfg.min_votes_recover, 1);
        assert!((cfg.min_vote_weight_frac - 0.55).abs() < 1e-6);
        assert!((cfg.h_reproj_gate_px - 30.0).abs() < 1e-9);
        assert!(cfg.homography_fallback_enable);
        assert_eq!(cfg.homography_min_trusted, 24);
        assert_eq!(cfg.homography_min_inliers, 12);
        assert_eq!(cfg.max_iters, 5);
        assert!(!cfg.remove_unverified);
        assert!((cfg.seed_min_confidence - 0.7).abs() < 1e-6);
    }

    #[test]
    fn id_correction_config_unknown_fields_are_silently_ignored() {
        // Old config JSON with fields that no longer exist — serde should ignore them
        // and fill in current defaults for the missing new fields.
        let json = r#"{
            "enable": true,
            "neighbor_search_radius_px": null,
            "homography_ransac_max_iters": 1200,
            "homography_use_recovered_seeds": false,
            "homography_candidate_top_k": 19,
            "min_votes": 2,
            "min_votes_recover": 1,
            "min_vote_weight_frac": 0.55,
            "h_reproj_gate_px": 30.0,
            "max_iters": 5,
            "remove_unverified": false,
            "seed_min_decode_confidence": 0.7
        }"#;
        let cfg: IdCorrectionConfig =
            serde_json::from_str(json).expect("deserialize old id correction config");
        assert_eq!(
            cfg.auto_search_radius_outer_muls,
            vec![2.4, 2.9, 3.5, 4.2, 5.0]
        );
        assert!((cfg.consistency_outer_mul - 3.2).abs() < 1e-9);
        assert_eq!(cfg.consistency_min_neighbors, 1);
        assert_eq!(cfg.consistency_min_support_edges, 1);
        assert!(cfg.homography_fallback_enable);
        assert_eq!(cfg.homography_min_trusted, 24);
        assert_eq!(cfg.homography_min_inliers, 12);
    }

    #[test]
    fn projective_center_rejects_pre_0_8_shift_key() {
        // The 0.8.0 rename's alias is gone: the old key fails loudly.
        assert!(
            serde_json::from_str::<ProjectiveCenterConfig>(r#"{"max_center_shift_px": 7.5}"#)
                .is_err()
        );
        let cfg: ProjectiveCenterConfig =
            serde_json::from_str(r#"{"max_correction_shift_px": 3.0}"#).expect("deserialize");
        assert_eq!(cfg.max_correction_shift_px, Some(3.0));
    }

    #[test]
    fn photometric_rejects_pre_0_20_shift_key() {
        // Renamed to `max_correction_shift_px` in 0.20; the old key fails
        // loudly instead of silently dropping the setting.
        assert!(
            serde_json::from_str::<PhotometricConfig>(r#"{"max_center_shift_px": 2.0}"#).is_err()
        );
        let cfg: PhotometricConfig =
            serde_json::from_str(r#"{"max_correction_shift_px": 2.0}"#).expect("deserialize");
        assert_eq!(cfg.max_correction_shift_px, Some(2.0));
    }
}
