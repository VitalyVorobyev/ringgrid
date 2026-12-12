//! Radial symmetry center detection for ellipse/circle proposals.
//!
//! This module detects candidate ellipse/circle centers in grayscale images
//! using radsym's Radial Symmetry Detector (RSD). For each pixel with a strong
//! gradient, magnitude-weighted votes are cast along the gradient direction at
//! discrete radii. Elliptical features produce peaks in the accumulator at
//! their centers because gradient vectors from the boundary converge radially.
//!
//! # Standalone usage
//!
//! [`find_ellipse_centers`] and [`find_ellipse_centers_with_heatmap`] are
//! self-contained and take no ringgrid-specific types (board layouts, marker
//! specs, etc.). [`propose_with_marker_scale`] and
//! [`propose_with_heatmap_and_marker_scale`] derive the configuration from a
//! target layout and a marker scale prior instead, as the detector does.
//!
//! ```no_run
//! use ringgrid::proposal::{find_ellipse_centers, ProposalConfig};
//!
//! let image = image::open("photo.png").unwrap().to_luma8();
//! let config = ProposalConfig::new(5.0, 25.0, 10.0);
//! let centers = find_ellipse_centers(&image, &config);
//! for c in &centers {
//!     println!("center at ({:.1}, {:.1}), score={:.1}", c.x, c.y, c.score);
//! }
//! ```

mod config;

pub use crate::api::{propose_with_heatmap_and_marker_scale, propose_with_marker_scale};
pub use config::ProposalConfig;

use image::GrayImage;

// ── Public types ─────────────────────────────────────────────────────────

/// A proposed ellipse center with its vote score.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Proposal {
    /// X coordinate (pixels).
    pub x: f32,
    /// Y coordinate (pixels).
    pub y: f32,
    /// Accumulator peak score.
    pub score: f32,
}

/// Proposals together with the vote heatmap for visualization or custom
/// processing.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ProposalResult {
    /// Image dimensions `[width, height]`.
    pub image_size: [u32; 2],
    /// Post-smoothing vote accumulator, row-major `[height × width]`.
    pub heatmap: Vec<f32>,
    /// Proposals sorted by score (highest first).
    pub proposals: Vec<Proposal>,
}

// ── Public entry points ──────────────────────────────────────────────────

/// Detect candidate ellipse centers via radial symmetry voting.
///
/// Returns proposals sorted by score (highest first), with all pairs
/// separated by at least [`ProposalConfig::min_distance`] pixels.
pub fn find_ellipse_centers(gray: &GrayImage, config: &ProposalConfig) -> Vec<Proposal> {
    ImageGradient::new(gray).proposals(config)
}

/// Detect candidate ellipse centers and return the vote heatmap.
///
/// The heatmap is the post-smoothed RSD accumulator in row-major order
/// with shape `[image_height, image_width]`.
pub fn find_ellipse_centers_with_heatmap(
    gray: &GrayImage,
    config: &ProposalConfig,
) -> ProposalResult {
    ImageGradient::new(gray).proposals_with_heatmap(config)
}

// ── Internal: radsym RSD adapter ─────────────────────────────────────────

/// Build RSD radii from the continuous `[r_min, r_max]` range.
///
/// Tests integer radii from `r_min` to `r_max` with stride `step` (clamped to
/// ≥ 1). `step > 1` subsamples the radius set to cut voting cost roughly
/// proportionally; the maximum radius is always included so the largest
/// features still cast votes. The pipeline's `ProposalDownscale` independently
/// reduces the image (and thus the radii) for large images.
fn build_radii(r_min: f32, r_max: f32, step: u32) -> Vec<u32> {
    let lo = (r_min.ceil() as u32).max(1);
    let hi = r_max.floor() as u32;
    if hi < lo {
        return Vec::new();
    }
    let step = step.max(1) as usize;
    let mut radii: Vec<u32> = (lo..=hi).step_by(step).collect();
    // Keep the top of the range even when the stride skips past it.
    if radii.last() != Some(&hi) {
        radii.push(hi);
    }
    radii
}

/// The radius-independent half of proposal generation for one image: its
/// Scharr gradient field and peak gradient magnitude.
///
/// A proposal pass depends on the image only through this, so every pass over
/// the same image can share one — multi-scale and adaptive detection run one
/// pass per scale tier over the same image and compute its gradient once.
/// [`proposals`](Self::proposals) is bit-identical to
/// [`find_ellipse_centers`] on the image the gradient was taken from.
pub(crate) struct ImageGradient {
    width: u32,
    height: u32,
    /// The gradient field and its peak magnitude; `None` when the image yields
    /// no proposals whatever the radii (smaller than 4×4, or flat).
    field: Option<(radsym::GradientField, f32)>,
}

impl ImageGradient {
    pub(crate) fn new(gray: &GrayImage) -> Self {
        let (width, height) = gray.dimensions();
        let field = (width >= 4 && height >= 4)
            .then(|| {
                // Convert GrayImage → radsym::ImageView (zero-copy)
                let view =
                    radsym::ImageView::from_slice(gray.as_raw(), width as usize, height as usize)
                        .expect("GrayImage dimensions always valid");
                // Scharr gradient (matches the old internal code's operator)
                radsym::scharr_gradient(&view).ok()
            })
            .flatten()
            .map(|gradient| {
                let max_mag = gradient.max_magnitude();
                (gradient, max_mag)
            })
            .filter(|&(_, max_mag)| max_mag >= 1e-6);
        Self {
            width,
            height,
            field,
        }
    }

    /// Image dimensions `(width, height)`.
    pub(crate) fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Proposals for `config` (see [`find_ellipse_centers`]).
    pub(crate) fn proposals(&self, config: &ProposalConfig) -> Vec<Proposal> {
        self.compute(config, false).0
    }

    /// Proposals and vote heatmap for `config` (see
    /// [`find_ellipse_centers_with_heatmap`]).
    pub(crate) fn proposals_with_heatmap(&self, config: &ProposalConfig) -> ProposalResult {
        let n = self.width as usize * self.height as usize;
        let (proposals, heatmap) = self.compute(config, true);
        ProposalResult {
            image_size: [self.width, self.height],
            heatmap: heatmap.unwrap_or_else(|| vec![0.0; n]),
            proposals,
        }
    }

    /// Core implementation: run radsym RSD and convert results.
    fn compute(
        &self,
        config: &ProposalConfig,
        keep_heatmap: bool,
    ) -> (Vec<Proposal>, Option<Vec<f32>>) {
        let empty = || {
            let heatmap =
                keep_heatmap.then(|| vec![0.0; self.width as usize * self.height as usize]);
            (Vec::new(), heatmap)
        };
        let Some((gradient, max_mag)) = &self.field else {
            return empty();
        };
        if config.r_max < config.r_min {
            return empty();
        }
        let radii = build_radii(config.r_min, config.r_max, config.radius_step);
        if radii.is_empty() {
            return empty();
        }

        // Note: radsym 0.4.1 offers `thin_gradient` (Canny-style gradient-direction
        // NMS before voting). Measured on this fused-RSD path it is a net ~14 %
        // proposal-stage *regression* with no accuracy gain — the fused single-blur
        // voting is no longer pixel-count-dominated, so the extra full-image thinning
        // pass costs more than the voting pixels it removes. Deliberately not used;
        // see docs/performance.md (bottlenecks and levers) for the A/B evidence.

        // Translate relative gradient threshold to absolute
        let abs_threshold = config.grad_threshold * max_mag;

        // radsym's `RsdConfig` is `#[non_exhaustive]`, so it cannot be built with
        // a struct literal from outside the crate. Start from the defaults and
        // override the fields the proposal stage drives.
        let mut rsd_config = radsym::RsdConfig::default();
        rsd_config.radii = radii;
        rsd_config.gradient_threshold = abs_threshold;
        rsd_config.polarity = radsym::Polarity::Both;
        rsd_config.smoothing_factor = 0.5;

        let response = match radsym::rsd_response_fused(gradient, &rsd_config) {
            Ok(r) => r,
            Err(_) => return empty(),
        };

        // Translate min_vote_frac to absolute NMS threshold
        let response_max = response
            .response()
            .data()
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        let nms_threshold = config.min_vote_frac * response_max;

        // NMS radius: cap at 10 for efficiency
        let nms_radius = (config.min_distance as usize).clamp(1, 10);

        // Initial budget: generous to allow distance suppression to work properly
        let initial_budget = config.max_candidates.unwrap_or(4096).max(512);

        // radsym's `NmsConfig` is `#[non_exhaustive]`; override post-default.
        let mut nms_config = radsym::NmsConfig::default();
        nms_config.radius = nms_radius;
        nms_config.threshold = nms_threshold;
        nms_config.max_detections = initial_budget;

        let radsym_proposals =
            radsym::extract_proposals(&response, &nms_config, radsym::Polarity::Both);

        // Apply greedy distance suppression
        let max_detections = config.max_candidates.unwrap_or(initial_budget);
        let suppressed = radsym::suppress_proposals_by_distance(
            &radsym_proposals,
            config.min_distance,
            max_detections,
        );

        // Convert radsym::Proposal → ringgrid::Proposal
        let proposals: Vec<Proposal> = suppressed
            .iter()
            .map(|p| Proposal {
                x: p.seed.position.x,
                y: p.seed.position.y,
                score: p.seed.score,
            })
            .collect();

        // Extract heatmap if requested
        let heatmap = if keep_heatmap {
            Some(response.into_response().into_data())
        } else {
            drop(response);
            None
        };

        (proposals, heatmap)
    }
}

#[cfg(test)]
mod tests;
