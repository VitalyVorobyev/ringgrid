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
//! let centers = find_ellipse_centers(&image, &config)?;
//! for c in &centers {
//!     println!("center at ({:.1}, {:.1}), score={:.1}", c.x, c.y, c.score);
//! }
//! # Ok::<(), ringgrid::ConfigError>(())
//! ```

mod config;

pub use crate::api::{propose_with_heatmap_and_marker_scale, propose_with_marker_scale};
pub use config::ProposalConfig;

use std::collections::HashMap;

use image::GrayImage;

use crate::validation::ConfigError;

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
#[non_exhaustive]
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
///
/// # Errors
///
/// [`ConfigError`] when a field of `config` has a value the proposal stage
/// cannot use.
pub fn find_ellipse_centers(
    gray: &GrayImage,
    config: &ProposalConfig,
) -> Result<Vec<Proposal>, ConfigError> {
    config.validate("")?;
    Ok(ImageGradient::new(gray).proposals(config))
}

/// Detect candidate ellipse centers and return the vote heatmap.
///
/// The heatmap is the post-smoothed RSD accumulator in row-major order
/// with shape `[image_height, image_width]`.
///
/// # Errors
///
/// As [`find_ellipse_centers`].
pub fn find_ellipse_centers_with_heatmap(
    gray: &GrayImage,
    config: &ProposalConfig,
) -> Result<ProposalResult, ConfigError> {
    config.validate("")?;
    Ok(ImageGradient::new(gray).proposals_with_heatmap(config))
}

// ── Internal: radsym RSD adapter ─────────────────────────────────────────

/// Build RSD radii from the continuous `[r_min, r_max]` range.
///
/// Tests integer radii from `r_min` to `r_max` with stride `step` (at least
/// 1). `step > 1` subsamples the radius set to cut voting cost roughly
/// proportionally; the maximum radius is always included so the largest
/// features still cast votes. The pipeline's `ProposalDownscale` independently
/// reduces the image (and thus the radii) for large images.
fn build_radii(r_min: f32, r_max: f32, step: u32) -> Vec<u32> {
    let lo = (r_min.ceil() as u32).max(1);
    let hi = r_max.floor() as u32;
    if hi < lo {
        return Vec::new();
    }
    let mut radii: Vec<u32> = (lo..=hi).step_by(step as usize).collect();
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
        self.vote(config)
            .map(|response| extract(&response, config))
            .unwrap_or_default()
    }

    /// Proposals and vote heatmap for `config` (see
    /// [`find_ellipse_centers_with_heatmap`]).
    pub(crate) fn proposals_with_heatmap(&self, config: &ProposalConfig) -> ProposalResult {
        let n = self.width as usize * self.height as usize;
        let (proposals, heatmap) = match self.vote(config) {
            Some(response) => (
                extract(&response, config),
                response.into_response().into_data(),
            ),
            None => (Vec::new(), vec![0.0; n]),
        };
        ProposalResult {
            image_size: [self.width, self.height],
            heatmap,
            proposals,
        }
    }

    /// Proposals for several passes over this gradient, in `configs` order.
    ///
    /// Passes with the same gradient threshold are voted together
    /// (`radsym::rsd_response_fused_bands`): each distinct radius of the group
    /// is voted once, and each pass gets its own response map, equal to its
    /// own fused vote up to `f32` summation order. Each pass then runs its
    /// own peak extraction. A pass alone in its group is [`Self::proposals`].
    /// The output depends only on the passes and the image, not on the thread
    /// count.
    pub(crate) fn proposals_together(&self, configs: &[&ProposalConfig]) -> Vec<Vec<Proposal>> {
        self.proposals_together_within(configs, RESPONSE_BUDGET_BYTES)
    }

    /// [`Self::proposals_together`] holding at most `budget_bytes` of response
    /// maps at once (at least one): a larger group is voted in consecutive
    /// chunks of passes.
    fn proposals_together_within(
        &self,
        configs: &[&ProposalConfig],
        budget_bytes: usize,
    ) -> Vec<Vec<Proposal>> {
        let mut out = vec![Vec::new(); configs.len()];
        let Some((gradient, _)) = &self.field else {
            return out;
        };

        // Group the passes that vote at all by absolute gradient threshold,
        // in order of first appearance.
        let mut groups: Vec<VoteGroup> = Vec::new();
        for (index, config) in configs.iter().enumerate() {
            let Some((radii, threshold)) = self.vote_plan(config) else {
                continue;
            };
            match groups
                .iter_mut()
                .find(|g| g.threshold.to_bits() == threshold.to_bits())
            {
                Some(group) => group.passes.push((index, radii)),
                None => groups.push(VoteGroup {
                    threshold,
                    passes: vec![(index, radii)],
                }),
            }
        }

        let map_bytes = self.width as usize * self.height as usize * size_of::<f32>();
        let maps_per_call = (budget_bytes / map_bytes).max(1);
        for VoteGroup { threshold, passes } in groups {
            for chunk in passes.chunks(maps_per_call) {
                let radii: Vec<&[u32]> = chunk.iter().map(|(_, r)| r.as_slice()).collect();
                let Some(responses) = vote_together(gradient, &radii, threshold) else {
                    continue; // radsym rejected the vote: no proposals
                };
                let indexed: Vec<_> = chunk.iter().map(|(i, _)| *i).zip(responses).collect();
                let extracted = crate::parallel::map_ordered(&indexed, |(index, response)| {
                    extract(response, configs[*index])
                });
                for ((index, _), proposals) in indexed.iter().zip(extracted) {
                    out[*index] = proposals;
                }
            }
        }
        out
    }

    /// The radii and absolute gradient threshold `config` votes with; `None`
    /// when it cannot produce proposals on this image.
    fn vote_plan(&self, config: &ProposalConfig) -> Option<(Vec<u32>, f32)> {
        let (_, max_mag) = self.field.as_ref()?;
        if config.r_max < config.r_min {
            return None;
        }
        let radii = build_radii(config.r_min, config.r_max, config.radius_step);
        // The gradient threshold is relative to the image's peak magnitude.
        (!radii.is_empty()).then(|| (radii, config.grad_threshold * max_mag))
    }

    /// The fused RSD response of one pass.
    fn vote(&self, config: &ProposalConfig) -> Option<radsym::ResponseMap> {
        let (gradient, _) = self.field.as_ref()?;
        let (radii, threshold) = self.vote_plan(config)?;
        fused(gradient, radii, threshold)
    }
}

// Note: radsym offers `thin_gradient` (Canny-style gradient-direction NMS
// before voting). Measured on this fused-RSD path it is a net ~14 %
// proposal-stage *regression* with no accuracy gain — the fused single-blur
// voting is no longer pixel-count-dominated, so the extra full-image thinning
// pass costs more than the voting pixels it removes. Deliberately not used;
// see docs/performance.md (bottlenecks and levers) for the A/B evidence.

/// Passes that vote with one absolute gradient threshold.
struct VoteGroup {
    threshold: f32,
    /// `(pass index, radii)`, in pass order.
    passes: Vec<(usize, Vec<u32>)>,
}

/// Both polarities: ring edges vote towards the centre from either side.
const POLARITY: radsym::Polarity = radsym::Polarity::Both;

/// Gaussian smoothing of a response map, relative to its median radius.
const SMOOTHING_FACTOR: f32 = 0.5;

/// Cap on the response maps one shared voting call holds at once (one `f32`
/// image per pass): 16 adaptive passes of a 720×540 image take 25 MiB; on a
/// 12-megapixel image the passes are voted eleven at a time.
const RESPONSE_BUDGET_BYTES: usize = 512 << 20;

/// One pass's fused RSD response; `None` if radsym rejects the vote.
fn fused(
    gradient: &radsym::GradientField,
    radii: Vec<u32>,
    threshold: f32,
) -> Option<radsym::ResponseMap> {
    // radsym's `RsdConfig` is `#[non_exhaustive]`, so it cannot be built with
    // a struct literal from outside the crate. Start from the defaults and
    // override the fields the proposal stage drives.
    let mut rsd_config = radsym::RsdConfig::default();
    rsd_config.radii = radii;
    rsd_config.gradient_threshold = threshold;
    rsd_config.polarity = POLARITY;
    rsd_config.smoothing_factor = SMOOTHING_FACTOR;
    radsym::rsd_response_fused(gradient, &rsd_config).ok()
}

/// The response maps of passes voting at `radii` (one set per pass) with one
/// gradient threshold, in pass order: one shared vote, or the pass's own fused
/// vote when it is alone. `None` if radsym rejects the vote.
fn vote_together(
    gradient: &radsym::GradientField,
    radii: &[&[u32]],
    threshold: f32,
) -> Option<Vec<radsym::ResponseMap>> {
    if let [radii] = radii {
        return fused(gradient, radii.to_vec(), threshold).map(|response| vec![response]);
    }
    let bands = radii
        .iter()
        .map(|radii| radsym::RsdBand::new(radii.to_vec(), SMOOTHING_FACTOR))
        .collect();
    let config = radsym::RsdBandsConfig::new(bands, threshold, POLARITY);
    radsym::rsd_response_fused_bands(gradient, &config).ok()
}

/// Peak extraction of one pass on its response map: NMS above
/// `min_vote_frac` of the peak, then greedy suppression to `min_distance`.
fn extract(response: &radsym::ResponseMap, config: &ProposalConfig) -> Vec<Proposal> {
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

    // Peaks kept for the distance suppression: more than a small cap asks for,
    // because the suppression drops some of them.
    let peak_budget = config.max_candidates.map_or(usize::MAX, |n| n.max(512));

    // radsym's `NmsConfig` is `#[non_exhaustive]`; override post-default.
    let mut nms_config = radsym::NmsConfig::default();
    nms_config.radius = nms_radius;
    nms_config.threshold = nms_threshold;
    nms_config.max_detections = peak_budget;

    let peaks = radsym::extract_proposals(response, &nms_config, POLARITY)
        .into_iter()
        .map(|p| Proposal {
            x: p.seed.position.x,
            y: p.seed.position.y,
            score: p.seed.score,
        });
    suppress_within(
        peaks,
        config.min_distance,
        config.max_candidates.unwrap_or(usize::MAX),
    )
}

/// Greedy distance suppression: keep each peak, best first, unless a kept one
/// is closer than `min_distance`; stop at `max_kept`.
///
/// Kept peaks are looked up by grid cell. Without a candidate cap a large
/// textured image has tens of thousands of peaks, too many to compare all
/// pairs.
fn suppress_within(
    peaks: impl Iterator<Item = Proposal>,
    min_distance: f32,
    max_kept: usize,
) -> Vec<Proposal> {
    let min_distance_sq = min_distance.max(0.0).powi(2);
    // Slightly wider than the distance, so that rounding in the division
    // cannot put two peaks in reach of each other more than one cell apart.
    let cell_size = (1.001 * min_distance).max(1.0);
    let cell_of = |p: &Proposal| ((p.x / cell_size) as i32, (p.y / cell_size) as i32);
    let mut kept_by_cell: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    let mut kept: Vec<Proposal> = Vec::new();
    for peak in peaks {
        if kept.len() == max_kept {
            break;
        }
        let (cx, cy) = cell_of(&peak);
        let is_suppressed = (cx - 1..=cx + 1)
            .flat_map(|x| (cy - 1..=cy + 1).map(move |y| (x, y)))
            .filter_map(|cell| kept_by_cell.get(&cell))
            .flatten()
            .any(|&i| {
                let (dx, dy) = (peak.x - kept[i].x, peak.y - kept[i].y);
                dx * dx + dy * dy < min_distance_sq
            });
        if !is_suppressed {
            kept_by_cell.entry((cx, cy)).or_default().push(kept.len());
            kept.push(peak);
        }
    }
    kept
}

#[cfg(test)]
mod tests;
