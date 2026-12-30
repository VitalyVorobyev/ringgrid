//! The pipeline's proposal stage: the configured proposal downscale, and the
//! image gradient that every proposal pass over one image shares.

use std::sync::OnceLock;

use image::GrayImage;

use crate::detector::{DetectConfig, ProposalDownscale};
use crate::proposal::{ImageGradient, Proposal, ProposalConfig, ProposalResult};

/// Largest proposal downscale factor.
const MAX_DOWNSCALE: usize = ProposalDownscale::MAX_FACTOR as usize;

/// One image as the proposal stage sees it, at each downscale factor.
///
/// A proposal pass depends on the image only through the (downscaled) image's
/// gradient field ([`ImageGradient`]), which does not depend on the voting
/// radii. Multi-scale and adaptive detection run one pass per scale tier over
/// the same image, so each factor's downscaled image and gradient are built on
/// first use and shared by every later pass — results are bit-identical to
/// building them per pass. Safe to share across threads.
pub(crate) struct ProposalImage<'a> {
    gray: &'a GrayImage,
    levels: [OnceLock<Level>; MAX_DOWNSCALE],
}

/// The proposal input at one downscale factor.
struct Level {
    gradient: ImageGradient,
    /// Image-space size over level size per axis `(x, y)`; `None` at factor 1.
    upscale: Option<(f32, f32)>,
}

/// One proposal pass: a proposal config at a downscale factor.
#[derive(Debug, Clone)]
pub(crate) struct ProposalPass {
    /// Proposal downscale factor, in `[1, MAX_DOWNSCALE]`.
    factor: u32,
    /// The pass's config in image-space pixels.
    config: ProposalConfig,
}

impl ProposalPass {
    /// The pass of a detection config: its proposal config and downscale.
    pub(crate) fn of(config: &DetectConfig) -> Self {
        Self {
            factor: downscale_factor(config),
            config: config.advanced.proposal.clone(),
        }
    }

    /// A raw proposal config on the full-resolution image.
    pub(crate) fn full_resolution(config: ProposalConfig) -> Self {
        Self { factor: 1, config }
    }
}

impl<'a> ProposalImage<'a> {
    pub(crate) fn new(gray: &'a GrayImage) -> Self {
        Self {
            gray,
            levels: Default::default(),
        }
    }

    /// The full-resolution image.
    pub(crate) fn gray(&self) -> &'a GrayImage {
        self.gray
    }

    /// Proposal seeds for `config` (its proposal config and downscale).
    pub(crate) fn seeds(&self, config: &DetectConfig) -> Vec<Proposal> {
        let pass = ProposalPass::of(config);
        let level = self.level(pass.factor);
        match level.upscale {
            None => level.gradient.proposals(&pass.config),
            Some((scale_x, scale_y)) => rescale_proposals_to_image_space(
                level
                    .gradient
                    .proposals(&scaled_config(&pass.config, scale_x, scale_y)),
                scale_x,
                scale_y,
            ),
        }
    }

    /// Proposal seeds of several passes, in `passes` order, computed
    /// together: the passes at one downscale factor share their voting
    /// ([`ImageGradient::proposals_together`]). For a pass alone at its
    /// factor this is [`Self::seeds`].
    pub(crate) fn seeds_together(&self, passes: &[ProposalPass]) -> Vec<Vec<Proposal>> {
        let mut out = vec![Vec::new(); passes.len()];
        let mut factors: Vec<u32> = passes.iter().map(|p| p.factor).collect();
        factors.sort_unstable();
        factors.dedup();
        for factor in factors {
            let level = self.level(factor);
            let indices: Vec<usize> = (0..passes.len())
                .filter(|&i| passes[i].factor == factor)
                .collect();
            let configs: Vec<ProposalConfig> = indices
                .iter()
                .map(|&i| match level.upscale {
                    None => passes[i].config.clone(),
                    Some((sx, sy)) => scaled_config(&passes[i].config, sx, sy),
                })
                .collect();
            let refs: Vec<&ProposalConfig> = configs.iter().collect();
            let seeds = level.gradient.proposals_together(&refs);
            for (i, seeds) in indices.into_iter().zip(seeds) {
                out[i] = match level.upscale {
                    None => seeds,
                    Some((sx, sy)) => rescale_proposals_to_image_space(seeds, sx, sy),
                };
            }
        }
        out
    }

    /// Proposals and vote heatmap for `config`, in image space.
    pub(crate) fn result(&self, config: &DetectConfig) -> ProposalResult {
        let factor = downscale_factor(config);
        let level = self.level(factor);
        let Some((scale_x, scale_y)) = level.upscale else {
            return level
                .gradient
                .proposals_with_heatmap(&config.advanced.proposal);
        };
        let scaled = scaled_config(&config.advanced.proposal, scale_x, scale_y);
        let small = level.gradient.proposals_with_heatmap(&scaled);
        let (w, h) = self.gray.dimensions();
        let (small_w, small_h) = level.gradient.dimensions();
        ProposalResult {
            image_size: [w, h],
            proposals: rescale_proposals_to_image_space(small.proposals, scale_x, scale_y),
            heatmap: resize_heatmap_to_image_space(small.heatmap, small_w, small_h, w, h),
        }
    }

    fn level(&self, factor: u32) -> &Level {
        self.levels[factor as usize - 1].get_or_init(|| {
            if factor == 1 {
                return Level {
                    gradient: ImageGradient::new(self.gray),
                    upscale: None,
                };
            }
            // The image is resized to `(w/factor, h/factor)` with triangle
            // (bilinear) interpolation; proposals found on it are scaled back
            // to image space by the actual resize ratios.
            let (w, h) = self.gray.dimensions();
            let small_w = (w / factor).max(4);
            let small_h = (h / factor).max(4);
            let small = image::imageops::resize(
                self.gray,
                small_w,
                small_h,
                image::imageops::FilterType::Triangle,
            );
            Level {
                gradient: ImageGradient::new(&small),
                upscale: Some((w as f32 / small_w as f32, h as f32 / small_h as f32)),
            }
        })
    }
}

fn downscale_factor(config: &DetectConfig) -> u32 {
    config
        .advanced
        .proposal_downscale
        .resolve(config.marker_scale())
}

/// `config` with its pixel distances scaled down to a downscaled image.
fn scaled_config(config: &ProposalConfig, scale_x: f32, scale_y: f32) -> ProposalConfig {
    let distance_scale = 0.5 * (scale_x + scale_y);
    let mut scaled = config.clone();
    scaled.r_min /= distance_scale;
    scaled.r_max /= distance_scale;
    scaled.min_distance /= distance_scale;
    scaled
}

fn rescale_proposals_to_image_space(
    proposals: Vec<Proposal>,
    scale_x: f32,
    scale_y: f32,
) -> Vec<Proposal> {
    proposals
        .into_iter()
        .map(|p| Proposal {
            x: p.x * scale_x,
            y: p.y * scale_y,
            score: p.score,
        })
        .collect()
}

fn resize_heatmap_to_image_space(
    heatmap: Vec<f32>,
    small_w: u32,
    small_h: u32,
    w: u32,
    h: u32,
) -> Vec<f32> {
    let heatmap_img =
        image::ImageBuffer::<image::Luma<f32>, Vec<f32>>::from_raw(small_w, small_h, heatmap)
            .expect("proposal heatmap dimensions match");
    image::imageops::resize(&heatmap_img, w, h, image::imageops::FilterType::Triangle).into_raw()
}

/// Proposal seeds for `config` on `gray`.
pub(crate) fn proposal_seeds_for_config(gray: &GrayImage, config: &DetectConfig) -> Vec<Proposal> {
    ProposalImage::new(gray).seeds(config)
}

/// Proposals and vote heatmap for `config` on `gray`.
pub(crate) fn proposal_result_for_config(
    gray: &GrayImage,
    config: &DetectConfig,
) -> ProposalResult {
    ProposalImage::new(gray).result(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposal_rescaling_uses_actual_resize_ratios() {
        let proposals = vec![Proposal {
            x: 24.0,
            y: 23.0,
            score: 7.0,
        }];

        let scaled = rescale_proposals_to_image_space(proposals, 101.0 / 25.0, 98.0 / 24.0);
        let best = scaled[0];

        assert!((best.x - 96.96).abs() < 1.0e-5);
        assert!((best.y - (23.0 * 98.0 / 24.0)).abs() < 1.0e-5);
        assert_ne!(best.x.to_bits(), (24.0f32 * 4.0f32).to_bits());
        assert_ne!(best.y.to_bits(), (23.0f32 * 4.0f32).to_bits());
    }

    /// A shared `ProposalImage` serves every pass exactly as a fresh one does,
    /// at every downscale factor and in any order.
    #[test]
    fn shared_image_matches_fresh_passes() {
        let gray = crate::test_utils::draw_ring_image(200, 160, [90.0, 80.0], 30.0, 15.0, 30, 220);
        let shared = ProposalImage::new(&gray);
        let mut config = DetectConfig::from_target(crate::TargetLayout::default_hex());
        for factor in [2u32, 1, 4, 3, 1, 2] {
            for (d_min, d_max) in [(14.0, 66.0), (8.0, 24.0), (36.0, 100.0)] {
                config.set_scale(crate::ScaleMode::Fixed(crate::MarkerScalePrior::new(
                    d_min, d_max,
                )));
                config.advanced.proposal_downscale =
                    crate::config::ProposalDownscale::Factor(factor);
                let seeds = shared.seeds(&config);
                assert_eq!(seeds, proposal_seeds_for_config(&gray, &config));
                if factor == 1 {
                    let direct =
                        crate::proposal::find_ellipse_centers(&gray, &config.advanced.proposal)
                            .expect("valid config");
                    assert_eq!(seeds, direct);
                }
                assert_eq!(
                    shared.result(&config),
                    proposal_result_for_config(&gray, &config)
                );
            }
        }
    }

    /// Passes computed together are grouped by downscale factor and come back
    /// in pass order: each pass gets what the passes at its own factor give
    /// together, and a pass alone is exactly [`ProposalImage::seeds`].
    #[test]
    fn seeds_together_groups_by_factor_in_pass_order() {
        let gray = crate::test_utils::draw_ring_image(200, 160, [90.0, 80.0], 30.0, 15.0, 30, 220);
        let image = ProposalImage::new(&gray);
        let configs: Vec<DetectConfig> = [
            (1u32, 14.0, 66.0),
            (2, 8.0, 24.0),
            (1, 36.0, 100.0),
            (2, 20.0, 80.0),
        ]
        .into_iter()
        .map(|(factor, d_min, d_max)| {
            let mut config = DetectConfig::from_target(crate::TargetLayout::default_hex())
                .with_scale(crate::ScaleMode::Fixed(crate::MarkerScalePrior::new(
                    d_min, d_max,
                )));
            config.advanced.proposal_downscale = crate::config::ProposalDownscale::Factor(factor);
            config
        })
        .collect();
        let passes: Vec<ProposalPass> = configs.iter().map(ProposalPass::of).collect();

        let together = image.seeds_together(&passes);
        let factor_1 = image.seeds_together(&[passes[0].clone(), passes[2].clone()]);
        let factor_2 = image.seeds_together(&[passes[1].clone(), passes[3].clone()]);
        assert_eq!(
            together,
            vec![
                factor_1[0].clone(),
                factor_2[0].clone(),
                factor_1[1].clone(),
                factor_2[1].clone(),
            ]
        );
        assert!(together.iter().any(|seeds| !seeds.is_empty()));
        for (config, pass) in configs.iter().zip(&passes) {
            assert_eq!(
                image.seeds_together(std::slice::from_ref(pass)),
                vec![image.seeds(config)]
            );
        }
    }
}
