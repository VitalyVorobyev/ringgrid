//! Top-level pipeline orchestrator: fit_decode → finalize.

use super::time_compat::{Instant, duration_ms};
use super::*;
use crate::detector::config::{MarkerScalePrior, ScaleTier, ScaleTiers};
use crate::detector::dedup::{MERGE_SIZE_K_NEIGHBORS, merge_multiscale_markers};
use crate::detector::marker_build::DetectionSource;
#[cfg(feature = "study")]
use crate::detector::photometric_refine::StudySink;
use crate::pixelmap::{PixelMapper, estimate_self_undistort};
use crate::proposal::{
    Proposal, ProposalConfig, ProposalResult, find_ellipse_centers,
    find_ellipse_centers_with_heatmap,
};
use image::{ImageBuffer, Luma};
use std::collections::HashSet;

pub(super) fn run(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    proposals: Vec<Proposal>,
    source: DetectionSource,
) -> PipelineResult {
    let total_start = Instant::now();

    let fit_decode_start = Instant::now();
    let fit_markers = super::fit_decode::run(gray, config, mapper, proposals, source);
    let fit_decode_elapsed = fit_decode_start.elapsed();
    let fit_marker_count = fit_markers.len();

    let finalize_start = Instant::now();
    let mut result = super::finalize::run(gray, fit_markers, config, mapper);
    let finalize_elapsed = finalize_start.elapsed();
    let total_elapsed = total_start.elapsed();

    tracing::info!(
        markers_after_fit_decode = fit_marker_count,
        markers_final = result.markers.len(),
        fit_decode_ms = duration_ms(fit_decode_elapsed),
        finalize_ms = duration_ms(finalize_elapsed),
        total_ms = duration_ms(total_elapsed),
        "pipeline timing summary"
    );

    // Surface the downstream stage split on the result. `proposal_ms` is filled
    // in by `detect_single_pass`, which owns the proposal stage; the `total_ms`
    // recorded here covers fit/decode + finalize and is overwritten with the
    // full end-to-end total by the single-pass caller.
    result.timings = Some(StageTimings {
        fit_decode_ms: duration_ms(fit_decode_elapsed),
        finalize_ms: duration_ms(finalize_elapsed),
        total_ms: duration_ms(total_elapsed),
        ..StageTimings::default()
    });

    result
}

// ---------------------------------------------------------------------------
// Pass-2 orchestration (shared by two-pass and self-undistort)
// ---------------------------------------------------------------------------
fn run_pass2(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: &dyn PixelMapper,
    pass1: &PipelineResult,
) -> PipelineResult {
    let seed_params = &config.advanced.seed_proposals;
    let proposals = seed_proposals(&pass1.markers, seed_params.max_seeds);
    run(
        gray,
        config,
        Some(mapper),
        proposals,
        DetectionSource::SeededPass,
    )
}

// ---------------------------------------------------------------------------
// Downscaled proposal generation
// ---------------------------------------------------------------------------

/// Run proposal generation, optionally on a downscaled image copy.
///
/// When `factor > 1`, the image is resized to `(w/factor, h/factor)` using
/// triangle (bilinear) interpolation, proposals are found on the smaller image,
/// and coordinates are scaled back to original image space.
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
    let heatmap_img = ImageBuffer::<Luma<f32>, Vec<f32>>::from_raw(small_w, small_h, heatmap)
        .expect("proposal heatmap dimensions match");
    image::imageops::resize(&heatmap_img, w, h, image::imageops::FilterType::Triangle).into_raw()
}

/// Shared downscale setup: when `factor > 1`, produce the resized image, the
/// distance-scaled proposal config, and the x/y scale factors back to image
/// space. Returns `None` when no downscaling is needed (`factor <= 1`), so the
/// caller can run on the original image.
fn downscale_setup(
    gray: &GrayImage,
    proposal_config: &ProposalConfig,
    factor: u32,
) -> Option<(GrayImage, ProposalConfig, f32, f32)> {
    if factor <= 1 {
        return None;
    }

    let (w, h) = gray.dimensions();
    let small_w = (w / factor).max(4);
    let small_h = (h / factor).max(4);
    let scale_x = w as f32 / small_w as f32;
    let scale_y = h as f32 / small_h as f32;
    let distance_scale = 0.5 * (scale_x + scale_y);

    let small = image::imageops::resize(
        gray,
        small_w,
        small_h,
        image::imageops::FilterType::Triangle,
    );

    let mut scaled_config = proposal_config.clone();
    scaled_config.r_min /= distance_scale;
    scaled_config.r_max /= distance_scale;
    scaled_config.min_distance /= distance_scale;

    Some((small, scaled_config, scale_x, scale_y))
}

fn proposal_result_with_downscale(
    gray: &GrayImage,
    proposal_config: &ProposalConfig,
    factor: u32,
) -> ProposalResult {
    let Some((small, scaled_config, scale_x, scale_y)) =
        downscale_setup(gray, proposal_config, factor)
    else {
        return find_ellipse_centers_with_heatmap(gray, proposal_config);
    };

    let (w, h) = gray.dimensions();
    let (small_w, small_h) = small.dimensions();
    let small_result = find_ellipse_centers_with_heatmap(&small, &scaled_config);

    ProposalResult {
        image_size: [w, h],
        proposals: rescale_proposals_to_image_space(small_result.proposals, scale_x, scale_y),
        heatmap: resize_heatmap_to_image_space(small_result.heatmap, small_w, small_h, w, h),
    }
}

/// Proposal seeds only (no heatmap).
///
/// The detection pipeline discards the vote heatmap, so this skips computing it
/// — and, under downscaling, skips the full-image heatmap resize entirely. The
/// returned proposals are identical to those from
/// [`proposal_result_with_downscale`]; only the heatmap byproduct is omitted.
fn find_proposals_with_downscale(
    gray: &GrayImage,
    proposal_config: &ProposalConfig,
    factor: u32,
) -> Vec<Proposal> {
    match downscale_setup(gray, proposal_config, factor) {
        None => find_ellipse_centers(gray, proposal_config),
        Some((small, scaled_config, scale_x, scale_y)) => {
            let small_proposals = find_ellipse_centers(&small, &scaled_config);
            rescale_proposals_to_image_space(small_proposals, scale_x, scale_y)
        }
    }
}

pub(crate) fn proposal_seeds_for_config(gray: &GrayImage, config: &DetectConfig) -> Vec<Proposal> {
    let factor = config
        .advanced
        .proposal_downscale
        .resolve(config.marker_scale);
    find_proposals_with_downscale(gray, &config.advanced.proposal, factor)
}

pub(crate) fn proposal_result_for_config(
    gray: &GrayImage,
    config: &DetectConfig,
) -> ProposalResult {
    let factor = config
        .advanced
        .proposal_downscale
        .resolve(config.marker_scale);
    proposal_result_with_downscale(gray, &config.advanced.proposal, factor)
}

// ---------------------------------------------------------------------------
// Public entry points
//
// Each returns a finished result: its internal flow (the private function
// below without the `detect_` prefix), then the photometric stage, exactly
// once per call (`super::photometric`). The internal flows compose each
// other unrefined, so no pass, scale tier or adaptive candidate is refined on
// its own.
// ---------------------------------------------------------------------------

/// Single-pass detection in image coordinates.
pub fn detect_single_pass(gray: &GrayImage, config: &DetectConfig) -> PipelineResult {
    let result = single_pass(gray, config);
    super::photometric::finish(gray, config, None, result, None)
}

/// Two-pass detection: pass-1 without mapper, pass-2 with mapper + seeds.
///
/// Returned marker centers are always image-space (`MarkerRecord.center`).
/// When a mapper is active, mapper-frame centers are preserved in
/// `MarkerRecord.center_mapped` and homography frame metadata is set to
/// `DetectionFrame::Working`.
pub fn detect_with_mapper(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: &dyn PixelMapper,
) -> PipelineResult {
    let result = with_mapper(gray, config, mapper);
    super::photometric::finish(gray, config, Some(mapper), result, None)
}

/// Detect markers, then estimate and optionally apply a self-undistort model.
///
/// Runs a baseline pass first. If `config.self_undistort.enable` is true and
/// enough markers with edge points are available, estimates a division-model
/// mapper and re-runs pass-2 with seeded proposals.
pub fn detect_with_self_undistort(gray: &GrayImage, config: &DetectConfig) -> PipelineResult {
    let result = with_self_undistort(gray, config);
    super::photometric::finish(gray, config, None, result, None)
}

/// Detect markers across multiple scale tiers.
///
/// For each tier:
/// 1. Clones `config` and applies the tier's scale prior.
/// 2. Runs fit/decode + projective centers (`detect_premerge`).
///
/// After all tiers:
/// 3. Merges results with size-consistency-aware dedup
///    ([`merge_multiscale_markers`]).
/// 4. Runs grid labeling + anchoring + completion + final H refit once on the
///    merged pool.
///
/// The merge dedup radius is `min_tier_diameter × 0.6`, clamped to at least
/// `config.advanced.dedup_radius`.
pub fn detect_multiscale(
    gray: &GrayImage,
    config: &DetectConfig,
    tiers: &ScaleTiers,
) -> PipelineResult {
    let result = multiscale(gray, config, tiers);
    super::photometric::finish(gray, config, None, result, None)
}

/// Adaptive detection using automatically selected scale tiers.
///
/// Equivalent to [`detect_adaptive_with_hint`] with `nominal_diameter_px=None`.
pub fn detect_adaptive(gray: &GrayImage, config: &DetectConfig) -> PipelineResult {
    detect_adaptive_with_hint(gray, config, None)
}

/// Adaptive detection with an optional nominal-diameter hint.
///
/// When `nominal_diameter_px` is `Some`, skips the scale probe and builds a
/// two-tier bracket around `[0.5×, 1.5×]` the hint. When `None`, behaves
/// identically to [`detect_adaptive`]. Only the selected candidate is refined.
pub fn detect_adaptive_with_hint(
    gray: &GrayImage,
    config: &DetectConfig,
    nominal_diameter_px: Option<f32>,
) -> PipelineResult {
    let result = adaptive(gray, config, nominal_diameter_px);
    super::photometric::finish(gray, config, None, result, None)
}

/// [`detect_with_self_undistort`] (a single pass when self-undistort is off)
/// that also collects the photometric fits' per-pixel residuals.
#[cfg(feature = "study")]
pub(crate) fn detect_collecting_residuals(
    gray: &GrayImage,
    config: &DetectConfig,
    residuals: &mut StudySink,
) -> PipelineResult {
    let result = with_self_undistort(gray, config);
    super::photometric::finish(gray, config, None, result, Some(residuals))
}

/// [`detect_adaptive`] that also collects the photometric fits' per-pixel
/// residuals.
#[cfg(feature = "study")]
pub(crate) fn detect_adaptive_collecting_residuals(
    gray: &GrayImage,
    config: &DetectConfig,
    residuals: &mut StudySink,
) -> PipelineResult {
    let result = adaptive(gray, config, None);
    super::photometric::finish(gray, config, None, result, Some(residuals))
}

// ---------------------------------------------------------------------------
// Internal flows (not photometrically refined)
// ---------------------------------------------------------------------------

fn single_pass(gray: &GrayImage, config: &DetectConfig) -> PipelineResult {
    let total_start = Instant::now();
    let (image_width, image_height) = gray.dimensions();

    let factor = config
        .advanced
        .proposal_downscale
        .resolve(config.marker_scale);

    let proposal_start = Instant::now();
    let proposals = proposal_seeds_for_config(gray, config);
    let proposal_elapsed = proposal_start.elapsed();
    let proposal_count = proposals.len();

    let downstream_start = Instant::now();
    let mut result = run(gray, config, None, proposals, DetectionSource::FitDecoded);
    let downstream_elapsed = downstream_start.elapsed();
    let total_elapsed = total_start.elapsed();

    tracing::info!(
        image_width,
        image_height,
        proposals = proposal_count,
        proposal_downscale_factor = factor,
        markers = result.markers.len(),
        proposal_ms = duration_ms(proposal_elapsed),
        downstream_ms = duration_ms(downstream_elapsed),
        total_ms = duration_ms(total_elapsed),
        "detect_single_pass timing summary"
    );

    // Complete the stage timings recorded by `run`: add the proposal stage this
    // function owns and the full end-to-end total (proposal + downstream).
    if let Some(timings) = result.timings.as_mut() {
        timings.proposal_ms = duration_ms(proposal_elapsed);
        timings.total_ms = duration_ms(total_elapsed);
    }

    result
}

fn with_mapper(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: &dyn PixelMapper,
) -> PipelineResult {
    let total_start = Instant::now();

    let pass1_start = Instant::now();
    let pass1 = single_pass(gray, config);
    let pass1_elapsed = pass1_start.elapsed();

    let pass2_start = Instant::now();
    let result = run_pass2(gray, config, mapper, &pass1);
    let pass2_elapsed = pass2_start.elapsed();

    tracing::info!(
        pass1_markers = pass1.markers.len(),
        markers_final = result.markers.len(),
        pass1_ms = duration_ms(pass1_elapsed),
        pass2_ms = duration_ms(pass2_elapsed),
        total_ms = duration_ms(total_start.elapsed()),
        "detect_with_mapper timing summary"
    );

    result
}

// ---------------------------------------------------------------------------
// Multi-scale / adaptive entry points
// ---------------------------------------------------------------------------

/// Run a single scale tier through fit/decode and per-tier finalization
/// (projective centers), adding the time of each stage to `timings`.
///
/// Returns a raw marker list **without** grid labeling, completion, or final H
/// refit. [`multiscale`] merges and finalizes across tiers.
pub(crate) fn detect_premerge(
    gray: &GrayImage,
    config: &DetectConfig,
    timings: &mut StageTimings,
) -> Vec<crate::detector::MarkerRecord> {
    let proposal_start = Instant::now();
    let proposals = proposal_seeds_for_config(gray, config);
    timings.proposal_ms += duration_ms(proposal_start.elapsed());

    let fit_decode_start = Instant::now();
    let fit_markers =
        super::fit_decode::run(gray, config, None, proposals, DetectionSource::FitDecoded);
    timings.fit_decode_ms += duration_ms(fit_decode_start.elapsed());

    let finalize_start = Instant::now();
    let markers = super::finalize::finalize_premerge(fit_markers, config);
    timings.finalize_ms += duration_ms(finalize_start.elapsed());
    markers
}

/// The tier loop and merge of [`detect_multiscale`].
fn multiscale(gray: &GrayImage, config: &DetectConfig, tiers: &ScaleTiers) -> PipelineResult {
    warn_center_correction_without_intrinsics(config, false);

    let total_start = Instant::now();
    let mut timings = StageTimings::default();
    let mut all_markers: Vec<crate::detector::MarkerRecord> = Vec::new();

    for tier in tiers.tiers() {
        let mut tier_config = config.clone();
        tier_config.set_marker_scale_prior(tier.prior);

        tracing::debug!(
            d_min = tier.prior.diameter_min_px,
            d_max = tier.prior.diameter_max_px,
            "running scale tier"
        );

        let tier_markers = detect_premerge(gray, &tier_config, &mut timings);
        tracing::debug!(n = tier_markers.len(), "tier produced markers before merge");
        all_markers.extend(tier_markers);
    }

    // Merge dedup radius: small enough not to suppress neighboring markers,
    // large enough to collapse same-marker duplicates from overlapping tiers.
    let min_tier_d = tiers
        .tiers()
        .iter()
        .map(|t| t.prior.diameter_min_px as f64)
        .fold(f64::INFINITY, f64::min);
    let dedup_radius = (min_tier_d * 0.6).max(config.advanced.dedup_radius);

    let finalize_start = Instant::now();
    let merged = merge_multiscale_markers(all_markers, dedup_radius, MERGE_SIZE_K_NEIGHBORS);

    tracing::info!(
        n_merged = merged.len(),
        n_tiers = tiers.tiers().len(),
        dedup_radius,
        "merged markers from all tiers"
    );

    let mut result = super::finalize::finalize_postmerge(gray, merged, config, None);
    timings.finalize_ms += duration_ms(finalize_start.elapsed());
    timings.total_ms = duration_ms(total_start.elapsed());
    result.timings = Some(timings);
    result
}

/// Select adaptive scale tiers for one image.
///
/// When `nominal_diameter_px` is `Some`, skips the scale probe and builds a
/// two-tier bracket around `[0.5×, 1.5×]` the hint with a small overlap at the
/// split point.
///
/// When `nominal_diameter_px` is `None`, runs scale probing and derives tiers
/// from dominant radii. Falls back to [`ScaleTiers::four_tier_wide`] when the
/// probe returns no usable signal.
pub fn select_adaptive_tiers(gray: &GrayImage, nominal_diameter_px: Option<f32>) -> ScaleTiers {
    match nominal_diameter_px {
        Some(d) => {
            let d_lo = (d * 0.5).max(4.0);
            let d_hi = d * 1.5;
            // Split at nominal with 5 % overlap to avoid a tier boundary gap.
            let d_split = d * 1.05;
            ScaleTiers::new(vec![
                ScaleTier::new(d_lo, d_split),
                ScaleTier::new(d_split * 0.95, d_hi),
            ])
        }
        None => {
            let probe_radii = super::scale_probe::scale_probe(gray, 64, 16);
            if probe_radii.is_empty() {
                tracing::debug!(
                    "scale probe found no dominant radii; using four_tier_wide fallback"
                );
                ScaleTiers::four_tier_wide()
            } else {
                tracing::debug!(n = probe_radii.len(), "scale probe succeeded");
                ScaleTiers::from_detected_radii(&probe_radii)
            }
        }
    }
}

/// How an adaptive candidate's result ranks, scored on what the caller would
/// receive (see [`AdaptiveCandidateScore::of_reported`]).
#[derive(Debug, Clone, Copy)]
struct AdaptiveCandidateScore {
    /// Markers with an absolute board position: decoded or identified rings
    /// on a coded target, anchored rings on a plain one.
    mapped: usize,
    has_ransac: usize,
    ransac_inliers: usize,
    decoded: usize,
    ransac_neg_err_px: f64,
    mean_confidence: f64,
    total: usize,
}

impl AdaptiveCandidateScore {
    /// Score a candidate on the markers the output contract would report
    /// (`min_confidence`, corrected centres): a candidate whose labeled rings
    /// all fall below the contract reports nothing and must not win on them.
    fn of_reported(result: &PipelineResult, config: &DetectConfig) -> Self {
        let mut reported = result.clone();
        super::finalize::apply_output_contract(&mut reported, config);
        Self::from_result(&reported)
    }

    fn from_result(result: &PipelineResult) -> Self {
        let mut mapped = 0usize;
        let mut decoded = 0usize;
        let mut mapped_conf_sum = 0.0f64;

        for marker in &result.markers {
            decoded += usize::from(marker.id.is_some());
            if marker.board_xy_mm.is_some() {
                mapped += 1;
                mapped_conf_sum += f64::from(marker.confidence);
            }
        }

        let mean_confidence = if mapped > 0 {
            mapped_conf_sum / mapped as f64
        } else {
            0.0
        };

        let (has_ransac, ransac_inliers, ransac_neg_err_px) = result
            .ransac
            .as_ref()
            .map(|stats| (1usize, stats.n_inliers, -stats.mean_err_px))
            .unwrap_or((0usize, 0usize, f64::NEG_INFINITY));

        Self {
            mapped,
            has_ransac,
            ransac_inliers,
            decoded,
            ransac_neg_err_px,
            mean_confidence,
            total: result.markers.len(),
        }
    }

    fn is_better_than(&self, other: &Self) -> bool {
        self.mapped > other.mapped
            || (self.mapped == other.mapped && self.has_ransac > other.has_ransac)
            || (self.mapped == other.mapped
                && self.has_ransac == other.has_ransac
                && self.ransac_inliers > other.ransac_inliers)
            || (self.mapped == other.mapped
                && self.has_ransac == other.has_ransac
                && self.ransac_inliers == other.ransac_inliers
                && self.decoded > other.decoded)
            || (self.mapped == other.mapped
                && self.has_ransac == other.has_ransac
                && self.ransac_inliers == other.ransac_inliers
                && self.decoded == other.decoded
                && self.ransac_neg_err_px > other.ransac_neg_err_px)
            || (self.mapped == other.mapped
                && self.has_ransac == other.has_ransac
                && self.ransac_inliers == other.ransac_inliers
                && self.decoded == other.decoded
                && self.ransac_neg_err_px == other.ransac_neg_err_px
                && self.mean_confidence > other.mean_confidence)
            || (self.mapped == other.mapped
                && self.has_ransac == other.has_ransac
                && self.ransac_inliers == other.ransac_inliers
                && self.decoded == other.decoded
                && self.ransac_neg_err_px == other.ransac_neg_err_px
                && self.mean_confidence == other.mean_confidence
                && self.total > other.total)
    }
}

#[derive(Debug, Clone)]
struct AdaptiveCandidate {
    label: &'static str,
    tiers: ScaleTiers,
}

fn tiers_signature(tiers: &ScaleTiers) -> Vec<(u32, u32)> {
    tiers
        .tiers()
        .iter()
        .map(|tier| {
            (
                tier.prior.diameter_min_px.to_bits(),
                tier.prior.diameter_max_px.to_bits(),
            )
        })
        .collect()
}

fn candidate_single_prior(
    label: &'static str,
    diameter_min_px: f32,
    diameter_max_px: f32,
) -> AdaptiveCandidate {
    AdaptiveCandidate {
        label,
        tiers: ScaleTiers::single(MarkerScalePrior::new(diameter_min_px, diameter_max_px)),
    }
}

fn build_adaptive_candidates(
    gray: &GrayImage,
    config: &DetectConfig,
    nominal_diameter_px: Option<f32>,
) -> Vec<AdaptiveCandidate> {
    let mut candidates: Vec<AdaptiveCandidate> = Vec::new();
    let mut seen: HashSet<Vec<(u32, u32)>> = HashSet::new();

    let mut push_candidate = |candidate: AdaptiveCandidate| {
        let signature = tiers_signature(&candidate.tiers);
        if seen.insert(signature) {
            candidates.push(candidate);
        }
    };

    // The scale probe reads the code band's angular variance; a plain ring
    // has no code band, and the probe's radii then pile up at its largest
    // candidate radius (IPGS plate: tiers from 68–162 px up to 371 px for
    // ~110 px rings, zero markers on every view). A diameter hint needs no
    // probe and stays.
    if config.target.is_coded() || nominal_diameter_px.is_some() {
        push_candidate(AdaptiveCandidate {
            label: "probe",
            tiers: select_adaptive_tiers(gray, nominal_diameter_px),
        });
    }
    push_candidate(AdaptiveCandidate {
        label: "two_tier_standard",
        tiers: ScaleTiers::two_tier_standard(),
    });
    push_candidate(AdaptiveCandidate {
        label: "four_tier_wide",
        tiers: ScaleTiers::four_tier_wide(),
    });
    push_candidate(AdaptiveCandidate {
        label: "single_config",
        tiers: ScaleTiers::single(config.marker_scale),
    });

    // Curated fallback priors mirror historical RTV3D tuning presets.
    push_candidate(candidate_single_prior("single_14_80", 14.0, 80.0));
    push_candidate(candidate_single_prior("single_18_100", 18.0, 100.0));
    push_candidate(candidate_single_prior("single_16_120", 16.0, 120.0));
    push_candidate(candidate_single_prior("single_10_120", 10.0, 120.0));
    push_candidate(candidate_single_prior("single_14_140", 14.0, 140.0));
    push_candidate(candidate_single_prior("single_20_140", 20.0, 140.0));
    push_candidate(candidate_single_prior("single_8_220", 8.0, 220.0));

    candidates
}

/// Run every adaptive candidate, keep the best-scoring result, and join into
/// it the anchored markers of the candidates that labeled the same board
/// placement ([`finalize::join_anchored_candidates`](super::finalize)).
fn adaptive(
    gray: &GrayImage,
    config: &DetectConfig,
    nominal_diameter_px: Option<f32>,
) -> PipelineResult {
    let total_start = Instant::now();
    let mut timings = StageTimings::default();
    let candidates = build_adaptive_candidates(gray, config, nominal_diameter_px);
    let mut results: Vec<PipelineResult> = Vec::with_capacity(candidates.len());
    let mut best: Option<(usize, AdaptiveCandidateScore)> = None;
    let mut best_label = "<none>";

    for candidate in candidates {
        let result = multiscale(gray, config, &candidate.tiers);
        if let Some(candidate_timings) = &result.timings {
            timings.add_stages(candidate_timings);
        }
        let score = AdaptiveCandidateScore::of_reported(&result, config);
        if best
            .as_ref()
            .is_none_or(|(_, best_score)| score.is_better_than(best_score))
        {
            best_label = candidate.label;
            best = Some((results.len(), score));
        }
        results.push(result);
    }

    let (best_index, best_score) = best.expect("adaptive candidate list must not be empty");
    tracing::debug!(
        selected = best_label,
        mapped = best_score.mapped,
        decoded = best_score.decoded,
        has_ransac = best_score.has_ransac,
        inliers = best_score.ransac_inliers,
        "adaptive candidate selected"
    );

    let mut result = results.swap_remove(best_index);
    let join_start = Instant::now();
    super::finalize::join_anchored_candidates(&mut result, results, config);
    timings.finalize_ms += duration_ms(join_start.elapsed());
    timings.total_ms = duration_ms(total_start.elapsed());
    result.timings = Some(timings);
    result
}

fn with_self_undistort(gray: &GrayImage, config: &DetectConfig) -> PipelineResult {
    let total_start = Instant::now();

    let pass1_start = Instant::now();
    let mut result = single_pass(gray, config);
    let pass1_elapsed = pass1_start.elapsed();
    let su_cfg = &config.self_undistort;
    if !su_cfg.enable {
        return result;
    }

    let su_result = match estimate_self_undistort(
        &result.markers,
        result.image_size,
        su_cfg,
        Some(&config.target),
    ) {
        Some(r) => r,
        None => return result,
    };

    if su_result.applied {
        let model = su_result.model;
        let pass2_start = Instant::now();
        result = run_pass2(gray, config, &model, &result);
        tracing::info!(
            pass1_ms = duration_ms(pass1_elapsed),
            pass2_ms = duration_ms(pass2_start.elapsed()),
            total_ms = duration_ms(total_start.elapsed()),
            markers_final = result.markers.len(),
            "detect_with_self_undistort timing summary"
        );
    }

    result.self_undistort = Some(su_result);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score_from(
        mapped: usize,
        decoded: usize,
        has_ransac: bool,
        inliers: usize,
        mean_err_px: f64,
    ) -> AdaptiveCandidateScore {
        let mut result = PipelineResult {
            markers: (0..decoded)
                .map(|i| {
                    let mut marker = crate::detector::MarkerRecord {
                        id: Some(i),
                        confidence: 0.8,
                        ..crate::detector::MarkerRecord::default()
                    };
                    if i < mapped {
                        marker.board_xy_mm = Some([0.0, 0.0]);
                    }
                    marker
                })
                .collect(),
            ..PipelineResult::default()
        };

        if has_ransac {
            result.ransac = Some(crate::homography::RansacStats {
                n_candidates: decoded,
                n_inliers: inliers,
                threshold_px: 4.0,
                mean_err_px,
                p95_err_px: mean_err_px,
            });
        }

        AdaptiveCandidateScore::from_result(&result)
    }

    #[test]
    fn adaptive_score_prefers_mapped_over_all_other_axes() {
        let a = score_from(12, 12, false, 0, 0.0);
        let b = score_from(10, 20, true, 20, 0.1);
        assert!(a.is_better_than(&b));
    }

    /// Plain targets carry no IDs: anchored markers (board positions) are
    /// what a caller can use, and they must rank a candidate.
    #[test]
    fn adaptive_score_counts_anchored_plain_markers() {
        let plain = |n_anchored: usize, n_relative: usize| {
            let markers = (0..n_anchored + n_relative)
                .map(|i| crate::detector::MarkerRecord {
                    grid_coord: Some([i as i32, 0]),
                    board_xy_mm: (i < n_anchored).then_some([0.0, 0.0]),
                    confidence: 0.8,
                    ..crate::detector::MarkerRecord::default()
                })
                .collect();
            AdaptiveCandidateScore::from_result(&PipelineResult {
                markers,
                ..PipelineResult::default()
            })
        };
        assert!(plain(20, 0).is_better_than(&plain(0, 80)));
    }

    #[test]
    fn adaptive_score_prefers_ransac_when_mapped_ties() {
        let a = score_from(12, 12, true, 10, 0.6);
        let b = score_from(12, 12, false, 0, 0.0);
        assert!(a.is_better_than(&b));
    }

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

    struct IdentityMapper;

    impl PixelMapper for IdentityMapper {
        fn image_to_working_pixel(&self, image_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some(image_xy)
        }

        fn working_to_image_pixel(&self, working_xy: [f64; 2]) -> Option<[f64; 2]> {
            Some(working_xy)
        }
    }

    /// Photometric stage runs on this thread while `f` runs.
    fn photometric_runs(f: impl FnOnce() -> PipelineResult) -> usize {
        let before = super::super::photometric::RUNS.with(|n| n.get());
        let _ = f();
        super::super::photometric::RUNS.with(|n| n.get()) - before
    }

    /// Every public entry point refines exactly once, however many passes,
    /// tiers or adaptive candidates it runs internally — and not at all when
    /// the method is not photometric.
    #[test]
    fn photometric_stage_runs_once_per_entry_point() {
        let gray = crate::test_utils::draw_ring_image(160, 160, [80.0, 80.0], 24.0, 12.0, 30, 220);
        let mut config = DetectConfig::from_target(crate::TargetLayout::default_hex());
        config.circle_refinement = crate::CircleRefinementMethod::Photometric;
        let mut su_config = config.clone();
        su_config.self_undistort.enable = true;
        su_config.self_undistort.min_markers = 0;
        let tiers = ScaleTiers::four_tier_wide();
        assert!(tiers.tiers().len() > 1);
        assert!(build_adaptive_candidates(&gray, &config, None).len() > 1);

        let cases: [(&str, &dyn Fn() -> PipelineResult); 6] = [
            ("single_pass", &|| detect_single_pass(&gray, &config)),
            ("mapper", &|| {
                detect_with_mapper(&gray, &config, &IdentityMapper)
            }),
            ("self_undistort", &|| {
                detect_with_self_undistort(&gray, &su_config)
            }),
            ("multiscale", &|| detect_multiscale(&gray, &config, &tiers)),
            ("adaptive", &|| detect_adaptive(&gray, &config)),
            ("adaptive_hint", &|| {
                detect_adaptive_with_hint(&gray, &config, Some(48.0))
            }),
        ];
        for (name, run) in cases {
            assert_eq!(photometric_runs(run), 1, "{name}");
        }

        config.circle_refinement = crate::CircleRefinementMethod::ProjectiveCenter;
        assert_eq!(
            photometric_runs(|| detect_with_mapper(&gray, &config, &IdentityMapper)),
            0
        );
    }
}
