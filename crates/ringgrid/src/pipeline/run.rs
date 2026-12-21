//! Top-level pipeline orchestrator: fit_decode → finalize.

use super::time_compat::{Instant, duration_ms};
use super::*;
use crate::detector::config::{MarkerScalePrior, ScaleMode, ScaleTier, ScaleTiers};
use crate::detector::dedup::{MERGE_SIZE_K_NEIGHBORS, merge_multiscale_markers};
use crate::detector::marker_build::DetectionSource;
use crate::detector::photometric_refine::ResidualSink;
#[cfg(feature = "study")]
use crate::detector::photometric_refine::StudySink;
use crate::parallel::{join, map_ordered};
use crate::pixelmap::{PixelMapper, SelfUndistortConfig, estimate_self_undistort};
use crate::proposal::Proposal;
use std::collections::HashSet;

use super::proposals::{ProposalImage, ProposalPass, proposal_seeds_for_config};
use super::scale_probe::probe_pass;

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
// Entry point
//
// `detect` runs one flow (the private functions below), then the photometric
// stage, exactly once per call (`super::photometric`). The internal flows
// compose each other unrefined, so no pass, scale tier or adaptive candidate
// is refined on its own.
// ---------------------------------------------------------------------------

/// One detection flow: the scale strategy and lens handling of a call, as the
/// public API resolved them from the config and the caller's mapper. Only the
/// combinations the pipeline implements are representable.
#[derive(Clone, Copy)]
pub(crate) enum Flow<'a> {
    /// [`ScaleMode::Fixed`](crate::ScaleMode::Fixed), no lens handling:
    /// one pass in image coordinates.
    SinglePass,
    /// Fixed scale with an external mapper: pass-1 without it, a seeded
    /// pass-2 with it. Marker centres stay image-space; mapper-frame centres
    /// are in `center_mapped` and the homography is in the working frame.
    Mapper(&'a dyn PixelMapper),
    /// Fixed scale with self-undistort: a baseline pass, a division-model
    /// estimate from it and, when the estimate is applied, a seeded pass-2
    /// with that model.
    SelfUndistort(&'a SelfUndistortConfig),
    /// [`ScaleMode::Tiers`](crate::ScaleMode::Tiers): per-tier
    /// fit/decode, a merge, one finalize.
    Tiers(&'a ScaleTiers),
    /// [`ScaleMode::Adaptive`](crate::ScaleMode::Adaptive) with its
    /// optional diameter hint.
    Adaptive(Option<f32>),
}

/// Run `flow` and finish the result with the photometric stage.
pub(crate) fn detect(gray: &GrayImage, config: &DetectConfig, flow: Flow<'_>) -> PipelineResult {
    detect_into(gray, config, flow, None)
}

/// [`detect`] that also collects the photometric fits' per-pixel residuals.
#[cfg(feature = "study")]
pub(crate) fn detect_collecting_residuals(
    gray: &GrayImage,
    config: &DetectConfig,
    flow: Flow<'_>,
    residuals: &mut StudySink,
) -> PipelineResult {
    detect_into(gray, config, flow, Some(residuals))
}

fn detect_into(
    gray: &GrayImage,
    config: &DetectConfig,
    flow: Flow<'_>,
    residuals: ResidualSink<'_>,
) -> PipelineResult {
    let (result, mapper) = match flow {
        Flow::SinglePass => (single_pass(gray, config), None),
        Flow::Mapper(mapper) => (with_mapper(gray, config, mapper), Some(mapper)),
        Flow::SelfUndistort(su_cfg) => (with_self_undistort(gray, config, su_cfg), None),
        Flow::Tiers(tiers) => (multiscale(gray, config, tiers), None),
        Flow::Adaptive(hint) => (adaptive(gray, config, hint), None),
    };
    super::photometric::finish(gray, config, mapper, result, residuals)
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
        .resolve(config.marker_scale());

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
/// (projective centers) from its proposal seeds, adding the time of each stage
/// to `timings`.
///
/// Returns a raw marker list **without** grid labeling, completion, or final H
/// refit. [`multiscale`] merges and finalizes across tiers.
fn detect_premerge(
    gray: &GrayImage,
    tier: &SeededTier,
    timings: &mut StageTimings,
) -> Vec<crate::detector::MarkerRecord> {
    let (config, proposals) = tier;
    let fit_decode_start = Instant::now();
    let fit_markers = super::fit_decode::run(
        gray,
        config,
        None,
        proposals.clone(),
        DetectionSource::FitDecoded,
    );
    timings.fit_decode_ms += duration_ms(fit_decode_start.elapsed());

    let finalize_start = Instant::now();
    let markers = super::finalize::finalize_premerge(gray, None, fit_markers, config);
    timings.finalize_ms += duration_ms(finalize_start.elapsed());
    markers
}

/// One scale tier: `config` with the tier's prior, and its proposal seeds.
type SeededTier = (DetectConfig, Vec<Proposal>);

/// `config` with each tier's scale prior, in tier order.
fn tier_configs(config: &DetectConfig, tiers: &ScaleTiers) -> Vec<DetectConfig> {
    tiers
        .tiers()
        .iter()
        .map(|tier| config.clone().with_scale(ScaleMode::Fixed(tier.prior)))
        .collect()
}

/// The tier loop and merge of [`Flow::Tiers`].
///
/// The tiers' proposal passes are computed together (one shared vote per
/// downscale factor, [`ProposalImage::seeds_together`]), then
/// [`multiscale_seeded`] runs the tiers and the merge.
fn multiscale(gray: &GrayImage, config: &DetectConfig, tiers: &ScaleTiers) -> PipelineResult {
    multiscale_on(&ProposalImage::new(gray), config, tiers)
}

/// [`multiscale`] on a proposal image that other runs over the same image
/// may share.
fn multiscale_on(
    image: &ProposalImage<'_>,
    config: &DetectConfig,
    tiers: &ScaleTiers,
) -> PipelineResult {
    let total_start = Instant::now();
    let configs = tier_configs(config, tiers);
    let passes: Vec<ProposalPass> = configs.iter().map(ProposalPass::of).collect();
    let seeds = image.seeds_together(&passes);
    let proposal_ms = duration_ms(total_start.elapsed());

    let seeded: Vec<SeededTier> = configs.into_iter().zip(seeds).collect();
    let mut result = multiscale_seeded(image.gray(), config, &seeded);
    if let Some(timings) = result.timings.as_mut() {
        timings.proposal_ms += proposal_ms;
        timings.total_ms = duration_ms(total_start.elapsed());
    }
    result
}

/// The tiers of a multi-scale run, from their proposal seeds, and their merge.
///
/// For each tier, fit/decode + projective centers (`detect_premerge`); the
/// tiers are independent until the merge, so they run as an ordered map (in
/// parallel with the `parallel` feature). After all tiers:
/// 1. Merges results with size-consistency-aware dedup
///    ([`merge_multiscale_markers`]).
/// 2. Runs grid labeling + anchoring + completion + final H refit once on the
///    merged pool.
///
/// The merge dedup radius is `min_tier_diameter × 0.6`, clamped to at least
/// `config.advanced.dedup_radius`. The returned timings hold no proposal
/// time: the seeds' caller adds it.
fn multiscale_seeded(
    gray: &GrayImage,
    config: &DetectConfig,
    tiers: &[SeededTier],
) -> PipelineResult {
    warn_center_correction_without_intrinsics(config, false);

    let total_start = Instant::now();

    let per_tier = map_ordered(tiers, |tier| {
        let scale = tier.0.marker_scale();
        tracing::debug!(
            d_min = scale.diameter_min_px,
            d_max = scale.diameter_max_px,
            "running scale tier"
        );

        let mut tier_timings = StageTimings::default();
        let tier_markers = detect_premerge(gray, tier, &mut tier_timings);
        tracing::debug!(n = tier_markers.len(), "tier produced markers before merge");
        (tier_markers, tier_timings)
    });
    let mut timings = StageTimings::default();
    let mut all_markers: Vec<crate::detector::MarkerRecord> = Vec::new();
    for (tier_markers, tier_timings) in per_tier {
        timings.add_stages(&tier_timings);
        all_markers.extend(tier_markers);
    }

    // Merge dedup radius: small enough not to suppress neighboring markers,
    // large enough to collapse same-marker duplicates from overlapping tiers.
    let min_tier_d = tiers
        .iter()
        .map(|(tier_config, _)| tier_config.marker_scale().diameter_min_px as f64)
        .fold(f64::INFINITY, f64::min);
    let dedup_radius = (min_tier_d * 0.6).max(config.advanced.dedup_radius);

    let finalize_start = Instant::now();
    let merged = merge_multiscale_markers(all_markers, dedup_radius, MERGE_SIZE_K_NEIGHBORS);

    tracing::info!(
        n_merged = merged.len(),
        n_tiers = tiers.len(),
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
    adaptive_tiers(&ProposalImage::new(gray), nominal_diameter_px)
}

/// [`select_adaptive_tiers`] on a shared proposal image.
fn adaptive_tiers(image: &ProposalImage<'_>, nominal_diameter_px: Option<f32>) -> ScaleTiers {
    match nominal_diameter_px {
        Some(d) => hint_tiers(d),
        None => probe_tiers(&super::scale_probe::scale_probe(image)),
    }
}

/// Two tiers bracketing `[0.5×, 1.5×]` a diameter hint.
fn hint_tiers(d: f32) -> ScaleTiers {
    let d_lo = (d * 0.5).max(4.0);
    let d_hi = d * 1.5;
    // Split at nominal with 5 % overlap to avoid a tier boundary gap.
    let d_split = d * 1.05;
    ScaleTiers::new(vec![
        ScaleTier::new(d_lo, d_split),
        ScaleTier::new(d_split * 0.95, d_hi),
    ])
}

/// Tiers from the scale probe's dominant radii, or
/// [`ScaleTiers::four_tier_wide`] when the probe found none.
fn probe_tiers(probe_radii: &[f32]) -> ScaleTiers {
    if probe_radii.is_empty() {
        tracing::debug!("scale probe found no dominant radii; using four_tier_wide fallback");
        ScaleTiers::four_tier_wide()
    } else {
        tracing::debug!(n = probe_radii.len(), "scale probe succeeded");
        ScaleTiers::from_detected_radii(probe_radii)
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

/// Whether adaptive detection runs the scale probe's proposal pass: with no
/// diameter hint, on a coded target.
///
/// The scale probe reads the code band's angular variance; a plain ring has no
/// code band, and the probe's radii then pile up at its largest candidate
/// radius (IPGS plate: tiers from 68–162 px up to 371 px for ~110 px rings,
/// zero markers on every view). A diameter hint needs no probe.
fn runs_scale_probe(config: &DetectConfig, nominal_diameter_px: Option<f32>) -> bool {
    nominal_diameter_px.is_none() && config.target.is_coded()
}

/// The candidate built from the diameter hint or, without one, from the scale
/// probe's proposal seeds (when the probe ran, see [`runs_scale_probe`]).
fn probe_candidate(
    gray: &GrayImage,
    nominal_diameter_px: Option<f32>,
    probe_seeds: Option<&[Proposal]>,
) -> Option<AdaptiveCandidate> {
    let tiers = match (nominal_diameter_px, probe_seeds) {
        (Some(d), _) => hint_tiers(d),
        (None, Some(seeds)) => probe_tiers(&super::scale_probe::dominant_radii(gray, seeds)),
        (None, None) => return None,
    };
    Some(AdaptiveCandidate {
        label: "probe",
        tiers,
    })
}

/// The candidates that do not depend on the image, in order, without
/// duplicate tier sets (the first of equal ones is kept).
fn fixed_adaptive_candidates(config: &DetectConfig) -> Vec<AdaptiveCandidate> {
    let candidates = [
        // Not `ScaleTiers::two_tier_standard`: the candidate set is tuned on
        // rtv3d, and this pair (rings of about 22–36 and 56–90 px) is part of
        // it: the preset's tiers in its place lose 245 of 8300 adaptive IDs
        // there.
        AdaptiveCandidate {
            label: "tiers_14_42_36_100",
            tiers: ScaleTiers::new(vec![
                ScaleTier::new(14.0, 42.0),
                ScaleTier::new(36.0, 100.0),
            ]),
        },
        AdaptiveCandidate {
            label: "four_tier_wide",
            tiers: ScaleTiers::four_tier_wide(),
        },
        AdaptiveCandidate {
            label: "single_config",
            tiers: ScaleTiers::single(config.marker_scale()),
        },
        // Curated fallback priors mirror historical RTV3D tuning presets.
        candidate_single_prior("single_14_80", 14.0, 80.0),
        candidate_single_prior("single_18_100", 18.0, 100.0),
        candidate_single_prior("single_16_120", 16.0, 120.0),
        candidate_single_prior("single_10_120", 10.0, 120.0),
        candidate_single_prior("single_14_140", 14.0, 140.0),
        candidate_single_prior("single_20_140", 20.0, 140.0),
        candidate_single_prior("single_8_220", 8.0, 220.0),
    ];
    let mut seen: HashSet<Vec<(u32, u32)>> = HashSet::new();
    candidates
        .into_iter()
        .filter(|candidate| seen.insert(tiers_signature(&candidate.tiers)))
        .collect()
}

/// One adaptive candidate's result and score.
type CandidateRun = (PipelineResult, AdaptiveCandidateScore);

fn score_run(result: PipelineResult, config: &DetectConfig) -> CandidateRun {
    let score = AdaptiveCandidateScore::of_reported(&result, config);
    (result, score)
}

/// Run every adaptive candidate, in candidate order: the probe candidate
/// first (when there is one), then the fixed candidates whose tier set differs
/// from it. Also returns the time of the shared proposal vote (ms).
///
/// Every proposal pass known before any candidate runs — the fixed
/// candidates' tiers and the scale probe's own pass — is computed in one
/// shared vote ([`ProposalImage::seeds_together`]). The probe candidate's
/// tiers are known only after the probe; its run computes them together on
/// its own. Every run is independent until selection: the probe candidate runs
/// alongside the fixed ones (in parallel with the `parallel` feature). A probe
/// tier set equal to a fixed candidate's reuses that run — the same tiers on
/// the same image give the same result — and the fixed candidate leaves the
/// list, as it would have as a duplicate of the probe's.
fn run_adaptive_candidates(
    image: &ProposalImage<'_>,
    config: &DetectConfig,
    nominal_diameter_px: Option<f32>,
) -> (Vec<(AdaptiveCandidate, CandidateRun)>, f64) {
    let fixed = fixed_adaptive_candidates(config);
    let fixed_signatures: Vec<_> = fixed.iter().map(|c| tiers_signature(&c.tiers)).collect();
    let probe_pass = runs_scale_probe(config, nominal_diameter_px).then(probe_pass);

    let proposal_start = Instant::now();
    let fixed_configs: Vec<Vec<DetectConfig>> = fixed
        .iter()
        .map(|candidate| tier_configs(config, &candidate.tiers))
        .collect();
    let mut passes: Vec<ProposalPass> = fixed_configs
        .iter()
        .flatten()
        .map(ProposalPass::of)
        .collect();
    passes.extend(probe_pass);
    let mut seeds = image.seeds_together(&passes).into_iter();
    let fixed_seeded: Vec<Vec<SeededTier>> = fixed_configs
        .into_iter()
        .map(|configs| configs.into_iter().zip(seeds.by_ref()).collect())
        .collect();
    let probe_seeds: Option<Vec<Proposal>> = seeds.next();
    let probe = probe_candidate(image.gray(), nominal_diameter_px, probe_seeds.as_deref());
    let proposal_ms = duration_ms(proposal_start.elapsed());

    let (probe, fixed_runs) = join(
        || {
            let candidate = probe?;
            let signature = tiers_signature(&candidate.tiers);
            let duplicate = fixed_signatures.iter().position(|s| *s == signature);
            let run = duplicate
                .is_none()
                .then(|| score_run(multiscale_on(image, config, &candidate.tiers), config));
            Some((candidate, duplicate, run))
        },
        || {
            map_ordered(&fixed_seeded, |tiers| {
                score_run(multiscale_seeded(image.gray(), config, tiers), config)
            })
        },
    );

    let mut fixed_runs: Vec<Option<CandidateRun>> = fixed_runs.into_iter().map(Some).collect();
    let mut runs = Vec::with_capacity(fixed.len() + 1);
    if let Some((candidate, duplicate, run)) = probe {
        let run = match duplicate {
            Some(index) => fixed_runs[index].take(),
            None => run,
        };
        runs.push((
            candidate,
            run.expect("the probe candidate ran or reuses a fixed run"),
        ));
    }
    runs.extend(
        fixed
            .into_iter()
            .zip(fixed_runs)
            .filter_map(|(candidate, run)| Some((candidate, run?))),
    );
    (runs, proposal_ms)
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
    // One proposal image for every candidate's tiers and the scale probe.
    let image = ProposalImage::new(gray);
    // Selection and joining run sequentially in candidate order, exactly as a
    // sequential loop over the candidates would.
    let (runs, shared_proposal_ms) = run_adaptive_candidates(&image, config, nominal_diameter_px);
    timings.proposal_ms += shared_proposal_ms;
    let mut results: Vec<PipelineResult> = Vec::with_capacity(runs.len());
    let mut best: Option<(usize, AdaptiveCandidateScore)> = None;
    let mut best_label = "<none>";

    for (candidate, (result, score)) in runs {
        if let Some(candidate_timings) = &result.timings {
            timings.add_stages(candidate_timings);
        }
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

fn with_self_undistort(
    gray: &GrayImage,
    config: &DetectConfig,
    su_cfg: &SelfUndistortConfig,
) -> PipelineResult {
    let total_start = Instant::now();

    let pass1_start = Instant::now();
    let mut result = single_pass(gray, config);
    let pass1_elapsed = pass1_start.elapsed();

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

    fn candidate_labels(runs: &[(AdaptiveCandidate, CandidateRun)]) -> Vec<&'static str> {
        runs.iter().map(|(candidate, _)| candidate.label).collect()
    }

    /// The probe candidate comes first, then every fixed candidate.
    #[test]
    fn adaptive_candidates_run_in_candidate_order() {
        let gray = crate::test_utils::draw_ring_image(160, 160, [80.0, 80.0], 24.0, 12.0, 30, 220);
        let config = DetectConfig::from_target(crate::TargetLayout::default_hex());
        let image = ProposalImage::new(&gray);
        let mut expected = vec!["probe"];
        expected.extend(fixed_adaptive_candidates(&config).iter().map(|c| c.label));
        let (runs, _) = run_adaptive_candidates(&image, &config, Some(48.0));
        assert_eq!(candidate_labels(&runs), expected);
    }

    /// A probe that finds no scale falls back to `four_tier_wide`, a fixed
    /// candidate: the probe takes its place (first) and its run, and the
    /// fixed duplicate leaves the list.
    #[test]
    fn probe_duplicating_a_fixed_candidate_reuses_its_run() {
        let gray = GrayImage::new(160, 160);
        let config = DetectConfig::from_target(crate::TargetLayout::default_hex());
        let image = ProposalImage::new(&gray);
        assert!(runs_scale_probe(&config, None), "coded targets probe");
        let probe_seeds = image.seeds_together(&[probe_pass()]).remove(0);
        let probe = probe_candidate(&gray, None, Some(&probe_seeds)).expect("probe candidate");
        assert_eq!(
            tiers_signature(&probe.tiers),
            tiers_signature(&ScaleTiers::four_tier_wide())
        );
        let mut expected = vec!["probe"];
        expected.extend(
            fixed_adaptive_candidates(&config)
                .iter()
                .map(|c| c.label)
                .filter(|label| *label != "four_tier_wide"),
        );
        let (runs, _) = run_adaptive_candidates(&image, &config, None);
        assert_eq!(candidate_labels(&runs), expected);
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

    /// Every flow refines exactly once, however many passes, tiers or
    /// adaptive candidates it runs internally — and not at all when the method
    /// is not photometric.
    #[test]
    fn photometric_stage_runs_once_per_flow() {
        let gray = crate::test_utils::draw_ring_image(160, 160, [80.0, 80.0], 24.0, 12.0, 30, 220);
        let mut config = DetectConfig::from_target(crate::TargetLayout::default_hex());
        config.circle_refinement = crate::CircleRefinementMethod::Photometric;
        let su_cfg = SelfUndistortConfig {
            min_markers: 0,
            ..SelfUndistortConfig::default()
        };
        let tiers = ScaleTiers::four_tier_wide();
        assert!(tiers.tiers().len() > 1);
        assert!(fixed_adaptive_candidates(&config).len() > 1);

        let flows = [
            ("single_pass", Flow::SinglePass),
            ("mapper", Flow::Mapper(&IdentityMapper)),
            ("self_undistort", Flow::SelfUndistort(&su_cfg)),
            ("tiers", Flow::Tiers(&tiers)),
            ("adaptive", Flow::Adaptive(None)),
            ("adaptive_hint", Flow::Adaptive(Some(48.0))),
        ];
        for (name, flow) in flows {
            assert_eq!(
                photometric_runs(|| detect(&gray, &config, flow)),
                1,
                "{name}"
            );
        }

        config.circle_refinement = crate::CircleRefinementMethod::ProjectiveCenter;
        assert_eq!(
            photometric_runs(|| detect(&gray, &config, Flow::Mapper(&IdentityMapper))),
            0
        );
    }
}
