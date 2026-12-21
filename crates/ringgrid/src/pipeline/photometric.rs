//! Final centre refinement. Photometric fits can rescue markers before
//! the output contract. The joint projective fit only moves retained centres.
//!
//! Each public entry point in [`super::run`] finishes its result here, exactly
//! once per call. The per-marker fits cost milliseconds each, so the stage runs
//! on the finished result only — after every pass, scale tier and adaptive
//! candidate has been decided — never inside them. Accepted fits move marker
//! centres, so the final homography and its statistics are then refit from
//! the refined centres.

use super::time_compat::{Instant, duration_ms};
use super::*;
use crate::detector::photometric_refine::{
    ResidualSink, apply_photometric_centers, mark_unrefined,
};
use crate::pixelmap::PixelMapper;

#[cfg(test)]
thread_local! {
    /// Times the stage ran on this thread (tests only: the "exactly once per
    /// public call" contract).
    pub(super) static RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Refine the centres of a finished result when the configuration asks for
/// it, then apply the corrected-centre output contract
/// ([`finalize::apply_output_contract`](super::finalize)).
///
/// `mapper` is the caller's external mapper, if any; a self-undistort model
/// the result applied is used when there is none. `residuals`, when given
/// (`study` feature), receives every fitted marker's per-pixel residuals.
pub(super) fn finish(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    mut result: PipelineResult,
    mut residuals: ResidualSink<'_>,
) -> PipelineResult {
    if config.circle_refinement.uses_photometric() {
        #[cfg(test)]
        RUNS.with(|n| n.set(n.get() + 1));

        let start = Instant::now();
        refine(gray, config, mapper, &mut result, residuals.as_deref_mut());
        // The stage is part of the end-to-end total.
        if let Some(timings) = result.timings.as_mut() {
            let elapsed_ms = duration_ms(start.elapsed());
            timings.photometric_ms = elapsed_ms;
            timings.total_ms += elapsed_ms;
        }
    }
    let new_index = super::finalize::apply_output_contract(&mut result, config);
    if config.circle_refinement == crate::detector::CircleRefinementMethod::ProjectiveCenter {
        let start = Instant::now();
        super::joint_center::refine(gray, config, mapper, &mut result);
        if let Some(t) = result.timings.as_mut() {
            let elapsed = duration_ms(start.elapsed());
            t.finalize_ms += elapsed;
            t.total_ms += elapsed;
        }
    }
    reindex_residuals(residuals, &new_index);
    result
}

/// Point the collected residuals at the markers' indices in the reported
/// result, dropping those of markers the output contract removed.
#[cfg(feature = "study")]
fn reindex_residuals(residuals: ResidualSink<'_>, new_index: &[Option<usize>]) {
    if let Some(sink) = residuals {
        sink.rows
            .retain_mut(|r| match new_index.get(r.marker_index).copied().flatten() {
                Some(i) => {
                    r.marker_index = i;
                    true
                }
                None => false,
            });
    }
}

#[cfg(not(feature = "study"))]
fn reindex_residuals(_: ResidualSink<'_>, _: &[Option<usize>]) {}

fn refine(
    gray: &GrayImage,
    config: &DetectConfig,
    mapper: Option<&dyn PixelMapper>,
    result: &mut PipelineResult,
    residuals: ResidualSink<'_>,
) {
    let self_undistort = result
        .self_undistort
        .as_ref()
        .filter(|s| s.applied)
        .map(|s| s.model);
    let mapper: Option<&dyn PixelMapper> = match result.homography_frame {
        DetectionFrame::Image => None,
        DetectionFrame::Working => {
            match mapper.or(self_undistort.as_ref().map(|m| m as &dyn PixelMapper)) {
                Some(m) => Some(m),
                None => {
                    // No way back to image pixels: nothing can be placed.
                    mark_unrefined(&mut result.markers);
                    return;
                }
            }
        }
    };
    let h = result.homography;
    result.photometric_print_radii_mm = apply_photometric_centers(
        gray,
        &mut result.markers,
        h.as_ref(),
        result.board_frame,
        mapper,
        config,
        residuals,
    );
    // Accepted fits moved centres: the homography follows them.
    if result
        .markers
        .iter()
        .any(|m| m.center_source.photometric().is_some())
    {
        super::finalize::refit_final_homography(result, config);
    }
}
