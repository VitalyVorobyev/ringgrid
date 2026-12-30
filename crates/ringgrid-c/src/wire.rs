//! JSON payloads of this ABI that are not a ringgrid type of their own. The
//! WASM binding returns the same shapes.

use serde::Serialize;

/// Proposal payload (`{"image_size": [w, h], "proposals": [...]}`) — the heatmap
/// is delivered separately through the borrowed accessor.
#[derive(Serialize)]
pub(crate) struct ProposalPayload<'a> {
    pub image_size: [u32; 2],
    pub proposals: &'a [ringgrid::proposal::Proposal],
}

/// Combined payload for the diagnostics-returning entry points: the slim
/// [`ringgrid::DetectionResult`] under `result` and the opt-in
/// [`ringgrid::diagnostics::DetectionDiagnostics`] under `diagnostics`
/// (`diagnostics.markers` aligns 1:1 with `result.detected_markers`).
#[derive(Serialize)]
pub(crate) struct DetectionWithDiagnostics {
    pub result: ringgrid::DetectionResult,
    pub diagnostics: ringgrid::diagnostics::DetectionDiagnostics,
}
