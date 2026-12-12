//! JSON wire types shared with the Python and WASM bindings so all three
//! bindings stay isomorphic at the boundary.

use serde::Serialize;

use crate::status::RinggridStatus;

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

/// Serialize a [`ringgrid::ScaleTiers`] to its canonical JSON
/// (`[{"prior": {...}}, ...]`), the `tiers` value of a
/// `{"scale": {"mode": "tiers", "tiers": ...}}` config.
pub(crate) fn scale_tiers_to_json(tiers: &ringgrid::ScaleTiers) -> Result<String, RinggridStatus> {
    serde_json::to_string(tiers).map_err(|_| RinggridStatus::ErrSerialize)
}
