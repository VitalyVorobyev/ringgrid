//! High-level detection pipeline.
//!
//! This module is the internal "glue" layer that wires together detector stages:
//! proposal generation -> fit/decode -> dedup -> global filter -> completion.
//!
//! Algorithmic primitives live in `crate::detector`, `crate::ring`, and `crate::pixelmap`.
//! The pipeline layer focuses on stage boundaries, call order, and data flow.
//!
//! Entry points (each returns a finished result, photometric centre
//! refinement included when configured — once per call):
//! - `detect_single_pass`: baseline detection
//! - `detect_with_mapper`: baseline pass + seeded mapper pass
//! - `detect_with_self_undistort`: baseline pass + estimate division-model mapper + optional rerun
//! - `detect_multiscale`, `detect_adaptive*`: per-tier fit/decode, merge, one finalize
//!
//! See `docs/pipeline_analysis.md` for a detailed architecture write-up.

mod anchor;
mod assign;
mod axis_ratio_filter;
mod finalize;
mod fit_decode;
mod geometric_verify;
mod lattice_basis;
mod photometric;
mod prelude;
mod proposals;
mod result;
mod run;
mod scale_probe;
pub(crate) mod stats;
pub(crate) mod symmetry;
#[cfg(test)]
mod symmetry_order_e2e;
mod time_compat;

pub use result::{
    BoardFrame, DetectedMarker, DetectionDiagnostics, DetectionFrame, DetectionResult,
    MarkerDiagnostics, StageTimings,
};

pub(crate) use assign::frame_xy_mm;
pub(crate) use geometric_verify::{GridMap, build_grid_map, marker_cell_coord};
pub(crate) use prelude::*;
pub(crate) use result::{PipelineResult, seed_proposals};

pub(crate) use proposals::{proposal_result_for_config, proposal_seeds_for_config};
pub(crate) use run::{
    detect_adaptive, detect_adaptive_with_hint, detect_multiscale, detect_single_pass,
    detect_with_mapper, detect_with_self_undistort, select_adaptive_tiers,
};
#[cfg(feature = "study")]
pub(crate) use run::{detect_adaptive_collecting_residuals, detect_collecting_residuals};
