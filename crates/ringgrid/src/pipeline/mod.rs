//! High-level detection pipeline.
//!
//! This module is the internal "glue" layer that wires together detector stages:
//! proposal generation -> fit/decode -> dedup -> global filter -> completion.
//!
//! Algorithmic primitives live in `crate::detector`, `crate::ring`, and `crate::pixelmap`.
//! The pipeline layer focuses on stage boundaries, call order, and data flow.
//!
//! Entry point: `detect(image, config, flow)` returns a finished result,
//! photometric centre refinement included when configured — once per call.
//! The `Flow` (resolved by the public API from `DetectConfig::scale`,
//! `DetectConfig::self_undistort` and the caller's mapper) selects:
//! - `SinglePass`: baseline detection
//! - `Mapper`: baseline pass + seeded mapper pass
//! - `SelfUndistort`: baseline pass + estimate division-model mapper + optional rerun
//! - `Tiers`, `Adaptive`: per-tier fit/decode, merge, one finalize
//!
//! See `docs/pipeline_analysis.md` for a detailed architecture write-up.

mod anchor;
mod assign;
mod axis_ratio_filter;
mod finalize;
mod fit_decode;
mod geometric_verify;
mod joint_center;
mod lattice_basis;
mod photometric;
mod prelude;
mod proposals;
mod result;
mod run;
mod scale_probe;
pub(crate) mod stats;
pub(crate) mod symmetry;
// Loads its scenes from files.
#[cfg(all(test, feature = "fs"))]
mod symmetry_order_e2e;
mod time_compat;

pub use result::{
    BoardFrame, BoardFrameKind, DetectedMarker, DetectionDiagnostics, DetectionFrame,
    DetectionResult, MarkerDiagnostics, StageTimings,
};

pub(crate) use assign::frame_xy_mm;
pub(crate) use geometric_verify::{GridMap, build_grid_map, marker_cell_coord};
pub(crate) use prelude::*;
pub(crate) use result::{PipelineResult, seed_proposals};

pub(crate) use proposals::{proposal_result_for_config, proposal_seeds_for_config};
#[cfg(feature = "study")]
pub(crate) use run::detect_collecting_residuals;
pub(crate) use run::{Flow, detect, select_adaptive_tiers};
