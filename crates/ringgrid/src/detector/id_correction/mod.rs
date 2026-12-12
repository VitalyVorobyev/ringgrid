//! Structural ID verification and correction using hex neighborhood consensus.
//!
//! This stage operates in image-space pixels (`MarkerRecord.center`) and
//! board-space millimeters (`TargetLayout` marker coordinates).
//!
//! ## Staged algorithm
//!
//! 1. Build board index and per-marker local scale (`ellipse_outer.mean_axis`).
//! 2. Bootstrap trusted anchors from decoded IDs.
//! 3. Pre-recovery consistency scrub (precision-first).
//! 4. Local iterative recovery with local-scale neighborhoods.
//! 5. Constrained rough-homography fallback seeding.
//! 6. Post-recovery consistency sweep + short local refill.
//! 7. Cleanup and deterministic conflict resolution.

mod bootstrap;
mod cleanup;
mod consistency;
mod diagnostics;
mod engine;
mod homography;
mod index;
mod local;
mod math;
mod types;
mod vote;
mod workspace;

pub(crate) use engine::verify_and_correct_ids;

use crate::target::TargetLayout;
use projective_grid::{Coord, LatticeKind};

/// Whether ID correction can apply to `target`: it is a consensus over the
/// decoded IDs of each coded cell's six hex-lattice neighbours, so it needs a
/// hex target whose coded cells have coded neighbours — every on-board
/// neighbour of a coded cell carries an ID. A rect target has no hex
/// neighbourhood; a target without codes has nothing to correct; on a sparse
/// coded target (a [`code_period`](crate::CodedRingSpec::code_period) of 2 or
/// more) no two coded cells are neighbours, and a consensus with no
/// neighbours is no evidence.
pub(crate) fn applies_to(target: &TargetLayout) -> bool {
    target.lattice_kind() == LatticeKind::Hex
        && target.n_coded_cells() > 0
        && target
            .cells()
            .iter()
            .filter(|cell| cell.id.is_some())
            .all(|cell| {
                index::HEX_NEIGHBORS.iter().all(|&(du, dv)| {
                    let n = Coord::new(cell.coord.u + du, cell.coord.v + dv);
                    target.lattice_cell_xy_mm(n).is_none() || target.lattice_id_of(n).is_some()
                })
            })
}
pub(crate) use math::{affine_to_image, fit_local_affine};
pub(crate) use types::IdCorrectionStats;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_correction_needs_coded_hex_neighbourhoods() {
        assert!(applies_to(&TargetLayout::default_hex()));
        for k in [2, 3] {
            assert!(
                !applies_to(&crate::target::layout::sparse_coded_hex(k)),
                "k = {k}"
            );
        }
        let rect = TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152).expect("valid");
        assert!(!applies_to(&rect));
        assert!(!applies_to(&TargetLayout::rect_24x24()));
    }
}
