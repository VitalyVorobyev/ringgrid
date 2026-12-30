//! Compositional target model.
//!
//! A printed calibration target is described by [`TargetLayout`], which
//! composes four orthogonal aspects:
//!
//! - **lattice** ([`LatticeGeometry`]): hex or rectangular cell arrangement,
//! - **marker** ([`RingGeometry`]): the ring radii shared by every marker,
//! - **coding** ([`MarkerCoding`]): 16-sector coded rings (on every cell or a
//!   periodic sublattice of cells) or plain annuli,
//! - **fiducials** ([`OriginFiducials`]): optional origin/orientation dots,
//!   whose positions are derived from the lattice rather than stored.
//!
//! Targets round-trip through the `ringgrid.target.v6` JSON schema, the only
//! one the loaders accept.

mod error;
mod fiducials;
mod grid_coord;
mod lattice;
pub(crate) mod layout;
mod page;
mod ring;
mod schema;

pub use error::{TargetLoadError, TargetValidationError};
pub use fiducials::OriginFiducials;
pub use grid_coord::GridCoord;
pub(crate) use lattice::MAX_TARGET_CELLS;
pub use lattice::{HexGeometry, LatticeGeometry, RectGeometry};
pub use layout::{OriginDots, TargetCell, TargetLayout};
pub use page::{PageOrientation, PageSize, PageSpec};
pub(crate) use ring::filled_footprint;
pub use ring::{CodedRingSpec, MarkerCoding, RingGeometry};
// The CLI recipe schema shares `code_period`'s serde default with the target.
#[cfg(feature = "cli")]
pub(crate) use ring::{default_code_period, is_default_code_period};
pub use schema::TARGET_SCHEMA_VERSION;
#[cfg(feature = "schemars")]
pub use schema::target_spec_schema;

/// `deserialize_with` for a unit variant of an internally tagged enum: the
/// content beside the tag must be empty. serde ignores any key there, even
/// with `deny_unknown_fields` on the enum.
pub(crate) fn deserialize_no_fields<'de, D>(deserializer: D) -> Result<(), D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct NoFields {}
    serde::Deserialize::deserialize(deserializer).map(|NoFields {}| ())
}
