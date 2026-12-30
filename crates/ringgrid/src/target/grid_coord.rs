//! `GridCoord`: the lattice coordinate of a target cell.

/// Lattice coordinate of a target cell: the key that links a detected marker
/// ([`DetectedMarker::grid_coord`](crate::DetectedMarker::grid_coord)) to its
/// cell on the target ([`TargetCell::coord`](crate::TargetCell::coord),
/// [`TargetLayout::cell_xy_mm`](crate::TargetLayout::cell_xy_mm),
/// [`TargetLayout::id_of`](crate::TargetLayout::id_of)).
///
/// What the two indices mean depends on the lattice:
///
/// - **rect** ([`LatticeGeometry::Rect`](crate::LatticeGeometry::Rect)):
///   `u` is the column, `v` the row, both counted from the board's centre
///   cell (index `(n - 1) / 2` on an axis of `n` cells), so a 24-wide board
///   runs `-11..=12`; `+u` is board `+x`, `+v` board `+y`.
/// - **hex** ([`LatticeGeometry::Hex`](crate::LatticeGeometry::Hex)): axial
///   coordinates, `u` = `q` and `v` = `r`, with `r = 0` the middle row; the
///   neighbours of a cell are `±(1, 0)`, `±(0, 1)` and `±(1, −1)`.
///
/// Serialized as the two-element array `[u, v]`.
///
/// ```
/// use ringgrid::{GridCoord, TargetLayout};
///
/// let target = TargetLayout::rect_24x24();
/// let origin = GridCoord::new(0, 0);
/// assert!(target.cell_xy_mm(origin).is_some());
/// assert_eq!(serde_json::to_string(&origin).unwrap(), "[0,0]");
/// ```
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(from = "[i32; 2]", into = "[i32; 2]")]
pub struct GridCoord {
    /// First lattice index: the column on a rect lattice, axial `q` on hex.
    pub u: i32,
    /// Second lattice index: the row on a rect lattice, axial `r` on hex.
    pub v: i32,
}

impl GridCoord {
    /// The coordinate `(u, v)`.
    #[must_use]
    pub const fn new(u: i32, v: i32) -> Self {
        Self { u, v }
    }

    /// From the grid-labeling coordinate of the pipeline. With
    /// [`lattice`](Self::lattice), the one conversion between the public
    /// coordinate and `projective_grid`'s.
    pub(crate) const fn from_lattice(c: projective_grid::Coord) -> Self {
        Self::new(c.u, c.v)
    }

    /// As the grid-labeling coordinate of the pipeline.
    pub(crate) const fn lattice(self) -> projective_grid::Coord {
        projective_grid::Coord::new(self.u, self.v)
    }
}

impl From<[i32; 2]> for GridCoord {
    fn from([u, v]: [i32; 2]) -> Self {
        Self::new(u, v)
    }
}

impl From<GridCoord> for [i32; 2] {
    fn from(c: GridCoord) -> Self {
        [c.u, c.v]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_as_a_pair() {
        let c = GridCoord::new(-3, 7);
        let text = serde_json::to_string(&c).unwrap();
        assert_eq!(text, "[-3,7]");
        assert_eq!(serde_json::from_str::<GridCoord>(&text).unwrap(), c);
        assert_eq!(GridCoord::from_lattice(c.lattice()), c);
    }
}
