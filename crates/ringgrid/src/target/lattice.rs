//! Lattice geometry: cell arrangements for hex and rectangular targets.

use projective_grid::{Coord, LatticeKind};

use super::error::TargetValidationError;

/// Most cells a target may have, checked before any cell is generated: the
/// dimensions come from files, and every cell costs memory, rendering time and
/// a share of the quadratic symmetry checks. 128 × 128, several times the
/// largest boards in use.
pub(crate) const MAX_TARGET_CELLS: usize = 16_384;

/// Hex-lattice geometry: axial rows alternating between long and short rows.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HexGeometry {
    /// Number of marker rows (at least 1). A target has at most 16 384 cells.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = MAX_TARGET_CELLS)))]
    pub rows: usize,
    /// Number of columns in the longest (even-offset) rows; at least 1, and at least 2 when `rows` > 1.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = MAX_TARGET_CELLS)))]
    pub long_row_cols: usize,
    /// Axial lattice pitch in millimeters, greater than 0. The nearest-neighbor center distance is `pitch_mm * sqrt(3)`.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "mm")))]
    pub pitch_mm: f32,
}

/// Rectangular (square-lattice) geometry: `rows × cols` cells at uniform pitch.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RectGeometry {
    /// Number of marker rows (at least 1). A target has at most 16 384 cells.
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = MAX_TARGET_CELLS)))]
    pub rows: usize,
    /// Number of marker columns (at least 1).
    #[cfg_attr(feature = "schemars", schemars(range(min = 1, max = MAX_TARGET_CELLS)))]
    pub cols: usize,
    /// Center-to-center spacing between adjacent markers in millimeters, greater than 0.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "mm")))]
    pub pitch_mm: f32,
}

/// Lattice arrangement of marker cells.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum LatticeGeometry {
    /// Hexagonal lattice (axial rows with alternating long/short rows).
    Hex(HexGeometry),
    /// Rectangular lattice (`rows × cols` grid).
    Rect(RectGeometry),
}

impl LatticeGeometry {
    /// The projective-grid lattice kind matching this geometry.
    pub(crate) fn kind(&self) -> LatticeKind {
        match self {
            Self::Hex(_) => LatticeKind::Hex,
            Self::Rect(_) => LatticeKind::Square,
        }
    }

    /// Lattice pitch in millimeters.
    pub fn pitch_mm(&self) -> f32 {
        match self {
            Self::Hex(h) => h.pitch_mm,
            Self::Rect(r) => r.pitch_mm,
        }
    }

    /// Minimum center-to-center spacing between adjacent markers (mm).
    pub fn min_center_spacing_mm(&self) -> f32 {
        match self {
            // Hex nearest-neighbor distance in this axial layout.
            Self::Hex(h) => h.pitch_mm * f32::sqrt(3.0),
            Self::Rect(r) => r.pitch_mm,
        }
    }

    /// Board-mm displacement of one lattice step along each coordinate axis:
    /// `[step_u, step_v]`, so a coordinate offset `(du, dv)` moves a cell by
    /// `du · step_u + dv · step_v`. Matches the cell generators (pinned by
    /// `basis_matches_generated_cells`).
    pub(crate) fn basis_mm(&self) -> [[f64; 2]; 2] {
        match *self {
            Self::Hex(HexGeometry { pitch_mm, .. }) => {
                let p = f64::from(pitch_mm);
                [
                    [f64::sqrt(3.0) * p, 0.0],
                    [0.5 * f64::sqrt(3.0) * p, 1.5 * p],
                ]
            }
            Self::Rect(RectGeometry { pitch_mm, .. }) => {
                let p = f64::from(pitch_mm);
                [[p, 0.0], [0.0, p]]
            }
        }
    }

    /// Lattice distance between two cells, in steps: the hex distance on
    /// axial coordinates (whose neighbours are `±(1, 0)`, `±(0, 1)`,
    /// `±(1, −1)`), the Chebyshev distance on a rectangular lattice.
    pub(crate) fn cell_distance(&self, a: Coord, b: Coord) -> i32 {
        let (du, dv) = (a.u - b.u, a.v - b.v);
        match self {
            Self::Hex(_) => (du.abs() + dv.abs() + (du + dv).abs()) / 2,
            Self::Rect(_) => du.abs().max(dv.abs()),
        }
    }

    pub(crate) fn validate(&self) -> Result<(), TargetValidationError> {
        let pitch_mm = self.pitch_mm();
        if !pitch_mm.is_finite() || pitch_mm <= 0.0 {
            return Err(TargetValidationError::InvalidPitch { pitch_mm });
        }
        match *self {
            Self::Hex(HexGeometry {
                rows,
                long_row_cols,
                ..
            }) => {
                if rows == 0 {
                    return Err(TargetValidationError::InvalidRows { rows });
                }
                if long_row_cols == 0 {
                    return Err(TargetValidationError::InvalidLongRowCols { long_row_cols });
                }
                if rows > 1 && long_row_cols < 2 {
                    return Err(TargetValidationError::InvalidLongRowColsForRows {
                        rows,
                        long_row_cols,
                    });
                }
            }
            Self::Rect(RectGeometry { rows, cols, .. }) => {
                if rows == 0 {
                    return Err(TargetValidationError::InvalidRows { rows });
                }
                if cols == 0 {
                    return Err(TargetValidationError::InvalidCols { cols });
                }
            }
        }
        if self.n_cells().is_none_or(|n| n > MAX_TARGET_CELLS) {
            let [rows, cols] = self.dimensions();
            return Err(TargetValidationError::TooManyCells {
                rows,
                cols,
                max_cells: MAX_TARGET_CELLS,
            });
        }
        Ok(())
    }

    /// `[rows, columns]`, columns counted along the longest row.
    pub(crate) fn dimensions(&self) -> [usize; 2] {
        match *self {
            Self::Hex(h) => [h.rows, h.long_row_cols],
            Self::Rect(r) => [r.rows, r.cols],
        }
    }

    /// Number of cells [`generate_cells`](Self::generate_cells) produces,
    /// computed without generating them; `None` when it overflows `usize`.
    pub(crate) fn n_cells(&self) -> Option<usize> {
        let [rows, cols] = self.dimensions();
        let slots = rows.checked_mul(cols)?;
        match self {
            Self::Hex(_) if rows > 1 && cols > 0 => {
                // Every other row is one cell short. With an odd row count one
                // row is left unpaired, short when the first row is.
                let first_is_short = (cols - 1) % 2 != (rows / 2) % 2;
                Some(slots - rows / 2 - usize::from(rows % 2 == 1 && first_is_short))
            }
            _ => Some(slots),
        }
    }

    /// Generate cell coordinates and positions in generation order. The
    /// geometry must have passed [`validate`](Self::validate), which bounds
    /// the cell count.
    ///
    /// The first generated cell is normalized to `[0, 0]` mm; downstream
    /// consumers (homography, ID assignment) rely on this anchoring.
    pub(crate) fn generate_cells(&self) -> Result<Vec<(Coord, [f32; 2])>, TargetValidationError> {
        let mut cells = match *self {
            Self::Hex(HexGeometry {
                rows,
                long_row_cols,
                pitch_mm,
            }) => generate_hex_cells(rows, long_row_cols, pitch_mm)?,
            Self::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm,
            }) => generate_rect_cells(rows, cols, pitch_mm),
        };
        normalize_cell_origin(&mut cells);
        Ok(cells)
    }
}

/// Generate hex cells row by row.
///
/// This is the single source of truth for hex marker placement. The math is
/// kept in f64 and the generation order (top row
/// first, left to right) is load-bearing: sequential IDs and the `[0, 0]`
/// anchor both derive from it.
fn generate_hex_cells(
    rows: usize,
    long_row_cols: usize,
    pitch_mm: f32,
) -> Result<Vec<(Coord, [f32; 2])>, TargetValidationError> {
    let short_row_cols = long_row_cols.saturating_sub(1);
    let mut cells = Vec::new();
    let row_mid = (rows as i32) / 2;

    for row_idx in 0..rows {
        let r = row_idx as i32 - row_mid;
        let n_cols = if rows == 1 || ((r + long_row_cols as i32 - 1) & 1) == 0 {
            long_row_cols
        } else {
            short_row_cols
        };

        if n_cols == 0 {
            return Err(TargetValidationError::DerivedZeroColumns {
                row_index: row_idx,
                rows,
                long_row_cols,
            });
        }

        let q_start = -((r + n_cols as i32 - 1) / 2);
        for col_idx in 0..n_cols {
            let q = q_start + col_idx as i32;
            cells.push((Coord::new(q, r), hex_axial_to_xy_mm(q, r, pitch_mm)));
        }
    }

    Ok(cells)
}

/// Generate rect cells row by row, top-left first.
///
/// Coordinates are **centered**: index `0` is the middle cell on each axis, so
/// a 24-wide board runs `-11..=12` and cell `(0, 0)` always exists near the
/// board center — matching the hex lattice's centered axial convention, and
/// giving [`origin fiducials`](super::fiducials) a lattice-relative anchor that
/// survives a change of dimensions.
///
/// Generation *order* is unchanged (row-major from the physical top-left), so
/// the `[0, 0]` mm anchor and sequential coded-ID assignment are unaffected.
fn generate_rect_cells(rows: usize, cols: usize, pitch_mm: f32) -> Vec<(Coord, [f32; 2])> {
    let pitch = f64::from(pitch_mm);
    let (col_mid, row_mid) = (center_index(cols), center_index(rows));
    let mut cells = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        for col in 0..cols {
            let x = (pitch * col as f64) as f32;
            let y = (pitch * row as f64) as f32;
            cells.push((
                Coord::new(col as i32 - col_mid, row as i32 - row_mid),
                [x, y],
            ));
        }
    }
    cells
}

/// Index of the center cell along an axis of `n` cells.
///
/// `(n - 1) / 2`, so even-sized axes put the extra cell on the positive side
/// (24 cells → `-11..=12`). Applied to both rect axes, which is what makes the
/// fiducial anchor at cell `(0, 0)` land on the same physical cell regardless
/// of board size.
fn center_index(n: usize) -> i32 {
    (n as i32 - 1) / 2
}

fn hex_axial_to_xy_mm(q: i32, r: i32, pitch_mm: f32) -> [f32; 2] {
    let qf = q as f64;
    let rf = r as f64;
    let pitch = pitch_mm as f64;
    let x = pitch * (f64::sqrt(3.0) * qf + 0.5 * f64::sqrt(3.0) * rf);
    let y = pitch * (1.5 * rf);
    [x as f32, y as f32]
}

fn normalize_cell_origin(cells: &mut [(Coord, [f32; 2])]) {
    let Some(anchor) = cells.first().map(|(_, xy)| *xy) else {
        return;
    };
    for (_, xy) in cells {
        xy[0] -= anchor[0];
        xy[1] -= anchor[1];
    }
}

/// A rotational symmetry of the finite cell set.
///
/// Rotating every cell center by `angle_rad` about `center_mm` maps the cell
/// set onto itself. Only orientation-preserving symmetries are considered:
/// an opaque planar target seen by a camera always yields an
/// orientation-preserving homography, so reflections can never cause
/// labeling ambiguity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LatticeRotation {
    /// Rotation angle in radians (counter-clockwise in board frame).
    pub angle_rad: f64,
    /// Rotation center in board millimeters.
    pub center_mm: [f64; 2],
}

impl LatticeRotation {
    /// Apply the rotation to a point in board millimeters.
    pub fn apply(&self, xy_mm: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.angle_rad.sin_cos();
        let dx = xy_mm[0] - self.center_mm[0];
        let dy = xy_mm[1] - self.center_mm[1];
        [
            self.center_mm[0] + cos * dx - sin * dy,
            self.center_mm[1] + sin * dx + cos * dy,
        ]
    }
}

/// Compute the non-identity rotational symmetries of a finite cell set.
///
/// Candidate angles come from the underlying lattice (90° steps for square,
/// 60° steps for hex); each candidate is verified numerically against the
/// actual cell positions, so finite-patch effects (e.g. a non-square rect
/// grid only admitting 180°) are handled exactly.
pub(crate) fn rotational_symmetries(kind: LatticeKind, cells: &[[f32; 2]]) -> Vec<LatticeRotation> {
    if cells.is_empty() {
        return Vec::new();
    }

    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for &[x, y] in cells {
        min[0] = min[0].min(f64::from(x));
        min[1] = min[1].min(f64::from(y));
        max[0] = max[0].max(f64::from(x));
        max[1] = max[1].max(f64::from(y));
    }
    let center = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])];
    let span = (max[0] - min[0]).max(max[1] - min[1]);
    let tol = (span * 1e-6).max(1e-6);

    let steps: usize = match kind {
        LatticeKind::Hex => 6,
        _ => 4,
    };

    (1..steps)
        .map(|k| LatticeRotation {
            angle_rad: 2.0 * std::f64::consts::PI * (k as f64) / (steps as f64),
            center_mm: center,
        })
        .filter(|rot| {
            let points: Vec<[f64; 2]> = cells
                .iter()
                .map(|&[x, y]| [f64::from(x), f64::from(y)])
                .collect();
            point_set_invariant_under(&points, rot, tol)
        })
        .collect()
}

/// Check whether a point set maps onto itself under a rotation, within `tol`.
pub(crate) fn point_set_invariant_under(
    points: &[[f64; 2]],
    rotation: &LatticeRotation,
    tol: f64,
) -> bool {
    points.iter().all(|&p| {
        let rp = rotation.apply(p);
        points
            .iter()
            .any(|&q| (q[0] - rp[0]).abs() <= tol && (q[1] - rp[1]).abs() <= tol)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn n_cells_matches_the_generated_cells() {
        for rows in 1..=9 {
            for cols in 1..=9 {
                let hex = LatticeGeometry::Hex(HexGeometry {
                    rows,
                    long_row_cols: cols,
                    pitch_mm: 8.0,
                });
                let rect = LatticeGeometry::Rect(RectGeometry {
                    rows,
                    cols,
                    pitch_mm: 8.0,
                });
                for lattice in [hex, rect] {
                    if lattice.validate().is_ok() {
                        let cells = lattice.generate_cells().expect("valid geometry");
                        assert_eq!(lattice.n_cells(), Some(cells.len()), "{lattice:?}");
                    }
                }
            }
        }
    }

    /// Oversized dimensions are a typed error, before anything is allocated
    /// and without overflowing.
    #[test]
    fn oversized_boards_are_rejected_before_generation() {
        for (rows, cols) in [
            (130, 128),
            (1, MAX_TARGET_CELLS + 1),
            (1_000_000, 1_000_000),
            (usize::MAX, usize::MAX),
            (usize::MAX, 2),
        ] {
            let hex = LatticeGeometry::Hex(HexGeometry {
                rows,
                long_row_cols: cols,
                pitch_mm: 8.0,
            });
            let rect = LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm: 8.0,
            });
            for lattice in [hex, rect] {
                assert!(
                    matches!(
                        lattice.validate(),
                        Err(TargetValidationError::TooManyCells { .. })
                    ),
                    "{lattice:?}"
                );
            }
        }
        let largest = LatticeGeometry::Rect(RectGeometry {
            rows: 128,
            cols: 128,
            pitch_mm: 8.0,
        });
        assert!(largest.validate().is_ok());
    }

    #[test]
    fn cell_distance_counts_lattice_steps() {
        let hex = LatticeGeometry::Hex(HexGeometry {
            rows: 3,
            long_row_cols: 3,
            pitch_mm: 8.0,
        });
        let rect = LatticeGeometry::Rect(RectGeometry {
            rows: 3,
            cols: 3,
            pitch_mm: 8.0,
        });
        let o = Coord::new(0, 0);
        for (lattice, kind) in [(hex, LatticeKind::Hex), (rect, LatticeKind::Square)] {
            for &n in kind.neighbour_offsets() {
                assert_eq!(lattice.cell_distance(n, o), 1, "{kind:?} {n:?}");
            }
        }
        // Cells within 3 steps, the origin excluded: 3·3·4 on hex, 7² − 1 on rect.
        let ball = |l: &LatticeGeometry| {
            (-3..=3)
                .flat_map(|u| (-3..=3).map(move |v| Coord::new(u, v)))
                .filter(|&c| (1..=3).contains(&l.cell_distance(c, o)))
                .count()
        };
        assert_eq!(ball(&hex), 36);
        assert_eq!(ball(&rect), 48);
        assert_eq!(hex.cell_distance(Coord::new(1, 1), o), 2);
        assert_eq!(rect.cell_distance(Coord::new(1, 1), o), 1);
    }

    /// Generation order stays row-major from the physical top-left (the `[0, 0]`
    /// mm anchor and sequential coded IDs depend on it); only the coordinate
    /// labels are centered.
    #[test]
    fn rect_cells_are_row_major_with_centered_coords() {
        let lattice = LatticeGeometry::Rect(RectGeometry {
            rows: 2,
            cols: 3,
            pitch_mm: 14.0,
        });
        let cells = lattice.generate_cells().expect("valid geometry");
        assert_eq!(cells.len(), 6);
        // cols=3 -> col_mid 1 (indices -1..=1); rows=2 -> row_mid 0 (0..=1).
        assert_eq!(cells[0], (Coord::new(-1, 0), [0.0, 0.0]));
        assert_eq!(cells[1], (Coord::new(0, 0), [14.0, 0.0]));
        assert_eq!(cells[3], (Coord::new(-1, 1), [0.0, 14.0]));
        assert_eq!(cells[5], (Coord::new(1, 1), [28.0, 14.0]));
    }

    /// Cell `(0, 0)` must exist on every rect board — the origin fiducial
    /// anchor depends on it.
    #[test]
    fn rect_origin_cell_always_exists_and_is_central() {
        for (rows, cols) in [(1, 1), (2, 3), (4, 4), (5, 7), (24, 24), (23, 24)] {
            let lattice = LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm: 14.0,
            });
            let cells = lattice.generate_cells().expect("valid geometry");
            let origin = cells
                .iter()
                .find(|(c, _)| *c == Coord::new(0, 0))
                .unwrap_or_else(|| panic!("{rows}x{cols} has no (0,0) cell"));
            // Within half a pitch of the board's bounding-box center.
            let max_x = 14.0 * (cols - 1) as f32;
            let max_y = 14.0 * (rows - 1) as f32;
            assert!((origin.1[0] - 0.5 * max_x).abs() <= 7.0);
            assert!((origin.1[1] - 0.5 * max_y).abs() <= 7.0);
        }
    }

    /// `basis_mm` is the generators' lattice: every cell sits at the origin
    /// cell plus its coordinate offset through the basis.
    #[test]
    fn basis_matches_generated_cells() {
        let lattices = [
            LatticeGeometry::Rect(RectGeometry {
                rows: 5,
                cols: 7,
                pitch_mm: 2.0,
            }),
            LatticeGeometry::Hex(HexGeometry {
                rows: 7,
                long_row_cols: 6,
                pitch_mm: 8.0,
            }),
        ];
        for lattice in lattices {
            let cells = lattice.generate_cells().expect("valid geometry");
            let (_, origin) = cells
                .iter()
                .find(|(c, _)| *c == Coord::new(0, 0))
                .expect("origin cell");
            let [bu, bv] = lattice.basis_mm();
            for (c, xy) in &cells {
                let (u, v) = (f64::from(c.u), f64::from(c.v));
                let x = f64::from(origin[0]) + u * bu[0] + v * bv[0];
                let y = f64::from(origin[1]) + u * bu[1] + v * bv[1];
                assert!((x - f64::from(xy[0])).abs() < 1e-4, "{lattice:?} {c:?}");
                assert!((y - f64::from(xy[1])).abs() < 1e-4, "{lattice:?} {c:?}");
            }
        }
    }

    #[test]
    fn square_rect_has_all_c4_rotations() {
        let lattice = LatticeGeometry::Rect(RectGeometry {
            rows: 4,
            cols: 4,
            pitch_mm: 10.0,
        });
        let cells = lattice.generate_cells().expect("valid geometry");
        let positions: Vec<[f32; 2]> = cells.iter().map(|(_, xy)| *xy).collect();
        let syms = rotational_symmetries(LatticeKind::Square, &positions);
        assert_eq!(syms.len(), 3, "square patch admits 90/180/270");
    }

    #[test]
    fn oblong_rect_has_only_half_turn() {
        let lattice = LatticeGeometry::Rect(RectGeometry {
            rows: 3,
            cols: 5,
            pitch_mm: 10.0,
        });
        let cells = lattice.generate_cells().expect("valid geometry");
        let positions: Vec<[f32; 2]> = cells.iter().map(|(_, xy)| *xy).collect();
        let syms = rotational_symmetries(LatticeKind::Square, &positions);
        assert_eq!(syms.len(), 1, "oblong patch admits only 180");
        assert!((syms[0].angle_rad - std::f64::consts::PI).abs() < 1e-12);
    }

    #[test]
    fn rotation_apply_round_trips() {
        let rot = LatticeRotation {
            angle_rad: std::f64::consts::FRAC_PI_2,
            center_mm: [10.0, 20.0],
        };
        let p = rot.apply([13.0, 20.0]);
        assert!((p[0] - 10.0).abs() < 1e-12);
        assert!((p[1] - 23.0).abs() < 1e-12);
    }
}
