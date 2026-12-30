//! `TargetLayout`: the compositional target model.

use std::collections::HashMap;
use std::num::NonZeroU32;

use projective_grid::{Coord, LatticeKind};

use super::grid_coord::GridCoord;

use super::error::TargetValidationError;
use super::fiducials::{OriginFiducials, origin_dot_positions_mm};
use super::lattice::{HexGeometry, LatticeGeometry, RectGeometry};
use super::ring::{CodedRingSpec, MarkerCoding, RingGeometry};

const DEFAULT_HEX_NAME: &str = "ringgrid_200mm_hex";
const DEFAULT_HEX_PITCH_MM: f32 = 8.0;
const DEFAULT_HEX_ROWS: usize = 15;
const DEFAULT_HEX_LONG_ROW_COLS: usize = 14;
const DEFAULT_OUTER_RADIUS_MM: f32 = 4.8;
const DEFAULT_INNER_RADIUS_MM: f32 = 3.2;
const DEFAULT_RING_WIDTH_MM: f32 = 1.152;

/// One marker cell of a target: lattice coordinate, board position, and
/// (for coded cells) the assigned codebook ID.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TargetCell {
    /// Lattice coordinate (axial `(q, r)` for hex, `(col, row)` for rect;
    /// see [`GridCoord`]).
    pub coord: GridCoord,
    /// Cell center in board-frame millimeters.
    pub xy_mm: [f32; 2],
    /// Codebook ID of a cell that carries a code; `None` for a plain ring
    /// (every cell of a plain target, and the non-coded cells of a coded
    /// target whose [`code_period`](crate::CodedRingSpec::code_period) is
    /// above 1).
    pub id: Option<usize>,
}

/// Whether a plain target carries origin fiducial dots.
///
/// Plain markers encode no identity, so a plain board is anchored either by an
/// origin-dot triad ([`Auto`](Self::Auto)) or by detecting the complete board
/// ([`None`](Self::None)). Selector for
/// [`TargetLayout::plain_rect`] / [`TargetLayout::plain_hex`]; coded targets
/// take no dots at all, so this type does not appear in their constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum OriginDots {
    /// Auto-place a rotation-asymmetric dot triad in the lattice gaps near the
    /// board center (see [`OriginFiducials::auto`]). Detection resolves an
    /// absolute board frame.
    Auto,
    /// No dots. Labeling is only known up to the lattice symmetry, so results
    /// stay in a relative canonical frame and success is gated on the complete
    /// board being detected.
    None,
}

/// Compositional target layout: lattice × ring geometry × coding × fiducials.
///
/// This is the runtime description of a printed calibration target. It
/// composes four orthogonal aspects:
///
/// - [`LatticeGeometry`] — how marker cells are arranged (hex or rect grid),
/// - [`RingGeometry`] — the ring radii shared by every marker,
/// - [`MarkerCoding`] — whether markers carry a 16-sector identity code or
///   are plain annuli,
/// - [`OriginFiducials`] — optional filled dots that anchor origin and
///   orientation for targets whose markers don't encode identity.
///
/// Construct via [`TargetLayout::new`], a preset
/// ([`TargetLayout::default_hex`], [`TargetLayout::rect_24x24`]), or the
/// JSON loaders. All construction paths validate; geometry cannot be mutated
/// in place because the derived cell cache would silently desync.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetLayout {
    name: String,
    lattice: LatticeGeometry,
    marker: RingGeometry,
    coding: MarkerCoding,
    fiducials: Option<OriginFiducials>,

    /// Derived cell cache in generation order.
    cells: Vec<TargetCell>,
    /// Derived origin-dot positions in board mm; empty when there are no
    /// fiducials. Cached alongside `cells` because detection projects these
    /// once per anchoring candidate.
    fiducial_dots_mm: Vec<[f32; 2]>,
    /// Fast lookup: codebook ID -> index into `cells`, one entry per coded
    /// cell (empty for plain).
    id_to_idx: HashMap<usize, usize>,
    /// Fast lookup: lattice coordinate -> index into `cells`.
    coord_to_idx: HashMap<GridCoord, usize>,
}

/// Neighbouring markers must not touch, at their nominal outer radius or at
/// their drawn one.
pub(super) fn validate_marker_spacing(
    lattice: &LatticeGeometry,
    marker: &RingGeometry,
    coding: &MarkerCoding,
) -> Result<(), TargetValidationError> {
    let min_center_spacing_mm = lattice.min_center_spacing_mm();
    let ring_outer_diameter_mm = marker.outer_radius_mm * 2.0;
    if ring_outer_diameter_mm >= min_center_spacing_mm {
        return Err(
            TargetValidationError::OuterDiameterExceedsMinCenterSpacing {
                ring_outer_diameter_mm,
                min_center_spacing_mm,
            },
        );
    }
    let marker_draw_diameter_mm = 2.0 * coding.outer_draw_radius_mm(marker);
    if marker_draw_diameter_mm >= min_center_spacing_mm {
        return Err(
            TargetValidationError::MarkerDrawDiameterExceedsMinCenterSpacing {
                marker_draw_diameter_mm,
                min_center_spacing_mm,
            },
        );
    }
    Ok(())
}

impl TargetLayout {
    /// Construct and validate a target layout.
    ///
    /// # Errors
    ///
    /// The first rule of [`TargetValidationError`] the target breaks: an empty
    /// name, an invalid or oversized lattice, invalid ring radii or coding,
    /// markers that touch, or fiducials that do not fit or that a coded
    /// target carries.
    pub fn new(
        name: impl Into<String>,
        lattice: LatticeGeometry,
        marker: RingGeometry,
        coding: MarkerCoding,
        fiducials: Option<OriginFiducials>,
    ) -> Result<Self, TargetValidationError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(TargetValidationError::EmptyName);
        }
        lattice.validate()?;
        marker.validate()?;

        let raw_cells = lattice.generate_cells()?;
        let coded = coded_cell_mask(&coding, &raw_cells);
        let n_coded_cells = coded.iter().filter(|&&is_coded| is_coded).count();
        coding.validate(&marker, n_coded_cells)?;

        validate_marker_spacing(&lattice, &marker, &coding)?;

        let mut fiducial_dots_mm = Vec::new();
        if let Some(fiducials) = &fiducials {
            // The one excluded combination of the target matrix: coded markers
            // already anchor the board through their decoded IDs, so dots are
            // redundant. Enforced here so every construction path — `new`,
            // `with_auto_fiducials`, the JSON loaders, and the CLI recipe —
            // shares one rule.
            if coding.is_coded() {
                return Err(TargetValidationError::CodedWithFiducials);
            }
            let positions: Vec<[f32; 2]> = raw_cells.iter().map(|(_, xy)| *xy).collect();
            fiducials.validate(&lattice, &positions, coding.outer_draw_radius_mm(&marker))?;
            fiducial_dots_mm = origin_dot_positions_mm(&lattice)?;
        }

        let assignment = match &coding {
            MarkerCoding::Coded16(spec) => spec.id_assignment.as_deref(),
            MarkerCoding::Plain => None,
        };
        // `id_assignment` and sequential IDs both index the coded cells in
        // generation order.
        let mut coded_ids = (0..n_coded_cells).map(|rank| match assignment {
            Some(ids) => ids[rank],
            None => rank,
        });
        let cells: Vec<TargetCell> = raw_cells
            .into_iter()
            .zip(coded)
            .map(|((coord, xy_mm), is_coded)| TargetCell {
                coord: GridCoord::from_lattice(coord),
                xy_mm,
                id: if is_coded { coded_ids.next() } else { None },
            })
            .collect();

        let id_to_idx = cells
            .iter()
            .enumerate()
            .filter_map(|(idx, cell)| cell.id.map(|id| (id, idx)))
            .collect();
        let coord_to_idx = cells
            .iter()
            .enumerate()
            .map(|(idx, cell)| (cell.coord, idx))
            .collect();

        Ok(Self {
            name,
            lattice,
            marker,
            coding,
            fiducials,
            cells,
            fiducial_dots_mm,
            id_to_idx,
            coord_to_idx,
        })
    }

    /// Construct and validate a target layout with automatically-placed origin
    /// fiducials.
    ///
    /// The generic escape hatch for custom lattice geometry: convenience over
    /// [`new`](Self::new) that computes an asymmetric dot triad in the lattice
    /// gaps near the board center via [`OriginFiducials::auto`], then
    /// constructs. The recipe's `fiducials = "auto"` option routes here.
    ///
    /// For the standard shapes prefer the scalar constructors
    /// [`plain_rect`](Self::plain_rect) / [`plain_hex`](Self::plain_hex), which
    /// take this same path without requiring the geometry types to be imported.
    ///
    /// # Errors
    ///
    /// Returns [`TargetValidationError::CodedWithFiducials`] if `coding` is
    /// coded — decoded IDs already anchor the board, so dots are redundant —
    /// and every error of [`new`](Self::new) otherwise.
    pub fn with_auto_fiducials(
        name: impl Into<String>,
        lattice: LatticeGeometry,
        marker: RingGeometry,
        coding: MarkerCoding,
    ) -> Result<Self, TargetValidationError> {
        // Check before placing, so a tightly-packed coded target reports the
        // real problem (coded + dots) rather than a gap-fitting failure.
        if coding.is_coded() {
            return Err(TargetValidationError::CodedWithFiducials);
        }
        let fiducials = OriginFiducials::auto(&lattice, marker, &coding)?;
        Self::new(name, lattice, marker, coding, Some(fiducials))
    }

    /// Construct a 16-sector coded target with the geometry-derived name the
    /// scalar constructors assign: the general form of
    /// [`coded_hex`](Self::coded_hex) / [`coded_rect`](Self::coded_rect),
    /// taking the whole [`CodedRingSpec`] (codebook profile, code period, ID
    /// assignment).
    ///
    /// The spec is validated as given, so this is how to build a sparse
    /// target whose fully coded counterpart would not fit the codebook:
    ///
    /// ```
    /// # use ringgrid::{CodedRingSpec, LatticeGeometry, RectGeometry, RingGeometry, TargetLayout};
    /// use std::num::NonZeroU32;
    ///
    /// let lattice = LatticeGeometry::Rect(RectGeometry { rows: 40, cols: 40, pitch_mm: 14.0 });
    /// let ring = RingGeometry { outer_radius_mm: 4.8, inner_radius_mm: 3.2 };
    /// // 1600 cells: too many to code them all, 400 at period 2.
    /// assert!(TargetLayout::coded(lattice, ring, CodedRingSpec::new(1.152)).is_err());
    /// let spec = CodedRingSpec::new(1.152).with_code_period(NonZeroU32::new(2).unwrap());
    /// let target = TargetLayout::coded(lattice, ring, spec)?;
    /// assert_eq!(target.n_coded_cells(), 400);
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`TargetValidationError`] when the geometry is unusable: a non-positive
    /// or non-finite size, markers that touch or overlap, too many cells, or more
    /// coded cells than the codebook has IDs.
    pub fn coded(
        lattice: LatticeGeometry,
        ring: RingGeometry,
        spec: CodedRingSpec,
    ) -> Result<Self, TargetValidationError> {
        let name = match lattice {
            LatticeGeometry::Hex(hex) => hex_generated_name(
                hex.pitch_mm,
                hex.rows,
                hex.long_row_cols,
                ring.outer_radius_mm,
                ring.inner_radius_mm,
                spec.ring_width_mm,
            ),
            LatticeGeometry::Rect(_) => {
                generated_name(&lattice, ring, &MarkerCoding::Coded16(spec.clone()), None)
            }
        };
        Self::new(name, lattice, ring, MarkerCoding::Coded16(spec), None)
    }

    /// Construct a 16-sector coded hex target from direct geometry arguments.
    ///
    /// Uses a deterministic geometry-derived name so the layout round-trips through JSON without the caller
    /// supplying a name up front. [`coded`](Self::coded) takes a full
    /// [`CodedRingSpec`] (a sparse code period, for example).
    ///
    /// # Errors
    ///
    /// As [`coded`](Self::coded).
    pub fn coded_hex(
        pitch_mm: f32,
        rows: usize,
        long_row_cols: usize,
        outer_radius_mm: f32,
        inner_radius_mm: f32,
        ring_width_mm: f32,
    ) -> Result<Self, TargetValidationError> {
        Self::coded(
            LatticeGeometry::Hex(HexGeometry {
                rows,
                long_row_cols,
                pitch_mm,
            }),
            RingGeometry {
                outer_radius_mm,
                inner_radius_mm,
            },
            CodedRingSpec::new(ring_width_mm),
        )
    }

    /// Construct a 16-sector coded rect target from direct geometry arguments.
    ///
    /// The rect counterpart of [`coded_hex`](Self::coded_hex). Coded targets
    /// never carry origin fiducials — decoded IDs anchor the board directly.
    ///
    /// ```
    /// # use ringgrid::TargetLayout;
    /// let target = TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)?;
    /// assert_eq!(target.n_cells(), 400);
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`coded`](Self::coded).
    pub fn coded_rect(
        pitch_mm: f32,
        rows: usize,
        cols: usize,
        outer_radius_mm: f32,
        inner_radius_mm: f32,
        ring_width_mm: f32,
    ) -> Result<Self, TargetValidationError> {
        Self::coded(
            LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm,
            }),
            RingGeometry {
                outer_radius_mm,
                inner_radius_mm,
            },
            CodedRingSpec::new(ring_width_mm),
        )
    }

    /// Construct a plain (uncoded) hex target from direct geometry arguments.
    ///
    /// `dots` selects how the board is anchored: [`OriginDots::Auto`] places a
    /// rotation-asymmetric dot triad in the lattice gaps near the board center
    /// (absolute board frame), [`OriginDots::None`] omits them (the board is
    /// then labeled only up to lattice symmetry — see
    /// [`BoardFrame::complete`](crate::BoardFrame::complete)).
    ///
    /// ```
    /// # use ringgrid::{OriginDots, TargetLayout};
    /// let target = TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, OriginDots::Auto)?;
    /// assert_eq!(target.fiducial_dots_mm().len(), 3);
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`TargetValidationError`] when the geometry is unusable: a non-positive
    /// or non-finite size, markers that touch or overlap, too many cells.
    pub fn plain_hex(
        pitch_mm: f32,
        rows: usize,
        long_row_cols: usize,
        outer_radius_mm: f32,
        inner_radius_mm: f32,
        dots: OriginDots,
    ) -> Result<Self, TargetValidationError> {
        Self::plain(
            LatticeGeometry::Hex(HexGeometry {
                rows,
                long_row_cols,
                pitch_mm,
            }),
            RingGeometry {
                outer_radius_mm,
                inner_radius_mm,
            },
            dots,
        )
    }

    /// Construct a plain (uncoded) rect target from direct geometry arguments.
    ///
    /// The rect counterpart of [`plain_hex`](Self::plain_hex); see there for
    /// how `dots` anchors the board.
    ///
    /// ```
    /// # use ringgrid::{OriginDots, TargetLayout};
    /// let target = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)?;
    /// assert_eq!(target.n_cells(), 576);
    /// assert!(target.fiducials().is_some());
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`plain_hex`](Self::plain_hex).
    pub fn plain_rect(
        pitch_mm: f32,
        rows: usize,
        cols: usize,
        outer_radius_mm: f32,
        inner_radius_mm: f32,
        dots: OriginDots,
    ) -> Result<Self, TargetValidationError> {
        Self::plain(
            LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm,
            }),
            RingGeometry {
                outer_radius_mm,
                inner_radius_mm,
            },
            dots,
        )
    }

    /// Shared body of [`plain_hex`](Self::plain_hex) / [`plain_rect`](Self::plain_rect):
    /// resolve `dots` to fiducials and construct under a derived name.
    fn plain(
        lattice: LatticeGeometry,
        marker: RingGeometry,
        dots: OriginDots,
    ) -> Result<Self, TargetValidationError> {
        let coding = MarkerCoding::Plain;
        let fiducials = match dots {
            OriginDots::Auto => Some(OriginFiducials::auto(&lattice, marker, &coding)?),
            OriginDots::None => None,
        };
        Self::new(
            generated_name(&lattice, marker, &coding, Some(dots)),
            lattice,
            marker,
            coding,
            fiducials,
        )
    }

    /// Rename this layout, re-validating the new name.
    ///
    /// The scalar constructors ([`coded_hex`](Self::coded_hex),
    /// [`plain_rect`](Self::plain_rect), …) derive a deterministic
    /// geometry-based name so identical geometry always yields an identical
    /// spec. Use this to attach a human-readable one without falling back to
    /// [`new`](Self::new).
    ///
    /// ```
    /// # use ringgrid::{OriginDots, TargetLayout};
    /// let target = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)?
    ///     .with_name("lab_bench_rect")?;
    /// assert_eq!(target.name(), "lab_bench_rect");
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`TargetValidationError::EmptyName`] if `name` is blank.
    pub fn with_name(mut self, name: impl Into<String>) -> Result<Self, TargetValidationError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(TargetValidationError::EmptyName);
        }
        self.name = name;
        Ok(self)
    }

    /// Code only every `k`-th cell along both lattice axes
    /// ([`CodedRingSpec::code_period`]), re-validating the target. Re-codes a
    /// target that is valid as built; a board whose fully coded form exceeds
    /// the codebook is built sparse from the start with
    /// [`coded`](Self::coded).
    ///
    /// ```
    /// # use ringgrid::TargetLayout;
    /// use std::num::NonZeroU32;
    ///
    /// let target = TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)?
    ///     .with_code_period(NonZeroU32::new(2).unwrap())?;
    /// assert_eq!(target.n_cells(), 400);
    /// assert_eq!(target.n_coded_cells(), 100);
    /// # Ok::<(), ringgrid::TargetValidationError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`TargetValidationError::CodePeriodOnPlainTarget`] for a plain
    /// target, and every error of [`new`](Self::new) for the re-validated
    /// target — an [`id_assignment`](CodedRingSpec::id_assignment) whose
    /// length no longer matches the coded-cell count, for example.
    pub fn with_code_period(self, code_period: NonZeroU32) -> Result<Self, TargetValidationError> {
        let MarkerCoding::Coded16(spec) = self.coding else {
            return Err(TargetValidationError::CodePeriodOnPlainTarget);
        };
        Self::new(
            self.name,
            self.lattice,
            self.marker,
            MarkerCoding::Coded16(spec.with_code_period(code_period)),
            self.fiducials,
        )
    }

    /// The classic ringgrid target: 15-row hex lattice of 16-sector coded
    /// rings at 8 mm pitch (203 markers on a 200 mm board).
    #[must_use]
    pub fn default_hex() -> Self {
        Self::new(
            DEFAULT_HEX_NAME,
            LatticeGeometry::Hex(HexGeometry {
                rows: DEFAULT_HEX_ROWS,
                long_row_cols: DEFAULT_HEX_LONG_ROW_COLS,
                pitch_mm: DEFAULT_HEX_PITCH_MM,
            }),
            RingGeometry {
                outer_radius_mm: DEFAULT_OUTER_RADIUS_MM,
                inner_radius_mm: DEFAULT_INNER_RADIUS_MM,
            },
            MarkerCoding::Coded16(CodedRingSpec::new(DEFAULT_RING_WIDTH_MM)),
            None,
        )
        .expect("default hex target spec must be valid")
    }

    /// A 24×24 plain rect target: a square lattice of plain rings at 14 mm
    /// pitch (outer Ø11.2 / inner Ø5.6 mm) with an origin-dot triad in the cell
    /// gaps near the board center.
    ///
    /// The dot geometry is **frozen** — Ø2.8 mm dots at `[161, 161]`,
    /// `[147, 161]` and `[161, 175]` mm: physical boards printed from this
    /// preset depend on these exact positions to anchor. Automatic placement reproduces it exactly (locked by
    /// `rect_24x24_derived_dots_match_the_printed_board`), so the preset is
    /// simply `plain_rect` with a stable name.
    #[must_use]
    pub fn rect_24x24() -> Self {
        Self::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)
            .and_then(|target| target.with_name("rect_24x24"))
            .expect("rect_24x24 preset must be valid")
    }

    /// Human-readable name of the target layout.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Lattice arrangement of marker cells.
    pub fn lattice(&self) -> &LatticeGeometry {
        &self.lattice
    }

    /// The projective-grid lattice kind matching this target.
    pub(crate) fn lattice_kind(&self) -> LatticeKind {
        self.lattice.kind()
    }

    /// Ring radii shared by every marker.
    pub fn ring(&self) -> RingGeometry {
        self.marker
    }

    /// Marker coding style.
    pub fn coding(&self) -> &MarkerCoding {
        &self.coding
    }

    /// Origin-dot centers in board-frame millimeters; empty when the target has
    /// no fiducials.
    ///
    /// Derived from the lattice at construction time and cached, so positions
    /// always track the geometry instead of being stored beside it. See
    /// [`OriginFiducials`] for the placement rule.
    ///
    /// ```
    /// # use ringgrid::TargetLayout;
    /// let dots = TargetLayout::rect_24x24().fiducial_dots_mm().to_vec();
    /// assert_eq!(dots, vec![[161.0, 161.0], [147.0, 161.0], [161.0, 175.0]]);
    /// ```
    pub fn fiducial_dots_mm(&self) -> &[[f32; 2]] {
        &self.fiducial_dots_mm
    }

    /// Origin fiducials, when the target defines them.
    pub fn fiducials(&self) -> Option<&OriginFiducials> {
        self.fiducials.as_ref()
    }

    /// Whether markers encode a decodable identity.
    pub fn is_coded(&self) -> bool {
        self.coding.is_coded()
    }

    /// Lattice pitch in millimeters.
    pub fn pitch_mm(&self) -> f32 {
        self.lattice.pitch_mm()
    }

    /// Minimum center-to-center spacing between adjacent markers (mm).
    pub fn min_center_spacing_mm(&self) -> f32 {
        self.lattice.min_center_spacing_mm()
    }

    /// Outermost drawn radius of a marker (mm), including ring stroke.
    pub fn outer_draw_radius_mm(&self) -> f32 {
        self.coding.outer_draw_radius_mm(&self.marker)
    }

    /// Code band bounds `(inner_mm, outer_mm)` for coded targets.
    pub fn code_band_bounds_mm(&self) -> Option<(f32, f32)> {
        self.coding.code_band_bounds_mm(&self.marker)
    }

    /// All marker cells in generation order.
    pub fn cells(&self) -> &[TargetCell] {
        &self.cells
    }

    /// Total number of marker cells.
    pub fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of cells that carry a code: [`n_cells`](Self::n_cells) for a
    /// fully coded target, fewer with a
    /// [`code_period`](crate::CodedRingSpec::code_period) above 1, and 0 for a
    /// plain target. The codebook capacity and an `id_assignment` are checked
    /// against this count.
    pub fn n_coded_cells(&self) -> usize {
        self.id_to_idx.len()
    }

    /// Cell center in board millimeters for a lattice coordinate; `None`
    /// when no cell of the target has it.
    ///
    /// A detected marker's [`grid_coord`](crate::DetectedMarker::grid_coord)
    /// in the absolute board frame is a valid argument.
    pub fn cell_xy_mm(&self, coord: GridCoord) -> Option<[f32; 2]> {
        self.coord_to_idx.get(&coord).map(|&i| self.cells[i].xy_mm)
    }

    /// Codebook ID assigned to a lattice coordinate (coded cells only).
    pub fn id_of(&self, coord: GridCoord) -> Option<usize> {
        self.coord_to_idx
            .get(&coord)
            .and_then(|&i| self.cells[i].id)
    }

    /// Lattice coordinate of a codebook ID (coded targets only).
    pub fn coord_of_id(&self, id: usize) -> Option<GridCoord> {
        self.id_to_idx.get(&id).map(|&i| self.cells[i].coord)
    }

    // The pipeline labels rings with `projective_grid::Coord`; these are the
    // lookups above in its coordinate, converted by `GridCoord`'s pair of
    // crate-private conversions.

    /// [`cell_xy_mm`](Self::cell_xy_mm) for a grid-labeling coordinate.
    pub(crate) fn lattice_cell_xy_mm(&self, coord: Coord) -> Option<[f32; 2]> {
        self.cell_xy_mm(GridCoord::from_lattice(coord))
    }

    /// [`id_of`](Self::id_of) for a grid-labeling coordinate.
    pub(crate) fn lattice_id_of(&self, coord: Coord) -> Option<usize> {
        self.id_of(GridCoord::from_lattice(coord))
    }

    /// [`coord_of_id`](Self::coord_of_id) as a grid-labeling coordinate.
    pub(crate) fn lattice_coord_of_id(&self, id: usize) -> Option<Coord> {
        self.coord_of_id(id).map(GridCoord::lattice)
    }

    /// Cell center in board millimeters for a codebook ID (coded targets only).
    pub fn xy_mm_of_id(&self, id: usize) -> Option<[f32; 2]> {
        self.id_to_idx.get(&id).map(|&i| self.cells[i].xy_mm)
    }

    /// Cell carrying a codebook ID (coded targets only).
    pub fn cell_of_id(&self, id: usize) -> Option<&TargetCell> {
        self.id_to_idx.get(&id).map(|&i| &self.cells[i])
    }

    /// Iterator over all codebook IDs present on the target, one per coded
    /// cell, in generation order.
    pub fn marker_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.cells.iter().filter_map(|cell| cell.id)
    }

    /// Largest codebook ID on the target; `None` for a target without coded
    /// cells (0 is a valid ID).
    pub fn max_marker_id(&self) -> Option<usize> {
        self.marker_ids().max()
    }

    /// Axis-aligned cell-center bounds in board mm: `(min_xy, max_xy)`.
    /// Every valid target has at least one cell.
    pub fn marker_bounds_mm(&self) -> ([f32; 2], [f32; 2]) {
        let first = self.cells[0].xy_mm;
        self.cells[1..]
            .iter()
            .fold((first, first), |(min_xy, max_xy), cell| {
                (
                    [min_xy[0].min(cell.xy_mm[0]), min_xy[1].min(cell.xy_mm[1])],
                    [max_xy[0].max(cell.xy_mm[0]), max_xy[1].max(cell.xy_mm[1])],
                )
            })
    }

    /// Axis-aligned cell-center span in board mm (`[width, height]`).
    pub fn marker_span_mm(&self) -> [f32; 2] {
        let (min_xy, max_xy) = self.marker_bounds_mm();
        [max_xy[0] - min_xy[0], max_xy[1] - min_xy[1]]
    }
}

/// Which generated cells carry a code, in generation order: the
/// [`CodedRingSpec::codes_cell`] rule anchored at the first generated cell.
fn coded_cell_mask(coding: &MarkerCoding, cells: &[(Coord, [f32; 2])]) -> Vec<bool> {
    match (coding, cells.first()) {
        (MarkerCoding::Coded16(spec), Some(&(first, _))) => cells
            .iter()
            .map(|&(coord, _)| spec.codes_cell(first, coord))
            .collect(),
        _ => vec![false; cells.len()],
    }
}

impl Default for TargetLayout {
    fn default() -> Self {
        Self::default_hex()
    }
}

/// The default hex board (15 rows × 14, 203 cells) coding every `k`-th cell
/// along both lattice axes (ADR-030): 56 coded cells at `k = 2`, 23 at
/// `k = 3`. Shared by the pipeline's unit tests.
#[cfg(test)]
pub(crate) fn sparse_coded_hex(k: u32) -> TargetLayout {
    TargetLayout::new(
        format!("sparse_hex_k{k}"),
        LatticeGeometry::Hex(HexGeometry {
            rows: 15,
            long_row_cols: 14,
            pitch_mm: 8.0,
        }),
        RingGeometry {
            outer_radius_mm: 4.8,
            inner_radius_mm: 3.2,
        },
        MarkerCoding::Coded16(
            CodedRingSpec::new(1.152)
                .with_code_period(std::num::NonZeroU32::new(k).expect("non-zero period")),
        ),
        None,
    )
    .expect("valid sparse hex")
}

/// Deterministic geometry-derived name for coded hex targets, matching the
/// scheme legacy v4 boards used so v4 and v5 flows produce identical names for
/// identical geometry.
pub(crate) fn hex_generated_name(
    pitch_mm: f32,
    rows: usize,
    long_row_cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
) -> String {
    format!(
        "ringgrid_hex_r{rows}_c{long_row_cols}_p{pitch_mm:.3}_o{outer_radius_mm:.3}_i{inner_radius_mm:.3}_w{ring_width_mm:.3}"
    )
}

/// Deterministic geometry-derived name for the scalar constructors added in
/// 0.11 (`coded_rect`, `plain_hex`, `plain_rect`).
///
/// Kept separate from [`hex_generated_name`], which must stay bit-identical
/// because it reproduces the legacy v4 naming scheme that `coded_hex` boards
/// round-trip through.
fn generated_name(
    lattice: &LatticeGeometry,
    marker: RingGeometry,
    coding: &MarkerCoding,
    dots: Option<OriginDots>,
) -> String {
    let (kind, a, b) = match lattice {
        LatticeGeometry::Hex(hex) => ("hex", hex.rows, hex.long_row_cols),
        LatticeGeometry::Rect(rect) => ("rect", rect.rows, rect.cols),
    };
    let pitch_mm = lattice.pitch_mm();
    let RingGeometry {
        outer_radius_mm,
        inner_radius_mm,
    } = marker;
    let mut name = format!(
        "ringgrid_{kind}_r{a}_c{b}_p{pitch_mm:.3}_o{outer_radius_mm:.3}_i{inner_radius_mm:.3}"
    );
    match coding {
        MarkerCoding::Coded16(spec) => {
            let ring_width_mm = spec.ring_width_mm;
            name.push_str(&format!("_w{ring_width_mm:.3}_coded"));
        }
        MarkerCoding::Plain => name.push_str("_plain"),
    }
    if let Some(OriginDots::Auto) = dots {
        name.push_str("_dots");
    }
    name
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::marker::CodebookProfile;
    use std::num::NonZeroU32;

    fn hex_lattice(rows: usize, long_row_cols: usize, pitch_mm: f32) -> LatticeGeometry {
        LatticeGeometry::Hex(HexGeometry {
            rows,
            long_row_cols,
            pitch_mm,
        })
    }

    fn coded(ring_width_mm: f32) -> MarkerCoding {
        MarkerCoding::Coded16(CodedRingSpec::new(ring_width_mm))
    }

    fn sparse(period: u32, profile: CodebookProfile, ids: Option<Vec<usize>>) -> MarkerCoding {
        MarkerCoding::Coded16(CodedRingSpec {
            ring_width_mm: 1.152,
            codebook_profile: profile,
            code_period: NonZeroU32::new(period).expect("non-zero period"),
            id_assignment: ids,
        })
    }

    fn rect_lattice(rows: usize, cols: usize) -> LatticeGeometry {
        LatticeGeometry::Rect(RectGeometry {
            rows,
            cols,
            pitch_mm: 14.0,
        })
    }

    fn sparse_target(lattice: LatticeGeometry, coding: MarkerCoding) -> TargetLayout {
        TargetLayout::new(
            "sparse",
            lattice,
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 3.2,
            },
            coding,
            None,
        )
        .expect("valid sparse target")
    }

    /// On a rect board the coded cells are exactly the rows and columns that
    /// are multiples of `k` from the top-left (first generated) cell, and IDs
    /// run sequentially over them in generation order.
    #[test]
    fn rect_code_period_codes_every_kth_row_and_column() {
        let (rows, cols) = (7, 8);
        for k in 1..=3usize {
            let target = sparse_target(
                rect_lattice(rows, cols),
                sparse(k as u32, CodebookProfile::Base, None),
            );
            assert_eq!(target.n_cells(), rows * cols);
            assert_eq!(
                target.n_coded_cells(),
                rows.div_ceil(k) * cols.div_ceil(k),
                "k={k}"
            );
            let mut next_id = 0;
            for (idx, cell) in target.cells().iter().enumerate() {
                let (row, col) = (idx / cols, idx % cols);
                if row % k == 0 && col % k == 0 {
                    assert_eq!(cell.id, Some(next_id), "k={k} row={row} col={col}");
                    assert_eq!(target.coord_of_id(next_id), Some(cell.coord));
                    next_id += 1;
                } else {
                    assert_eq!(cell.id, None, "k={k} row={row} col={col}");
                    assert_eq!(target.id_of(cell.coord), None);
                }
            }
            assert_eq!(next_id, target.n_coded_cells());
            assert_eq!(target.marker_ids().count(), target.n_coded_cells());
            assert_eq!(target.max_marker_id(), Some(target.n_coded_cells() - 1));
        }
    }

    /// On a hex board the coded cells are those whose axial `(q, r)` differ
    /// from the first generated cell's by multiples of `k`, IDs in generation
    /// order; `k = 1` is today's fully coded board.
    #[test]
    fn hex_code_period_codes_an_axial_sublattice() {
        let lattice = hex_lattice(15, 14, 8.0);
        let full = TargetLayout::default_hex();
        for (k, expected_coded) in [(1, 203), (2, 56), (3, 23)] {
            let target = sparse_target(lattice, sparse(k, CodebookProfile::Base, None));
            assert_eq!(target.n_cells(), 203);
            assert_eq!(target.n_coded_cells(), expected_coded, "k={k}");
            let first = target.cells()[0].coord;
            let k = k as i32;
            let mut next_id = 0;
            for cell in target.cells() {
                let coded = (cell.coord.u - first.u).rem_euclid(k) == 0
                    && (cell.coord.v - first.v).rem_euclid(k) == 0;
                assert_eq!(cell.id, coded.then_some(next_id), "{:?}", cell.coord);
                next_id += usize::from(coded);
            }
            if k == 1 {
                assert_eq!(target.cells(), full.cells(), "k = 1 is the full board");
            }
        }
    }

    /// The anchoring stage maps lattice coordinates through the symmetry
    /// group of the lattice. About any coded cell, every symmetry must map
    /// coded cells to coded cells (and plain to plain) wherever both cells
    /// are on the board — otherwise a correctly decoded marker could imply a
    /// placement whose coded cells disagree with the printed ones.
    #[test]
    fn code_period_sublattice_is_preserved_by_every_lattice_symmetry() {
        use crate::pipeline::symmetry::symmetry_table;

        let lattices = [hex_lattice(15, 14, 8.0), rect_lattice(13, 11)];
        for lattice in lattices {
            for k in [2, 3] {
                let target = sparse_target(lattice, sparse(k, CodebookProfile::Base, None));
                let is_coded = |c: Coord| {
                    let idx = target.coord_to_idx.get(&GridCoord::from_lattice(c))?;
                    Some(target.cells[*idx].id.is_some())
                };
                let mut checked = 0usize;
                for g in symmetry_table(target.lattice_kind()).iter() {
                    let shift = g.apply(Coord::new(0, 0));
                    for pivot in target.cells().iter().filter(|c| c.id.is_some()) {
                        let p = pivot.coord.lattice();
                        for cell in target.cells() {
                            let image = g.apply(Coord::new(cell.coord.u - p.u, cell.coord.v - p.v));
                            let image =
                                Coord::new(p.u + image.u - shift.u, p.v + image.v - shift.v);
                            if let Some(image_coded) = is_coded(image) {
                                assert_eq!(
                                    image_coded,
                                    cell.id.is_some(),
                                    "{lattice:?} k={k} g={g:?} pivot={p:?} cell={:?}",
                                    cell.coord
                                );
                                checked += 1;
                            }
                        }
                    }
                }
                assert!(checked > 10_000, "{lattice:?} k={k}: {checked} pairs");
            }
        }
    }

    /// The coded cells of a sparse hex board are a hex lattice themselves:
    /// an interior coded cell has exactly six coded neighbours, all at `k`
    /// times the board's centre spacing, and none closer.
    #[test]
    fn hex_coded_cells_form_a_scaled_hex_lattice() {
        let target = sparse_target(
            hex_lattice(21, 20, 8.0),
            sparse(3, CodebookProfile::Base, None),
        );
        let spacing = 3.0 * target.min_center_spacing_mm();
        let coded: Vec<[f32; 2]> = target
            .cells()
            .iter()
            .filter(|c| c.id.is_some())
            .map(|c| c.xy_mm)
            .collect();
        let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
        let mut interior = 0;
        for &a in &coded {
            let near: Vec<f32> = coded
                .iter()
                .map(|&b| dist(a, b))
                .filter(|&d| d > 0.0 && d < 1.5 * spacing)
                .collect();
            assert!(near.iter().all(|&d| (d - spacing).abs() < 1e-3), "{near:?}");
            if near.len() == 6 {
                interior += 1;
            }
            assert!(near.len() <= 6);
        }
        assert!(interior >= 10, "{interior} interior coded cells");
    }

    /// Capacity is checked against the coded cells, not every cell.
    #[test]
    fn codebook_capacity_counts_coded_cells() {
        // 60×60 = 3600 cells. k = 2 codes 30×30 = 900 > 893 base codewords.
        let err = TargetLayout::new(
            "t",
            rect_lattice(60, 60),
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 3.2,
            },
            sparse(2, CodebookProfile::Base, None),
            None,
        )
        .expect_err("900 coded cells exceed the base codebook");
        assert!(matches!(
            err,
            TargetValidationError::CodebookCapacityExceeded {
                n_coded_cells: 900,
                codebook_len: 893,
            }
        ));
        // k = 3 codes 20×20 = 400.
        let target = sparse_target(rect_lattice(60, 60), sparse(3, CodebookProfile::Base, None));
        assert_eq!((target.n_cells(), target.n_coded_cells()), (3600, 400));

        // A board no fully coded target can reach: 10 000 markers, 34² coded.
        let large = sparse_target(
            rect_lattice(100, 100),
            sparse(3, CodebookProfile::Extended, None),
        );
        assert_eq!((large.n_cells(), large.n_coded_cells()), (10_000, 1156));
    }

    /// `id_assignment` indexes the coded cells: its length is the coded-cell
    /// count, entry `i` goes to the i-th coded cell, and duplicate and
    /// out-of-range IDs are rejected at their position in that order.
    #[test]
    fn id_assignment_indexes_coded_cells() {
        let make = |ids: Vec<usize>| {
            TargetLayout::new(
                "t",
                rect_lattice(5, 5),
                RingGeometry {
                    outer_radius_mm: 4.8,
                    inner_radius_mm: 3.2,
                },
                sparse(2, CodebookProfile::Base, Some(ids)),
                None,
            )
        };
        // 5×5 at k = 2: rows/cols 0, 2, 4 -> 9 coded cells.
        let ids: Vec<usize> = (0..9).map(|i| 100 + 7 * i).collect();
        let target = make(ids.clone()).expect("nine IDs for nine coded cells");
        let assigned: Vec<usize> = target.marker_ids().collect();
        assert_eq!(assigned, ids);
        assert_eq!(target.cells()[0].id, Some(100));
        assert_eq!(target.cells()[1].id, None);
        assert_eq!(target.cells()[2].id, Some(107));

        assert!(matches!(
            make((0..25).collect()),
            Err(TargetValidationError::IdAssignmentLength {
                expected: 9,
                got: 25
            })
        ));
        assert!(matches!(
            make(vec![0, 1, 2, 3, 4, 5, 6, 7, 3]),
            Err(TargetValidationError::IdAssignmentDuplicate { id: 3, position: 8 })
        ));
        assert!(matches!(
            make(vec![0, 1, 2, 3, 893, 5, 6, 7, 8]),
            Err(TargetValidationError::IdAssignmentOutOfRange {
                id: 893,
                position: 4,
                codebook_len: 893
            })
        ));
    }

    /// Coded targets take no dots, sparse ones included: a sparse board's
    /// coded cells anchor it.
    #[test]
    fn sparse_coded_targets_reject_fiducials() {
        let marker = RingGeometry {
            outer_radius_mm: 4.8,
            inner_radius_mm: 3.2,
        };
        assert!(matches!(
            TargetLayout::new(
                "t",
                rect_lattice(8, 8),
                marker,
                sparse(2, CodebookProfile::Base, None),
                Some(OriginFiducials { dot_radius_mm: 0.8 }),
            ),
            Err(TargetValidationError::CodedWithFiducials)
        ));
    }

    /// A plain cell of a sparse coded target is the coded marker with the gap
    /// inked in: the same hole edge and outer edge, so the drawn extent and
    /// the spacing check are unchanged.
    #[test]
    fn plain_cells_of_a_coded_target_fill_the_coded_footprint() {
        let target = sparse_target(rect_lattice(4, 4), sparse(2, CodebookProfile::Base, None));
        let ring = target.ring();
        let coded = target.coding().ink_radii_mm_f64(&ring);
        let plain = target.coding().plain_cell_ink_radii_mm_f64(&ring);
        assert_eq!(plain, [coded[0], coded[3], coded[3], coded[3]]);
        assert!((plain[0] - (3.2 - 0.576)).abs() < 1e-6);
        assert!((plain[3] - (4.8 + 0.576)).abs() < 1e-6);
        assert_eq!(target.outer_draw_radius_mm(), 4.8 + 0.576);

        // A plain target's cells are its own annulus.
        let plain_target = TargetLayout::rect_24x24();
        let ring = plain_target.ring();
        assert_eq!(
            plain_target.coding().plain_cell_ink_radii_mm_f64(&ring),
            plain_target.coding().ink_radii_mm_f64(&ring)
        );
    }

    /// The scalar constructors cover the whole target matrix. Locks the shape
    /// each one produces so the docs table stays a truthful API index.
    #[test]
    fn scalar_constructors_cover_the_target_matrix() {
        let coded_hex = TargetLayout::coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152).expect("coded hex");
        assert!(coded_hex.is_coded());
        assert!(coded_hex.fiducials().is_none());
        assert_eq!(coded_hex.n_cells(), 203);

        let coded_rect =
            TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152).expect("coded rect");
        assert!(coded_rect.is_coded());
        assert!(coded_rect.fiducials().is_none());
        assert_eq!(coded_rect.n_cells(), 400);

        for dots in [OriginDots::Auto, OriginDots::None] {
            let hex = TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, dots).expect("plain hex");
            let rect = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, dots).expect("plain rect");
            for target in [&hex, &rect] {
                assert!(!target.is_coded());
                assert_eq!(target.fiducials().is_some(), dots == OriginDots::Auto);
            }
            assert_eq!(hex.n_cells(), 203);
            assert_eq!(rect.n_cells(), 576);
        }
    }

    /// `OriginDots::Auto` must yield dots that survive the same validation the
    /// detector's anchoring relies on — three of them, clear of every marker
    /// and breaking every lattice rotation.
    #[test]
    fn auto_dots_are_a_valid_anchoring_triad() {
        let target = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)
            .expect("plain rect with dots");
        let fiducials = target.fiducials().expect("auto placed dots");
        assert_eq!(target.fiducial_dots_mm().len(), 3);

        let cells: Vec<[f32; 2]> = target.cells().iter().map(|cell| cell.xy_mm).collect();
        fiducials
            .validate(target.lattice(), &cells, target.outer_draw_radius_mm())
            .expect("auto dots must pass fiducial validation");
    }

    /// Coded markers already anchor the board through decoded IDs, so dots are
    /// the one excluded combination — rejected on *every* construction path.
    #[test]
    fn coded_targets_reject_fiducials_on_every_path() {
        let lattice = hex_lattice(5, 5, 8.0);
        let marker = RingGeometry {
            outer_radius_mm: 4.8,
            inner_radius_mm: 3.2,
        };

        assert!(matches!(
            TargetLayout::with_auto_fiducials("coded_dots", lattice, marker, coded(1.152)),
            Err(TargetValidationError::CodedWithFiducials)
        ));

        assert!(matches!(
            TargetLayout::new(
                "coded_dots",
                lattice,
                marker,
                coded(1.152),
                Some(OriginFiducials { dot_radius_mm: 0.8 }),
            ),
            Err(TargetValidationError::CodedWithFiducials)
        ));
    }

    /// `coded_hex` reproduces the legacy v4 naming scheme; boards round-trip
    /// through that name, so it must never drift.
    #[test]
    fn generated_names_are_stable() {
        assert_eq!(TargetLayout::default_hex().name(), "ringgrid_200mm_hex");
        assert_eq!(
            TargetLayout::coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152)
                .expect("coded hex")
                .name(),
            "ringgrid_hex_r15_c14_p8.000_o4.800_i3.200_w1.152"
        );
        // The 0.11 constructors use their own scheme, tagged by coding and dots
        // so distinct matrix rows never collide on a name.
        assert_eq!(
            TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)
                .expect("plain rect")
                .name(),
            "ringgrid_rect_r24_c24_p14.000_o5.600_i2.800_plain_dots"
        );
        assert_eq!(
            TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::None)
                .expect("plain rect")
                .name(),
            "ringgrid_rect_r24_c24_p14.000_o5.600_i2.800_plain"
        );
    }

    #[test]
    fn with_name_overrides_the_derived_name() {
        let target = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)
            .expect("plain rect")
            .with_name("lab_bench_rect")
            .expect("non-empty name");
        assert_eq!(target.name(), "lab_bench_rect");
        // Renaming must not disturb the derived geometry.
        assert_eq!(target.n_cells(), 576);
        assert!(target.fiducials().is_some());

        assert!(matches!(
            target.with_name("  "),
            Err(TargetValidationError::EmptyName)
        ));
    }

    #[test]
    fn rect_preset_has_expected_shape() {
        let target = TargetLayout::rect_24x24();
        assert_eq!(target.n_cells(), 576);
        assert!(!target.is_coded());
        assert_eq!(target.pitch_mm(), 14.0);
        assert_eq!(target.min_center_spacing_mm(), 14.0);
        assert_eq!(target.outer_draw_radius_mm(), 5.6);
        assert_eq!(target.code_band_bounds_mm(), None);

        // 23 pitches of 14 mm per side.
        let span = target.marker_span_mm();
        assert_eq!(span, [322.0, 322.0]);

        // Coordinates are centered: 24 cells run -11..=12 per axis, so the
        // corners are (-11,-11) and (12,12) and cell (0,0) sits mid-board.
        assert_eq!(
            target.cell_xy_mm(GridCoord::new(-11, -11)),
            Some([0.0, 0.0])
        );
        assert_eq!(
            target.cell_xy_mm(GridCoord::new(12, 12)),
            Some([322.0, 322.0])
        );
        assert_eq!(
            target.cell_xy_mm(GridCoord::new(0, 0)),
            Some([154.0, 154.0])
        );

        let fiducials = target.fiducials().expect("preset has dots");
        assert_eq!(target.fiducial_dots_mm().len(), 3);
        assert_eq!(fiducials.dot_radius_mm, 1.4);

        // Plain targets expose no IDs.
        assert_eq!(target.marker_ids().count(), 0);
        assert_eq!(target.id_of(GridCoord::new(0, 0)), None);
    }

    #[test]
    fn coded_ids_are_sequential_without_assignment() {
        let target = TargetLayout::new(
            "t",
            hex_lattice(3, 4, 8.0),
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 3.2,
            },
            coded(1.152),
            None,
        )
        .expect("valid");
        for (idx, cell) in target.cells().iter().enumerate() {
            assert_eq!(cell.id, Some(idx));
        }
        assert_eq!(target.coord_of_id(0), Some(target.cells()[0].coord));
        assert_eq!(target.xy_mm_of_id(0), Some([0.0, 0.0]));
    }

    #[test]
    fn rejects_codebook_capacity_overflow() {
        // 40×40 rect = 1600 cells > 893 codewords.
        let err = TargetLayout::new(
            "t",
            LatticeGeometry::Rect(RectGeometry {
                rows: 40,
                cols: 40,
                pitch_mm: 14.0,
            }),
            RingGeometry {
                outer_radius_mm: 5.6,
                inner_radius_mm: 2.8,
            },
            coded(0.8),
            None,
        )
        .expect_err("capacity exceeded");
        assert!(matches!(
            err,
            TargetValidationError::CodebookCapacityExceeded {
                n_coded_cells: 1600,
                ..
            }
        ));

        // The same board as plain is fine: no identity coding needed.
        TargetLayout::new(
            "t",
            LatticeGeometry::Rect(RectGeometry {
                rows: 40,
                cols: 40,
                pitch_mm: 14.0,
            }),
            RingGeometry {
                outer_radius_mm: 5.6,
                inner_radius_mm: 2.8,
            },
            MarkerCoding::Plain,
            None,
        )
        .expect("plain has no capacity limit");
    }

    /// With positions derived from the lattice, the remaining way to specify a
    /// bad dot is its size: too large and it collides with the rings it is
    /// meant to sit between.
    #[test]
    fn rejects_dot_radius_that_overlaps_a_marker() {
        let make = |dot_radius_mm: f32| {
            TargetLayout::new(
                "t",
                LatticeGeometry::Rect(RectGeometry {
                    rows: 4,
                    cols: 4,
                    pitch_mm: 14.0,
                }),
                RingGeometry {
                    outer_radius_mm: 5.6,
                    inner_radius_mm: 2.8,
                },
                MarkerCoding::Plain,
                Some(OriginFiducials { dot_radius_mm }),
            )
        };
        // Gap clearance is pitch/sqrt(2) ~= 9.9 mm and rings draw out to 5.6 mm,
        // so anything past ~4.3 mm touches a marker.
        assert!(matches!(
            make(5.0),
            Err(TargetValidationError::DotOverlapsMarker { .. })
        ));
        assert!(matches!(
            make(0.0),
            Err(TargetValidationError::InvalidDotRadius { .. })
        ));
        assert!(matches!(
            make(f32::NAN),
            Err(TargetValidationError::InvalidDotRadius { .. })
        ));
        make(1.4).expect("a legible dot fits the gap");
    }

    /// Boards too small to hold the triad inside the marker field are rejected
    /// rather than placing dots the anchoring homography would extrapolate to.
    #[test]
    fn rejects_boards_too_small_for_origin_dots() {
        assert!(matches!(
            TargetLayout::plain_rect(14.0, 3, 3, 5.6, 2.8, OriginDots::Auto),
            Err(TargetValidationError::OriginDotsOutsideBoard)
        ));
        // Without dots the same board is fine — it just cannot be anchored.
        TargetLayout::plain_rect(14.0, 3, 3, 5.6, 2.8, OriginDots::None)
            .expect("small board is valid without dots");
    }

    #[test]
    fn validation_rejects_degenerate_geometry() {
        let ring = |outer, inner| RingGeometry {
            outer_radius_mm: outer,
            inner_radius_mm: inner,
        };
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(0, 4, 8.0),
                ring(4.8, 3.2),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::InvalidRows { rows: 0 })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 1, 8.0),
                ring(4.8, 3.2),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::InvalidLongRowColsForRows {
                rows: 3,
                long_row_cols: 1,
            })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 4, 8.0),
                ring(4.8, 4.8),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::InnerRadiusNotSmallerThanOuter { .. })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 4, 8.0),
                ring(4.8, 4.1),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::NonPositiveCodeBandGap { .. })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 4, f32::NAN),
                ring(4.8, 3.2),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::InvalidPitch { .. })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 4, 5.0),
                ring(4.0, 2.0),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::MarkerDrawDiameterExceedsMinCenterSpacing { .. })
        ));
        assert!(matches!(
            TargetLayout::new(
                "t",
                hex_lattice(3, 4, 8.0),
                ring(4.8, 3.2),
                coded(0.0),
                None
            ),
            Err(TargetValidationError::InvalidRingWidth { .. })
        ));
        assert!(matches!(
            TargetLayout::new(
                "",
                hex_lattice(3, 4, 8.0),
                ring(4.8, 3.2),
                coded(1.152),
                None
            ),
            Err(TargetValidationError::EmptyName)
        ));
    }

    #[test]
    fn with_code_period_rebuilds_the_sparse_target() {
        let k2 = NonZeroU32::new(2).unwrap();
        let dense = TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152).unwrap();
        let sparse = dense.clone().with_code_period(k2).unwrap();
        assert_eq!(sparse.name(), dense.name());
        assert_eq!(sparse.n_cells(), 400);
        assert_eq!(sparse.n_coded_cells(), 100);
        let MarkerCoding::Coded16(spec) = sparse.coding() else {
            panic!("coded");
        };
        assert_eq!(spec.code_period, k2);
        // The same target as building the spec with the period directly.
        let direct = TargetLayout::new(
            dense.name(),
            *dense.lattice(),
            dense.ring(),
            MarkerCoding::Coded16(CodedRingSpec::new(1.152).with_code_period(k2)),
            None,
        )
        .unwrap();
        assert_eq!(sparse.cells(), direct.cells());

        let plain = TargetLayout::plain_rect(14.0, 8, 8, 4.8, 2.4, OriginDots::None).unwrap();
        assert!(matches!(
            plain.with_code_period(k2),
            Err(TargetValidationError::CodePeriodOnPlainTarget)
        ));
        // Re-validated: an assignment sized for every cell no longer fits.
        let assigned = TargetLayout::new(
            "assigned",
            hex_lattice(3, 3, 8.0),
            RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 3.2,
            },
            MarkerCoding::Coded16(CodedRingSpec::new(1.152).with_id_assignment((0..7).collect())),
            None,
        )
        .unwrap();
        assert!(matches!(
            assigned.with_code_period(k2),
            Err(TargetValidationError::IdAssignmentLength { .. })
        ));
    }

    #[test]
    fn max_marker_id_and_bounds() {
        let coded = TargetLayout::default_hex();
        assert_eq!(coded.max_marker_id(), Some(coded.n_cells() - 1));
        assert_eq!(TargetLayout::rect_24x24().max_marker_id(), None);
        assert_eq!(TargetLayout::rect_24x24().marker_span_mm(), [322.0, 322.0]);
    }

    /// Bad geometry reports the same error with automatic dots as without:
    /// the dots are placed on a lattice and marker that are already known to
    /// be valid.
    #[test]
    fn auto_dots_report_the_geometry_error_not_a_placement_one() {
        // (pitch, rows, cols, outer, inner)
        for (pitch, rows, cols, outer, inner) in [
            (0.0, 8, 8, 5.6, 2.8),
            (f32::NAN, 8, 8, 5.6, 2.8),
            (14.0, 0, 8, 5.6, 2.8),
            (14.0, 8, 0, 5.6, 2.8),
            (14.0, 8, 8, -1.0, 2.8),
            (14.0, 8, 8, f32::NAN, 2.8),
            (14.0, 8, 8, 5.6, 0.0),
            (14.0, 8, 8, 5.6, 6.0),
            (14.0, 8, 8, 13.0, 2.8),
        ] {
            type Build = fn(
                f32,
                usize,
                usize,
                f32,
                f32,
                OriginDots,
            ) -> Result<TargetLayout, TargetValidationError>;
            for build in [TargetLayout::plain_rect as Build, TargetLayout::plain_hex] {
                let message = |dots| {
                    build(pitch, rows, cols, outer, inner, dots)
                        .err()
                        .map(|e| e.to_string())
                };
                let (auto, none) = (message(OriginDots::Auto), message(OriginDots::None));
                assert!(none.is_some(), "{pitch} {rows}x{cols} {outer}/{inner}");
                assert_eq!(auto, none, "{pitch} {rows}x{cols} {outer}/{inner}");
            }
        }
    }
}
