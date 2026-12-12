//! Ring geometry and marker coding style.

use super::error::TargetValidationError;
use crate::marker::CodebookProfile;
use crate::marker::codec::Codebook;
use projective_grid::Coord;
use std::num::NonZeroU32;
use std::ops::{Add, Sub};

/// Ring radii shared by every marker on the target, in millimeters.
///
/// For [`MarkerCoding::Coded16`] markers these are the *centerline* radii of
/// the stroked outer and inner rings; for [`MarkerCoding::Plain`] markers they
/// bound the filled annulus directly.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RingGeometry {
    /// Outer ring radius in millimeters, greater than 0 (centerline radius for coded markers).
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "mm")))]
    pub outer_radius_mm: f32,
    /// Inner ring radius in millimeters, greater than 0 and smaller than the outer radius (centerline radius for coded markers).
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "mm")))]
    pub inner_radius_mm: f32,
}

impl RingGeometry {
    pub(crate) fn validate(&self) -> Result<(), TargetValidationError> {
        if !self.outer_radius_mm.is_finite() || self.outer_radius_mm <= 0.0 {
            return Err(TargetValidationError::InvalidOuterRadius {
                ring_outer_radius_mm: self.outer_radius_mm,
            });
        }
        if !self.inner_radius_mm.is_finite() || self.inner_radius_mm <= 0.0 {
            return Err(TargetValidationError::InvalidInnerRadius {
                ring_inner_radius_mm: self.inner_radius_mm,
            });
        }
        if self.inner_radius_mm >= self.outer_radius_mm {
            return Err(TargetValidationError::InnerRadiusNotSmallerThanOuter {
                ring_inner_radius_mm: self.inner_radius_mm,
                ring_outer_radius_mm: self.outer_radius_mm,
            });
        }
        Ok(())
    }
}

/// Parameters of the 16-sector coded ring style; build one with
/// [`new`](Self::new) and the `with_*` setters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct CodedRingSpec {
    /// Stroke width of the inner and outer rings in millimeters, greater than 0.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "mm")))]
    pub ring_width_mm: f32,
    /// Embedded codeword table these markers are drawn from.
    ///
    /// A property of the printed target, not of a rendering or a detector run:
    /// a target printed from one profile can only be decoded against the same
    /// one. Detection derives its profile from here, so the two cannot drift.
    ///
    /// Defaults to [`CodebookProfile::Base`], the 893-word table, which is what
    /// every target predating this field used. Omitted from serialized specs
    /// when it is `Base`, so targets written before this field existed keep
    /// their exact JSON.
    #[serde(default, skip_serializing_if = "is_base_profile")]
    pub codebook_profile: CodebookProfile,
    /// Code period `k`, at least 1: which cells carry a code.
    ///
    /// A cell is coded when both of its lattice coordinates differ from the
    /// first generated cell's by a multiple of `k` (axial `(q, r)` on hex,
    /// `(col, row)` on rect). The coded cells form the same lattice scaled by
    /// `k` — `1/k²` of the cells — so every lattice symmetry about a coded cell
    /// maps coded cells to coded cells. Every other cell is a plain ring with
    /// the coded marker's footprint: the gap between the two rings, code band
    /// included, is inked in, so all markers share one hole edge and one outer
    /// edge.
    ///
    /// `1` (the default) codes every cell. Omitted from serialized specs when
    /// it is `1`, so targets written before this field existed keep their
    /// exact JSON.
    #[serde(
        default = "default_code_period",
        skip_serializing_if = "is_default_code_period"
    )]
    pub code_period: NonZeroU32,
    /// Optional optimized codebook-ID assignment. When present,
    /// `id_assignment[i]` is the codebook ID of the i-th **coded** cell in
    /// generation order (with the default `code_period` of 1, every cell).
    /// When absent, IDs are assigned sequentially (0, 1, 2, ...) in the same
    /// order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_assignment: Option<Vec<usize>>,
}

impl CodedRingSpec {
    /// A coded ring of stroke width `ring_width_mm`, with every other field at
    /// its default: the [`Base`](CodebookProfile::Base) codebook, a
    /// [`code_period`](Self::code_period) of 1 (every cell coded) and
    /// sequential IDs. The stroke width is validated with the target.
    ///
    /// ```
    /// use ringgrid::{CodebookProfile, CodedRingSpec};
    /// use std::num::NonZeroU32;
    ///
    /// let spec = CodedRingSpec::new(1.152)
    ///     .with_codebook_profile(CodebookProfile::Extended)
    ///     .with_code_period(NonZeroU32::new(3).unwrap());
    /// assert_eq!(spec.code_period.get(), 3);
    /// assert!(spec.id_assignment.is_none());
    /// ```
    pub fn new(ring_width_mm: f32) -> Self {
        Self {
            ring_width_mm,
            codebook_profile: CodebookProfile::Base,
            code_period: default_code_period(),
            id_assignment: None,
        }
    }

    /// Set the [`code_period`](Self::code_period) `k`: code every `k`-th cell
    /// along both lattice axes.
    pub fn with_code_period(mut self, code_period: NonZeroU32) -> Self {
        self.code_period = code_period;
        self
    }

    /// Set the [`codebook_profile`](Self::codebook_profile) the codes are
    /// drawn from.
    pub fn with_codebook_profile(mut self, codebook_profile: CodebookProfile) -> Self {
        self.codebook_profile = codebook_profile;
        self
    }

    /// Set the [`id_assignment`](Self::id_assignment): `ids[i]` is the
    /// codebook ID of the i-th coded cell in generation order.
    pub fn with_id_assignment(mut self, ids: Vec<usize>) -> Self {
        self.id_assignment = Some(ids);
        self
    }

    /// Whether the cell at `cell` carries a code, given the first generated
    /// cell `first`. The one definition of the sparse placement rule.
    pub(crate) fn codes_cell(&self, first: Coord, cell: Coord) -> bool {
        // i64: a period beyond `i32::MAX` must not wrap to a negative modulus.
        let k = i64::from(self.code_period.get());
        let on_period = |d: i32| i64::from(d).rem_euclid(k) == 0;
        on_period(cell.u - first.u) && on_period(cell.v - first.v)
    }
}

fn is_base_profile(profile: &CodebookProfile) -> bool {
    matches!(profile, CodebookProfile::Base)
}

/// The default [`CodedRingSpec::code_period`]: 1, every cell coded. The one
/// definition, shared by the spec and the CLI recipe.
pub(crate) fn default_code_period() -> NonZeroU32 {
    NonZeroU32::MIN
}

pub(crate) fn is_default_code_period(period: &NonZeroU32) -> bool {
    *period == default_code_period()
}

/// Marker coding style: how (and whether) markers encode their identity.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MarkerCoding {
    /// Two stroked rings with a 16-sector code band between them, on every
    /// cell or — with [`CodedRingSpec::code_period`] above 1 — on a periodic
    /// sublattice, the remaining cells being plain rings of the same footprint.
    Coded16(CodedRingSpec),
    /// A plain filled annulus between the inner and outer radii; markers
    /// carry no identity and are labeled by lattice position instead.
    Plain,
}

impl MarkerCoding {
    /// Whether markers encode a decodable identity.
    pub fn is_coded(&self) -> bool {
        matches!(self, Self::Coded16(_))
    }

    fn ink_radii_mm_f32(&self, ring: &RingGeometry) -> [f32; 4] {
        let half = match self {
            Self::Coded16(spec) => Some(0.5 * spec.ring_width_mm),
            Self::Plain => None,
        };
        ink_radii(ring.inner_radius_mm, ring.outer_radius_mm, half)
    }

    /// Radial ink boundaries for the f64 intensity model, of a marker that
    /// carries this coding's code (every cell of a plain target). Promote
    /// before computing the offsets, while drawing APIs keep their f32
    /// arithmetic. Cells without a code use
    /// [`plain_cell_ink_radii_mm_f64`](Self::plain_cell_ink_radii_mm_f64).
    pub(crate) fn ink_radii_mm_f64(&self, ring: &RingGeometry) -> [f64; 4] {
        let half = match self {
            Self::Coded16(spec) => Some(0.5 * f64::from(spec.ring_width_mm)),
            Self::Plain => None,
        };
        ink_radii(
            f64::from(ring.inner_radius_mm),
            f64::from(ring.outer_radius_mm),
            half,
        )
    }

    /// Radial ink boundaries of a cell that carries no code: every cell of a
    /// plain target, and the non-coded cells of a sparse coded one. The
    /// [`filled_footprint`] of [`ink_radii_mm_f64`](Self::ink_radii_mm_f64),
    /// so for a plain target the two agree.
    pub(crate) fn plain_cell_ink_radii_mm_f64(&self, ring: &RingGeometry) -> [f64; 4] {
        filled_footprint(self.ink_radii_mm_f64(ring))
    }

    /// Outermost drawn radius of a marker: stroked rings overshoot the
    /// centerline radius by half the stroke width; plain annuli do not.
    pub(crate) fn outer_draw_radius_mm(&self, ring: &RingGeometry) -> f32 {
        self.ink_radii_mm_f32(ring)[3]
    }

    /// Code band bounds `(inner_mm, outer_mm)` for coded markers.
    pub(crate) fn code_band_bounds_mm(&self, ring: &RingGeometry) -> Option<(f32, f32)> {
        self.is_coded().then(|| {
            let [_, inner, outer, _] = self.ink_radii_mm_f32(ring);
            (inner, outer)
        })
    }

    /// Validate the coding against the ring geometry and the number of cells
    /// that carry a code (0 for plain targets).
    pub(crate) fn validate(
        &self,
        ring: &RingGeometry,
        n_coded_cells: usize,
    ) -> Result<(), TargetValidationError> {
        match self {
            Self::Coded16(spec) => {
                if !spec.ring_width_mm.is_finite() || spec.ring_width_mm <= 0.0 {
                    return Err(TargetValidationError::InvalidRingWidth {
                        ring_width_mm: spec.ring_width_mm,
                    });
                }

                let [_, inner_ring_outer_edge_mm, outer_ring_inner_edge_mm, _] =
                    self.ink_radii_mm_f32(ring);
                if inner_ring_outer_edge_mm >= outer_ring_inner_edge_mm {
                    return Err(TargetValidationError::NonPositiveCodeBandGap {
                        inner_ring_outer_edge_mm,
                        outer_ring_inner_edge_mm,
                    });
                }

                let codebook_len = Codebook::from_profile(spec.codebook_profile).len();
                if n_coded_cells > codebook_len {
                    return Err(TargetValidationError::CodebookCapacityExceeded {
                        n_coded_cells,
                        codebook_len,
                    });
                }

                if let Some(assignment) = &spec.id_assignment {
                    if assignment.len() != n_coded_cells {
                        return Err(TargetValidationError::IdAssignmentLength {
                            expected: n_coded_cells,
                            got: assignment.len(),
                        });
                    }
                    let mut seen = std::collections::HashSet::new();
                    for (position, &id) in assignment.iter().enumerate() {
                        if id >= codebook_len {
                            return Err(TargetValidationError::IdAssignmentOutOfRange {
                                id,
                                position,
                                codebook_len,
                            });
                        }
                        if !seen.insert(id) {
                            return Err(TargetValidationError::IdAssignmentDuplicate {
                                id,
                                position,
                            });
                        }
                    }
                }
                Ok(())
            }
            Self::Plain => Ok(()),
        }
    }
}

/// The ink radii of a plain cell with the given marker's footprint: from its
/// hole edge to its outer edge, everything between inked in.
///
/// Applied to a coded marker's `[r − h, r + h, R − h, R + h]` it gives
/// `[r − h, R + h, R + h, R + h]` — the coded marker with the gap filled — and
/// leaves a plain annulus unchanged. The one definition of plain-cell geometry
/// on a sparse coded target: take it from the nominal radii or from radii
/// estimated per image, never recompute it.
pub(crate) fn filled_footprint<T: Copy>(ink: [T; 4]) -> [T; 4] {
    let [hole, _, _, outer] = ink;
    [hole, outer, outer, outer]
}

/// From the hole edge to the outer edge of the printed ink. A plain annulus
/// repeats its outer edge because there is no intervening code band.
fn ink_radii<T>(inner: T, outer: T, half: Option<T>) -> [T; 4]
where
    T: Copy + Add<Output = T> + Sub<Output = T>,
{
    match half {
        Some(half) => [inner - half, inner + half, outer - half, outer + half],
        None => [inner, outer, outer, outer],
    }
}
