//! Validation and load errors for target layout specifications.

/// Validation failures for a target layout specification.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum TargetValidationError {
    /// Validation failed: the file's schema is not the supported
    /// [`TARGET_SCHEMA_VERSION`](crate::TARGET_SCHEMA_VERSION), the only one
    /// the loaders accept.
    UnsupportedSchema {
        /// Schema string found in the file.
        found: String,
    },
    /// Validation failed: target name is empty.
    EmptyName,
    /// Validation failed: pitch is non-positive or non-finite.
    InvalidPitch {
        /// The invalid pitch value.
        pitch_mm: f32,
    },
    /// Validation failed: row count is zero.
    InvalidRows {
        /// The invalid row count.
        rows: usize,
    },
    /// Validation failed: rectangular column count is zero.
    InvalidCols {
        /// The invalid column count.
        cols: usize,
    },
    /// Validation failed: long-row column count is zero.
    InvalidLongRowCols {
        /// The invalid column count.
        long_row_cols: usize,
    },
    /// Validation failed: long-row columns must exceed short-row columns derived from row count.
    InvalidLongRowColsForRows {
        /// Total number of rows.
        rows: usize,
        /// Column count for the longest row.
        long_row_cols: usize,
    },
    /// Validation failed: outer radius is non-positive or non-finite.
    InvalidOuterRadius {
        /// The invalid outer radius value.
        ring_outer_radius_mm: f32,
    },
    /// Validation failed: inner radius is non-positive or non-finite.
    InvalidInnerRadius {
        /// The invalid inner radius value.
        ring_inner_radius_mm: f32,
    },
    /// Validation failed: ring width is non-positive or non-finite.
    InvalidRingWidth {
        /// The invalid ring width value.
        ring_width_mm: f32,
    },
    /// Validation failed: inner radius must be strictly less than outer radius.
    InnerRadiusNotSmallerThanOuter {
        /// The inner radius value.
        ring_inner_radius_mm: f32,
        /// The outer radius value.
        ring_outer_radius_mm: f32,
    },
    /// Validation failed: code band gap between inner and outer rings is non-positive.
    NonPositiveCodeBandGap {
        /// Outer edge of the inner ring in mm.
        inner_ring_outer_edge_mm: f32,
        /// Inner edge of the outer ring in mm.
        outer_ring_inner_edge_mm: f32,
    },
    /// Validation failed: outer diameter exceeds minimum center-to-center spacing.
    OuterDiameterExceedsMinCenterSpacing {
        /// Outer diameter in mm.
        ring_outer_diameter_mm: f32,
        /// Minimum center spacing in mm.
        min_center_spacing_mm: f32,
    },
    /// Validation failed: marker draw diameter exceeds minimum center-to-center spacing.
    MarkerDrawDiameterExceedsMinCenterSpacing {
        /// Marker draw diameter in mm.
        marker_draw_diameter_mm: f32,
        /// Minimum center spacing in mm.
        min_center_spacing_mm: f32,
    },
    /// Validation failed: a row has zero columns after applying hex-lattice offset.
    DerivedZeroColumns {
        /// Index of the problematic row.
        row_index: usize,
        /// Total number of rows.
        rows: usize,
        /// Column count for the longest row.
        long_row_cols: usize,
    },
    /// Validation failed: a coded target has more coded cells than its
    /// codebook profile has codewords. A larger
    /// [`code_period`](crate::CodedRingSpec::code_period) codes fewer cells.
    CodebookCapacityExceeded {
        /// Number of coded cells, each requiring a distinct codeword.
        n_coded_cells: usize,
        /// Number of codewords in the target's codebook profile.
        codebook_len: usize,
    },
    /// Validation failed: `id_assignment` length does not match the number of
    /// coded cells.
    IdAssignmentLength {
        /// Expected length (coded-cell count).
        expected: usize,
        /// Actual length.
        got: usize,
    },
    /// Validation failed: `id_assignment` contains duplicate IDs.
    IdAssignmentDuplicate {
        /// The duplicated codebook ID.
        id: usize,
        /// Position index where the duplicate was found.
        position: usize,
    },
    /// Validation failed: `id_assignment` contains an ID beyond the codebook.
    IdAssignmentOutOfRange {
        /// The out-of-range codebook ID.
        id: usize,
        /// Position index where it was found.
        position: usize,
        /// Number of codewords in the target's codebook profile.
        codebook_len: usize,
    },
    /// Validation failed: fiducial dot radius is non-positive or non-finite.
    InvalidDotRadius {
        /// The invalid dot radius value.
        dot_radius_mm: f32,
    },
    /// Validation failed: the board is too small to hold the origin-dot triad
    /// inside its marker field. Rect boards need at least 3 columns and 4 rows.
    OriginDotsOutsideBoard,
    /// Validation failed: a fiducial dot disk overlaps a marker's drawn extent.
    DotOverlapsMarker {
        /// Index of the problematic dot in the derived triad.
        index: usize,
    },
    /// Validation failed: the fiducial dot pattern is invariant under a
    /// rotational symmetry of the cell lattice, so it cannot resolve the
    /// target's orientation.
    FiducialsRotationallySymmetric {
        /// The rotation angle (degrees) under which the dots are invariant.
        angle_deg: f32,
    },
    /// A code period was requested for a target without coded cells
    /// ([`TargetLayout::with_code_period`](crate::TargetLayout::with_code_period)
    /// on a [`MarkerCoding::Plain`](crate::MarkerCoding::Plain) target).
    CodePeriodOnPlainTarget,
    /// Validation failed: a coded target carries origin fiducials. Decoded IDs
    /// already anchor every marker to a physical cell, so dots are redundant —
    /// this is the one excluded combination of the target matrix.
    CodedWithFiducials,
    /// Automatic fiducial placement could not fit a dot in the lattice gaps:
    /// the markers are too large relative to the pitch to leave a usable gap.
    AutoFiducialsDoNotFit {
        /// Lattice pitch in mm.
        pitch_mm: f32,
        /// Largest dot radius (mm) that would clear the gaps; `<= 0` means none.
        max_dot_radius_mm: f32,
    },
}

impl std::fmt::Display for TargetValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedSchema { found } => {
                write!(
                    f,
                    "unsupported target schema '{found}' (expected '{}')",
                    crate::TARGET_SCHEMA_VERSION
                )?;
                if matches!(
                    found.as_str(),
                    "ringgrid.target.v4" | "ringgrid.target.v5"
                ) {
                    f.write_str(
                        "; convert an older file by loading it with ringgrid 0.15 and saving it again",
                    )?;
                }
                Ok(())
            }
            Self::EmptyName => f.write_str("target name must not be empty"),
            Self::InvalidPitch { pitch_mm } => {
                write!(f, "pitch_mm must be finite and > 0 (got {pitch_mm})")
            }
            Self::InvalidRows { rows } => write!(f, "rows must be >= 1 (got {rows})"),
            Self::InvalidCols { cols } => write!(f, "cols must be >= 1 (got {cols})"),
            Self::InvalidLongRowCols { long_row_cols } => {
                write!(f, "long_row_cols must be >= 1 (got {long_row_cols})")
            }
            Self::InvalidLongRowColsForRows {
                rows,
                long_row_cols,
            } => write!(
                f,
                "long_row_cols must be >= 2 when rows > 1 (got rows={}, long_row_cols={})",
                rows, long_row_cols
            ),
            Self::InvalidOuterRadius {
                ring_outer_radius_mm,
            } => write!(
                f,
                "ring_outer_radius_mm must be finite and > 0 (got {ring_outer_radius_mm})"
            ),
            Self::InvalidInnerRadius {
                ring_inner_radius_mm,
            } => write!(
                f,
                "ring_inner_radius_mm must be finite and > 0 (got {ring_inner_radius_mm})"
            ),
            Self::InvalidRingWidth {
                ring_width_mm,
            } => write!(
                f,
                "ring_width_mm must be finite and > 0 (got {ring_width_mm})"
            ),
            Self::InnerRadiusNotSmallerThanOuter {
                ring_inner_radius_mm,
                ring_outer_radius_mm,
            } => write!(
                f,
                "ring_inner_radius_mm must be < ring_outer_radius_mm (inner={}, outer={})",
                ring_inner_radius_mm, ring_outer_radius_mm
            ),
            Self::NonPositiveCodeBandGap {
                inner_ring_outer_edge_mm,
                outer_ring_inner_edge_mm,
            } => write!(
                f,
                "ring geometry leaves no code band between rings (inner ring outer edge={inner_ring_outer_edge_mm:.4}mm, outer ring inner edge={outer_ring_inner_edge_mm:.4}mm)"
            ),
            Self::OuterDiameterExceedsMinCenterSpacing {
                ring_outer_diameter_mm,
                min_center_spacing_mm,
            } => write!(
                f,
                "ring outer diameter ({ring_outer_diameter_mm:.4}mm) must be smaller than minimum center spacing ({min_center_spacing_mm:.4}mm)"
            ),
            Self::MarkerDrawDiameterExceedsMinCenterSpacing {
                marker_draw_diameter_mm,
                min_center_spacing_mm,
            } => write!(
                f,
                "printed marker diameter including ring stroke ({marker_draw_diameter_mm:.4}mm) must be smaller than minimum center spacing ({min_center_spacing_mm:.4}mm)"
            ),
            Self::DerivedZeroColumns {
                row_index,
                rows,
                long_row_cols,
            } => write!(
                f,
                "derived row has zero columns at row {} (rows={}, long_row_cols={})",
                row_index, rows, long_row_cols
            ),
            Self::CodebookCapacityExceeded {
                n_coded_cells,
                codebook_len,
            } => write!(
                f,
                "coded target has {n_coded_cells} coded cells but the embedded codebook holds only {codebook_len} codewords (a larger code_period codes fewer cells)"
            ),
            Self::IdAssignmentLength { expected, got } => write!(
                f,
                "id_assignment length ({got}) does not match the coded-cell count ({expected})"
            ),
            Self::IdAssignmentDuplicate { id, position } => write!(
                f,
                "id_assignment contains duplicate ID {id} at position {position}"
            ),
            Self::IdAssignmentOutOfRange {
                id,
                position,
                codebook_len,
            } => write!(
                f,
                "id_assignment contains ID {id} at position {position}, beyond the embedded codebook ({codebook_len} codewords)"
            ),
            Self::InvalidDotRadius { dot_radius_mm } => {
                write!(
                    f,
                    "dot_radius_mm must be finite and > 0 (got {dot_radius_mm})"
                )
            }
            Self::OriginDotsOutsideBoard => f.write_str(
                "board is too small for an origin-dot triad inside the marker field (rect boards need at least 3 columns and 4 rows)",
            ),
            Self::DotOverlapsMarker { index } => {
                write!(f, "fiducial dot {index} overlaps a marker's drawn extent")
            }
            Self::FiducialsRotationallySymmetric { angle_deg } => write!(
                f,
                "fiducial dots are invariant under a {angle_deg:.0}° lattice rotation and cannot resolve orientation"
            ),
            Self::CodePeriodOnPlainTarget => f.write_str(
                "a code period applies to coded targets only; this target is plain",
            ),
            Self::CodedWithFiducials => f.write_str(
                "coded markers cannot carry origin fiducials — decoded IDs already anchor the board; use plain coding or drop the fiducials",
            ),
            Self::AutoFiducialsDoNotFit {
                pitch_mm,
                max_dot_radius_mm,
            } => write!(
                f,
                "automatic fiducial placement cannot fit a dot in the lattice gaps (pitch={pitch_mm:.4}mm, largest fitting dot radius={max_dot_radius_mm:.4}mm); markers are too large relative to pitch"
            ),
        }
    }
}

impl std::error::Error for TargetValidationError {}

/// Load-time failures for target layout JSON.
#[derive(Debug)]
#[non_exhaustive]
pub enum TargetLoadError {
    /// File I/O error while reading the layout JSON (`from_json_file`, `fs`
    /// feature). The variants are the same with the feature off.
    Io(std::io::Error),
    /// JSON deserialization failed.
    JsonParse(serde_json::Error),
    /// Deserialized values failed validation.
    Validation(TargetValidationError),
}

impl std::fmt::Display for TargetLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "failed to read target JSON: {err}"),
            Self::JsonParse(err) => write!(f, "failed to parse target JSON: {err}"),
            Self::Validation(err) => write!(f, "invalid target spec: {err}"),
        }
    }
}

impl std::error::Error for TargetLoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::JsonParse(err) => Some(err),
            Self::Validation(err) => Some(err),
        }
    }
}

impl From<std::io::Error> for TargetLoadError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for TargetLoadError {
    fn from(value: serde_json::Error) -> Self {
        Self::JsonParse(value)
    }
}

impl From<TargetValidationError> for TargetLoadError {
    fn from(value: TargetValidationError) -> Self {
        Self::Validation(value)
    }
}
