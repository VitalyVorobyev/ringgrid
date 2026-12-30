//! Friendly TOML/JSON target *recipe*: the high-level authoring schema the
//! `ringgrid` CLI lowers into a canonical [`TargetLayout`].
//!
//! The recipe owns *authoring* defaults (dpi, formats, `fiducials = "auto"`);
//! the library owns *geometry* defaults and validation. A recipe is the source,
//! the v6 `target_spec.json` is the emitted canonical form.

use std::num::NonZeroU32;

use serde::{Deserialize, Serialize};

use crate::marker::CodebookProfile;
use crate::target::{
    CodedRingSpec, HexGeometry, LatticeGeometry, MarkerCoding, OriginFiducials, PageSpec,
    RectGeometry, RingGeometry, TargetLayout, TargetValidationError, default_code_period,
    is_default_code_period,
};
use crate::target_generation::TargetRenderOptions;

/// A hand-authored target description, lowered to a [`TargetLayout`] via
/// [`TargetRecipe::to_target`]. CLI flags override fields before lowering.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetRecipe {
    /// Human-readable target name.
    pub name: String,
    /// Lattice arrangement.
    pub lattice: LatticeRecipe,
    /// Ring geometry shared by every marker.
    pub marker: MarkerRecipe,
    /// Marker coding style (default: plain).
    #[serde(default)]
    pub coding: CodingRecipe,
    /// Origin fiducial dots (default: none).
    #[serde(default)]
    pub fiducials: FiducialsRecipe,
    /// Rendering options.
    #[serde(default)]
    pub render: RenderRecipe,
}

/// Lattice arrangement in a recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LatticeRecipe {
    /// Hexagonal lattice.
    Hex {
        /// Number of rows.
        rows: usize,
        /// Columns in the longest rows.
        long_row_cols: usize,
        /// Axial pitch (mm).
        pitch_mm: f32,
    },
    /// Rectangular (square) lattice.
    Rect {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
        /// Center-to-center pitch (mm).
        pitch_mm: f32,
    },
}

/// Ring geometry in a recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MarkerRecipe {
    /// Outer ring radius (mm).
    pub outer_radius_mm: f32,
    /// Inner ring radius (mm).
    pub inner_radius_mm: f32,
    /// Ring stroke width (mm). Required for coded markers, ignored for plain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ring_width_mm: Option<f32>,
}

/// Coding style: coded 16-sector rings, or plain annuli.
///
/// Tagged like [`LatticeRecipe`] so the codebook profile and code period —
/// which only mean anything for coded markers — cannot be written on a plain
/// target at all.
///
/// ```toml
/// coding = { kind = "plain" }
/// # or
/// [coding]
/// kind = "coded"
/// codebook_profile = "extended"   # optional, defaults to "base"
/// code_period = 3                 # optional, defaults to 1 (every cell coded)
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CodingRecipe {
    /// 16-sector coded rings.
    Coded {
        /// Embedded codeword table the markers are drawn from.
        #[serde(default)]
        codebook_profile: CodebookProfile,
        /// Code every `code_period`-th cell along both lattice axes; the
        /// rest are plain rings. See [`CodedRingSpec::code_period`].
        #[serde(
            default = "default_code_period",
            skip_serializing_if = "is_default_code_period"
        )]
        code_period: NonZeroU32,
    },
    /// Plain (uncoded) annuli.
    #[default]
    #[serde(deserialize_with = "crate::target::deserialize_no_fields")]
    Plain,
}

/// Origin-dot placement mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FiducialMode {
    /// No origin dots.
    None,
    /// Auto-place a valid dot triad in the gaps near the board center.
    Auto,
}

/// Origin fiducials in a recipe: `"none"`, `"auto"`, or `{ dot_radius_mm }`.
///
/// Dot *positions* are derived from the lattice, so the only thing left to
/// author is the size — and `"auto"` derives that too.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FiducialsRecipe {
    /// `"none"` or `"auto"`.
    Mode(FiducialMode),
    /// `{ dot_radius_mm }` — auto placement with an explicit dot size.
    Explicit(OriginFiducials),
}

impl Default for FiducialsRecipe {
    fn default() -> Self {
        Self::Mode(FiducialMode::None)
    }
}

/// Rendering options for the emitted artifacts.
///
/// A thin authoring mirror of [`TargetRenderOptions`] plus `formats` — which
/// files to write, a CLI concern the library has no opinion on. It is spelled
/// out rather than flattened so the recipe can keep `deny_unknown_fields`: a
/// stale `margin_mm` at this level must fail loudly, not be ignored and print
/// at the wrong size. [`TargetRenderOptions`] owns every default; this only
/// forwards them.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderRecipe {
    /// Sheet the target is printed on (size, orientation, margin).
    #[serde(default)]
    pub page: PageSpec,
    /// PNG raster resolution (dots per inch).
    #[serde(default = "default_dpi")]
    pub dpi: f32,
    /// Draw a printed scale bar.
    #[serde(default = "default_scale_bar")]
    pub scale_bar: bool,
    /// Artifact formats to emit.
    #[serde(default = "default_formats")]
    pub formats: Vec<Format>,
}

impl Default for RenderRecipe {
    fn default() -> Self {
        Self {
            page: PageSpec::default(),
            dpi: default_dpi(),
            scale_bar: default_scale_bar(),
            formats: default_formats(),
        }
    }
}

impl RenderRecipe {
    /// Lower to the library's render options. The single place the authoring
    /// vocabulary is translated into the rendering one.
    pub fn to_render_options(&self) -> TargetRenderOptions {
        TargetRenderOptions {
            page: self.page,
            include_scale_bar: self.scale_bar,
            png_dpi: self.dpi,
        }
    }
}

fn default_dpi() -> f32 {
    TargetRenderOptions::default().png_dpi
}
fn default_scale_bar() -> bool {
    TargetRenderOptions::default().include_scale_bar
}
fn default_formats() -> Vec<Format> {
    vec![Format::Json, Format::Svg, Format::Png, Format::Dxf]
}

/// An output artifact format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// Canonical v6 `target_spec.json`.
    Json,
    /// Printable SVG.
    Svg,
    /// Printable PNG raster.
    Png,
    /// Fabrication DXF (2D CAD, millimeters).
    Dxf,
}

/// Failure lowering a [`TargetRecipe`] to a [`TargetLayout`].
#[derive(Debug)]
pub enum RecipeError {
    /// Coded markers require `marker.ring_width_mm`.
    MissingRingWidth,
    /// The lowered geometry failed target validation. Coded markers combined
    /// with origin dots — the one excluded combination of the target matrix —
    /// surface here as [`TargetValidationError::CodedWithFiducials`], which the
    /// library enforces for every construction path.
    Validation(TargetValidationError),
}

impl std::fmt::Display for RecipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingRingWidth => {
                f.write_str("coded markers require marker.ring_width_mm in the recipe")
            }
            Self::Validation(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RecipeError {}

impl From<TargetValidationError> for RecipeError {
    fn from(value: TargetValidationError) -> Self {
        Self::Validation(value)
    }
}

impl TargetRecipe {
    /// Parse a recipe from TOML text.
    pub fn parse_toml(text: &str) -> Result<Self, toml::de::Error> {
        toml::from_str(text)
    }

    /// Parse a recipe from JSON text.
    pub fn parse_json(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Lower this recipe into a validated [`TargetLayout`].
    pub fn to_target(&self) -> Result<TargetLayout, RecipeError> {
        let lattice = match self.lattice {
            LatticeRecipe::Hex {
                rows,
                long_row_cols,
                pitch_mm,
            } => LatticeGeometry::Hex(HexGeometry {
                rows,
                long_row_cols,
                pitch_mm,
            }),
            LatticeRecipe::Rect {
                rows,
                cols,
                pitch_mm,
            } => LatticeGeometry::Rect(RectGeometry {
                rows,
                cols,
                pitch_mm,
            }),
        };
        let marker = RingGeometry {
            outer_radius_mm: self.marker.outer_radius_mm,
            inner_radius_mm: self.marker.inner_radius_mm,
        };
        let coding = match self.coding {
            CodingRecipe::Coded {
                codebook_profile,
                code_period,
            } => {
                let ring_width_mm = self
                    .marker
                    .ring_width_mm
                    .ok_or(RecipeError::MissingRingWidth)?;
                MarkerCoding::Coded16(CodedRingSpec {
                    ring_width_mm,
                    codebook_profile,
                    code_period,
                    id_assignment: None,
                })
            }
            CodingRecipe::Plain => MarkerCoding::Plain,
        };

        // Coded-with-dots is rejected inside `TargetLayout`, so the recipe just
        // lowers and lets validation speak.
        match &self.fiducials {
            FiducialsRecipe::Mode(FiducialMode::None) => Ok(TargetLayout::new(
                &self.name, lattice, marker, coding, None,
            )?),
            FiducialsRecipe::Mode(FiducialMode::Auto) => Ok(TargetLayout::with_auto_fiducials(
                &self.name, lattice, marker, coding,
            )?),
            FiducialsRecipe::Explicit(dots) => Ok(TargetLayout::new(
                &self.name,
                lattice,
                marker,
                coding,
                Some(*dots),
            )?),
        }
    }

    /// Override the lattice pitch (mm) in place (CLI `--pitch-mm`).
    pub fn set_pitch_mm(&mut self, pitch_mm: f32) {
        match &mut self.lattice {
            LatticeRecipe::Hex { pitch_mm: p, .. } | LatticeRecipe::Rect { pitch_mm: p, .. } => {
                *p = pitch_mm;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_lowers_every_matrix_combo() {
        for (name, text) in super::super::EXAMPLE_RECIPES {
            let recipe =
                TargetRecipe::parse_toml(text).unwrap_or_else(|e| panic!("{name} parse: {e}"));
            recipe
                .to_target()
                .unwrap_or_else(|e| panic!("{name} lower: {e}"));
        }
    }

    /// Every built-in recipe must lower to exactly what the matching scalar
    /// `TargetLayout` constructor produces. Two authoring surfaces, one
    /// geometry: this is the guard that keeps the CLI and the Rust API from
    /// drifting apart as either side is edited.
    #[test]
    fn every_example_recipe_matches_its_scalar_constructor() {
        use crate::target::OriginDots;

        let cases: [(&str, TargetLayout); 6] = [
            (
                "hex_coded",
                TargetLayout::coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152).expect("coded hex"),
            ),
            (
                "rect_coded",
                TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152).expect("coded rect"),
            ),
            (
                "hex_plain_dots",
                TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, OriginDots::Auto)
                    .expect("plain hex + dots"),
            ),
            (
                "hex_plain_nodots",
                TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, OriginDots::None)
                    .expect("plain hex"),
            ),
            (
                "rect_plain_dots",
                TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)
                    .expect("plain rect + dots"),
            ),
            (
                "rect_plain_nodots",
                TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::None)
                    .expect("plain rect"),
            ),
        ];

        for (name, from_api) in cases {
            let from_recipe =
                TargetRecipe::parse_toml(super::super::example_recipe(name).expect("example"))
                    .unwrap_or_else(|e| panic!("{name} parse: {e}"))
                    .to_target()
                    .unwrap_or_else(|e| panic!("{name} lower: {e}"));
            // Names differ by design (the recipe carries an authored one, the
            // constructor derives a deterministic one); compare the geometry.
            let from_api = from_api.with_name(name).expect("non-empty name");
            assert_eq!(
                from_recipe.to_json_string(),
                from_api.to_json_string(),
                "recipe '{name}' and its scalar constructor disagree"
            );
        }
    }

    /// Each sparse example is its fully coded sibling with only the code
    /// period changed, so the two differ in which cells carry codes and
    /// nothing else.
    #[test]
    fn sparse_examples_differ_from_their_coded_sibling_only_in_code_period() {
        let lower = |name: &str| {
            TargetRecipe::parse_toml(super::super::example_recipe(name).expect("example"))
                .unwrap_or_else(|e| panic!("{name} parse: {e}"))
                .to_target()
                .unwrap_or_else(|e| panic!("{name} lower: {e}"))
        };
        // (example, sibling, k, coded cells, all cells)
        let cases = [
            ("hex_coded_k2", "hex_coded", 2, 56, 203),
            ("hex_coded_k3", "hex_coded", 3, 23, 203),
            ("rect_coded_k2", "rect_coded", 2, 100, 400),
            ("rect_coded_k3", "rect_coded", 3, 49, 400),
        ];
        for (name, sibling, k, n_coded, n_cells) in cases {
            let target = lower(name);
            assert_eq!(
                (target.n_coded_cells(), target.n_cells()),
                (n_coded, n_cells),
                "{name}"
            );
            let MarkerCoding::Coded16(spec) = target.coding() else {
                panic!("{name} is coded")
            };
            assert_eq!(spec.code_period.get(), k, "{name}");
            let mut sibling = lower(sibling).with_name(name).expect("name");
            let MarkerCoding::Coded16(sibling_spec) = sibling.coding() else {
                panic!("{name} sibling is coded")
            };
            sibling = TargetLayout::new(
                name,
                *sibling.lattice(),
                sibling.ring(),
                MarkerCoding::Coded16(CodedRingSpec {
                    code_period: spec.code_period,
                    ..sibling_spec.clone()
                }),
                None,
            )
            .expect("sibling with the period");
            assert_eq!(target.to_json_string(), sibling.to_json_string(), "{name}");
        }

        let large = lower("rect_coded_k3_large");
        assert_eq!((large.n_coded_cells(), large.n_cells()), (1156, 10_000));
    }

    #[test]
    fn rect_plain_dots_matches_preset_shape() {
        let recipe = TargetRecipe::parse_toml(
            super::super::example_recipe("rect_plain_dots").expect("example present"),
        )
        .expect("parse");
        let target = recipe.to_target().expect("lower");
        assert!(!target.is_coded());
        assert!(target.fiducials().is_some());
        assert_eq!(target.n_cells(), 24 * 24);
    }

    #[test]
    fn coded_with_auto_dots_is_rejected() {
        let text = r#"
            name = "bad"
            coding = { kind = "coded" }
            fiducials = "auto"
            [lattice]
            kind = "hex"
            rows = 5
            long_row_cols = 5
            pitch_mm = 8.0
            [marker]
            outer_radius_mm = 4.8
            inner_radius_mm = 3.2
            ring_width_mm = 1.152
        "#;
        let recipe = TargetRecipe::parse_toml(text).expect("parse");
        assert!(matches!(
            recipe.to_target(),
            Err(RecipeError::Validation(
                TargetValidationError::CodedWithFiducials
            ))
        ));
    }

    #[test]
    fn coded_without_ring_width_is_rejected() {
        let text = r#"
            name = "bad"
            coding = { kind = "coded" }
            [lattice]
            kind = "rect"
            rows = 5
            cols = 5
            pitch_mm = 14.0
            [marker]
            outer_radius_mm = 4.8
            inner_radius_mm = 3.2
        "#;
        let recipe = TargetRecipe::parse_toml(text).expect("parse");
        assert!(matches!(
            recipe.to_target(),
            Err(RecipeError::MissingRingWidth)
        ));
    }

    /// An unknown key anywhere in a recipe is an error, whichever format it is
    /// written in.
    #[test]
    fn unknown_keys_are_rejected() {
        let base = super::super::example_recipe("rect_plain_dots").expect("example");
        let recipe = TargetRecipe::parse_toml(base).expect("parse");
        let doc = serde_json::to_value(&recipe).expect("json");
        assert!(TargetRecipe::parse_json(&doc.to_string()).is_ok());
        for (pointer, key) in [
            ("", "codebook"),
            ("/lattice", "long_row_cols"),
            ("/marker", "radius_mm"),
            ("/coding", "code_period"),
            ("/render", "margin_mm"),
            ("/render/page", "margin"),
            ("/render/page/size", "width_mm"),
        ] {
            let mut bad = doc.clone();
            bad.pointer_mut(pointer)
                .and_then(serde_json::Value::as_object_mut)
                .unwrap_or_else(|| panic!("{pointer} is an object"))
                .insert(key.to_string(), serde_json::json!(1));
            assert!(
                TargetRecipe::parse_json(&bad.to_string()).is_err(),
                "JSON {pointer}/{key}"
            );
            let toml_text = toml::to_string(&bad).expect("toml");
            assert!(
                TargetRecipe::parse_toml(&toml_text).is_err(),
                "TOML {pointer}/{key}"
            );
        }
    }
}
