//! WebAssembly bindings for ringgrid. Targets, configs, lens models and results
//! cross the boundary as JSON strings, pixels as typed arrays. Every failure
//! throws an `Error` whose `message` says what is wrong.

use ringgrid::gray::{PixelFormat, PixelLayout, PixelLayoutError};
use ringgrid::image::GrayImage;
use ringgrid::{DetectConfig, DetectError, Detector, LensModel, PixelMapper, TargetLayout};
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

/// Install console_error_panic_hook for better WASM panic messages.
/// Call this before any detection to get stack traces in the browser console.
#[wasm_bindgen]
pub fn init_panic_hook() {
    console_error_panic_hook::set_once();
}

// ── Argument helpers ────────────────────────────────────────────────

/// Parse the JSON argument `name`.
fn parse_json<T: DeserializeOwned>(json: &str, name: &str) -> Result<T, JsError> {
    serde_json::from_str(json).map_err(|e| bad_argument(name, e))
}

fn bad_argument(name: &str, error: impl std::fmt::Display) -> JsError {
    JsError::new(&format!("`{name}`: {error}"))
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<String, JsError> {
    Ok(serde_json::to_string(value)?)
}

/// Every config that enters a detector passes here, so a detector never holds
/// one that detection would reject for its values.
fn checked_detector(config: DetectConfig) -> Result<Detector, DetectError> {
    config.validate()?;
    Ok(Detector::with_config(config))
}

fn gray_image(pixels: Vec<u8>, width: u32, height: u32) -> Result<GrayImage, PixelLayoutError> {
    let layout = PixelLayout::packed(width, height, PixelFormat::Gray);
    if layout.min_len()? == pixels.len() {
        // wasm-bindgen has already copied the pixels into this buffer: a
        // packed gray buffer is the image, so take it over as it is.
        return Ok(GrayImage::from_raw(width, height, pixels).expect("one byte per pixel"));
    }
    layout.to_gray(&pixels)
}

fn rgba_image(pixels: &[u8], width: u32, height: u32) -> Result<GrayImage, PixelLayoutError> {
    PixelLayout::packed(width, height, PixelFormat::Rgba).to_gray(pixels)
}

// ── Main class ──────────────────────────────────────────────────────

/// Stateful ring marker detector for WebAssembly.
///
/// Holds the target layout and the detection configuration. Create it once and
/// call the detection methods on many images. The configuration's `scale`
/// selects the detection strategy (`fixed`, `adaptive` or `tiers`): set it
/// through `with_config` or `update_config`, then call `detect`.
#[wasm_bindgen]
pub struct RinggridDetector {
    detector: Detector,
    last_heatmap: Option<Vec<f32>>,
    last_heatmap_size: [u32; 2],
}

/// The entry points without the pixel format: each exported method converts its
/// pixels to grayscale and calls one of these.
impl RinggridDetector {
    fn from_config(config: DetectConfig) -> Result<Self, JsError> {
        Ok(Self {
            detector: checked_detector(config)?,
            last_heatmap: None,
            last_heatmap_size: [0, 0],
        })
    }

    fn run(&self, gray: &GrayImage) -> Result<String, JsError> {
        to_json(&self.detector.detect(gray)?)
    }

    fn run_with_mapper(&self, gray: &GrayImage, lens_json: &str) -> Result<String, JsError> {
        let lens: LensModel = parse_json(lens_json, "lens_json")?;
        to_json(&self.detector.detect_with_mapper(gray, &lens)?)
    }

    fn run_with_diagnostics(
        &self,
        gray: &GrayImage,
        lens_json: Option<&str>,
    ) -> Result<String, JsError> {
        let lens: Option<LensModel> = lens_json
            .map(|json| parse_json(json, "lens_json"))
            .transpose()?;
        let mapper = lens.as_ref().map(|lens| lens as &dyn PixelMapper);
        let (result, diagnostics) = self.detector.detect_with_diagnostics(gray, mapper)?;
        to_json(&DetectionWithDiagnostics {
            result,
            diagnostics,
        })
    }

    fn run_propose(&mut self, gray: &GrayImage) -> Result<String, JsError> {
        let result = self.detector.propose_with_heatmap(gray)?;
        self.last_heatmap_size = result.image_size;
        self.last_heatmap = Some(result.heatmap);
        to_json(&ProposalPayload {
            image_size: self.last_heatmap_size,
            proposals: &result.proposals,
        })
    }
}

#[wasm_bindgen]
impl RinggridDetector {
    /// Create a detector from a target layout JSON string (`ringgrid.target.v6`).
    #[wasm_bindgen(constructor)]
    pub fn new(target_json: &str) -> Result<RinggridDetector, JsError> {
        Self::from_config(DetectConfig::from_target(TargetLayout::from_json_str(
            target_json,
        )?))
    }

    /// Create a detector from a target layout and a `DetectConfig` JSON object.
    ///
    /// `config_json` may be partial: omitted fields keep their defaults for
    /// this target, so `{"scale": {"mode": "adaptive", "hint_diameter_px": 32}}`
    /// is a complete adaptive-detection config. A full snapshot from
    /// `config_json()` works too. Throws on an unknown key and on a value
    /// outside its allowed range.
    pub fn with_config(target_json: &str, config_json: &str) -> Result<RinggridDetector, JsError> {
        let target = TargetLayout::from_json_str(target_json)?;
        let config: DetectConfig = parse_json(config_json, "config_json")?;
        Self::from_config(config.with_target(target))
    }

    // ── Config access ──────────────────────────────────────────────

    /// The current detection config as a JSON string.
    pub fn config_json(&self) -> Result<String, JsError> {
        to_json(self.detector.config())
    }

    /// Apply a partial config overlay: a JSON object with any subset of the
    /// config fields; only the named fields change. When it throws, the
    /// detector keeps its previous config.
    pub fn update_config(&mut self, overlay_json: &str) -> Result<(), JsError> {
        let name = "overlay_json";
        let overlay: serde_json::Value = parse_json(overlay_json, name)?;
        if !overlay.is_object() {
            return Err(bad_argument(name, "expected a JSON object"));
        }
        let merged = self
            .detector
            .config()
            .with_json_overlay(overlay)
            .map_err(|e| bad_argument(name, e))?;
        self.detector = checked_detector(merged)?;
        Ok(())
    }

    // ── Detection ───────────────────────────────────────────────────

    /// Detect markers in grayscale pixels (one byte each, row by row) with the
    /// configured scale strategy. Returns a `DetectionResult` JSON string.
    pub fn detect(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<String, JsError> {
        self.run(&gray_image(pixels, width, height)?)
    }

    /// `detect` for RGBA pixels, such as a canvas `ImageData.data`.
    pub fn detect_rgba(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<String, JsError> {
        self.run(&rgba_image(pixels, width, height)?)
    }

    /// Two-pass detection in grayscale pixels through a known lens model.
    ///
    /// `lens_json` is a pinhole camera with radial-tangential distortion,
    /// `{"kind": "camera", "intrinsics": {"fx", "fy", "cx", "cy"},
    /// "distortion": {"k1", "k2", "p1", "p2", "k3"}}` (omitted distortion
    /// coefficients are 0), or a division model, `{"kind": "division",
    /// "lambda", "cx", "cy"}`. It needs the `fixed` scale mode and no
    /// `self_undistort`. Returns a `DetectionResult` JSON string: marker
    /// centers stay in image pixels, `center_mapped` and the homography are in
    /// undistorted pixels.
    pub fn detect_with_mapper(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: Vec<u8>,
        width: u32,
        height: u32,
        lens_json: &str,
    ) -> Result<String, JsError> {
        self.run_with_mapper(&gray_image(pixels, width, height)?, lens_json)
    }

    /// `detect_with_mapper` for RGBA pixels, such as a canvas `ImageData.data`.
    pub fn detect_with_mapper_rgba(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: &[u8],
        width: u32,
        height: u32,
        lens_json: &str,
    ) -> Result<String, JsError> {
        self.run_with_mapper(&rgba_image(pixels, width, height)?, lens_json)
    }

    /// Detect markers in grayscale pixels and return diagnostics as well: the
    /// JSON object `{"result": DetectionResult, "diagnostics":
    /// DetectionDiagnostics}`. `diagnostics.markers` is positionally aligned
    /// 1:1 with `result.detected_markers`.
    ///
    /// Without `lens_json` it detects as `detect` does, with one as
    /// `detect_with_mapper` does.
    pub fn detect_with_diagnostics(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: Vec<u8>,
        width: u32,
        height: u32,
        lens_json: Option<String>,
    ) -> Result<String, JsError> {
        self.run_with_diagnostics(&gray_image(pixels, width, height)?, lens_json.as_deref())
    }

    /// `detect_with_diagnostics` for RGBA pixels, such as a canvas
    /// `ImageData.data`.
    pub fn detect_with_diagnostics_rgba(
        &self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: &[u8],
        width: u32,
        height: u32,
        lens_json: Option<String>,
    ) -> Result<String, JsError> {
        self.run_with_diagnostics(&rgba_image(pixels, width, height)?, lens_json.as_deref())
    }

    // ── Proposal + heatmap ──────────────────────────────────────────

    /// Generate center proposals and their vote heatmap from grayscale pixels.
    /// Returns `{"image_size": [w, h], "proposals": [...]}` as a JSON string;
    /// read the heatmap with `heatmap_f32()`. Needs the `fixed` scale mode.
    pub fn propose_with_heatmap(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: Vec<u8>,
        width: u32,
        height: u32,
    ) -> Result<String, JsError> {
        self.run_propose(&gray_image(pixels, width, height)?)
    }

    /// `propose_with_heatmap` for RGBA pixels, such as a canvas
    /// `ImageData.data`.
    pub fn propose_with_heatmap_rgba(
        &mut self,
        #[wasm_bindgen(unchecked_param_type = "Uint8Array | Uint8ClampedArray")] pixels: &[u8],
        width: u32,
        height: u32,
    ) -> Result<String, JsError> {
        self.run_propose(&rgba_image(pixels, width, height)?)
    }

    /// Get the last heatmap as a Float32Array for canvas rendering.
    /// Call `propose_with_heatmap` or `propose_with_heatmap_rgba` first.
    pub fn heatmap_f32(&self) -> Result<js_sys::Float32Array, JsError> {
        match &self.last_heatmap {
            Some(data) => Ok(js_sys::Float32Array::from(data.as_slice())),
            None => Err(JsError::new(
                "no heatmap available; call propose_with_heatmap first",
            )),
        }
    }

    /// Heatmap width from the last proposal call.
    pub fn heatmap_width(&self) -> u32 {
        self.last_heatmap_size[0]
    }

    /// Heatmap height from the last proposal call.
    pub fn heatmap_height(&self) -> u32 {
        self.last_heatmap_size[1]
    }
}

// ── Free functions ──────────────────────────────────────────────────

/// Default target layout as a JSON string (`ringgrid.target.v6` schema).
///
/// The classic coded hex target: a 15-row hex lattice of 16-sector coded rings.
#[wasm_bindgen]
pub fn default_target_json() -> String {
    TargetLayout::default_hex().to_json_string()
}

/// 24×24 plain rect target as a JSON string (`ringgrid.target.v6` schema).
///
/// A 24×24 square lattice of plain (uncoded) rings with three origin fiducial
/// dots. Grid-coordinate labeling replaces ID decoding; the origin resolves to
/// an absolute board frame only when the fiducials are located.
#[wasm_bindgen]
pub fn rect_24x24_target_json() -> String {
    TargetLayout::rect_24x24().to_json_string()
}

/// Origin-dot centers of a target, in board millimeters, as a JSON array of
/// `[x, y]` pairs (empty when the target has no fiducials).
///
/// Dot positions are derived from the lattice rather than stored in the spec,
/// so callers that want to draw them — an overlay projecting dots through the
/// board→image homography, say — must ask the library instead of reading the
/// target JSON.
#[wasm_bindgen]
pub fn target_fiducial_dots_mm(target_json: &str) -> Result<String, JsError> {
    let target = TargetLayout::from_json_str(target_json)?;
    to_json(&target.fiducial_dots_mm())
}

/// Default detection config for a given target layout, as a JSON string.
#[wasm_bindgen]
pub fn default_config_json(target_json: &str) -> Result<String, JsError> {
    let target = TargetLayout::from_json_str(target_json)?;
    to_json(&DetectConfig::from_target(target))
}

fn scale_tiers_to_json(tiers: &ringgrid::ScaleTiers) -> String {
    serde_json::to_string(tiers).expect("scale tiers serialize")
}

/// Four-tier wide scale tiers preset (8-220 px marker diameter) as JSON:
/// `[{"prior": {"diameter_min_px": .., "diameter_max_px": ..}}, ...]`, the
/// `tiers` value of a `{"scale": {"mode": "tiers", "tiers": ...}}` config.
#[wasm_bindgen]
pub fn scale_tiers_four_tier_wide_json() -> String {
    scale_tiers_to_json(&ringgrid::ScaleTiers::four_tier_wide())
}

/// Two-tier standard scale tiers preset (rings of about 20-66 px diameter) as JSON,
/// in the same form as `scale_tiers_four_tier_wide_json`.
#[wasm_bindgen]
pub fn scale_tiers_two_tier_standard_json() -> String {
    scale_tiers_to_json(&ringgrid::ScaleTiers::two_tier_standard())
}

// ── Target construction ─────────────────────────────────────────────

/// A coded target (mirrors `TargetLayout::coded`). `code_period` (`k`,
/// default 1) codes every `k`-th cell along both lattice axes; it applies
/// before validation, so a board too large to code fully can be built
/// sparse. Split out so the error path is reachable from a native test.
fn coded_target(
    lattice: ringgrid::LatticeGeometry,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    code_period: Option<u32>,
) -> Result<TargetLayout, String> {
    let period = std::num::NonZeroU32::new(code_period.unwrap_or(1))
        .ok_or_else(|| "code_period must be at least 1".to_string())?;
    let ring = ringgrid::RingGeometry {
        outer_radius_mm,
        inner_radius_mm,
    };
    let spec = ringgrid::CodedRingSpec::new(ring_width_mm).with_code_period(period);
    TargetLayout::coded(lattice, ring, spec).map_err(|e| e.to_string())
}

/// Coded hex target as a JSON string. All lengths in millimeters.
/// `code_period` (optional, default 1) codes every `k`-th cell along both
/// lattice axes; the rest are plain rings.
#[wasm_bindgen]
pub fn coded_hex_target_json(
    pitch_mm: f32,
    rows: usize,
    long_row_cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    code_period: Option<u32>,
) -> Result<String, JsError> {
    let lattice = ringgrid::LatticeGeometry::Hex(ringgrid::HexGeometry {
        rows,
        long_row_cols,
        pitch_mm,
    });
    coded_target(
        lattice,
        outer_radius_mm,
        inner_radius_mm,
        ring_width_mm,
        code_period,
    )
    .map(|t| t.to_json_string())
    .map_err(|e| JsError::new(&e))
}

/// Coded rect target as a JSON string. All lengths in millimeters.
/// `code_period` as in `coded_hex_target_json`.
#[wasm_bindgen]
pub fn coded_rect_target_json(
    pitch_mm: f32,
    rows: usize,
    cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    code_period: Option<u32>,
) -> Result<String, JsError> {
    let lattice = ringgrid::LatticeGeometry::Rect(ringgrid::RectGeometry {
        rows,
        cols,
        pitch_mm,
    });
    coded_target(
        lattice,
        outer_radius_mm,
        inner_radius_mm,
        ring_width_mm,
        code_period,
    )
    .map(|t| t.to_json_string())
    .map_err(|e| JsError::new(&e))
}

/// Plain hex target as a JSON string. `origin_dots` places the validated dot
/// triad when `true`, and omits it when `false`.
#[wasm_bindgen]
pub fn plain_hex_target_json(
    pitch_mm: f32,
    rows: usize,
    long_row_cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    origin_dots: bool,
) -> Result<String, JsError> {
    Ok(TargetLayout::plain_hex(
        pitch_mm,
        rows,
        long_row_cols,
        outer_radius_mm,
        inner_radius_mm,
        origin_dots_of(origin_dots),
    )?
    .to_json_string())
}

/// Plain rect target as a JSON string. `origin_dots` places the validated dot
/// triad when `true`, and omits it when `false`.
#[wasm_bindgen]
pub fn plain_rect_target_json(
    pitch_mm: f32,
    rows: usize,
    cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    origin_dots: bool,
) -> Result<String, JsError> {
    Ok(TargetLayout::plain_rect(
        pitch_mm,
        rows,
        cols,
        outer_radius_mm,
        inner_radius_mm,
        origin_dots_of(origin_dots),
    )?
    .to_json_string())
}

/// Validate a `ringgrid.target.v6` target JSON and re-serialize it in the
/// canonical form (normalized key order, defaults omitted).
#[wasm_bindgen]
pub fn canonical_target_spec_json(target_json: &str) -> Result<String, JsError> {
    Ok(TargetLayout::from_json_str(target_json)?.to_json_string())
}

// ── Target rendering ────────────────────────────────────────────────

/// The render functions return plain objects, which wasm-bindgen types as `any`.
/// Declare their shapes so npm consumers get real types.
#[wasm_bindgen(typescript_custom_section)]
const TARGET_BUNDLE_TS: &'static str = r#"
export interface TargetBundle {
    /** The canonical `ringgrid.target.v6` spec, newline-terminated. */
    json_text: string;
    /** Printable SVG document. */
    svg_text: string;
    /** Printable PNG raster, carrying the requested DPI as `pHYs`. */
    png_bytes: Uint8Array;
    /** Fabrication DXF, in board-frame millimeters. */
    dxf_text: string;
}
"#;

/// Render every printable form of a target in one call.
///
/// `options_json` is a `TargetRenderOptions` object; pass `"{}"`
/// for the defaults (a square page fitted to the target, a scale bar, 300 dpi).
/// To place the target on real paper:
///
/// ```js
/// const bundle = render_target_bundle(targetJson, JSON.stringify({
///   page: { size: { kind: "a4" }, orientation: "portrait", margin_mm: 10 },
///   include_scale_bar: true,
///   png_dpi: 300,
/// }));
/// ```
///
/// Returns `{ json_text, svg_text, png_bytes, dxf_text }`, where `png_bytes` is
/// a `Uint8Array` and the rest are strings. Throws when the target JSON is
/// invalid, or when the target does not fit the requested page.
///
/// **Scale bar ownership:** with `include_scale_bar` (the default) ringgrid
/// draws the bar into the SVG and PNG. A consumer that draws its own scale line
/// must pass `false`, or the print carries two. The DXF never carries a scale
/// bar or any other page furniture — it is board-frame millimeters for
/// fabrication — so there the consumer's own line is the only one.
#[wasm_bindgen(unchecked_return_type = "TargetBundle")]
pub fn render_target_bundle(target_json: &str, options_json: &str) -> Result<JsValue, JsError> {
    let target = TargetLayout::from_json_str(target_json)?;
    let options: ringgrid::TargetRenderOptions = parse_json(options_json, "options_json")?;
    let bundle = target.render_target_artifacts(&options)?;
    Ok(js_object([
        ("json_text", bundle.json_text.into()),
        ("svg_text", bundle.svg_text.into()),
        ("png_bytes", png_array(&bundle.png_bytes)),
        ("dxf_text", bundle.dxf_text.into()),
    ]))
}

#[wasm_bindgen(typescript_custom_section)]
const SCREEN_TARGET_BUNDLE_TS: &'static str = r#"
export interface ScreenTargetOptions {
    width_px: number;
    height_px: number;
    pixel_pitch_mm: number;
    marker_diameter_mm: number;
    margin_px?: number;
}
export interface ScreenTargetMetadata {
    screen: ScreenTargetOptions;
    board_origin_px: [number, number];
    rows: number;
    columns: number;
    marker_count: number;
    drawn_marker_diameter_mm: number;
    drawn_marker_diameter_px: number;
    code_band_width_px: number | null;
}
export interface ScreenTargetBundle {
    png_bytes: Uint8Array;
    json_text: string;
    metadata: ScreenTargetMetadata;
}
"#;

/// Fit and render the target template for a native grayscale screen.
///
/// Pass `ScreenTargetOptions` as JSON. The returned metadata uses native
/// pixel-center coordinates and `json_text` holds the fitted detector spec.
#[wasm_bindgen(unchecked_return_type = "ScreenTargetBundle")]
pub fn render_fitted_screen_target(
    target_json: &str,
    options_json: &str,
) -> Result<JsValue, JsError> {
    let target = TargetLayout::from_json_str(target_json)?;
    let options: ringgrid::ScreenTargetOptions = parse_json(options_json, "options_json")?;
    let bundle = target.render_fitted_screen_target(&options)?;
    let metadata = js_sys::JSON::parse(&to_json(&bundle.metadata)?).expect("serde_json output");
    Ok(js_object([
        ("png_bytes", png_array(&bundle.png_bytes)),
        ("json_text", bundle.json_text.into()),
        ("metadata", metadata),
    ]))
}

/// Printed page size of a target as a JSON `[width_mm, height_mm]` pair.
///
/// The companion to `render_target_bundle` for a "will this fit?" check
/// before rendering. Takes the same `options_json`.
#[wasm_bindgen]
pub fn target_page_size_mm(target_json: &str, options_json: &str) -> Result<String, JsError> {
    let target = TargetLayout::from_json_str(target_json)?;
    let options: ringgrid::TargetRenderOptions = parse_json(options_json, "options_json")?;
    to_json(&target.page_size_mm(&options)?)
}

/// Package version string.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

// ── Internal helpers ────────────────────────────────────────────────

fn origin_dots_of(place: bool) -> ringgrid::OriginDots {
    if place {
        ringgrid::OriginDots::Auto
    } else {
        ringgrid::OriginDots::None
    }
}

/// A plain JS object with the given properties.
fn js_object<const N: usize>(fields: [(&str, JsValue); N]) -> JsValue {
    let object = js_sys::Object::new();
    for (key, value) in fields {
        js_sys::Reflect::set(&object, &key.into(), &value).expect("a new object is extensible");
    }
    object.into()
}

/// PNG bytes cross as a `Uint8Array` rather than a JSON array, so binary data is
/// a single buffer copy — the same reason `heatmap_f32` returns a
/// `Float32Array`.
fn png_array(png: &[u8]) -> JsValue {
    js_sys::Uint8Array::from(png).into()
}

#[derive(serde::Serialize)]
struct ProposalPayload<'a> {
    image_size: [u32; 2],
    proposals: &'a [ringgrid::proposal::Proposal],
}

/// Combined payload for the diagnostics-returning detection entry points.
///
/// The slim [`ringgrid::DetectionResult`] and the opt-in
/// [`ringgrid::diagnostics::DetectionDiagnostics`] are nested under `result` and
/// `diagnostics`; `diagnostics.markers` aligns 1:1 with
/// `result.detected_markers`.
#[derive(serde::Serialize)]
struct DetectionWithDiagnostics {
    result: ringgrid::DetectionResult,
    diagnostics: ringgrid::diagnostics::DetectionDiagnostics,
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::ImageReader;
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn load_fixture_image() -> GrayImage {
        let decoded = ImageReader::open(repo_root().join("testdata/target_3_split_00.png"))
            .expect("open fixture image")
            .decode()
            .expect("decode fixture image");
        ringgrid::gray::from_image(decoded)
    }

    fn fixture_target_json() -> String {
        std::fs::read_to_string(repo_root().join("testdata/board_ringgrid.json"))
            .unwrap_or_else(|_| default_target_json())
    }

    fn gray_to_rgba(gray: &GrayImage) -> Vec<u8> {
        gray.pixels()
            .flat_map(|p| [p.0[0], p.0[0], p.0[0], 255])
            .collect()
    }

    // Native tests cover what does not throw; `JsError` aborts off-wasm, so
    // `tests/` checks the errors.

    // ── Group 1: Arguments ─────────────────────────────────────────

    #[test]
    fn gray_pixels_are_taken_over_not_copied() {
        let pixels = vec![7u8; 6];
        let buffer = pixels.as_ptr();
        let image = gray_image(pixels, 3, 2).unwrap();
        assert_eq!(image.dimensions(), (3, 2));
        assert_eq!(image.as_raw().as_ptr(), buffer);
    }

    #[test]
    fn buffers_that_do_not_fit_are_rejected() {
        for (len, width, height, message) in [
            (5, 2, 2, "5 bytes, expected 4"),
            (3, 2, 2, "3 bytes, expected 4"),
            (0, 0, 2, "image is empty"),
            (0, 2, 0, "image is empty"),
            (4, u32::MAX, u32::MAX, "4 bytes, expected"),
        ] {
            let error = gray_image(vec![0; len], width, height).unwrap_err();
            assert!(error.to_string().contains(message), "{error}");
        }
        let error = rgba_image(&[0; 8], 2, 2).unwrap_err();
        assert_eq!(error.to_string(), "pixel buffer has 8 bytes, expected 16");
        assert_eq!(rgba_image(&[255, 0, 0, 7], 1, 1).unwrap().into_raw(), [77]);
    }

    #[test]
    fn out_of_range_config_values_are_rejected() {
        let config = DetectConfig::from_target(TargetLayout::default_hex())
            .with_json_overlay(serde_json::json!({"advanced": {"decode": {"n_radial_rings": 0}}}))
            .unwrap();
        let error = checked_detector(config).unwrap_err();
        assert!(error.to_string().contains("n_radial_rings"), "{error}");
    }

    // ── Group 3: Targets ───────────────────────────────────────────

    #[test]
    fn default_target_json_roundtrip() {
        let json = default_target_json();
        let target = TargetLayout::from_json_str(&json).unwrap();
        let default = TargetLayout::default_hex();
        assert_eq!(target.name(), default.name());
        assert_eq!(target.n_cells(), default.n_cells());
        assert!((target.pitch_mm() - default.pitch_mm()).abs() < 1e-6);
    }

    // ── Group 4: Detection parity (grayscale) ──────────────────────

    #[test]
    fn detect_parity_grayscale() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        // Native detection
        let native_detector = ringgrid::Detector::new(target);
        let native_result = native_detector.detect(&img).unwrap();

        // WASM wrapper detection (returns JSON)
        let wasm_det = RinggridDetector::new(&target_json).unwrap();
        let json_str = wasm_det.detect(pixels, w, h).unwrap();
        let wasm_result: ringgrid::DetectionResult = serde_json::from_str(&json_str).unwrap();

        // Compare
        assert_eq!(
            wasm_result.detected_markers.len(),
            native_result.detected_markers.len(),
            "marker count mismatch"
        );
        assert_eq!(wasm_result.image_size, native_result.image_size);

        for (wm, nm) in wasm_result
            .detected_markers
            .iter()
            .zip(native_result.detected_markers.iter())
        {
            assert_eq!(wm.id, nm.id, "marker ID mismatch");
            // JSON roundtrip can introduce tiny f64 precision differences
            assert!(
                (wm.center[0] - nm.center[0]).abs() < 1e-10
                    && (wm.center[1] - nm.center[1]).abs() < 1e-10,
                "center mismatch for id {:?}: {:?} vs {:?}",
                nm.id,
                wm.center,
                nm.center
            );
            assert!(
                (wm.confidence - nm.confidence).abs() < 1e-6,
                "confidence mismatch for id {:?}",
                nm.id
            );
        }

        // Verify we actually detected something
        assert!(
            !native_result.detected_markers.is_empty(),
            "fixture should produce detections"
        );
    }

    // ── Group 5: Adaptive detection parity ─────────────────────────

    #[test]
    fn detect_adaptive_parity() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        let native_detector = ringgrid::Detector::with_config(
            DetectConfig::from_target(target).with_scale(ringgrid::ScaleMode::Adaptive {
                hint_diameter_px: None,
            }),
        );
        let native_result = native_detector.detect(&img).unwrap();

        // A partial config selects the scale mode; `detect` runs it.
        let wasm_det =
            RinggridDetector::with_config(&target_json, r#"{"scale": {"mode": "adaptive"}}"#)
                .unwrap();
        let json_str = wasm_det.detect(pixels, w, h).unwrap();
        let wasm_result: ringgrid::DetectionResult = serde_json::from_str(&json_str).unwrap();

        assert_eq!(
            wasm_result.detected_markers.len(),
            native_result.detected_markers.len(),
            "adaptive marker count mismatch"
        );
        assert_eq!(wasm_result.image_size, native_result.image_size);

        for (wm, nm) in wasm_result
            .detected_markers
            .iter()
            .zip(native_result.detected_markers.iter())
        {
            assert_eq!(wm.id, nm.id);
            assert!(
                (wm.center[0] - nm.center[0]).abs() < 1e-10
                    && (wm.center[1] - nm.center[1]).abs() < 1e-10,
                "center mismatch for id {:?}: {:?} vs {:?}",
                nm.id,
                wm.center,
                nm.center
            );
        }

        assert!(
            !native_result.detected_markers.is_empty(),
            "adaptive detection should find markers on fixture"
        );
    }

    // ── Group 6: Proposal parity ───────────────────────────────────

    #[test]
    fn propose_with_heatmap_parity() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        // Native
        let native_detector = ringgrid::Detector::new(target);
        let native_result = native_detector.propose_with_heatmap(&img).unwrap();

        // WASM wrapper
        let mut wasm_det = RinggridDetector::new(&target_json).unwrap();
        let json_str = wasm_det.propose_with_heatmap(pixels, w, h).unwrap();
        let payload: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Compare proposal count
        let wasm_proposals = payload["proposals"].as_array().unwrap();
        assert_eq!(
            wasm_proposals.len(),
            native_result.proposals.len(),
            "proposal count mismatch"
        );

        // Compare image_size
        let wasm_size: [u32; 2] = serde_json::from_value(payload["image_size"].clone()).unwrap();
        assert_eq!(wasm_size, native_result.image_size);

        // Compare cached heatmap
        let cached = wasm_det.last_heatmap.as_ref().unwrap();
        assert_eq!(
            cached.len(),
            native_result.heatmap.len(),
            "heatmap length mismatch"
        );
        for (i, (w_val, n_val)) in cached.iter().zip(native_result.heatmap.iter()).enumerate() {
            assert!(
                (w_val - n_val).abs() < 1e-6,
                "heatmap mismatch at index {i}: {w_val} vs {n_val}"
            );
        }

        assert!(
            !native_result.proposals.is_empty(),
            "fixture should produce proposals"
        );
    }

    // ── Group 7: Heatmap state ─────────────────────────────────────

    #[test]
    fn heatmap_state_lifecycle() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        let mut det = RinggridDetector::new(&target_json).unwrap();

        // Before any proposal call
        assert!(det.last_heatmap.is_none());
        assert_eq!(det.last_heatmap_size, [0, 0]);

        // After proposal call
        det.propose_with_heatmap(pixels, w, h).unwrap();
        assert!(det.last_heatmap.is_some());
        assert_eq!(det.last_heatmap_size, [w, h]);
        assert_eq!(det.last_heatmap.as_ref().unwrap().len(), (w * h) as usize);
    }

    // ── Group 8: RGBA detection parity ─────────────────────────────

    #[test]
    fn detect_rgba_matches_grayscale() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let (w, h) = (img.width(), img.height());
        let gray_pixels = img.as_raw();
        let rgba_pixels = gray_to_rgba(&img);

        let det = RinggridDetector::new(&target_json).unwrap();

        let gray_json = det.detect(gray_pixels.clone(), w, h).unwrap();
        let rgba_json = det.detect_rgba(&rgba_pixels, w, h).unwrap();

        let gray_result: ringgrid::DetectionResult = serde_json::from_str(&gray_json).unwrap();
        let rgba_result: ringgrid::DetectionResult = serde_json::from_str(&rgba_json).unwrap();

        // When R=G=B=v, BT.601 gives: (77+150+29)*v + 128 >> 8 = (256*v+128)>>8 = v
        // So RGBA and grayscale paths should produce identical results
        assert_eq!(
            gray_result.detected_markers.len(),
            rgba_result.detected_markers.len(),
            "RGBA vs gray marker count mismatch"
        );

        for (gm, rm) in gray_result
            .detected_markers
            .iter()
            .zip(rgba_result.detected_markers.iter())
        {
            assert_eq!(gm.id, rm.id);
            assert_eq!(gm.center, rm.center);
        }
    }

    // ── Group 9: Constructors and version ──────────────────────────

    #[test]
    fn constructor_new_detects_markers() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let det = RinggridDetector::new(&target_json).unwrap();
        let json = det
            .detect(img.as_raw().clone(), img.width(), img.height())
            .unwrap();
        let result: ringgrid::DetectionResult = serde_json::from_str(&json).unwrap();
        assert!(!result.detected_markers.is_empty());
    }

    #[test]
    fn fixed_scale_config_detects_markers() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let det = RinggridDetector::with_config(
            &target_json,
            r#"{"scale": {"mode": "fixed", "diameter_min_px": 10.0, "diameter_max_px": 50.0}}"#,
        )
        .unwrap();
        let json = det
            .detect(img.as_raw().clone(), img.width(), img.height())
            .unwrap();
        let result: ringgrid::DetectionResult = serde_json::from_str(&json).unwrap();
        assert!(!result.detected_markers.is_empty());
    }

    #[test]
    fn partial_config_keeps_the_target_defaults() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let det = RinggridDetector::with_config(
            &target_json,
            r#"{"scale": {"mode": "fixed", "diameter_min_px": 30.0, "diameter_max_px": 30.0}}"#,
        )
        .unwrap();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let expected = DetectConfig::from_target(target)
            .with_scale(ringgrid::ScaleMode::fixed_diameter_px(30.0));
        assert_eq!(det.config_json().unwrap(), to_json(&expected).unwrap());
        let json = det
            .detect(img.as_raw().clone(), img.width(), img.height())
            .unwrap();
        let result: ringgrid::DetectionResult = serde_json::from_str(&json).unwrap();
        assert!(!result.detected_markers.is_empty());
    }

    #[test]
    fn version_matches_cargo_pkg() {
        assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    }

    // ── Group 10: Config roundtrip ────────────────────────────────

    #[test]
    fn config_json_roundtrip() {
        let target_json = fixture_target_json();
        let det1 = RinggridDetector::new(&target_json).unwrap();
        let config_json = det1.config_json().unwrap();

        // Reconstruct from the dumped config
        let det2 = RinggridDetector::with_config(&target_json, &config_json).unwrap();
        let config_json2 = det2.config_json().unwrap();

        // JSON roundtrip should be stable
        let v1: serde_json::Value = serde_json::from_str(&config_json).unwrap();
        let v2: serde_json::Value = serde_json::from_str(&config_json2).unwrap();
        assert_eq!(v1, v2, "config JSON roundtrip mismatch");
    }

    #[test]
    fn update_config_applies_overlay() {
        let target_json = fixture_target_json();
        let mut det = RinggridDetector::new(&target_json).unwrap();

        // Verify completion is enabled by default. Stage tuning nests under "advanced".
        let cfg: serde_json::Value = serde_json::from_str(&det.config_json().unwrap()).unwrap();
        assert_eq!(cfg["advanced"]["completion"]["enable"], true);

        // Disable completion via overlay (nested under "advanced").
        det.update_config(r#"{"advanced": {"completion": {"enable": false}}}"#)
            .unwrap();

        let cfg2: serde_json::Value = serde_json::from_str(&det.config_json().unwrap()).unwrap();
        assert_eq!(cfg2["advanced"]["completion"]["enable"], false);
    }

    #[test]
    fn update_config_merges_nested_completion_overlay() {
        let target_json = fixture_target_json();
        let mut det = RinggridDetector::new(&target_json).unwrap();

        det.update_config(
            r#"{"advanced": {"completion": {"require_perfect_decode": true, "max_attempts": 17}}}"#,
        )
        .unwrap();
        det.update_config(r#"{"advanced": {"completion": {"enable": false}}}"#)
            .unwrap();

        let cfg: serde_json::Value = serde_json::from_str(&det.config_json().unwrap()).unwrap();
        assert_eq!(cfg["advanced"]["completion"]["enable"], false);
        assert_eq!(
            cfg["advanced"]["completion"]["require_perfect_decode"],
            true
        );
        assert_eq!(
            cfg["advanced"]["completion"]["max_attempts"].as_u64(),
            Some(17)
        );
    }

    #[test]
    fn default_config_json_parses() {
        let target_json = fixture_target_json();
        let config_str = default_config_json(&target_json).unwrap();
        let value: serde_json::Value = serde_json::from_str(&config_str).unwrap();
        // Stage tuning nests under "advanced" in the new schema.
        assert!(value.get("advanced").is_some());
        let _: ringgrid::DetectConfig = serde_json::from_value(value).unwrap();
    }

    // ── Group 11: Multiscale detection parity ─────────────────────

    #[test]
    fn detect_multiscale_parity() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        let tiers = ringgrid::ScaleTiers::two_tier_standard();
        let tiers_json = scale_tiers_two_tier_standard_json();
        let overlay = format!(r#"{{"scale": {{"mode": "tiers", "tiers": {tiers_json}}}}}"#);

        // Native
        let native_detector = ringgrid::Detector::with_config(
            DetectConfig::from_target(target).with_scale(ringgrid::ScaleMode::Tiers { tiers }),
        );
        let native_result = native_detector.detect(&img).unwrap();

        // WASM wrapper: the preset JSON plugs into the config's tiers mode.
        let mut wasm_det = RinggridDetector::new(&target_json).unwrap();
        wasm_det.update_config(&overlay).unwrap();
        let json_str = wasm_det.detect(pixels, w, h).unwrap();
        let wasm_result: ringgrid::DetectionResult = serde_json::from_str(&json_str).unwrap();

        assert_eq!(
            wasm_result.detected_markers.len(),
            native_result.detected_markers.len(),
            "multiscale marker count mismatch"
        );

        for (wm, nm) in wasm_result
            .detected_markers
            .iter()
            .zip(native_result.detected_markers.iter())
        {
            assert_eq!(wm.id, nm.id, "marker ID mismatch");
            assert!(
                (wm.center[0] - nm.center[0]).abs() < 1e-10
                    && (wm.center[1] - nm.center[1]).abs() < 1e-10,
                "center mismatch for id {:?}",
                nm.id
            );
        }
    }

    // ── Group 12: Adaptive with hint parity ───────────────────────

    #[test]
    fn detect_adaptive_with_hint_parity() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let target = TargetLayout::from_json_str(&target_json).unwrap();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        let native_detector = ringgrid::Detector::with_config(
            DetectConfig::from_target(target).with_scale(ringgrid::ScaleMode::Adaptive {
                hint_diameter_px: Some(30.0),
            }),
        );
        let native_result = native_detector.detect(&img).unwrap();

        let wasm_det = RinggridDetector::with_config(
            &target_json,
            r#"{"scale": {"mode": "adaptive", "hint_diameter_px": 30.0}}"#,
        )
        .unwrap();
        let json_str = wasm_det.detect(pixels, w, h).unwrap();
        let wasm_result: ringgrid::DetectionResult = serde_json::from_str(&json_str).unwrap();

        assert_eq!(
            wasm_result.detected_markers.len(),
            native_result.detected_markers.len(),
            "adaptive-with-hint marker count mismatch"
        );

        for (wm, nm) in wasm_result
            .detected_markers
            .iter()
            .zip(native_result.detected_markers.iter())
        {
            assert_eq!(wm.id, nm.id);
            assert!(
                (wm.center[0] - nm.center[0]).abs() < 1e-10
                    && (wm.center[1] - nm.center[1]).abs() < 1e-10,
                "center mismatch for id {:?}",
                nm.id
            );
        }
    }

    // ── Group 13: Scale tier presets ──────────────────────────────

    #[test]
    fn scale_tier_presets_roundtrip() {
        let four = scale_tiers_four_tier_wide_json();
        let two = scale_tiers_two_tier_standard_json();

        let four_parsed: ringgrid::ScaleTiers = serde_json::from_str(&four).unwrap();
        let two_parsed: ringgrid::ScaleTiers = serde_json::from_str(&two).unwrap();

        assert_eq!(four_parsed, ringgrid::ScaleTiers::four_tier_wide());
        assert_eq!(two_parsed, ringgrid::ScaleTiers::two_tier_standard());
    }

    // ── Group 14: Diagnostics-returning detection ──────────────────

    #[test]
    fn detect_with_diagnostics_matches_detect_and_is_aligned() {
        let img = load_fixture_image();
        let target_json = fixture_target_json();
        let (w, h) = (img.width(), img.height());
        let pixels = img.as_raw().clone();

        let det = RinggridDetector::new(&target_json).unwrap();

        let lens = lens_json();
        let slim = det.detect(pixels.clone(), w, h).unwrap();
        let mapped = det.detect_with_mapper(pixels.clone(), w, h, &lens).unwrap();
        for (lens, expected) in [(None, slim), (Some(lens), mapped)] {
            let combined = det
                .detect_with_diagnostics(pixels.clone(), w, h, lens)
                .unwrap();
            let combined: serde_json::Value = serde_json::from_str(&combined).unwrap();
            let expected: serde_json::Value = serde_json::from_str(&expected).unwrap();
            assert_eq!(combined["result"], expected);
            let markers = expected["detected_markers"].as_array().unwrap().len();
            assert!(markers > 0);
            let diagnostics = combined["diagnostics"]["markers"].as_array().unwrap();
            assert_eq!(diagnostics.len(), markers);
        }
    }

    // ── Group 15: Lens models ──────────────────────────────────────

    /// A weak lens centred on the fixture image.
    fn lens_json() -> String {
        r#"{"kind": "camera",
            "intrinsics": {"fx": 900.0, "fy": 900.0, "cx": 360.0, "cy": 270.0},
            "distortion": {"k1": -0.02}}"#
            .to_string()
    }

    #[test]
    fn detect_with_mapper_parity() {
        let img = load_fixture_image();
        let (w, h) = img.dimensions();
        let target_json = fixture_target_json();
        let lens: LensModel = serde_json::from_str(&lens_json()).unwrap();
        let native = Detector::new(TargetLayout::from_json_str(&target_json).unwrap())
            .detect_with_mapper(&img, &lens)
            .unwrap();
        assert!(native.detected_markers[0].center_mapped.is_some());

        let det = RinggridDetector::new(&target_json).unwrap();
        let expected = to_json(&native).unwrap();
        let gray = det.detect_with_mapper(img.as_raw().clone(), w, h, &lens_json());
        assert_eq!(gray.unwrap(), expected);
        let rgba = det.detect_with_mapper_rgba(&gray_to_rgba(&img), w, h, &lens_json());
        assert_eq!(rgba.unwrap(), expected);
    }
}

#[cfg(test)]
mod target_render_tests {
    use ringgrid::{PageSize, PageSpec, TargetLayout, TargetRenderOptions};

    /// The wrapper must hand JS exactly what the library produces. `JsValue`
    /// aborts off-wasm, so this checks the layer underneath the marshalling —
    /// option parsing and the library call — which is where drift would appear.
    #[test]
    fn options_json_round_trips_into_the_library_options() {
        let parsed: TargetRenderOptions = serde_json::from_str(
            r#"{"page":{"size":{"kind":"a4"},"orientation":"landscape","margin_mm":10.0},
                "include_scale_bar":false,"png_dpi":150.0}"#,
        )
        .expect("options parse");
        assert_eq!(
            parsed,
            TargetRenderOptions::default()
                .with_page(
                    PageSpec::new(PageSize::A4)
                        .with_orientation(ringgrid::PageOrientation::Landscape)
                        .with_margin_mm(10.0)
                )
                .with_scale_bar(false)
                .with_png_dpi(150.0)
        );
    }

    #[test]
    fn empty_options_json_is_the_default() {
        let parsed: TargetRenderOptions = serde_json::from_str("{}").expect("defaults");
        assert_eq!(parsed, TargetRenderOptions::default());
    }

    #[test]
    fn bundle_fields_match_the_individual_renderers() {
        let target = TargetLayout::default_hex();
        let options = TargetRenderOptions::default().with_png_dpi(96.0);
        let bundle = target
            .render_target_artifacts(&options)
            .expect("render bundle");

        assert_eq!(bundle.svg_text, target.render_target_svg(&options).unwrap());
        assert_eq!(bundle.dxf_text, target.render_target_dxf());
        assert!(bundle.png_bytes.starts_with(b"\x89PNG"));
    }

    #[test]
    fn target_constructors_produce_loadable_specs() {
        for json in [
            super::default_target_json(),
            super::rect_24x24_target_json(),
            super::coded_hex_target_json(8.0, 5, 5, 4.8, 3.2, 1.152, None).expect("coded hex"),
            super::coded_rect_target_json(14.0, 5, 5, 4.8, 3.2, 1.152, None).expect("coded rect"),
            super::coded_rect_target_json(14.0, 40, 40, 4.8, 3.2, 1.152, Some(2))
                .expect("sparse coded rect"),
            super::plain_hex_target_json(8.0, 5, 5, 4.8, 3.2, true).expect("plain hex"),
            super::plain_rect_target_json(14.0, 5, 5, 5.6, 2.8, false).expect("plain rect"),
        ] {
            let target = TargetLayout::from_json_str(&json).expect("spec loads");
            assert!(target.n_cells() > 0);
        }
    }

    #[test]
    fn coded_constructors_apply_the_code_period_before_validation() {
        let rect = |rows, period| {
            let lattice = ringgrid::LatticeGeometry::Rect(ringgrid::RectGeometry {
                rows,
                cols: rows,
                pitch_mm: 14.0,
            });
            super::coded_target(lattice, 4.8, 3.2, 1.152, period)
        };
        // 40 x 40 = 1600 cells exceed the 893-word codebook; period 2 codes 400.
        assert!(rect(40, None).unwrap_err().contains("1600 coded cells"));
        let sparse = rect(40, Some(2)).expect("sparse");
        assert_eq!(sparse.n_coded_cells(), 400);
        assert!(rect(20, Some(0)).unwrap_err().contains("at least 1"));
        // `None` and `Some(1)` are the fully coded target of the scalar constructor.
        assert_eq!(
            rect(20, Some(1)).unwrap().to_json_string(),
            TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)
                .unwrap()
                .to_json_string()
        );
    }

    #[test]
    fn canonical_spec_is_idempotent() {
        let once = super::canonical_target_spec_json(&super::default_target_json()).expect("once");
        let twice = super::canonical_target_spec_json(&once).expect("twice");
        assert_eq!(once, twice);
    }
}
