use image::GrayImage;
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use ringgrid::TargetRenderOptions;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum MapperSpec {
    Camera {
        intrinsics: ringgrid::CameraIntrinsics,
        distortion: ringgrid::RadialTangentialDistortion,
    },
    Division {
        lambda: f64,
        cx: f64,
        cy: f64,
    },
}

#[derive(Serialize)]
struct ProposalResultPayload {
    image_size: [u32; 2],
    proposals: Vec<ringgrid::proposal::Proposal>,
}

/// Combined payload for the diagnostics-returning detection entry points.
///
/// The slim [`ringgrid::DetectionResult`] and the opt-in
/// [`ringgrid::diagnostics::DetectionDiagnostics`] are nested under `result` and
/// `diagnostics`; `diagnostics.markers` aligns 1:1 with
/// `result.detected_markers`.
#[derive(Serialize)]
struct DetectionWithDiagnostics {
    result: ringgrid::DetectionResult,
    diagnostics: ringgrid::diagnostics::DetectionDiagnostics,
}

fn py_value_error<E: std::fmt::Display>(err: E) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn py_target_generation_error(err: ringgrid::TargetGenerationError) -> PyErr {
    match err {
        // Every bad-input case, page placement included, is a ValueError.
        ringgrid::TargetGenerationError::InvalidMargin { .. }
        | ringgrid::TargetGenerationError::InvalidDpi { .. }
        | ringgrid::TargetGenerationError::InvalidPageSize { .. }
        | ringgrid::TargetGenerationError::EmptyPrintableArea { .. }
        | ringgrid::TargetGenerationError::ContentExceedsPage { .. } => {
            PyValueError::new_err(err.to_string())
        }
        ringgrid::TargetGenerationError::Io(io) => PyOSError::new_err(io.to_string()),
        // Encoding failures, and any variant a later release adds.
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

/// Parse a target spec (compositional `ringgrid.target.v6`).
fn target_from_spec_json(spec_json: &str) -> PyResult<ringgrid::TargetLayout> {
    ringgrid::TargetLayout::from_json_str(spec_json).map_err(py_value_error)
}

/// Reconstitute a [`ringgrid::DetectConfig`] from its JSON representation,
/// attaching `target` and re-deriving the target-coupled / scale-coupled fields.
fn config_from_json(
    target: ringgrid::TargetLayout,
    config_json: &serde_json::Value,
) -> PyResult<ringgrid::DetectConfig> {
    let config: ringgrid::DetectConfig =
        serde_json::from_value(config_json.clone()).map_err(py_value_error)?;
    Ok(config.with_target(target))
}

fn parse_overlay_object(overlay_json: &str) -> PyResult<serde_json::Value> {
    let overlay =
        serde_json::from_str::<serde_json::Value>(overlay_json).map_err(py_value_error)?;
    match overlay {
        obj @ serde_json::Value::Object(_) => Ok(obj),
        _ => Err(PyValueError::new_err(
            "config overlay must be a JSON object",
        )),
    }
}

/// Apply a partial config overlay onto `config`.
///
/// The overlay is a (possibly partial) [`ringgrid::DetectConfig`] JSON object;
/// stage tuning nests under `"advanced"`. It is recursively merged onto the
/// current config's JSON form so that a deeply nested partial section (e.g.
/// `{"advanced": {"completion": {"enable": false}}}`) overrides only the named
/// leaves. After the merge the config is deserialized and the target is
/// re-attached, which re-derives all target- and scale-coupled fields.
fn apply_overlay_json(config: &mut ringgrid::DetectConfig, overlay_json: &str) -> PyResult<()> {
    let overlay = parse_overlay_object(overlay_json)?;
    *config = config.with_json_overlay(overlay).map_err(py_value_error)?;
    Ok(())
}

fn detector_from_json(board_spec_json: &str, config_json: &str) -> PyResult<ringgrid::Detector> {
    let target = target_from_spec_json(board_spec_json)?;
    let config_value =
        serde_json::from_str::<serde_json::Value>(config_json).map_err(py_value_error)?;
    let config = config_from_json(target, &config_value)?;
    Ok(ringgrid::Detector::with_config(config))
}

/// The mapper a `MapperSpec` describes.
fn core_mapper(mapper_spec: &MapperSpec) -> Box<dyn ringgrid::PixelMapper> {
    match *mapper_spec {
        MapperSpec::Camera {
            intrinsics,
            distortion,
        } => Box::new(ringgrid::CameraModel {
            intrinsics,
            distortion,
        }),
        MapperSpec::Division { lambda, cx, cy } => {
            Box::new(ringgrid::DivisionModel::new(lambda, cx, cy))
        }
    }
}

fn parse_mapper(mapper_json: Option<&str>) -> PyResult<Option<MapperSpec>> {
    mapper_json
        .map(|json| serde_json::from_str::<MapperSpec>(json).map_err(py_value_error))
        .transpose()
}

/// `Detector::detect` or, with a mapper, `Detector::detect_with_mapper`, as
/// result JSON.
fn detect_json(
    detector: &ringgrid::Detector,
    gray: &GrayImage,
    mapper: Option<&MapperSpec>,
) -> PyResult<String> {
    let result = match mapper {
        None => detector.detect(gray),
        Some(spec) => detector.detect_with_mapper(gray, core_mapper(spec).as_ref()),
    }
    .map_err(py_value_error)?;
    serde_json::to_string(&result).map_err(py_value_error)
}

/// `Detector::detect_with_diagnostics` as `{"result": ..., "diagnostics": ...}` JSON.
fn detect_with_diagnostics_json(
    detector: &ringgrid::Detector,
    gray: &GrayImage,
    mapper: Option<&MapperSpec>,
) -> PyResult<String> {
    let mapper = mapper.map(core_mapper);
    let (result, diagnostics) = detector
        .detect_with_diagnostics(gray, mapper.as_deref())
        .map_err(py_value_error)?;
    serde_json::to_string(&DetectionWithDiagnostics {
        result,
        diagnostics,
    })
    .map_err(py_value_error)
}

fn validate_nominal_diameter_hint(nominal_diameter_px: Option<f32>) -> PyResult<Option<f32>> {
    if let Some(diameter_px) = nominal_diameter_px
        && (!diameter_px.is_finite() || diameter_px <= 0.0)
    {
        return Err(PyValueError::new_err(
            "nominal_diameter_px must be finite and > 0 when provided",
        ));
    }
    Ok(nominal_diameter_px)
}

/// Canonical serde JSON of a tier set (`[{"prior": {...}}, ...]`), the form
/// `DetectConfig.scale` carries under `{"mode": "tiers", "tiers": ...}`.
fn scale_tiers_json(tiers: &ringgrid::ScaleTiers) -> PyResult<String> {
    serde_json::to_string(tiers).map_err(py_value_error)
}

/// Run `op` on the image at `path`, decoding it and running `op` with the GIL
/// released so other Python threads (and other detections) run meanwhile.
fn on_path<T: Send>(
    py: Python<'_>,
    path: &str,
    op: impl FnOnce(&GrayImage) -> PyResult<T> + Send,
) -> PyResult<T> {
    py.detach(|| op(&load_gray_image(path)?))
}

/// Run `op` on a NumPy image: the pixels are copied while the GIL is held,
/// then `op` runs with it released.
fn on_array<T: Send>(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, u8>,
    op: impl FnOnce(&GrayImage) -> PyResult<T> + Send,
) -> PyResult<T> {
    let gray = gray_image_from_array(image)?;
    py.detach(|| op(&gray))
}

fn parse_proposal_config(
    config_json: Option<&str>,
) -> PyResult<ringgrid::proposal::ProposalConfig> {
    match config_json {
        Some(config_json) => serde_json::from_str(config_json).map_err(py_value_error),
        None => Ok(ringgrid::proposal::ProposalConfig::default()),
    }
}

fn parse_marker_scale(marker_scale_json: &str) -> PyResult<ringgrid::MarkerScalePrior> {
    serde_json::from_str(marker_scale_json).map_err(py_value_error)
}

fn load_gray_image(path: &str) -> PyResult<GrayImage> {
    image::open(path)
        .map(|img| img.to_luma8())
        .map_err(|e| py_value_error(format!("failed to open image '{path}': {e}")))
}

fn rgb_to_luma_u8(r: u8, g: u8, b: u8) -> u8 {
    let y = 77u32 * r as u32 + 150u32 * g as u32 + 29u32 * b as u32 + 128u32;
    (y >> 8) as u8
}

fn gray_image_from_array(array: PyReadonlyArrayDyn<'_, u8>) -> PyResult<GrayImage> {
    let shape = array.shape();
    let view = array.as_array();

    match shape {
        [h, w] => {
            let mut out = Vec::with_capacity(h.saturating_mul(*w));
            for y in 0..*h {
                for x in 0..*w {
                    out.push(view[[y, x]]);
                }
            }
            GrayImage::from_raw(*w as u32, *h as u32, out)
                .ok_or_else(|| PyRuntimeError::new_err("failed to build grayscale image"))
        }
        [h, w, c] => {
            if *c != 3 && *c != 4 {
                return Err(PyTypeError::new_err(
                    "expected image array with shape (H, W) or (H, W, 3|4)",
                ));
            }
            let mut out = Vec::with_capacity(h.saturating_mul(*w));
            for y in 0..*h {
                for x in 0..*w {
                    let r = view[[y, x, 0]];
                    let g = view[[y, x, 1]];
                    let b = view[[y, x, 2]];
                    out.push(rgb_to_luma_u8(r, g, b));
                }
            }
            GrayImage::from_raw(*w as u32, *h as u32, out)
                .ok_or_else(|| PyRuntimeError::new_err("failed to build grayscale image"))
        }
        _ => Err(PyTypeError::new_err(
            "expected image array with shape (H, W) or (H, W, 3|4)",
        )),
    }
}

fn proposal_json(proposals: &[ringgrid::proposal::Proposal]) -> PyResult<String> {
    serde_json::to_string(proposals).map_err(py_value_error)
}

fn proposal_result_payload<'py>(
    py: Python<'py>,
    result: ringgrid::proposal::ProposalResult,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let ringgrid::proposal::ProposalResult {
        image_size,
        proposals,
        heatmap,
    } = result;
    let [width, height] = image_size;
    let payload_json = serde_json::to_string(&ProposalResultPayload {
        image_size,
        proposals,
    })
    .map_err(py_value_error)?;
    let accumulator = Array2::from_shape_vec((height as usize, width as usize), heatmap)
        .expect("proposal accumulator shape matches image size");
    let accumulator = accumulator.into_pyarray(py).unbind();
    Ok((payload_json, accumulator))
}

#[pyclass(module = "ringgrid._ringgrid")]
struct DetectConfigCore {
    config: ringgrid::DetectConfig,
}

#[pymethods]
impl DetectConfigCore {
    #[new]
    fn new(board_spec_json: String) -> PyResult<Self> {
        let target = target_from_spec_json(&board_spec_json)?;
        let config = ringgrid::DetectConfig::from_target(target);
        Ok(Self { config })
    }

    fn dump_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.config).map_err(py_value_error)
    }

    fn apply_overlay_json(&mut self, overlay_json: &str) -> PyResult<()> {
        apply_overlay_json(&mut self.config, overlay_json)
    }
}

/// A native detector. Every method that runs detection or the proposal stage
/// releases the GIL while it works.
#[pyclass(module = "ringgrid._ringgrid", frozen)]
struct DetectorCore {
    detector: ringgrid::Detector,
}

#[pymethods]
impl DetectorCore {
    #[new]
    fn new(board_spec_json: &str, config_json: &str) -> PyResult<Self> {
        Ok(Self {
            detector: detector_from_json(board_spec_json, config_json)?,
        })
    }

    #[pyo3(signature = (image_path, mapper_json=None))]
    fn detect_path(
        &self,
        py: Python<'_>,
        image_path: &str,
        mapper_json: Option<&str>,
    ) -> PyResult<String> {
        let mapper = parse_mapper(mapper_json)?;
        on_path(py, image_path, |gray| {
            detect_json(&self.detector, gray, mapper.as_ref())
        })
    }

    #[pyo3(signature = (image, mapper_json=None))]
    fn detect_array(
        &self,
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, u8>,
        mapper_json: Option<&str>,
    ) -> PyResult<String> {
        let mapper = parse_mapper(mapper_json)?;
        on_array(py, image, |gray| {
            detect_json(&self.detector, gray, mapper.as_ref())
        })
    }

    #[pyo3(signature = (image_path, mapper_json=None))]
    fn detect_with_diagnostics_path(
        &self,
        py: Python<'_>,
        image_path: &str,
        mapper_json: Option<&str>,
    ) -> PyResult<String> {
        let mapper = parse_mapper(mapper_json)?;
        on_path(py, image_path, |gray| {
            detect_with_diagnostics_json(&self.detector, gray, mapper.as_ref())
        })
    }

    #[pyo3(signature = (image, mapper_json=None))]
    fn detect_with_diagnostics_array(
        &self,
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, u8>,
        mapper_json: Option<&str>,
    ) -> PyResult<String> {
        let mapper = parse_mapper(mapper_json)?;
        on_array(py, image, |gray| {
            detect_with_diagnostics_json(&self.detector, gray, mapper.as_ref())
        })
    }

    fn propose_path(&self, py: Python<'_>, image_path: &str) -> PyResult<String> {
        on_path(py, image_path, |gray| {
            proposal_json(&self.detector.propose(gray))
        })
    }

    fn propose_array(&self, py: Python<'_>, image: PyReadonlyArrayDyn<'_, u8>) -> PyResult<String> {
        on_array(py, image, |gray| {
            proposal_json(&self.detector.propose(gray))
        })
    }

    fn propose_with_heatmap_path(
        &self,
        py: Python<'_>,
        image_path: &str,
    ) -> PyResult<(String, Py<PyArray2<f32>>)> {
        let result = on_path(py, image_path, |gray| {
            Ok(self.detector.propose_with_heatmap(gray))
        })?;
        proposal_result_payload(py, result)
    }

    fn propose_with_heatmap_array(
        &self,
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, u8>,
    ) -> PyResult<(String, Py<PyArray2<f32>>)> {
        let result = on_array(py, image, |gray| {
            Ok(self.detector.propose_with_heatmap(gray))
        })?;
        proposal_result_payload(py, result)
    }

    #[pyo3(signature = (image_path, nominal_diameter_px=None))]
    fn adaptive_tiers_path(
        &self,
        py: Python<'_>,
        image_path: &str,
        nominal_diameter_px: Option<f32>,
    ) -> PyResult<String> {
        let hint = validate_nominal_diameter_hint(nominal_diameter_px)?;
        on_path(py, image_path, |gray| {
            scale_tiers_json(&self.detector.adaptive_tiers(gray, hint))
        })
    }

    #[pyo3(signature = (image, nominal_diameter_px=None))]
    fn adaptive_tiers_array(
        &self,
        py: Python<'_>,
        image: PyReadonlyArrayDyn<'_, u8>,
        nominal_diameter_px: Option<f32>,
    ) -> PyResult<String> {
        let hint = validate_nominal_diameter_hint(nominal_diameter_px)?;
        on_array(py, image, |gray| {
            scale_tiers_json(&self.detector.adaptive_tiers(gray, hint))
        })
    }
}

#[pyfunction]
fn package_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Canonical `ringgrid.target.v6` JSON for a named [`ringgrid::TargetLayout`]
/// preset. Presets are the single source of truth for their geometry — the
/// typed Python `TargetLayout` constructors read this JSON rather than
/// duplicating constants.
#[pyfunction]
fn target_preset_json(name: &str) -> PyResult<String> {
    let target = match name {
        "default_hex" => ringgrid::TargetLayout::default_hex(),
        "rect_24x24" => ringgrid::TargetLayout::rect_24x24(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown target preset '{other}' (expected 'default_hex' or 'rect_24x24')"
            )));
        }
    };
    Ok(target.to_json_string())
}

fn code_period(code_period: u32) -> PyResult<std::num::NonZeroU32> {
    std::num::NonZeroU32::new(code_period)
        .ok_or_else(|| PyValueError::new_err("code_period must be at least 1"))
}

/// A coded target built from a lattice, ring geometry and code period
/// (mirrors [`ringgrid::TargetLayout::coded`]). The period applies before
/// validation, so a board too large to code fully can be built sparse.
fn coded_target_json(
    lattice: ringgrid::LatticeGeometry,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    period: u32,
) -> PyResult<String> {
    let ring = ringgrid::RingGeometry {
        outer_radius_mm,
        inner_radius_mm,
    };
    let spec = ringgrid::CodedRingSpec::new(ring_width_mm).with_code_period(code_period(period)?);
    ringgrid::TargetLayout::coded(lattice, ring, spec)
        .map(|target| target.to_json_string())
        .map_err(py_value_error)
}

/// Canonical `ringgrid.target.v6` JSON for a 16-sector coded hex target built
/// from direct geometry arguments (mirrors [`ringgrid::TargetLayout::coded_hex`],
/// with a code period).
#[pyfunction]
#[pyo3(signature = (
    pitch_mm,
    rows,
    long_row_cols,
    outer_radius_mm,
    inner_radius_mm,
    ring_width_mm,
    code_period=1
))]
fn coded_hex_target_json(
    pitch_mm: f32,
    rows: usize,
    long_row_cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    code_period: u32,
) -> PyResult<String> {
    let lattice = ringgrid::LatticeGeometry::Hex(ringgrid::HexGeometry {
        rows,
        long_row_cols,
        pitch_mm,
    });
    coded_target_json(
        lattice,
        outer_radius_mm,
        inner_radius_mm,
        ring_width_mm,
        code_period,
    )
}

/// Canonical `ringgrid.target.v6` JSON for a 16-sector coded rect target built
/// from direct geometry arguments (mirrors [`ringgrid::TargetLayout::coded_rect`],
/// with a code period).
#[pyfunction]
#[pyo3(signature = (
    pitch_mm,
    rows,
    cols,
    outer_radius_mm,
    inner_radius_mm,
    ring_width_mm,
    code_period=1
))]
fn coded_rect_target_json(
    pitch_mm: f32,
    rows: usize,
    cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    ring_width_mm: f32,
    code_period: u32,
) -> PyResult<String> {
    let lattice = ringgrid::LatticeGeometry::Rect(ringgrid::RectGeometry {
        rows,
        cols,
        pitch_mm,
    });
    coded_target_json(
        lattice,
        outer_radius_mm,
        inner_radius_mm,
        ring_width_mm,
        code_period,
    )
}

/// A coded target spec re-coded with `code_period`, as canonical v6 JSON
/// (mirrors [`ringgrid::TargetLayout::with_code_period`]). A plain target, or
/// a re-coded target that no longer validates, is a `ValueError`.
#[pyfunction]
fn target_with_code_period_json(spec_json: &str, code_period: u32) -> PyResult<String> {
    target_from_spec_json(spec_json)?
        .with_code_period(self::code_period(code_period)?)
        .map(|target| target.to_json_string())
        .map_err(py_value_error)
}

/// Canonical `ringgrid.target.v6` JSON for a plain hex target built from direct
/// geometry arguments (mirrors [`ringgrid::TargetLayout::plain_hex`]).
///
/// `dots` selects auto-placed origin fiducials — the placement math (lattice
/// gaps + rotational-symmetry validation) lives in the native library, so
/// Python callers never hand-author dot coordinates.
#[pyfunction]
#[pyo3(signature = (pitch_mm, rows, long_row_cols, outer_radius_mm, inner_radius_mm, dots=true))]
fn plain_hex_target_json(
    pitch_mm: f32,
    rows: usize,
    long_row_cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    dots: bool,
) -> PyResult<String> {
    let target = ringgrid::TargetLayout::plain_hex(
        pitch_mm,
        rows,
        long_row_cols,
        outer_radius_mm,
        inner_radius_mm,
        origin_dots(dots),
    )
    .map_err(py_value_error)?;
    Ok(target.to_json_string())
}

/// Canonical `ringgrid.target.v6` JSON for a plain rect target built from direct
/// geometry arguments (mirrors [`ringgrid::TargetLayout::plain_rect`]).
#[pyfunction]
#[pyo3(signature = (pitch_mm, rows, cols, outer_radius_mm, inner_radius_mm, dots=true))]
fn plain_rect_target_json(
    pitch_mm: f32,
    rows: usize,
    cols: usize,
    outer_radius_mm: f32,
    inner_radius_mm: f32,
    dots: bool,
) -> PyResult<String> {
    let target = ringgrid::TargetLayout::plain_rect(
        pitch_mm,
        rows,
        cols,
        outer_radius_mm,
        inner_radius_mm,
        origin_dots(dots),
    )
    .map_err(py_value_error)?;
    Ok(target.to_json_string())
}

/// Origin-dot centers of a target spec, in board millimeters.
///
/// Positions are derived from the lattice rather than stored in the spec, so
/// callers drawing an overlay must ask the library instead of reading the JSON.
#[pyfunction]
fn target_fiducial_dots_mm(spec_json: &str) -> PyResult<Vec<[f32; 2]>> {
    Ok(target_from_spec_json(spec_json)?
        .fiducial_dots_mm()
        .to_vec())
}

/// Python exposes the two-state `OriginDots` selector as a plain `bool`.
fn origin_dots(dots: bool) -> ringgrid::OriginDots {
    if dots {
        ringgrid::OriginDots::Auto
    } else {
        ringgrid::OriginDots::None
    }
}

/// Validate a target spec (`ringgrid.target.v6`) and return its canonical `v6` JSON. Validation failures surface as
/// `ValueError` carrying the Rust error message.
#[pyfunction]
fn canonical_target_spec_json(spec_json: &str) -> PyResult<String> {
    let target = target_from_spec_json(spec_json)?;
    Ok(target.to_json_string())
}

/// Build render options from the writers' keyword arguments.
///
/// The writers keep their flat `dpi` / `margin_mm` / `include_scale_bar`
/// signature; anything richer (paper sizes, orientation) goes through
/// `render_target_bundle`'s `options_json`.
fn render_options(dpi: f32, margin_mm: f32, include_scale_bar: bool) -> TargetRenderOptions {
    TargetRenderOptions::default()
        .with_page(ringgrid::PageSpec::default().with_margin_mm(margin_mm))
        .with_scale_bar(include_scale_bar)
        .with_png_dpi(dpi)
}

#[pyfunction]
#[pyo3(signature = (spec_json, path, margin_mm=0.0, include_scale_bar=true))]
fn write_target_svg(
    py: Python<'_>,
    spec_json: &str,
    path: &str,
    margin_mm: f32,
    include_scale_bar: bool,
) -> PyResult<()> {
    let target = target_from_spec_json(spec_json)?;
    let options = render_options(
        TargetRenderOptions::default().png_dpi,
        margin_mm,
        include_scale_bar,
    );
    py.detach(|| target.write_target_svg(std::path::Path::new(path), &options))
        .map_err(py_target_generation_error)
}

#[pyfunction]
#[pyo3(signature = (spec_json, path, dpi=300.0, margin_mm=0.0, include_scale_bar=true))]
fn write_target_png(
    py: Python<'_>,
    spec_json: &str,
    path: &str,
    dpi: f32,
    margin_mm: f32,
    include_scale_bar: bool,
) -> PyResult<()> {
    let target = target_from_spec_json(spec_json)?;
    let options = render_options(dpi, margin_mm, include_scale_bar);
    py.detach(|| target.write_target_png(std::path::Path::new(path), &options))
        .map_err(py_target_generation_error)
}

#[pyfunction]
fn write_target_dxf(py: Python<'_>, spec_json: &str, path: &str) -> PyResult<()> {
    let target = target_from_spec_json(spec_json)?;
    py.detach(|| target.write_target_dxf(std::path::Path::new(path)))
        .map_err(py_target_generation_error)
}

/// Render every printable form of a target in one call.
///
/// `options_json` is a `TargetRenderOptions` object (pass `"{}"` for the
/// defaults). Returns a dict with `json_text` / `svg_text` / `dxf_text` as
/// `str` and `png_bytes` as `bytes` — the same four fields the WASM binding
/// hands JavaScript.
#[pyfunction]
#[pyo3(signature = (spec_json, options_json="{}"))]
fn render_target_bundle<'py>(
    py: Python<'py>,
    spec_json: &str,
    options_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let target = target_from_spec_json(spec_json)?;
    let options: TargetRenderOptions = serde_json::from_str(options_json)
        .map_err(|e| PyValueError::new_err(format!("invalid render options: {e}")))?;
    let bundle = py
        .detach(|| target.render_target_artifacts(&options))
        .map_err(py_target_generation_error)?;

    let dict = PyDict::new(py);
    dict.set_item("json_text", bundle.json_text)?;
    dict.set_item("svg_text", bundle.svg_text)?;
    dict.set_item("png_bytes", PyBytes::new(py, &bundle.png_bytes))?;
    dict.set_item("dxf_text", bundle.dxf_text)?;
    Ok(dict)
}

/// Fit and render the target template for a native grayscale screen.
#[pyfunction]
fn render_fitted_screen_target<'py>(
    py: Python<'py>,
    spec_json: &str,
    options_json: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let target = target_from_spec_json(spec_json)?;
    let options: ringgrid::ScreenTargetOptions =
        serde_json::from_str(options_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let bundle = py
        .detach(|| target.render_fitted_screen_target(&options))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dict = PyDict::new(py);
    dict.set_item("json_text", bundle.json_text)?;
    dict.set_item("png_bytes", PyBytes::new(py, &bundle.png_bytes))?;
    dict.set_item(
        "metadata_json",
        serde_json::to_string(&bundle.metadata)
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    )?;
    Ok(dict)
}

/// Printed page size of a target as a `(width_mm, height_mm)` tuple.
#[pyfunction]
#[pyo3(signature = (spec_json, options_json="{}"))]
fn target_page_size_mm(spec_json: &str, options_json: &str) -> PyResult<(f32, f32)> {
    let target = target_from_spec_json(spec_json)?;
    let options: TargetRenderOptions = serde_json::from_str(options_json)
        .map_err(|e| PyValueError::new_err(format!("invalid render options: {e}")))?;
    let [width_mm, height_mm] = target
        .page_size_mm(&options)
        .map_err(py_target_generation_error)?;
    Ok((width_mm, height_mm))
}

#[pyfunction]
#[pyo3(signature = (image_path, config_json=None))]
fn proposal_json_path(
    py: Python<'_>,
    image_path: &str,
    config_json: Option<&str>,
) -> PyResult<String> {
    let config = parse_proposal_config(config_json)?;
    on_path(py, image_path, |gray| {
        proposal_json(&ringgrid::proposal::find_ellipse_centers(gray, &config))
    })
}

#[pyfunction]
#[pyo3(signature = (image, config_json=None))]
fn proposal_json_array(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, u8>,
    config_json: Option<&str>,
) -> PyResult<String> {
    let config = parse_proposal_config(config_json)?;
    on_array(py, image, |gray| {
        proposal_json(&ringgrid::proposal::find_ellipse_centers(gray, &config))
    })
}

#[pyfunction]
#[pyo3(signature = (image_path, config_json=None))]
fn proposal_result_payload_path(
    py: Python<'_>,
    image_path: &str,
    config_json: Option<&str>,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let config = parse_proposal_config(config_json)?;
    let result = on_path(py, image_path, |gray| {
        Ok(ringgrid::proposal::find_ellipse_centers_with_heatmap(
            gray, &config,
        ))
    })?;
    proposal_result_payload(py, result)
}

#[pyfunction]
#[pyo3(signature = (image, config_json=None))]
fn proposal_result_payload_array(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, u8>,
    config_json: Option<&str>,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let config = parse_proposal_config(config_json)?;
    let result = on_array(py, image, |gray| {
        Ok(ringgrid::proposal::find_ellipse_centers_with_heatmap(
            gray, &config,
        ))
    })?;
    proposal_result_payload(py, result)
}

#[pyfunction]
fn proposal_with_scale_json_path(
    py: Python<'_>,
    image_path: &str,
    board_spec_json: &str,
    marker_scale_json: &str,
) -> PyResult<String> {
    let target = target_from_spec_json(board_spec_json)?;
    let marker_scale = parse_marker_scale(marker_scale_json)?;
    on_path(py, image_path, |gray| {
        proposal_json(&ringgrid::proposal::propose_with_marker_scale(
            gray,
            &target,
            marker_scale,
        ))
    })
}

#[pyfunction]
fn proposal_with_scale_json_array(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, u8>,
    board_spec_json: &str,
    marker_scale_json: &str,
) -> PyResult<String> {
    let target = target_from_spec_json(board_spec_json)?;
    let marker_scale = parse_marker_scale(marker_scale_json)?;
    on_array(py, image, |gray| {
        proposal_json(&ringgrid::proposal::propose_with_marker_scale(
            gray,
            &target,
            marker_scale,
        ))
    })
}

#[pyfunction]
fn proposal_result_with_scale_payload_path(
    py: Python<'_>,
    image_path: &str,
    board_spec_json: &str,
    marker_scale_json: &str,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let target = target_from_spec_json(board_spec_json)?;
    let marker_scale = parse_marker_scale(marker_scale_json)?;
    let result = on_path(py, image_path, |gray| {
        Ok(ringgrid::proposal::propose_with_heatmap_and_marker_scale(
            gray,
            &target,
            marker_scale,
        ))
    })?;
    proposal_result_payload(py, result)
}

#[pyfunction]
fn proposal_result_with_scale_payload_array(
    py: Python<'_>,
    image: PyReadonlyArrayDyn<'_, u8>,
    board_spec_json: &str,
    marker_scale_json: &str,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let target = target_from_spec_json(board_spec_json)?;
    let marker_scale = parse_marker_scale(marker_scale_json)?;
    let result = on_array(py, image, |gray| {
        Ok(ringgrid::proposal::propose_with_heatmap_and_marker_scale(
            gray,
            &target,
            marker_scale,
        ))
    })?;
    proposal_result_payload(py, result)
}

#[pyfunction]
#[pyo3(signature = (board_spec_json, overlay_json=None))]
fn resolve_config_json(board_spec_json: &str, overlay_json: Option<&str>) -> PyResult<String> {
    let target = target_from_spec_json(board_spec_json)?;
    let mut config = ringgrid::DetectConfig::from_target(target);
    apply_overlay_json(&mut config, overlay_json.unwrap_or("{}"))?;
    serde_json::to_string(&config).map_err(py_value_error)
}

#[pyfunction]
fn update_config_json(
    board_spec_json: &str,
    base_config_json: &str,
    overlay_json: &str,
) -> PyResult<String> {
    let target = target_from_spec_json(board_spec_json)?;
    let base_value =
        serde_json::from_str::<serde_json::Value>(base_config_json).map_err(py_value_error)?;
    let mut config = config_from_json(target, &base_value)?;
    apply_overlay_json(&mut config, overlay_json)?;
    serde_json::to_string(&config).map_err(py_value_error)
}

/// `MarkerScalePrior::default()` as JSON: the one definition of the default
/// fixed scale (`FixedScale()` on the Python side).
#[pyfunction]
fn default_marker_scale_prior_json() -> PyResult<String> {
    serde_json::to_string(&ringgrid::MarkerScalePrior::default()).map_err(py_value_error)
}

#[pyfunction]
fn scale_tiers_four_tier_wide_json() -> PyResult<String> {
    scale_tiers_json(&ringgrid::ScaleTiers::four_tier_wide())
}

#[pyfunction]
fn scale_tiers_two_tier_standard_json() -> PyResult<String> {
    scale_tiers_json(&ringgrid::ScaleTiers::two_tier_standard())
}

#[pymodule]
fn _ringgrid(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DetectConfigCore>()?;
    m.add_class::<DetectorCore>()?;

    m.add_function(wrap_pyfunction!(package_version, m)?)?;
    m.add_function(wrap_pyfunction!(target_preset_json, m)?)?;
    m.add_function(wrap_pyfunction!(coded_hex_target_json, m)?)?;
    m.add_function(wrap_pyfunction!(coded_rect_target_json, m)?)?;
    m.add_function(wrap_pyfunction!(target_with_code_period_json, m)?)?;
    m.add_function(wrap_pyfunction!(plain_hex_target_json, m)?)?;
    m.add_function(wrap_pyfunction!(plain_rect_target_json, m)?)?;
    m.add_function(wrap_pyfunction!(target_fiducial_dots_mm, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_target_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(write_target_svg, m)?)?;
    m.add_function(wrap_pyfunction!(write_target_png, m)?)?;
    m.add_function(wrap_pyfunction!(write_target_dxf, m)?)?;
    m.add_function(wrap_pyfunction!(render_target_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(render_fitted_screen_target, m)?)?;
    m.add_function(wrap_pyfunction!(target_page_size_mm, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_json_path, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_json_array, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_result_payload_path, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_result_payload_array, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_with_scale_json_path, m)?)?;
    m.add_function(wrap_pyfunction!(proposal_with_scale_json_array, m)?)?;
    m.add_function(wrap_pyfunction!(
        proposal_result_with_scale_payload_path,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        proposal_result_with_scale_payload_array,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(resolve_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(update_config_json, m)?)?;
    m.add_function(wrap_pyfunction!(default_marker_scale_prior_json, m)?)?;
    m.add_function(wrap_pyfunction!(scale_tiers_four_tier_wide_json, m)?)?;
    m.add_function(wrap_pyfunction!(scale_tiers_two_tier_standard_json, m)?)?;
    Ok(())
}
