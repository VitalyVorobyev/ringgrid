use std::path::PathBuf;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use ringgrid::gray::{PixelFormat, PixelLayout};
use ringgrid::image::{self, GrayImage};
use ringgrid::proposal::{Proposal, ProposalConfig, ProposalResult};
use ringgrid::{LensModel, PixelMapper, TargetRenderOptions};
use serde::Serialize;

#[derive(Serialize)]
struct ProposalResultPayload {
    image_size: [u32; 2],
    proposals: Vec<Proposal>,
}

/// Combined payload of the diagnostics-returning detection entry point.
///
/// `diagnostics.markers` aligns 1:1 with `result.detected_markers`.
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
        ringgrid::TargetGenerationError::Io(io) => PyOSError::new_err(io.to_string()),
        ringgrid::TargetGenerationError::Encoding(_) => PyRuntimeError::new_err(err.to_string()),
        // Everything else is an option the caller chose.
        _ => py_value_error(err),
    }
}

/// Parse a target spec (compositional `ringgrid.target.v6`).
fn target_from_spec_json(spec_json: &str) -> PyResult<ringgrid::TargetLayout> {
    ringgrid::TargetLayout::from_json_str(spec_json).map_err(py_value_error)
}

fn parse_lens(lens_json: &str) -> PyResult<LensModel> {
    serde_json::from_str(lens_json).map_err(py_value_error)
}

/// An image argument: a C-contiguous `uint8` array, or the path of a file.
#[derive(FromPyObject)]
enum ImageInput<'py> {
    Array(PyReadonlyArrayDyn<'py, u8>),
    Path(PathBuf),
}

impl ImageInput<'_> {
    /// Run `op` on the grayscale image with the GIL released.
    ///
    /// A file is also decoded without the GIL. An array is converted while
    /// the GIL is held: `op` then owns its pixels, and no Python thread can
    /// write to the array while Rust reads it.
    fn run<T: Send>(
        self,
        py: Python<'_>,
        op: impl FnOnce(&GrayImage) -> PyResult<T> + Send,
    ) -> PyResult<T> {
        match self {
            Self::Array(array) => {
                let gray = gray_from_array(&array)?;
                drop(array);
                py.detach(|| op(&gray))
            }
            Self::Path(path) => py.detach(|| op(&gray_from_file(&path)?)),
        }
    }
}

fn gray_from_file(path: &std::path::Path) -> PyResult<GrayImage> {
    image::open(path)
        .map(ringgrid::gray::from_image)
        .map_err(|e| py_value_error(format!("failed to open image '{}': {e}", path.display())))
}

fn gray_from_array(array: &PyReadonlyArrayDyn<'_, u8>) -> PyResult<GrayImage> {
    let (height, width, format) = match *array.shape() {
        [h, w] => (h, w, PixelFormat::Gray),
        [h, w, 3] => (h, w, PixelFormat::Rgb),
        [h, w, 4] => (h, w, PixelFormat::Rgba),
        _ => {
            return Err(PyTypeError::new_err(
                "image array must have shape (H, W) or (H, W, 3|4)",
            ));
        }
    };
    let side = |n: usize| u32::try_from(n).map_err(py_value_error);
    let pixels = array.as_slice().map_err(py_value_error)?;
    PixelLayout::packed(side(width)?, side(height)?, format)
        .to_gray(pixels)
        .map_err(py_value_error)
}

fn proposals_json(proposals: &[Proposal]) -> PyResult<String> {
    serde_json::to_string(proposals).map_err(py_value_error)
}

fn proposal_result_payload<'py>(
    py: Python<'py>,
    result: ProposalResult,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    let ProposalResult {
        image_size,
        proposals,
        heatmap,
        ..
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
    fn new(target_json: &str) -> PyResult<Self> {
        let config = ringgrid::DetectConfig::from_target(target_from_spec_json(target_json)?);
        Ok(Self { config })
    }

    fn dump_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.config).map_err(py_value_error)
    }

    /// Merge a partial [`ringgrid::DetectConfig`] JSON object into the config
    /// ([`with_json_overlay`](ringgrid::DetectConfig::with_json_overlay)).
    /// A rejected overlay leaves the config unchanged.
    fn apply_overlay_json(&mut self, overlay_json: &str) -> PyResult<()> {
        let overlay = serde_json::from_str(overlay_json).map_err(py_value_error)?;
        let config = self
            .config
            .with_json_overlay(overlay)
            .map_err(py_value_error)?;
        config.validate().map_err(py_value_error)?;
        self.config = config;
        Ok(())
    }
}

/// A native detector. Every method releases the GIL while it works.
#[pyclass(module = "ringgrid._ringgrid", frozen)]
struct DetectorCore {
    detector: ringgrid::Detector,
}

#[pymethods]
impl DetectorCore {
    #[new]
    fn new(config: PyRef<'_, DetectConfigCore>) -> Self {
        Self {
            detector: ringgrid::Detector::with_config(config.config.clone()),
        }
    }

    /// The [`ringgrid::DetectionResult`] as JSON.
    #[pyo3(signature = (image, lens_json=None))]
    fn detect(
        &self,
        py: Python<'_>,
        image: ImageInput<'_>,
        lens_json: Option<&str>,
    ) -> PyResult<String> {
        let lens = lens_json.map(parse_lens).transpose()?;
        image.run(py, |gray| {
            let result = match &lens {
                None => self.detector.detect(gray),
                Some(lens) => self.detector.detect_with_mapper(gray, lens),
            }
            .map_err(py_value_error)?;
            serde_json::to_string(&result).map_err(py_value_error)
        })
    }

    /// `{"result": ..., "diagnostics": ...}` JSON.
    #[pyo3(signature = (image, lens_json=None))]
    fn detect_with_diagnostics(
        &self,
        py: Python<'_>,
        image: ImageInput<'_>,
        lens_json: Option<&str>,
    ) -> PyResult<String> {
        let lens = lens_json.map(parse_lens).transpose()?;
        image.run(py, |gray| {
            let mapper = lens.as_ref().map(|lens| lens as &dyn PixelMapper);
            let (result, diagnostics) = self
                .detector
                .detect_with_diagnostics(gray, mapper)
                .map_err(py_value_error)?;
            serde_json::to_string(&DetectionWithDiagnostics {
                result,
                diagnostics,
            })
            .map_err(py_value_error)
        })
    }

    fn propose(&self, py: Python<'_>, image: ImageInput<'_>) -> PyResult<String> {
        image.run(py, |gray| {
            proposals_json(&self.detector.propose(gray).map_err(py_value_error)?)
        })
    }

    fn propose_with_heatmap(
        &self,
        py: Python<'_>,
        image: ImageInput<'_>,
    ) -> PyResult<(String, Py<PyArray2<f32>>)> {
        let result = image.run(py, |gray| {
            self.detector
                .propose_with_heatmap(gray)
                .map_err(py_value_error)
        })?;
        proposal_result_payload(py, result)
    }
}

/// Map `[x, y]` points of the working frame of a [`LensModel`] to image
/// pixels; a point outside the model's domain becomes `[nan, nan]`.
#[pyfunction]
fn lens_working_to_image(lens_json: &str, points: Vec<[f64; 2]>) -> PyResult<Vec<[f64; 2]>> {
    let lens = parse_lens(lens_json)?;
    Ok(points
        .into_iter()
        .map(|p| lens.working_to_image_pixel(p).unwrap_or([f64::NAN; 2]))
        .collect())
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

/// What the free proposal functions vote with.
enum ProposalRequest {
    /// An explicit proposal config.
    Config(ProposalConfig),
    /// A config derived from a target and a marker size.
    Scaled(Box<ringgrid::TargetLayout>, ringgrid::MarkerScalePrior),
}

impl ProposalRequest {
    fn new(
        config_json: Option<&str>,
        target_json: Option<&str>,
        marker_scale_json: Option<&str>,
    ) -> PyResult<Self> {
        match (config_json, target_json, marker_scale_json) {
            (None, None, None) => Ok(Self::Config(ProposalConfig::default())),
            (Some(config), None, None) => {
                let config = serde_json::from_str(config).map_err(py_value_error)?;
                Ok(Self::Config(config))
            }
            (None, Some(target), scale) => {
                let scale = match scale {
                    Some(scale) => serde_json::from_str(scale).map_err(py_value_error)?,
                    None => ringgrid::MarkerScalePrior::default(),
                };
                Ok(Self::Scaled(
                    Box::new(target_from_spec_json(target)?),
                    scale,
                ))
            }
            (None, None, Some(_)) => Err(PyValueError::new_err(
                "target is required when marker_diameter* is provided",
            )),
            (Some(_), _, _) => Err(PyValueError::new_err(
                "config cannot be combined with target or marker_diameter*",
            )),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (image, config_json=None, target_json=None, marker_scale_json=None))]
fn propose(
    py: Python<'_>,
    image: ImageInput<'_>,
    config_json: Option<&str>,
    target_json: Option<&str>,
    marker_scale_json: Option<&str>,
) -> PyResult<String> {
    use ringgrid::proposal::{find_ellipse_centers, propose_with_marker_scale};

    let request = ProposalRequest::new(config_json, target_json, marker_scale_json)?;
    image.run(py, |gray| {
        let proposals = match &request {
            ProposalRequest::Config(config) => find_ellipse_centers(gray, config),
            ProposalRequest::Scaled(target, scale) => {
                propose_with_marker_scale(gray, target, *scale)
            }
        };
        proposals_json(&proposals.map_err(py_value_error)?)
    })
}

#[pyfunction]
#[pyo3(signature = (image, config_json=None, target_json=None, marker_scale_json=None))]
fn propose_with_heatmap(
    py: Python<'_>,
    image: ImageInput<'_>,
    config_json: Option<&str>,
    target_json: Option<&str>,
    marker_scale_json: Option<&str>,
) -> PyResult<(String, Py<PyArray2<f32>>)> {
    use ringgrid::proposal::{
        find_ellipse_centers_with_heatmap, propose_with_heatmap_and_marker_scale,
    };

    let request = ProposalRequest::new(config_json, target_json, marker_scale_json)?;
    let result = image.run(py, |gray| {
        match &request {
            ProposalRequest::Config(config) => find_ellipse_centers_with_heatmap(gray, config),
            ProposalRequest::Scaled(target, scale) => {
                propose_with_heatmap_and_marker_scale(gray, target, *scale)
            }
        }
        .map_err(py_value_error)
    })?;
    proposal_result_payload(py, result)
}

/// `MarkerScalePrior::default()` as JSON: the one definition of the default
/// fixed scale (`FixedScale()` on the Python side).
#[pyfunction]
fn default_marker_scale_prior_json() -> PyResult<String> {
    serde_json::to_string(&ringgrid::MarkerScalePrior::default()).map_err(py_value_error)
}

#[pyfunction]
fn scale_tiers_four_tier_wide_json() -> PyResult<String> {
    serde_json::to_string(&ringgrid::ScaleTiers::four_tier_wide()).map_err(py_value_error)
}

#[pyfunction]
fn scale_tiers_two_tier_standard_json() -> PyResult<String> {
    serde_json::to_string(&ringgrid::ScaleTiers::two_tier_standard()).map_err(py_value_error)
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
    m.add_function(wrap_pyfunction!(propose, m)?)?;
    m.add_function(wrap_pyfunction!(propose_with_heatmap, m)?)?;
    m.add_function(wrap_pyfunction!(lens_working_to_image, m)?)?;
    m.add_function(wrap_pyfunction!(default_marker_scale_prior_json, m)?)?;
    m.add_function(wrap_pyfunction!(scale_tiers_four_tier_wide_json, m)?)?;
    m.add_function(wrap_pyfunction!(scale_tiers_two_tier_standard_json, m)?)?;
    Ok(())
}
