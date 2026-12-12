//! Detection entry points, mirroring the Rust `Detector`: `ringgrid_detect`,
//! `ringgrid_detect_with_mapper` and `ringgrid_detect_with_diagnostics` (with
//! an optional mapper). The detection strategy (`scale`: fixed, adaptive or
//! tiers; `self_undistort`) is the handle's config, not a function choice.
//! Each has a grayscale and an `_rgba` variant; the `_rgba` variants BT.601-
//! convert to grayscale first. Bodies are literal (so cbindgen sees every
//! signature) but delegate to shared runners and ops.

use std::ffi::c_char;

use image::GrayImage;

use crate::detector::{RinggridDetector, as_ref_handle};
use crate::mapper::{MapperSpec, parse_mapper};
use crate::status::RinggridStatus;
use crate::util::{gray_from_raw, gray_from_rgba, guard, read_cstr, to_json, write_out};
use crate::wire::DetectionWithDiagnostics;

/// Run `op` against a grayscale buffer and write its JSON to `out`.
///
/// # Safety
/// `handle` must be a live handle; `pixels` must point to `width*height` bytes;
/// `out` must be a writable `char*` slot.
unsafe fn run_gray<F>(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    out: *mut *mut c_char,
    op: F,
) -> Result<(), RinggridStatus>
where
    F: FnOnce(&ringgrid::Detector, &GrayImage) -> Result<String, RinggridStatus>,
{
    let det = unsafe { as_ref_handle(handle) }?;
    let gray = unsafe { gray_from_raw(pixels, width, height) }?;
    unsafe { write_out(out, op(&det.detector, &gray)?) }
}

/// Run `op` against an RGBA buffer (BT.601-converted) and write its JSON to `out`.
///
/// # Safety
/// As [`run_gray`], but `pixels` must point to `width*height*4` bytes.
unsafe fn run_rgba<F>(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    out: *mut *mut c_char,
    op: F,
) -> Result<(), RinggridStatus>
where
    F: FnOnce(&ringgrid::Detector, &GrayImage) -> Result<String, RinggridStatus>,
{
    let det = unsafe { as_ref_handle(handle) }?;
    let gray = unsafe { gray_from_rgba(pixels, width, height) }?;
    unsafe { write_out(out, op(&det.detector, &gray)?) }
}

// ── Ops (shared logic) ──────────────────────────────────────────────

fn op_detect(d: &ringgrid::Detector, g: &GrayImage) -> Result<String, RinggridStatus> {
    to_json(&d.detect(g).map_err(|_| RinggridStatus::ErrDetect)?)
}

fn op_detect_mapper(
    d: &ringgrid::Detector,
    g: &GrayImage,
    mapper: &MapperSpec,
) -> Result<String, RinggridStatus> {
    let result = d
        .detect_with_mapper(g, mapper.to_mapper().as_ref())
        .map_err(|_| RinggridStatus::ErrDetect)?;
    to_json(&result)
}

fn op_detect_diagnostics(
    d: &ringgrid::Detector,
    g: &GrayImage,
    mapper: Option<&MapperSpec>,
) -> Result<String, RinggridStatus> {
    let mapper = mapper.map(MapperSpec::to_mapper);
    let (result, diagnostics) = d
        .detect_with_diagnostics(g, mapper.as_deref())
        .map_err(|_| RinggridStatus::ErrDetect)?;
    to_json(&DetectionWithDiagnostics {
        result,
        diagnostics,
    })
}

/// Parse a nullable `mapper_json` argument: NULL is no mapper.
///
/// # Safety
/// `mapper_json` must be NULL or a valid NUL-terminated C string.
unsafe fn optional_mapper(
    mapper_json: *const c_char,
) -> Result<Option<MapperSpec>, RinggridStatus> {
    if mapper_json.is_null() {
        return Ok(None);
    }
    parse_mapper(unsafe { read_cstr(mapper_json) }?).map(Some)
}

// ── Entry points: detection ─────────────────────────────────────────

/// Detect markers in an 8-bit grayscale image with the handle's config (its
/// `scale` selects the fixed, adaptive or tiers strategy). Writes a
/// `DetectionResult` JSON string to `out` (owned; free with
/// `ringgrid_string_free`).
///
/// # Safety
/// `handle` must be a live handle; `pixels` must point to at least
/// `width * height` readable bytes; `out` must point to a writable `char*` slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| unsafe { run_gray(handle, pixels, width, height, out, op_detect) })
}

/// Detect markers in an RGBA image (BT.601-converted to grayscale first).
///
/// # Safety
/// As [`ringgrid_detect`], but `pixels` must point to `width * height * 4` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_rgba(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| unsafe { run_rgba(handle, pixels, width, height, out, op_detect) })
}

/// Two-pass detection through an external pixel mapper (grayscale).
/// `mapper_json` is a `MapperSpec` (`{"kind":"camera",...}` /
/// `{"kind":"division",...}`). The config's scale must be `fixed` and
/// `self_undistort` unset, else `RINGGRID_STATUS_ERR_DETECT`.
///
/// # Safety
/// As [`ringgrid_detect`]; `mapper_json` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_mapper(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    mapper_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| {
        let mapper = parse_mapper(unsafe { read_cstr(mapper_json) }?)?;
        unsafe {
            run_gray(handle, pixels, width, height, out, |d, g| {
                op_detect_mapper(d, g, &mapper)
            })
        }
    })
}

/// Two-pass detection through an external pixel mapper (RGBA).
///
/// # Safety
/// As [`ringgrid_detect_rgba`]; `mapper_json` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_mapper_rgba(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    mapper_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| {
        let mapper = parse_mapper(unsafe { read_cstr(mapper_json) }?)?;
        unsafe {
            run_rgba(handle, pixels, width, height, out, |d, g| {
                op_detect_mapper(d, g, &mapper)
            })
        }
    })
}

/// Detect markers (grayscale), writing `{"result": ..., "diagnostics": ...}` to
/// `out`. `diagnostics.markers` aligns 1:1 with `result.detected_markers`.
/// `mapper_json` is NULL for [`ringgrid_detect`] semantics, or a `MapperSpec`
/// for [`ringgrid_detect_with_mapper`] semantics.
///
/// # Safety
/// As [`ringgrid_detect`]; `mapper_json` must be NULL or a valid
/// NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_diagnostics(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    mapper_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| {
        let mapper = unsafe { optional_mapper(mapper_json) }?;
        unsafe {
            run_gray(handle, pixels, width, height, out, |d, g| {
                op_detect_diagnostics(d, g, mapper.as_ref())
            })
        }
    })
}

/// Detect markers (RGBA) with diagnostics. See
/// [`ringgrid_detect_with_diagnostics`].
///
/// # Safety
/// As [`ringgrid_detect_rgba`]; `mapper_json` must be NULL or a valid
/// NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_diagnostics_rgba(
    handle: *const RinggridDetector,
    pixels: *const u8,
    width: u32,
    height: u32,
    mapper_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    guard(|| {
        let mapper = unsafe { optional_mapper(mapper_json) }?;
        unsafe {
            run_rgba(handle, pixels, width, height, out, |d, g| {
                op_detect_diagnostics(d, g, mapper.as_ref())
            })
        }
    })
}
