//! Detection entry points, mirroring the Rust `Detector`: `ringgrid_detect`,
//! `ringgrid_detect_with_mapper` and `ringgrid_detect_with_diagnostics` (with
//! an optional lens model). The detection strategy (`scale`: fixed, adaptive or
//! tiers; `self_undistort`) is the handle's config, not a function choice.

use std::ffi::c_char;

use ringgrid::{LensModel, PixelMapper};

use crate::detector::{RinggridDetector, as_ref_handle};
use crate::image::RinggridImage;
use crate::status::RinggridStatus;
use crate::util::{guard_string, read_image, read_json, to_json};
use crate::wire::DetectionWithDiagnostics;

const LENS_ARG: &str = "lens_json";

/// Detect markers with the handle's config (its `scale` selects the fixed,
/// adaptive or tiers strategy). Writes a `DetectionResult` JSON string to `out`
/// (owned; free with `ringgrid_string_free`).
///
/// # Safety
/// `handle` must be a live handle; `image` must point to a `RinggridImage`
/// whose `data` is readable as described there; `out` must point to a writable
/// `char*` slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect(
    handle: *const RinggridDetector,
    image: *const RinggridImage,
    out: *mut *mut c_char,
) -> RinggridStatus {
    unsafe {
        guard_string(out, || {
            let detector = &as_ref_handle(handle)?.detector;
            to_json(&detector.detect(&read_image(image)?)?)
        })
    }
}

/// Two-pass detection through a known lens model, `lens_json`:
///
/// - `{"kind": "camera", "intrinsics": {"fx", "fy", "cx", "cy"},
///   "distortion": {"k1", "k2", "p1", "p2", "k3"}}` (omitted distortion
///   coefficients are 0)
/// - `{"kind": "division", "lambda", "cx", "cy"}`
///
/// The config's scale must be `fixed` and `self_undistort` unset, else
/// `RINGGRID_STATUS_ERR_DETECT`.
///
/// # Safety
/// As `ringgrid_detect`; `lens_json` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_mapper(
    handle: *const RinggridDetector,
    image: *const RinggridImage,
    lens_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    unsafe {
        guard_string(out, || {
            let detector = &as_ref_handle(handle)?.detector;
            let lens: LensModel = read_json(lens_json, LENS_ARG)?;
            to_json(&detector.detect_with_mapper(&read_image(image)?, &lens)?)
        })
    }
}

/// Detect markers, writing `{"result": ..., "diagnostics": ...}` to `out`.
/// `diagnostics.markers` aligns 1:1 with `result.detected_markers`.
/// `lens_json` is NULL to detect as `ringgrid_detect` does, or a lens model to
/// detect as `ringgrid_detect_with_mapper` does.
///
/// # Safety
/// As `ringgrid_detect`; `lens_json` must be NULL or a valid NUL-terminated C
/// string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detect_with_diagnostics(
    handle: *const RinggridDetector,
    image: *const RinggridImage,
    lens_json: *const c_char,
    out: *mut *mut c_char,
) -> RinggridStatus {
    unsafe {
        guard_string(out, || {
            let detector = &as_ref_handle(handle)?.detector;
            let lens: Option<LensModel> = if lens_json.is_null() {
                None
            } else {
                Some(read_json(lens_json, LENS_ARG)?)
            };
            let mapper = lens.as_ref().map(|lens| lens as &dyn PixelMapper);
            let (result, diagnostics) =
                detector.detect_with_diagnostics(&read_image(image)?, mapper)?;
            to_json(&DetectionWithDiagnostics {
                result,
                diagnostics,
            })
        })
    }
}
