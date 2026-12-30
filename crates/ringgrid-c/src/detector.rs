//! Detector handle lifecycle and configuration entry points.

use std::ffi::c_char;

use ringgrid::{DetectConfig, DetectError};

use crate::status::{Failure, RinggridStatus};
use crate::util::{guard, guard_string, read_json, read_target, to_json};

/// Opaque, heap-owned detector handle.
///
/// Holds the target layout, detection config, and the last proposal heatmap.
/// Create with `ringgrid_detector_new` (or `ringgrid_detector_with_config`) and release
/// with `ringgrid_detector_free`. Not thread-safe: use one handle per thread,
/// or synchronize externally.
pub struct RinggridDetector {
    pub(crate) detector: ringgrid::Detector,
    pub(crate) last_heatmap: Option<Vec<f32>>,
    pub(crate) last_heatmap_size: [u32; 2],
}

impl RinggridDetector {
    fn from_config(config: DetectConfig) -> Result<Self, Failure> {
        Ok(Self {
            detector: ringgrid::Detector::with_config(validated(config)?),
            last_heatmap: None,
            last_heatmap_size: [0, 0],
        })
    }
}

/// Every config that enters a handle passes here, so a handle never holds one
/// that detection would reject for its values.
fn validated(config: DetectConfig) -> Result<DetectConfig, Failure> {
    config.validate().map_err(DetectError::from)?;
    Ok(config)
}

/// Borrow a handle immutably, or `ErrNullArg`.
///
/// # Safety
/// `handle` must be NULL or a live handle from a `ringgrid_detector_*` constructor.
pub(crate) unsafe fn as_ref_handle<'a>(
    handle: *const RinggridDetector,
) -> Result<&'a RinggridDetector, Failure> {
    unsafe { handle.as_ref() }.ok_or_else(|| Failure::null("handle"))
}

/// Borrow a handle mutably, or `ErrNullArg`.
///
/// # Safety
/// `handle` must be NULL or a live handle from a `ringgrid_detector_*` constructor.
pub(crate) unsafe fn as_mut_handle<'a>(
    handle: *mut RinggridDetector,
) -> Result<&'a mut RinggridDetector, Failure> {
    unsafe { handle.as_mut() }.ok_or_else(|| Failure::null("handle"))
}

/// [`guard`] for the constructors: the handle `f` builds goes to `out`.
///
/// # Safety
/// `out` must be NULL or point to a writable `*mut RinggridDetector`.
unsafe fn guard_handle(
    out: *mut *mut RinggridDetector,
    f: impl FnOnce() -> Result<RinggridDetector, Failure>,
) -> RinggridStatus {
    guard(|| {
        let slot = unsafe { out.as_mut() }.ok_or_else(|| Failure::null("out"))?;
        *slot = Box::into_raw(Box::new(f()?));
        Ok(())
    })
}

/// Create a detector from a target layout JSON string (`ringgrid.target.v6`).
///
/// # Safety
/// `target_json` must be a valid NUL-terminated C string; `out` must point to a
/// writable handle slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detector_new(
    target_json: *const c_char,
    out: *mut *mut RinggridDetector,
) -> RinggridStatus {
    unsafe {
        guard_handle(out, || {
            RinggridDetector::from_config(DetectConfig::from_target(read_target(target_json)?))
        })
    }
}

/// Create a detector from a target plus a `DetectConfig` JSON object. The
/// config may be partial — omitted fields keep their defaults for this target
/// — so `{"scale": {"mode": "adaptive"}}` selects adaptive detection and
/// `{"scale": {"mode": "fixed", "diameter_min_px": 20, "diameter_max_px": 40}}`
/// a fixed marker-diameter range. A snapshot from
/// `ringgrid_detector_config_json` works too. A value outside its allowed range
/// is `RINGGRID_STATUS_ERR_BAD_CONFIG`.
///
/// # Safety
/// `target_json` and `config_json` must be valid NUL-terminated C strings;
/// `out` must point to a writable handle slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detector_with_config(
    target_json: *const c_char,
    config_json: *const c_char,
    out: *mut *mut RinggridDetector,
) -> RinggridStatus {
    unsafe {
        guard_handle(out, || {
            let target = read_target(target_json)?;
            let config: DetectConfig = read_json(config_json, "config_json")?;
            RinggridDetector::from_config(config.with_target(target))
        })
    }
}

/// Write the current detection config as a JSON string to `out` (owned; free
/// with `ringgrid_string_free`).
///
/// # Safety
/// `handle` must be a live handle; `out` must point to a writable `char*` slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detector_config_json(
    handle: *const RinggridDetector,
    out: *mut *mut c_char,
) -> RinggridStatus {
    unsafe { guard_string(out, || to_json(as_ref_handle(handle)?.detector.config())) }
}

/// Apply a partial config overlay (a JSON object with any subset of config
/// fields; stage tuning nests under `"advanced"`). Only the named leaves change.
/// When the call fails, the handle keeps its previous config.
///
/// # Safety
/// `handle` must be a live handle; `overlay_json` must be a valid
/// NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detector_update_config(
    handle: *mut RinggridDetector,
    overlay_json: *const c_char,
) -> RinggridStatus {
    guard(|| {
        let det = unsafe { as_mut_handle(handle) }?;
        let name = "overlay_json";
        let overlay: serde_json::Value = unsafe { read_json(overlay_json, name) }?;
        if !overlay.is_object() {
            return Err(Failure::bad_json(name, "expected a JSON object"));
        }
        let merged = det
            .detector
            .config()
            .with_json_overlay(overlay)
            .map_err(|e| Failure::bad_json(name, e))?;
        let merged = validated(merged)?;
        det.detector.update_config(|cfg| *cfg = merged);
        Ok(())
    })
}

/// Free a detector handle. NULL is a no-op.
///
/// # Safety
/// `handle` must be NULL or a handle returned by a `ringgrid_detector_*`
/// constructor, freed exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_detector_free(handle: *mut RinggridDetector) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}
