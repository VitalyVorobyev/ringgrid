//! Proposal + heatmap entry points. `propose_with_heatmap` caches the heatmap
//! in the handle; the accessors expose it as a borrowed buffer.

use std::ffi::c_char;

use crate::detector::{RinggridDetector, as_mut_handle, as_ref_handle};
use crate::image::RinggridImage;
use crate::status::{Failure, RinggridStatus};
use crate::util::{guard, guard_string, read_image, to_json};
use crate::wire::ProposalPayload;

/// Generate proposals with a heatmap. The heatmap is cached in the handle; read
/// it with `ringgrid_heatmap_data`. Writes `{"image_size": [w, h],
/// "proposals": [...]}` to `out` (owned; free with `ringgrid_string_free`).
/// The config's scale must be `fixed`, else `RINGGRID_STATUS_ERR_DETECT`.
///
/// # Safety
/// As `ringgrid_detect`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_propose_with_heatmap(
    handle: *mut RinggridDetector,
    image: *const RinggridImage,
    out: *mut *mut c_char,
) -> RinggridStatus {
    unsafe {
        guard_string(out, || {
            let det = as_mut_handle(handle)?;
            let result = det.detector.propose_with_heatmap(&read_image(image)?)?;
            det.last_heatmap_size = result.image_size;
            det.last_heatmap = Some(result.heatmap);
            to_json(&ProposalPayload {
                image_size: det.last_heatmap_size,
                proposals: &result.proposals,
            })
        })
    }
}

/// Borrow the last heatmap as a `float` buffer of `width*height` values.
///
/// The pointer written to `out_ptr` is **borrowed** from the handle: it is
/// valid until the next `ringgrid_propose_with_heatmap` call or
/// `ringgrid_detector_free`, and must **not** be freed. Returns
/// `RINGGRID_STATUS_ERR_NO_HEATMAP` if no proposal call has run yet.
///
/// # Safety
/// `handle` must be a live handle; `out_ptr` and `out_len` must point to
/// writable slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_heatmap_data(
    handle: *const RinggridDetector,
    out_ptr: *mut *const f32,
    out_len: *mut usize,
) -> RinggridStatus {
    guard(|| {
        let det = unsafe { as_ref_handle(handle) }?;
        let ptr_slot = unsafe { out_ptr.as_mut() }.ok_or_else(|| Failure::null("out_ptr"))?;
        let len_slot = unsafe { out_len.as_mut() }.ok_or_else(|| Failure::null("out_len"))?;
        match &det.last_heatmap {
            Some(data) => {
                *ptr_slot = data.as_ptr();
                *len_slot = data.len();
                Ok(())
            }
            None => Err(Failure::new(
                RinggridStatus::ErrNoHeatmap,
                "no heatmap available; call ringgrid_propose_with_heatmap first",
            )),
        }
    })
}

/// Width of the last heatmap (0 if none, or on NULL handle).
///
/// # Safety
/// `handle` must be NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_heatmap_width(handle: *const RinggridDetector) -> u32 {
    match unsafe { handle.as_ref() } {
        Some(det) => det.last_heatmap_size[0],
        None => 0,
    }
}

/// Height of the last heatmap (0 if none, or on NULL handle).
///
/// # Safety
/// `handle` must be NULL or a live handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ringgrid_heatmap_height(handle: *const RinggridDetector) -> u32 {
    match unsafe { handle.as_ref() } {
        Some(det) => det.last_heatmap_size[1],
        None => 0,
    }
}
