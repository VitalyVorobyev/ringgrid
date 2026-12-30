//! Boundary primitives shared by every entry point: panic guarding, failure
//! reporting, pointer validation, image marshalling and JSON
//! (de)serialization. No public ABI symbols live here — this is the internal
//! marshalling layer.

use std::any::Any;
use std::ffi::{CStr, CString, c_char};

use ringgrid::gray::{PixelFormat, PixelLayout, PixelLayoutError};
use ringgrid::image::GrayImage;
use serde::de::DeserializeOwned;

use crate::image::{
    RINGGRID_PIXEL_FORMAT_GRAY, RINGGRID_PIXEL_FORMAT_RGB, RINGGRID_PIXEL_FORMAT_RGBA,
    RinggridImage,
};
use crate::status::{Failure, RinggridStatus, set_last_error};

/// Run `f` behind a panic firewall and turn its outcome into a status: the one
/// place where a failure becomes a status code and the thread's last error
/// message. Edition-2024 `extern "C"` aborts on unwind, so this is also what
/// converts a Rust panic into an error code instead.
///
/// The closure captures raw pointers (`AssertUnwindSafe`); it only ever reads
/// through them under the documented safety preconditions of the entry point,
/// and returns before any observable state is left half-updated.
pub(crate) fn guard(f: impl FnOnce() -> Result<(), Failure>) -> RinggridStatus {
    let failure = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(Ok(())) => return RinggridStatus::Ok,
        Ok(Err(failure)) => failure,
        Err(payload) => Failure::new(
            RinggridStatus::ErrPanic,
            format!("internal panic: {}", panic_text(payload.as_ref())),
        ),
    };
    set_last_error(&failure.message);
    failure.status
}

fn panic_text(payload: &(dyn Any + Send)) -> &str {
    if let Some(text) = payload.downcast_ref::<&str>() {
        text
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text
    } else {
        "no message"
    }
}

/// [`guard`] for the entry points that return a string: `f`'s string goes to
/// the `char**` out-parameter, heap-owned by the caller (freed by
/// [`crate::ringgrid_string_free`]). A NULL `out` fails before `f` runs.
///
/// # Safety
/// `out` must be NULL or point to a writable `*mut c_char`.
pub(crate) unsafe fn guard_string(
    out: *mut *mut c_char,
    f: impl FnOnce() -> Result<String, Failure>,
) -> RinggridStatus {
    guard(|| {
        let slot = unsafe { out.as_mut() }.ok_or_else(|| Failure::null("out"))?;
        let owned = CString::new(f()?)
            .map_err(|e| Failure::new(RinggridStatus::ErrSerialize, e.to_string()))?;
        *slot = owned.into_raw();
        Ok(())
    })
}

/// Borrow the NUL-terminated string argument `name`, or fail with `ErrNullArg`
/// (NULL) / `ErrBadJson` (not valid UTF-8).
///
/// # Safety
/// `ptr` must be NULL or point to a valid NUL-terminated C string.
unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, Failure> {
    if ptr.is_null() {
        return Err(Failure::null(name));
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| Failure::bad_json(name, e))
}

/// Parse the JSON argument `name`.
///
/// # Safety
/// `ptr` must be NULL or point to a valid NUL-terminated C string.
pub(crate) unsafe fn read_json<T: DeserializeOwned>(
    ptr: *const c_char,
    name: &str,
) -> Result<T, Failure> {
    serde_json::from_str(unsafe { read_cstr(ptr, name) }?).map_err(|e| Failure::bad_json(name, e))
}

/// Parse the `target_json` argument (`ringgrid.target.v6`).
///
/// # Safety
/// `ptr` must be NULL or point to a valid NUL-terminated C string.
pub(crate) unsafe fn read_target(ptr: *const c_char) -> Result<ringgrid::TargetLayout, Failure> {
    let name = "target_json";
    ringgrid::TargetLayout::from_json_str(unsafe { read_cstr(ptr, name) }?)
        .map_err(|e| Failure::bad_json(name, e))
}

/// Serialize a value to a JSON string, mapping failure to `ErrSerialize`.
pub(crate) fn to_json<T: serde::Serialize>(value: &T) -> Result<String, Failure> {
    serde_json::to_string(value)
        .map_err(|e| Failure::new(RinggridStatus::ErrSerialize, e.to_string()))
}

/// Convert the caller's image to the grayscale image detection works on.
///
/// # Safety
/// `image` must be NULL or point to a readable [`RinggridImage`] whose `data`
/// is NULL or readable for as many bytes as the struct describes.
pub(crate) unsafe fn read_image(image: *const RinggridImage) -> Result<GrayImage, Failure> {
    let bad_image = |e: PixelLayoutError| Failure::new(RinggridStatus::ErrBadImage, e.to_string());
    let image = unsafe { image.as_ref() }.ok_or_else(|| Failure::null("image"))?;
    if image.data.is_null() {
        return Err(Failure::null("image->data"));
    }
    let format = match image.format {
        RINGGRID_PIXEL_FORMAT_GRAY => PixelFormat::Gray,
        RINGGRID_PIXEL_FORMAT_RGB => PixelFormat::Rgb,
        RINGGRID_PIXEL_FORMAT_RGBA => PixelFormat::Rgba,
        unknown => {
            return Err(Failure::new(
                RinggridStatus::ErrBadImage,
                format!("unknown pixel format {unknown}"),
            ));
        }
    };
    let mut layout = PixelLayout::packed(image.width, image.height, format);
    if image.row_stride != 0 {
        layout = layout.with_row_stride(image.row_stride);
    }
    let len = layout.min_len().map_err(bad_image)?;
    // A slice longer than `isize::MAX` bytes is undefined behaviour.
    if isize::try_from(len).is_err() {
        return Err(Failure::new(
            RinggridStatus::ErrBadImage,
            format!(
                "image of {}x{} pixels does not fit the address space",
                image.width, image.height
            ),
        ));
    }
    let pixels = unsafe { std::slice::from_raw_parts(image.data, len) };
    layout.to_gray(pixels).map_err(bad_image)
}
