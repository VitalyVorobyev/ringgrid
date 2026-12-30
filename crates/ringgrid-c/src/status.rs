//! ABI status codes and the per-thread error message.

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_int};
use std::fmt::Display;

/// Result status for every fallible `ringgrid_*` call.
///
/// `RINGGRID_STATUS_OK` (0) is success. Any other value is an error: the
/// call's out-parameters are left untouched and `ringgrid_last_error_message`
/// says what went wrong.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RinggridStatus {
    /// Success.
    Ok = 0,
    /// A required pointer argument was NULL.
    ErrNullArg = 1,
    /// A JSON argument is not usable: malformed, an unknown key, a value of
    /// the wrong type, or a target or lens model that cannot exist.
    ErrBadJson = 2,
    /// The image is empty, its row stride is shorter than a row, or its pixel
    /// format is unknown.
    ErrBadImage = 3,
    /// The config asks for a mode combination the detector does not implement:
    /// an `adaptive` or `tiers` scale mode with a lens model, `self_undistort`
    /// or proposal generation, or a lens model with `self_undistort`.
    ErrDetect = 4,
    /// Serializing the result to JSON failed (should not happen in practice).
    ErrSerialize = 5,
    /// A heatmap accessor was called before `ringgrid_propose_with_heatmap`.
    ErrNoHeatmap = 6,
    /// A Rust panic was caught at the FFI boundary.
    ErrPanic = 7,
    /// The config is well-formed JSON, but a value is outside its allowed
    /// range.
    ErrBadConfig = 8,
}

impl RinggridStatus {
    const ALL: [Self; 9] = [
        Self::Ok,
        Self::ErrNullArg,
        Self::ErrBadJson,
        Self::ErrBadImage,
        Self::ErrDetect,
        Self::ErrSerialize,
        Self::ErrNoHeatmap,
        Self::ErrPanic,
        Self::ErrBadConfig,
    ];

    fn description(self) -> &'static CStr {
        match self {
            Self::Ok => c"ok",
            Self::ErrNullArg => c"null argument",
            Self::ErrBadJson => c"invalid JSON argument",
            Self::ErrBadImage => c"invalid image",
            Self::ErrDetect => c"unsupported detection mode",
            Self::ErrSerialize => c"result serialization failed",
            Self::ErrNoHeatmap => c"no heatmap available; call ringgrid_propose_with_heatmap first",
            Self::ErrPanic => c"internal panic",
            Self::ErrBadConfig => c"invalid detector configuration",
        }
    }
}

/// Short description of a `RinggridStatus` value, `"unknown status"` for any
/// other number. For what went wrong in a particular call, see
/// `ringgrid_last_error_message`.
///
/// The returned pointer is a static, NUL-terminated string owned by the
/// library — the caller must **not** free it (unlike the owned strings the
/// other entry points return).
#[unsafe(no_mangle)]
pub extern "C" fn ringgrid_status_str(status: c_int) -> *const c_char {
    RinggridStatus::ALL
        .into_iter()
        .find(|&known| known as c_int == status)
        .map_or(c"unknown status", RinggridStatus::description)
        .as_ptr()
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::default();
}

/// What went wrong in the last failed `ringgrid_*` call on this thread, as a
/// NUL-terminated UTF-8 string: which argument, and for JSON and configs which
/// key and value. Empty when no call has failed on this thread; never NULL. A
/// successful call does not clear it, so read it only after a failure.
///
/// The string is owned by the library: do **not** free it. It is valid until
/// the next failing call on the same thread, or the end of the thread.
#[unsafe(no_mangle)]
pub extern "C" fn ringgrid_last_error_message() -> *const c_char {
    // While the thread is being torn down there is no message to return.
    LAST_ERROR
        .try_with(|message| message.borrow().as_ptr())
        .unwrap_or(c"".as_ptr())
}

pub(crate) fn set_last_error(message: &str) {
    // A quoted JSON key can hold a NUL, which would cut the message short.
    let message = CString::new(message.replace('\0', "\\0")).unwrap_or_default();
    let _ = LAST_ERROR.try_with(|last| last.replace(message));
}

/// Why an entry point fails: the status it returns and the message for
/// [`ringgrid_last_error_message`].
#[derive(Debug)]
pub(crate) struct Failure {
    pub(crate) status: RinggridStatus,
    pub(crate) message: String,
}

impl Failure {
    pub(crate) fn new(status: RinggridStatus, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }

    /// The pointer argument `name` is NULL.
    pub(crate) fn null(name: &str) -> Self {
        Self::new(RinggridStatus::ErrNullArg, format!("`{name}` is NULL"))
    }

    /// The JSON argument `name` is not usable.
    pub(crate) fn bad_json(name: &str, error: impl Display) -> Self {
        Self::new(RinggridStatus::ErrBadJson, format!("`{name}`: {error}"))
    }
}

impl From<ringgrid::DetectError> for Failure {
    fn from(error: ringgrid::DetectError) -> Self {
        let status = match error {
            ringgrid::DetectError::InvalidConfig(_) => RinggridStatus::ErrBadConfig,
            _ => RinggridStatus::ErrDetect,
        };
        Self::new(status, error.to_string())
    }
}
