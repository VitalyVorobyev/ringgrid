//! The image argument of every detection and proposal entry point.

/// Channel layout of a `RinggridImage`: one of the `RINGGRID_PIXEL_FORMAT_*`
/// constants. Any other value is `RINGGRID_STATUS_ERR_BAD_IMAGE`.
pub type RinggridPixelFormat = u32;

/// One gray byte per pixel.
pub const RINGGRID_PIXEL_FORMAT_GRAY: RinggridPixelFormat = 0;
/// Three bytes per pixel: red, green, blue.
pub const RINGGRID_PIXEL_FORMAT_RGB: RinggridPixelFormat = 1;
/// Four bytes per pixel: red, green, blue, alpha. Alpha is ignored.
pub const RINGGRID_PIXEL_FORMAT_RGBA: RinggridPixelFormat = 2;

/// A caller-owned 8-bit image, row by row from the top. The library only reads
/// it, and only during the call it is passed to.
///
/// `data` must be readable up to the end of the last row's pixels; the padding
/// after the last row may be missing. Colour is converted to gray with the
/// BT.601 weights `(77 R + 150 G + 29 B + 128) >> 8`.
///
/// With the trailing fields left zero, as in `{pixels, width, height}`, it is
/// a grayscale image without row padding.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RinggridImage {
    /// The first pixel of the top row.
    pub data: *const u8,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Bytes from the start of one row to the start of the next, or 0 when
    /// rows follow each other without padding.
    pub row_stride: usize,
    /// One of the `RINGGRID_PIXEL_FORMAT_*` constants.
    pub format: RinggridPixelFormat,
}
