//! Conversion of colour images and raw pixel buffers to the 8-bit grayscale
//! images detection works on.
//!
//! Every ringgrid tool and binding converts through this module, so the same
//! picture gives the same detections as a file, an array or a canvas buffer.
//! The luma weights are BT.601's, `(77 R + 150 G + 29 B + 128) >> 8`. (The
//! `image` crate's `to_luma8` uses other weights.) An alpha channel is
//! ignored.
//!
//! ```
//! use ringgrid::gray::{PixelFormat, PixelLayout};
//!
//! let rgba = [255u8, 0, 0, 255, 0, 255, 0, 255];
//! let gray = PixelLayout::packed(2, 1, PixelFormat::Rgba).to_gray(&rgba)?;
//! assert_eq!(gray.as_raw(), &[77, 149]);
//! # Ok::<(), ringgrid::gray::PixelLayoutError>(())
//! ```

use image::{DynamicImage, GrayImage};

/// Channels of an interleaved 8-bit pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelFormat {
    /// One gray byte per pixel.
    Gray,
    /// Red, green, blue.
    Rgb,
    /// Red, green, blue, alpha.
    Rgba,
}

impl PixelFormat {
    /// Bytes one pixel takes.
    #[must_use]
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Rgb => 3,
            Self::Rgba => 4,
        }
    }
}

/// How an image lies in a byte buffer: row by row from the top, channels
/// interleaved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixelLayout {
    width: u32,
    height: u32,
    format: PixelFormat,
    row_stride: usize,
}

/// A [`PixelLayout`] that describes no image, or a buffer that does not fit it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PixelLayoutError {
    /// The width or the height is zero.
    Empty {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },
    /// The row stride is shorter than one row of pixels.
    StrideTooShort {
        /// Bytes from one row to the next.
        row_stride: usize,
        /// Bytes one row of pixels takes.
        row_bytes: usize,
    },
    /// The buffer is not as long as the layout says.
    WrongLength {
        /// Length of the buffer in bytes.
        actual: usize,
        /// Bytes up to the end of the last row's pixels.
        min: usize,
        /// Bytes including the padding of the last row.
        max: usize,
    },
}

impl std::fmt::Display for PixelLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty { width, height } => {
                write!(f, "image is empty: {width}x{height} pixels")
            }
            Self::StrideTooShort {
                row_stride,
                row_bytes,
            } => write!(
                f,
                "row stride of {row_stride} bytes is shorter than a row of {row_bytes} bytes"
            ),
            Self::WrongLength { actual, min, max } if min == max => {
                write!(f, "pixel buffer has {actual} bytes, expected {min}")
            }
            Self::WrongLength { actual, min, max } => {
                write!(
                    f,
                    "pixel buffer has {actual} bytes, expected {min} to {max}"
                )
            }
        }
    }
}

impl std::error::Error for PixelLayoutError {}

impl PixelLayout {
    /// Rows follow each other without padding.
    #[must_use]
    pub fn packed(width: u32, height: u32, format: PixelFormat) -> Self {
        Self {
            width,
            height,
            format,
            row_stride: row_bytes(width, format),
        }
    }

    /// Rows start `row_stride` bytes apart; what lies between the end of a row
    /// and the start of the next is ignored.
    #[must_use]
    pub fn with_row_stride(mut self, row_stride: usize) -> Self {
        self.row_stride = row_stride;
        self
    }

    /// Bytes from the first pixel to the end of the last one: what a caller
    /// that holds only a pointer must be able to read.
    ///
    /// # Errors
    ///
    /// When the image is empty or the stride is shorter than a row.
    pub fn min_len(&self) -> Result<usize, PixelLayoutError> {
        let (width, height) = (self.width, self.height);
        if width == 0 || height == 0 {
            return Err(PixelLayoutError::Empty { width, height });
        }
        let row_bytes = row_bytes(width, self.format);
        if self.row_stride < row_bytes {
            return Err(PixelLayoutError::StrideTooShort {
                row_stride: self.row_stride,
                row_bytes,
            });
        }
        // Saturated, a size that overflows is longer than any buffer.
        Ok(self
            .row_stride
            .saturating_mul(height as usize - 1)
            .saturating_add(row_bytes))
    }

    /// The image in `pixels`, converted to grayscale.
    ///
    /// # Errors
    ///
    /// As [`min_len`](Self::min_len), and when the buffer length does not
    /// match the layout. The padding after the last row may be missing.
    pub fn to_gray(&self, pixels: &[u8]) -> Result<GrayImage, PixelLayoutError> {
        let min = self.min_len()?;
        let max = self.row_stride.saturating_mul(self.height as usize);
        if !(min..=max).contains(&pixels.len()) {
            return Err(PixelLayoutError::WrongLength {
                actual: pixels.len(),
                min,
                max,
            });
        }
        let row_bytes = row_bytes(self.width, self.format);
        let mut gray = Vec::with_capacity(self.width as usize * self.height as usize);
        for row in pixels.chunks(self.row_stride) {
            let row = &row[..row_bytes];
            match self.format {
                PixelFormat::Gray => gray.extend_from_slice(row),
                PixelFormat::Rgb => gray.extend(row.as_chunks::<3>().0.iter().map(luma)),
                PixelFormat::Rgba => {
                    gray.extend(
                        row.as_chunks::<4>()
                            .0
                            .iter()
                            .map(|[r, g, b, _]| luma(&[*r, *g, *b])),
                    );
                }
            }
        }
        Ok(GrayImage::from_raw(self.width, self.height, gray)
            .expect("one byte per pixel was written"))
    }
}

/// A decoded image of any type, converted to grayscale.
///
/// A grayscale image keeps its values (16-bit ones are scaled to 8 bits);
/// colour is converted with this module's weights.
#[must_use]
pub fn from_image(image: DynamicImage) -> GrayImage {
    if !image.color().has_color() {
        return image.into_luma8();
    }
    let rgb = image.into_rgb8();
    let (width, height) = rgb.dimensions();
    let gray = rgb.as_raw().as_chunks::<3>().0.iter().map(luma).collect();
    GrayImage::from_raw(width, height, gray).expect("one byte per pixel was written")
}

fn row_bytes(width: u32, format: PixelFormat) -> usize {
    (width as usize).saturating_mul(format.bytes_per_pixel())
}

fn luma(&[r, g, b]: &[u8; 3]) -> u8 {
    ((77 * u32::from(r) + 150 * u32::from(g) + 29 * u32::from(b) + 128) >> 8) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2×2 pixels with distinct channels.
    const RGB: [[u8; 3]; 4] = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [10, 200, 90]];
    const LUMA: [u8; 4] = [77, 149, 29, 130];

    #[test]
    fn files_arrays_and_canvas_buffers_give_the_same_gray() {
        let rgb: Vec<u8> = RGB.concat();
        let rgba: Vec<u8> = RGB.iter().flat_map(|&[r, g, b]| [r, g, b, 7]).collect();
        let decoded = |image| from_image(image).into_raw();
        let rgb_image = image::RgbImage::from_raw(2, 2, rgb.clone()).unwrap();
        let rgba_image = image::RgbaImage::from_raw(2, 2, rgba.clone()).unwrap();
        assert_eq!(decoded(DynamicImage::ImageRgb8(rgb_image.clone())), LUMA);
        assert_eq!(decoded(DynamicImage::ImageRgba8(rgba_image)), LUMA);
        let deep = DynamicImage::ImageRgb8(rgb_image).into_rgb16();
        assert_eq!(decoded(DynamicImage::ImageRgb16(deep)), LUMA);
        for (format, pixels) in [
            (PixelFormat::Gray, &LUMA.to_vec()),
            (PixelFormat::Rgb, &rgb),
            (PixelFormat::Rgba, &rgba),
        ] {
            let gray = PixelLayout::packed(2, 2, format).to_gray(pixels).unwrap();
            assert_eq!(gray.into_raw(), LUMA, "{format:?}");
        }
    }

    #[test]
    fn grayscale_files_keep_their_values() {
        let values: Vec<u8> = (0..=255).collect();
        let gray = GrayImage::from_raw(16, 16, values.clone()).unwrap();
        let deep = DynamicImage::ImageLuma8(gray.clone()).into_luma16();
        assert_eq!(
            from_image(DynamicImage::ImageLuma8(gray)).into_raw(),
            values
        );
        assert_eq!(
            from_image(DynamicImage::ImageLuma16(deep)).into_raw(),
            values
        );
    }

    #[test]
    fn row_padding_is_skipped_and_optional_after_the_last_row() {
        let mut padded = Vec::new();
        for row in RGB.chunks(2) {
            padded.extend(row.concat());
            padded.extend([99; 5]);
        }
        let layout = PixelLayout::packed(2, 2, PixelFormat::Rgb).with_row_stride(11);
        assert_eq!(layout.min_len(), Ok(17));
        for len in 17..=22 {
            let gray = layout.to_gray(&padded[..len]).expect("whole rows");
            assert_eq!(gray.into_raw(), LUMA, "{len}");
        }
        assert!(layout.to_gray(&padded[..16]).is_err());
    }

    #[test]
    fn impossible_layouts_are_errors() {
        let gray = |w, h| PixelLayout::packed(w, h, PixelFormat::Gray);
        for (w, h) in [(0, 5), (5, 0)] {
            let error = gray(w, h).to_gray(&[]).unwrap_err();
            assert_eq!(
                error,
                PixelLayoutError::Empty {
                    width: w,
                    height: h
                }
            );
        }
        let error = gray(5, 2).with_row_stride(4).to_gray(&[0; 10]).unwrap_err();
        assert!(matches!(error, PixelLayoutError::StrideTooShort { .. }));
        for len in [0, 9, 11] {
            let error = gray(5, 2).to_gray(&vec![0; len]).unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("pixel buffer has {len} bytes, expected 10")
            );
        }
        let huge = PixelLayout::packed(u32::MAX, u32::MAX, PixelFormat::Rgba);
        assert!(huge.with_row_stride(usize::MAX).to_gray(&[0; 4]).is_err());
        assert!(huge.to_gray(&[0; 4]).is_err());
    }
}
