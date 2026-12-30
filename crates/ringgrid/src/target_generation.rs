//! Printable target rendering (SVG and PNG) for any [`TargetLayout`].

use crate::marker::codec::Codebook;
use crate::target::{MarkerCoding, PageSize, PageSpec, TargetLayout};
use image::{GrayImage, Luma};
use png::{BitDepth, ColorType, Encoder as PngEncoder, PixelDimensions, Unit};
use std::f64::consts::PI;
#[cfg(feature = "fs")]
use std::fs::File;
#[cfg(feature = "fs")]
use std::io::BufWriter;
#[cfg(feature = "fs")]
use std::path::Path;

const CODE_SECTORS: usize = 16;

mod screen;
pub use screen::{
    ScreenTargetArtifacts, ScreenTargetError, ScreenTargetMetadata, ScreenTargetOptions,
};
const MM_PER_INCH: f64 = 25.4;
const DEFAULT_PNG_DPI: f32 = 300.0;
/// Largest PNG raster, checked before it is allocated (one byte per pixel).
/// An A0 sheet at 600 dpi, 558 million pixels, fits.
const MAX_RASTER_PIXELS: u64 = 600_000_000;

/// Options shared by every rendered target format.
///
/// One options type covers all formats: the page and scale bar apply to the
/// SVG and PNG renderings, and `png_dpi` is only consulted by the raster. The
/// DXF rendering ignores all of them — see
/// [`TargetLayout::render_target_dxf`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct TargetRenderOptions {
    /// Sheet the target is printed on.
    ///
    /// Defaults to [`PageSize::FitContent`] with no margin: a square page sized
    /// exactly to the drawn content.
    pub page: PageSpec,
    /// Draw a scale bar in a strip below the board, with its length printed
    /// beside it.
    ///
    /// The strip is part of the drawn content, so the page is sized to hold
    /// it and the bar never overlaps a marker or an origin dot. `true` by
    /// default. A consumer that draws its own scale line must set this to
    /// `false`, or the print carries two.
    pub include_scale_bar: bool,
    /// Raster density (dots per inch, greater than 0) used to convert millimeters into PNG pixels.
    ///
    /// The page may have at most 600 million pixels at this density, enough
    /// for an A0 sheet at 600 dpi.
    ///
    /// Also embedded in the encoded PNG as physical pixel dimensions (`pHYs`)
    /// so the file retains its intended print scale.
    #[cfg_attr(feature = "schemars", schemars(extend("exclusiveMinimum" = 0, "x-unit" = "dpi")))]
    pub png_dpi: f32,
}

impl Default for TargetRenderOptions {
    fn default() -> Self {
        Self {
            page: PageSpec::default(),
            include_scale_bar: true,
            png_dpi: DEFAULT_PNG_DPI,
        }
    }
}

impl TargetRenderOptions {
    /// Set the page.
    #[must_use]
    pub fn with_page(mut self, page: PageSpec) -> Self {
        self.page = page;
        self
    }

    /// Enable or disable the printed scale bar.
    #[must_use]
    pub fn with_scale_bar(mut self, include_scale_bar: bool) -> Self {
        self.include_scale_bar = include_scale_bar;
        self
    }

    /// Set the PNG raster density in dots per inch.
    #[must_use]
    pub fn with_png_dpi(mut self, png_dpi: f32) -> Self {
        self.png_dpi = png_dpi;
        self
    }
}

/// Target-generation failures.
///
/// The variants are the same with and without the `fs` feature; only the
/// file-writing helpers it gates produce [`Io`](Self::Io).
#[derive(Debug)]
#[non_exhaustive]
pub enum TargetGenerationError {
    /// Margin value is negative or non-finite.
    InvalidMargin {
        /// The invalid margin value.
        margin_mm: f32,
    },
    /// DPI value is non-positive or non-finite.
    InvalidDpi {
        /// The invalid DPI value.
        dpi: f32,
    },
    /// A [`PageSize::Custom`] whose dimensions are not finite and positive.
    InvalidPageSize {
        /// The invalid page width in millimeters.
        width_mm: f64,
        /// The invalid page height in millimeters.
        height_mm: f64,
    },
    /// The margin leaves no printable area on the chosen page.
    EmptyPrintableArea {
        /// Page size in millimeters, `[width, height]`.
        page_mm: [f64; 2],
        /// The margin that consumed it.
        margin_mm: f64,
    },
    /// The target does not fit the chosen page at the chosen margin.
    ContentExceedsPage {
        /// Drawn extent of the target in millimeters, `[width, height]`,
        /// including the scale bar strip when one is drawn.
        content_mm: [f64; 2],
        /// Printable area in millimeters, `[width, height]`.
        printable_mm: [f64; 2],
    },
    /// The page has more pixels at the requested density than a PNG raster may
    /// have (600 million). Checked before the raster is allocated; the vector
    /// formats have no such limit.
    RasterTooLarge {
        /// Page size in millimeters, `[width, height]`.
        page_mm: [f64; 2],
        /// The requested raster density.
        dpi: f32,
        /// The largest number of pixels a raster may have.
        max_pixels: u64,
    },
    /// File I/O error while writing a target file (the `write_target_*`
    /// helpers of the `fs` feature).
    Io(std::io::Error),
    /// Encoding the PNG raster failed;
    /// [`source`](std::error::Error::source) is the encoder's error.
    Encoding(Box<dyn std::error::Error + Send + Sync>),
}

impl std::fmt::Display for TargetGenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidMargin { margin_mm } => {
                write!(f, "margin_mm must be finite and >= 0 (got {margin_mm})")
            }
            Self::InvalidDpi { dpi } => {
                write!(f, "dpi must be finite and > 0 (got {dpi})")
            }
            Self::InvalidPageSize {
                width_mm,
                height_mm,
            } => write!(
                f,
                "custom page size must be finite and > 0 (got {width_mm} x {height_mm} mm)"
            ),
            Self::EmptyPrintableArea { page_mm, margin_mm } => write!(
                f,
                "a {margin_mm} mm margin leaves no printable area on a {} x {} mm page",
                page_mm[0], page_mm[1]
            ),
            Self::ContentExceedsPage {
                content_mm,
                printable_mm,
            } => write!(
                f,
                "target needs {} x {} mm but the printable area is only {} x {} mm",
                content_mm[0], content_mm[1], printable_mm[0], printable_mm[1]
            ),
            Self::RasterTooLarge {
                page_mm,
                dpi,
                max_pixels,
            } => write!(
                f,
                "a {} x {} mm page at {dpi} dpi exceeds the largest PNG raster ({max_pixels} pixels); lower png_dpi",
                page_mm[0], page_mm[1]
            ),
            Self::Io(err) => write!(f, "failed to write target output: {err}"),
            Self::Encoding(err) => write!(f, "failed to encode PNG target: {err}"),
        }
    }
}

impl std::error::Error for TargetGenerationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Encoding(err) => Some(err.as_ref()),
            Self::InvalidMargin { .. }
            | Self::InvalidDpi { .. }
            | Self::InvalidPageSize { .. }
            | Self::EmptyPrintableArea { .. }
            | Self::ContentExceedsPage { .. }
            | Self::RasterTooLarge { .. } => None,
        }
    }
}

impl From<std::io::Error> for TargetGenerationError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Per-target drawing geometry. Coded cells are stroked rings around a code
/// band; every other cell is the filled annulus `plain_annulus_mm`. Both
/// share `outer_draw_extent_mm`.
#[derive(Debug, Clone, Copy)]
struct RenderGeometry {
    /// Centerline radius of a coded cell's outer ring.
    outer_radius_mm: f64,
    /// Centerline radius of a coded cell's inner ring.
    inner_radius_mm: f64,
    /// Code band bounds; `None` for plain targets.
    code_band_mm: Option<(f64, f64)>,
    /// Half of the coded ring stroke width; 0 for plain targets.
    ring_half_thickness_mm: f64,
    /// `(hole edge, outer edge)` of a cell without a code: the plain ring of
    /// a plain target, the filled footprint of a coded marker on a sparse
    /// coded one.
    plain_annulus_mm: (f64, f64),
    outer_draw_extent_mm: f64,
}

/// Resolved page geometry for one rendering.
///
/// `printable_*` is the page minus the margin on every edge; the offsets
/// translate board millimeters (first cell at `[0, 0]`) into page millimeters
/// with a top-left origin and `+y` downward.
#[derive(Debug, Clone, Copy)]
struct CanvasLayout {
    canvas_w_mm: f64,
    canvas_h_mm: f64,
    offset_x_mm: f64,
    offset_y_mm: f64,
}

/// Everything a page rendering lays out: the drawing geometry, the page, and
/// the scale bar when one is drawn.
#[derive(Debug, Clone, Copy)]
struct PageLayout {
    geometry: RenderGeometry,
    canvas: CanvasLayout,
    scale_bar: Option<ScaleBarLayout>,
}

/// Axis-aligned box in millimeters.
#[derive(Debug, Clone, Copy, PartialEq)]
struct BoxMm {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl BoxMm {
    fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }

    fn width(self) -> f64 {
        self.max_x - self.min_x
    }

    fn height(self) -> f64 {
        self.max_y - self.min_y
    }
}

/// Scale bar in board millimeters (first cell at `[0, 0]`, `+y` down).
///
/// The bar sits in a strip one bar height below the board's drawn extent,
/// left-aligned with it; its length label sits one bar height to its right,
/// in a box of the bar's height. [`ScaleBarLayout::bounds_mm`] joins the
/// content bounds the page is fitted to, so neither the bar nor the label can
/// overlap a marker, an origin dot or each other.
#[derive(Debug, Clone, Copy)]
struct ScaleBarLayout {
    x0_mm: f64,
    y0_mm: f64,
    bar_len_mm: i32,
    bar_h_mm: f64,
    tick_step_mm: i32,
}

impl ScaleBarLayout {
    /// Width of one label character cell, in bar heights: the raster's 5x7
    /// glyph plus one column of spacing, scaled so the glyph is at most one
    /// bar height tall. The SVG font size is chosen to match (see
    /// [`Self::font_size_mm`]).
    const CHAR_ADVANCE_PER_BAR_H: f64 = 6.0 / 7.0;

    fn label(self) -> String {
        format!("{} mm", self.bar_len_mm)
    }

    /// Clearance between the board and the bar, and between bar and label.
    fn gap_mm(self) -> f64 {
        self.bar_h_mm
    }

    fn bar_box_mm(self) -> BoxMm {
        BoxMm {
            min_x: self.x0_mm,
            min_y: self.y0_mm,
            max_x: self.x0_mm + f64::from(self.bar_len_mm),
            max_y: self.y0_mm + self.bar_h_mm,
        }
    }

    /// Box reserved for the label: right of the bar, on the bar's rows.
    fn label_box_mm(self) -> BoxMm {
        let bar = self.bar_box_mm();
        let min_x = bar.max_x + self.gap_mm();
        let n_chars = self.label().chars().count() as f64;
        BoxMm {
            min_x,
            min_y: bar.min_y,
            max_x: min_x + n_chars * Self::CHAR_ADVANCE_PER_BAR_H * self.bar_h_mm,
            max_y: bar.max_y,
        }
    }

    fn bounds_mm(self) -> BoxMm {
        self.bar_box_mm().union(self.label_box_mm())
    }

    fn tick_w_mm(self) -> f64 {
        (0.08 * self.bar_h_mm).max(0.2)
    }

    /// SVG monospace font size: digits (at most 0.75 em tall in common
    /// monospace faces) set on the bar's bottom edge stay within its height,
    /// and the 0.6 em advance (0.8 bar heights) stays inside the reserved
    /// character cell.
    fn font_size_mm(self) -> f64 {
        self.bar_h_mm / 0.75
    }
}

impl TargetLayout {
    /// Size in millimeters of the printed page this target renders onto,
    /// as `[width, height]`, including the margin on every edge.
    ///
    /// Use it to check a target against a paper size before committing to a
    /// print run — this is the same figure [`TargetLayout::render_target_svg`]
    /// writes into the SVG `width`/`height`, so the two can never disagree.
    /// For the default [`PageSize::FitContent`] both components are equal,
    /// because that page is square.
    ///
    /// ```
    /// # use ringgrid::{TargetLayout, TargetRenderOptions, PageSpec};
    /// // 24x24 cells at 14 mm pitch, Ø11.2 mm markers, the scale bar strip
    /// // (8 mm) below them, 5 mm margin.
    /// let options = TargetRenderOptions::default()
    ///     .with_page(PageSpec::default().with_margin_mm(5.0));
    /// let [w, h] = TargetLayout::rect_24x24().page_size_mm(&options).unwrap();
    /// assert!((w - 351.2).abs() < 1e-3);
    /// assert!((h - 351.2).abs() < 1e-3);
    /// ```
    ///
    /// # Errors
    ///
    /// The page errors of [`TargetGenerationError`]: an invalid margin or page
    /// size, or a target that does not fit the page.
    pub fn page_size_mm(
        &self,
        options: &TargetRenderOptions,
    ) -> Result<[f32; 2], TargetGenerationError> {
        let canvas = page_layout(self, options)?.canvas;
        Ok([canvas.canvas_w_mm as f32, canvas.canvas_h_mm as f32])
    }

    /// Render a printable SVG target.
    ///
    /// Input marker centers stay in normalized board millimeters with the
    /// first cell anchored at `[0, 0]`. The returned SVG translates those
    /// markers onto the page described by [`TargetRenderOptions::page`], in
    /// millimeters with a top-left origin and `+y` increasing downward.
    ///
    /// # Errors
    ///
    /// The page errors of [`page_size_mm`](Self::page_size_mm).
    pub fn render_target_svg(
        &self,
        options: &TargetRenderOptions,
    ) -> Result<String, TargetGenerationError> {
        let PageLayout {
            geometry,
            canvas,
            scale_bar,
        } = page_layout(self, options)?;
        let codebook = target_codebook(self);
        let mut lines = Vec::new();

        lines.push("<?xml version=\"1.0\" encoding=\"UTF-8\"?>".to_string());
        lines.push(format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}mm\" height=\"{}mm\" viewBox=\"0 0 {} {}\">",
            svg_fmt(canvas.canvas_w_mm),
            svg_fmt(canvas.canvas_h_mm),
            svg_fmt(canvas.canvas_w_mm),
            svg_fmt(canvas.canvas_h_mm)
        ));
        lines.push(
            "<rect x=\"0\" y=\"0\" width=\"100%\" height=\"100%\" fill=\"white\"/>".to_string(),
        );

        for (idx, cell) in self.cells().iter().enumerate() {
            let cx = f64::from(cell.xy_mm[0]) + canvas.offset_x_mm;
            let cy = f64::from(cell.xy_mm[1]) + canvas.offset_y_mm;

            match cell.id {
                Some(id) => {
                    lines.push(format!("<g id=\"m{idx}\" data-id=\"{id}\">"));
                    let codeword = codeword_of(&codebook, id);
                    append_coded_marker_svg(&mut lines, cx, cy, geometry, codeword.into());
                    lines.push("</g>".to_string());
                }
                None => {
                    let (hole_mm, outer_mm) = geometry.plain_annulus_mm;
                    lines.push(format!("<g id=\"m{idx}\">"));
                    lines.push(format!(
                        "<path d=\"{}\" fill=\"black\" fill-rule=\"evenodd\"/>",
                        svg_annulus_path(cx, cy, outer_mm, hole_mm)
                    ));
                    lines.push("</g>".to_string());
                }
            }
        }

        if let Some(fiducials) = self.fiducials() {
            lines.push("<g id=\"fiducials\">".to_string());
            for dot in self.fiducial_dots_mm() {
                lines.push(format!(
                    "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"black\"/>",
                    svg_fmt(f64::from(dot[0]) + canvas.offset_x_mm),
                    svg_fmt(f64::from(dot[1]) + canvas.offset_y_mm),
                    svg_fmt(f64::from(fiducials.dot_radius_mm))
                ));
            }
            lines.push("</g>".to_string());
        }

        if let Some(scale_bar) = scale_bar {
            append_scale_bar_svg(&mut lines, scale_bar, canvas);
        }

        lines.push("</svg>".to_string());
        Ok(lines.join("\n") + "\n")
    }

    /// Write a printable SVG target to disk.
    ///
    /// # Errors
    ///
    /// Those of [`render_target_svg`](Self::render_target_svg), and
    /// [`TargetGenerationError::Io`].
    #[cfg(feature = "fs")]
    pub fn write_target_svg(
        &self,
        path: &Path,
        options: &TargetRenderOptions,
    ) -> Result<(), TargetGenerationError> {
        let svg = self.render_target_svg(options)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, svg)?;
        Ok(())
    }

    /// Render a printable PNG target.
    ///
    /// The raster uses integer pixel centers, matching the existing Python
    /// target generator's sampling convention.
    ///
    /// # Errors
    ///
    /// The page errors of [`page_size_mm`](Self::page_size_mm),
    /// [`TargetGenerationError::InvalidDpi`], and
    /// [`TargetGenerationError::RasterTooLarge`] for a page of more than
    /// 600 million pixels.
    pub fn render_target_png(
        &self,
        options: &TargetRenderOptions,
    ) -> Result<GrayImage, TargetGenerationError> {
        let dpi = validated_dpi(options.png_dpi)?;
        let PageLayout {
            geometry,
            canvas,
            scale_bar,
        } = page_layout(self, options)?;
        let codebook = target_codebook(self);

        let pixels_per_mm = dpi / MM_PER_INCH;
        let [width_px, height_px] = raster_size_px(canvas, options.png_dpi, pixels_per_mm)?;
        let mut image = GrayImage::from_pixel(width_px, height_px, Luma([255]));

        let ring_half_thickness_px = geometry.ring_half_thickness_mm * pixels_per_mm;
        let outer_radius_px = geometry.outer_radius_mm * pixels_per_mm;
        let inner_radius_px = geometry.inner_radius_mm * pixels_per_mm;
        let outer_draw_extent_px = geometry.outer_draw_extent_mm * pixels_per_mm;

        let outer_min_sq = square(outer_radius_px - ring_half_thickness_px);
        let outer_max_sq = square(outer_radius_px + ring_half_thickness_px);
        let inner_min_sq = square(inner_radius_px - ring_half_thickness_px);
        let inner_max_sq = square(inner_radius_px + ring_half_thickness_px);
        let code_band_sq = geometry.code_band_mm.map(|(inner_mm, outer_mm)| {
            (
                square(inner_mm * pixels_per_mm),
                square(outer_mm * pixels_per_mm),
            )
        });
        let (plain_min_sq, plain_max_sq) = (
            square(geometry.plain_annulus_mm.0 * pixels_per_mm),
            square(geometry.plain_annulus_mm.1 * pixels_per_mm),
        );
        let bound = outer_draw_extent_px + 2.0;

        for cell in self.cells() {
            let codeword = cell.id.map(|id| u32::from(codeword_of(&codebook, id)));
            let cx = (f64::from(cell.xy_mm[0]) + canvas.offset_x_mm) * pixels_per_mm;
            let cy = (f64::from(cell.xy_mm[1]) + canvas.offset_y_mm) * pixels_per_mm;

            let x0 = (cx - bound).floor().max(0.0) as u32;
            let x1 = ((cx + bound).ceil() + 1.0).min(f64::from(width_px)) as u32;
            let y0 = (cy - bound).floor().max(0.0) as u32;
            let y1 = ((cy + bound).ceil() + 1.0).min(f64::from(height_px)) as u32;
            if x0 >= x1 || y0 >= y1 {
                continue;
            }

            for y in y0..y1 {
                for x in x0..x1 {
                    let dx = f64::from(x) - cx;
                    let dy = f64::from(y) - cy;
                    let dist_sq = dx * dx + dy * dy;
                    let pixel = image.get_pixel_mut(x, y);

                    match codeword {
                        Some(codeword) => {
                            if (outer_min_sq..=outer_max_sq).contains(&dist_sq) {
                                pixel.0[0] = 0;
                            }
                            if (inner_min_sq..=inner_max_sq).contains(&dist_sq) {
                                pixel.0[0] = 0;
                            }
                            if let Some((code_min_sq, code_max_sq)) = code_band_sq
                                && (code_min_sq..=code_max_sq).contains(&dist_sq)
                            {
                                pixel.0[0] = if sector_is_white(codeword, dx, dy) {
                                    255
                                } else {
                                    0
                                };
                            }
                        }
                        None => {
                            // Plain cell: filled annulus.
                            if (plain_min_sq..=plain_max_sq).contains(&dist_sq) {
                                pixel.0[0] = 0;
                            }
                        }
                    }
                }
            }
        }

        if let Some(fiducials) = self.fiducials() {
            let dot_radius_px = f64::from(fiducials.dot_radius_mm) * pixels_per_mm;
            for dot in self.fiducial_dots_mm() {
                let cx = (f64::from(dot[0]) + canvas.offset_x_mm) * pixels_per_mm;
                let cy = (f64::from(dot[1]) + canvas.offset_y_mm) * pixels_per_mm;
                draw_disk(&mut image, cx, cy, dot_radius_px, 0);
            }
        }

        if let Some(scale_bar) = scale_bar {
            draw_scale_bar_raster(&mut image, scale_bar, canvas, pixels_per_mm);
        }

        Ok(image)
    }

    /// Write a printable PNG target to disk.
    ///
    /// This always writes PNG bytes and embeds the requested `dpi` as PNG
    /// physical pixel dimensions (`pHYs`) so the output preserves print scale.
    ///
    /// # Errors
    ///
    /// Those of [`render_target_png`](Self::render_target_png),
    /// [`TargetGenerationError::Encoding`] and [`TargetGenerationError::Io`].
    #[cfg(feature = "fs")]
    pub fn write_target_png(
        &self,
        path: &Path,
        options: &TargetRenderOptions,
    ) -> Result<(), TargetGenerationError> {
        let image = self.render_target_png(options)?;
        let dpi = validated_dpi(options.png_dpi)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let writer = BufWriter::new(File::create(path)?);
        encode_png(writer, &image, dpi)?;
        Ok(())
    }

    /// Render the target as a 2D DXF drawing in millimeters, for laser/CNC
    /// fabrication of a physical target.
    ///
    /// Model space carries real-world millimeters with the board-frame origin
    /// at the first cell. Coordinates are emitted with `y` flipped so that, in
    /// a standard `+y`-up CAD viewer, the drawing matches the printed SVG/PNG
    /// exactly (same handedness — the 16-sector codes are not mirror-symmetric,
    /// so a reflected target would decode to different IDs). Geometry is split
    /// across layers for cut/engrave workflows:
    /// - `rings` — two circles per marker: the ring centerlines of a coded
    ///   cell, the ink boundaries of a plain cell's filled annulus,
    /// - `code` — one closed polyline per dark code-band sector (coded cells),
    /// - `fiducials` — one circle per origin dot.
    pub fn render_target_dxf(&self) -> String {
        let geometry = render_geometry(self);
        let codebook = target_codebook(self);
        let mut lines: Vec<String> = Vec::new();
        dxf_prologue(&mut lines);

        for cell in self.cells() {
            let cx = f64::from(cell.xy_mm[0]);
            let cy = f64::from(cell.xy_mm[1]);
            match cell.id {
                Some(id) => append_coded_marker_dxf(
                    &mut lines,
                    cx,
                    cy,
                    geometry,
                    codeword_of(&codebook, id).into(),
                ),
                None => {
                    let (hole_mm, outer_mm) = geometry.plain_annulus_mm;
                    dxf_circle(&mut lines, DXF_LAYER_RINGS, cx, cy, outer_mm);
                    dxf_circle(&mut lines, DXF_LAYER_RINGS, cx, cy, hole_mm);
                }
            }
        }

        if let Some(fiducials) = self.fiducials() {
            let r = f64::from(fiducials.dot_radius_mm);
            for dot in self.fiducial_dots_mm() {
                dxf_circle(
                    &mut lines,
                    DXF_LAYER_FIDUCIALS,
                    f64::from(dot[0]),
                    f64::from(dot[1]),
                    r,
                );
            }
        }

        dxf_epilogue(&mut lines);
        lines.join("\n") + "\n"
    }

    /// Write a DXF target to disk. See [`TargetLayout::render_target_dxf`].
    ///
    /// # Errors
    ///
    /// [`TargetGenerationError::Io`].
    #[cfg(feature = "fs")]
    pub fn write_target_dxf(&self, path: &Path) -> Result<(), TargetGenerationError> {
        let dxf = self.render_target_dxf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, dxf)?;
        Ok(())
    }

    /// Render every target artifact in one pass, in memory.
    ///
    /// This is the whole target-generation surface in a single call: the
    /// canonical spec JSON plus the SVG, PNG and DXF renderings. Nothing is
    /// optional — rendering all four costs far less than a second round trip
    /// through a language binding, and a consumer simply ignores what it does
    /// not need. Which of them get written to files is a caller's concern.
    ///
    /// Available without the `fs` feature, so WebAssembly consumers get the
    /// same bundle as native ones.
    ///
    /// ```
    /// # use ringgrid::{TargetLayout, TargetRenderOptions};
    /// let bundle = TargetLayout::default_hex()
    ///     .render_target_artifacts(&TargetRenderOptions::default())
    ///     .unwrap();
    /// assert!(bundle.svg_text.starts_with("<?xml"));
    /// assert!(bundle.png_bytes.starts_with(b"\x89PNG"));
    /// assert!(bundle.dxf_text.ends_with("\nEOF\n"));
    /// ```
    ///
    /// # Errors
    ///
    /// Those of [`render_target_png`](Self::render_target_png) and
    /// [`TargetGenerationError::Encoding`].
    pub fn render_target_artifacts(
        &self,
        options: &TargetRenderOptions,
    ) -> Result<TargetArtifacts, TargetGenerationError> {
        // The raster has every check the vector formats have and more, so it
        // goes first.
        let image = self.render_target_png(options)?;
        let svg_text = self.render_target_svg(options)?;
        let dpi = validated_dpi(options.png_dpi)?;
        let mut png_bytes = Vec::new();
        encode_png(&mut png_bytes, &image, dpi)?;
        Ok(TargetArtifacts {
            // Newline-terminated, like every other text artifact here and like
            // `write_json_file`, so writing the bundle reproduces those files byte
            // for byte.
            json_text: format!("{}\n", self.to_json_string()),
            svg_text,
            png_bytes,
            dxf_text: self.render_target_dxf(),
        })
    }
}

/// Every rendered form of one target, held in memory.
///
/// Produced by [`TargetLayout::render_target_artifacts`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct TargetArtifacts {
    /// The canonical target spec, serialized as JSON and newline-terminated.
    pub json_text: String,
    /// The target rendered as an SVG document.
    pub svg_text: String,
    /// The target rendered as PNG bytes, carrying the requested DPI as
    /// physical pixel dimensions (`pHYs`).
    pub png_bytes: Vec<u8>,
    /// The target rendered as a DXF drawing for fabrication.
    pub dxf_text: String,
}

fn append_coded_marker_svg(
    lines: &mut Vec<String>,
    cx: f64,
    cy: f64,
    geometry: RenderGeometry,
    codeword: u32,
) {
    lines.push(format!(
        "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"none\" stroke=\"black\" stroke-width=\"{}\"/>",
        svg_fmt(cx),
        svg_fmt(cy),
        svg_fmt(geometry.outer_radius_mm),
        svg_fmt(2.0 * geometry.ring_half_thickness_mm)
    ));
    lines.push(format!(
        "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"none\" stroke=\"black\" stroke-width=\"{}\"/>",
        svg_fmt(cx),
        svg_fmt(cy),
        svg_fmt(geometry.inner_radius_mm),
        svg_fmt(2.0 * geometry.ring_half_thickness_mm)
    ));

    let (code_band_inner_mm, code_band_outer_mm) = geometry
        .code_band_mm
        .expect("coded markers always have a code band");
    lines.push(format!(
        "<path d=\"{}\" fill=\"white\" fill-rule=\"evenodd\"/>",
        svg_annulus_path(cx, cy, code_band_outer_mm, code_band_inner_mm)
    ));

    let dtheta = 2.0 * PI / CODE_SECTORS as f64;
    for sector in 0..CODE_SECTORS {
        if ((codeword >> sector) & 1) == 1 {
            continue;
        }
        let angle0 = -PI + sector as f64 * dtheta;
        let angle1 = angle0 + dtheta;
        lines.push(format!(
            "<path d=\"{}\" fill=\"black\"/>",
            svg_annular_sector_path(
                cx,
                cy,
                code_band_outer_mm,
                code_band_inner_mm,
                angle0,
                angle1,
            )
        ));
    }
}

// --- DXF (R12) target export ---------------------------------------------

const DXF_LAYER_RINGS: &str = "rings";
const DXF_LAYER_CODE: &str = "code";
const DXF_LAYER_FIDUCIALS: &str = "fiducials";
/// Straight segments per code-band arc (an R12 POLYLINE has no true arc).
const DXF_ARC_SEGMENTS: usize = 12;

/// Format a millimeter coordinate for DXF (fixed precision, no exponent).
fn dxf_fmt(x: f64) -> String {
    let v = if x == 0.0 { 0.0 } else { x }; // collapse "-0" to "0"
    format!("{v:.6}")
}

/// Append a DXF group-code / value pair.
fn dxf_pair(lines: &mut Vec<String>, code: i32, value: &str) {
    lines.push(code.to_string());
    lines.push(value.to_string());
}

fn dxf_layer(lines: &mut Vec<String>, name: &str, color: i32) {
    dxf_pair(lines, 0, "LAYER");
    dxf_pair(lines, 2, name);
    dxf_pair(lines, 70, "0");
    dxf_pair(lines, 62, &color.to_string());
    dxf_pair(lines, 6, "CONTINUOUS");
}

fn dxf_prologue(lines: &mut Vec<String>) {
    // R12 (AC1009) is the most portable DXF flavor for laser/CNC software and
    // needs no object handles.
    dxf_pair(lines, 0, "SECTION");
    dxf_pair(lines, 2, "HEADER");
    dxf_pair(lines, 9, "$ACADVER");
    dxf_pair(lines, 1, "AC1009");
    dxf_pair(lines, 9, "$INSUNITS");
    dxf_pair(lines, 70, "4"); // 4 = millimeters
    dxf_pair(lines, 0, "ENDSEC");

    dxf_pair(lines, 0, "SECTION");
    dxf_pair(lines, 2, "TABLES");
    dxf_pair(lines, 0, "TABLE");
    dxf_pair(lines, 2, "LAYER");
    dxf_pair(lines, 70, "4");
    dxf_layer(lines, "0", 7);
    dxf_layer(lines, DXF_LAYER_RINGS, 5);
    dxf_layer(lines, DXF_LAYER_CODE, 7);
    dxf_layer(lines, DXF_LAYER_FIDUCIALS, 1);
    dxf_pair(lines, 0, "ENDTAB");
    dxf_pair(lines, 0, "ENDSEC");

    dxf_pair(lines, 0, "SECTION");
    dxf_pair(lines, 2, "ENTITIES");
}

fn dxf_epilogue(lines: &mut Vec<String>) {
    dxf_pair(lines, 0, "ENDSEC");
    dxf_pair(lines, 0, "EOF");
}

/// Emit a CIRCLE. `cy` is board mm (`+y` down); flipped to CAD `+y`-up.
fn dxf_circle(lines: &mut Vec<String>, layer: &str, cx: f64, cy: f64, r: f64) {
    dxf_pair(lines, 0, "CIRCLE");
    dxf_pair(lines, 8, layer);
    dxf_pair(lines, 10, &dxf_fmt(cx));
    dxf_pair(lines, 20, &dxf_fmt(-cy));
    dxf_pair(lines, 30, "0.0");
    dxf_pair(lines, 40, &dxf_fmt(r));
}

/// Emit a closed POLYLINE from board-mm vertices (each `y` flipped to `+y`-up).
fn dxf_closed_polyline(lines: &mut Vec<String>, layer: &str, verts: &[(f64, f64)]) {
    dxf_pair(lines, 0, "POLYLINE");
    dxf_pair(lines, 8, layer);
    dxf_pair(lines, 66, "1"); // vertices follow
    dxf_pair(lines, 70, "1"); // closed
    for (vx, vy) in verts {
        dxf_pair(lines, 0, "VERTEX");
        dxf_pair(lines, 8, layer);
        dxf_pair(lines, 10, &dxf_fmt(*vx));
        dxf_pair(lines, 20, &dxf_fmt(-*vy));
        dxf_pair(lines, 30, "0.0");
    }
    dxf_pair(lines, 0, "SEQEND");
}

/// Closed annular-sector polygon in board mm (outer arc forward, inner back).
fn dxf_annular_sector_vertices(
    cx: f64,
    cy: f64,
    r_outer: f64,
    r_inner: f64,
    angle0: f64,
    angle1: f64,
) -> Vec<(f64, f64)> {
    let n = DXF_ARC_SEGMENTS;
    let mut verts = Vec::with_capacity(2 * (n + 1));
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let a = angle0 + (angle1 - angle0) * t;
        verts.push((cx + r_outer * a.cos(), cy + r_outer * a.sin()));
    }
    for i in 0..=n {
        let t = i as f64 / n as f64;
        let a = angle1 + (angle0 - angle1) * t;
        verts.push((cx + r_inner * a.cos(), cy + r_inner * a.sin()));
    }
    verts
}

/// Append a coded marker's DXF outline: the ring circles plus one closed
/// polyline per dark (bit == 0) code-band sector.
fn append_coded_marker_dxf(
    lines: &mut Vec<String>,
    cx: f64,
    cy: f64,
    geometry: RenderGeometry,
    codeword: u32,
) {
    dxf_circle(lines, DXF_LAYER_RINGS, cx, cy, geometry.outer_radius_mm);
    dxf_circle(lines, DXF_LAYER_RINGS, cx, cy, geometry.inner_radius_mm);

    let (code_band_inner_mm, code_band_outer_mm) = geometry
        .code_band_mm
        .expect("coded markers always have a code band");
    let dtheta = 2.0 * PI / CODE_SECTORS as f64;
    for sector in 0..CODE_SECTORS {
        if ((codeword >> sector) & 1) == 1 {
            continue; // bright sector: nothing to cut
        }
        let angle0 = -PI + sector as f64 * dtheta;
        let angle1 = angle0 + dtheta;
        let verts = dxf_annular_sector_vertices(
            cx,
            cy,
            code_band_outer_mm,
            code_band_inner_mm,
            angle0,
            angle1,
        );
        dxf_closed_polyline(lines, DXF_LAYER_CODE, &verts);
    }
}

fn draw_disk(image: &mut GrayImage, cx: f64, cy: f64, radius: f64, value: u8) {
    let width = f64::from(image.width());
    let height = f64::from(image.height());
    let x0 = (cx - radius - 1.0).floor().max(0.0) as u32;
    let x1 = ((cx + radius).ceil() + 1.0).min(width) as u32;
    let y0 = (cy - radius - 1.0).floor().max(0.0) as u32;
    let y1 = ((cy + radius).ceil() + 1.0).min(height) as u32;
    let radius_sq = radius * radius;
    for y in y0..y1 {
        for x in x0..x1 {
            let dx = f64::from(x) - cx;
            let dy = f64::from(y) - cy;
            if dx * dx + dy * dy <= radius_sq {
                image.put_pixel(x, y, Luma([value]));
            }
        }
    }
}

fn validated_margin(margin_mm: f32) -> Result<f64, TargetGenerationError> {
    if margin_mm.is_finite() && margin_mm >= 0.0 {
        Ok(f64::from(margin_mm))
    } else {
        Err(TargetGenerationError::InvalidMargin { margin_mm })
    }
}

/// Raster dimensions of a page, bounded by [`MAX_RASTER_PIXELS`].
fn raster_size_px(
    canvas: CanvasLayout,
    dpi: f32,
    pixels_per_mm: f64,
) -> Result<[u32; 2], TargetGenerationError> {
    let page_mm = [canvas.canvas_w_mm, canvas.canvas_h_mm];
    // In f64, where an oversized product is large or infinite, never wrapped.
    let [w, h] = page_mm.map(|mm| (mm * pixels_per_mm).round().max(1.0));
    if w * h <= MAX_RASTER_PIXELS as f64 {
        // Each side is at least 1 and their product fits, so both fit `u32`.
        Ok([w as u32, h as u32])
    } else {
        Err(TargetGenerationError::RasterTooLarge {
            page_mm,
            dpi,
            max_pixels: MAX_RASTER_PIXELS,
        })
    }
}

fn validated_dpi(dpi: f32) -> Result<f64, TargetGenerationError> {
    if dpi.is_finite() && dpi > 0.0 {
        Ok(f64::from(dpi))
    } else {
        Err(TargetGenerationError::InvalidDpi { dpi })
    }
}

fn encode_png<W: std::io::Write>(
    writer: W,
    image: &GrayImage,
    dpi: f64,
) -> Result<(), TargetGenerationError> {
    let mut encoder = PngEncoder::new(writer, image.width(), image.height());
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(BitDepth::Eight);
    encoder.set_pixel_dims(Some(PixelDimensions {
        xppu: dpi_to_pixels_per_meter(dpi),
        yppu: dpi_to_pixels_per_meter(dpi),
        unit: Unit::Meter,
    }));

    let encoding = |error: png::EncodingError| TargetGenerationError::Encoding(Box::new(error));
    let mut writer = encoder.write_header().map_err(encoding)?;
    writer.write_image_data(image.as_raw()).map_err(encoding)?;
    Ok(())
}

fn sector_is_white(codeword: u32, dx: f64, dy: f64) -> bool {
    let angle = dy.atan2(dx);
    let sector = (((angle / (2.0 * PI)) + 0.5) * CODE_SECTORS as f64).floor() as i32;
    let sector = sector.rem_euclid(CODE_SECTORS as i32) as u32;
    ((codeword >> sector) & 1) == 1
}

/// Codeword table this target's markers are drawn from.
///
/// Plain targets carry no codewords; the returned table is then unused.
fn target_codebook(target: &TargetLayout) -> Codebook {
    match target.coding() {
        MarkerCoding::Coded16(spec) => Codebook::from_profile(spec.codebook_profile),
        MarkerCoding::Plain => Codebook::default(),
    }
}

/// Codeword for an assigned cell ID.
///
/// `TargetLayout` validates every ID against its own profile's table on
/// construction and is immutable, so a missing word is a broken invariant
/// rather than a caller error — there is no way to reach it from the public API.
fn codeword_of(codebook: &Codebook, id: usize) -> u16 {
    codebook
        .word(id)
        .expect("target validation bounds every cell ID to its codebook profile")
}

fn render_geometry(target: &TargetLayout) -> RenderGeometry {
    let ring = target.ring();
    let [hole_mm, _, _, outer_mm] = target.coding().plain_cell_ink_radii_mm_f64(&ring);
    let is_coded = matches!(target.coding(), MarkerCoding::Coded16(_));
    // Match the renderer's historical f32 drawn extent and subtraction.
    let ring_half_thickness_mm = if is_coded {
        f64::from(target.outer_draw_radius_mm() - ring.outer_radius_mm)
    } else {
        0.0
    };

    RenderGeometry {
        outer_radius_mm: f64::from(ring.outer_radius_mm),
        inner_radius_mm: f64::from(ring.inner_radius_mm),
        code_band_mm: target
            .code_band_bounds_mm()
            .map(|(inner, outer)| (f64::from(inner), f64::from(outer))),
        ring_half_thickness_mm,
        plain_annulus_mm: (hole_mm, outer_mm),
        outer_draw_extent_mm: f64::from(target.outer_draw_radius_mm()),
    }
}

/// Drawn board bounds in board mm: marker centers padded by the marker draw
/// extent, unioned with fiducial dot disks (dots may lie outside the marker
/// bounding box and must not be clipped from the canvas).
fn board_bounds_mm(target: &TargetLayout, outer_draw_extent_mm: f64) -> BoxMm {
    let (min_xy, max_xy) = target.marker_bounds_mm();
    let mut bounds = BoxMm {
        min_x: f64::from(min_xy[0]) - outer_draw_extent_mm,
        min_y: f64::from(min_xy[1]) - outer_draw_extent_mm,
        max_x: f64::from(max_xy[0]) + outer_draw_extent_mm,
        max_y: f64::from(max_xy[1]) + outer_draw_extent_mm,
    };
    if let Some(fiducials) = target.fiducials() {
        let r = f64::from(fiducials.dot_radius_mm);
        for dot in target.fiducial_dots_mm() {
            let (x, y) = (f64::from(dot[0]), f64::from(dot[1]));
            bounds = bounds.union(BoxMm {
                min_x: x - r,
                min_y: y - r,
                max_x: x + r,
                max_y: y + r,
            });
        }
    }
    bounds
}

/// Lay out the page: the board, the scale bar below it when requested, and
/// the canvas that holds both.
fn page_layout(
    target: &TargetLayout,
    options: &TargetRenderOptions,
) -> Result<PageLayout, TargetGenerationError> {
    let geometry = render_geometry(target);
    let board = board_bounds_mm(target, geometry.outer_draw_extent_mm);
    let scale_bar = options
        .include_scale_bar
        .then(|| scale_bar_layout(target, board));
    let content = scale_bar.map_or(board, |bar| board.union(bar.bounds_mm()));
    let canvas = canvas_layout(content, &options.page)?;
    Ok(PageLayout {
        geometry,
        canvas,
        scale_bar,
    })
}

fn canvas_layout(content: BoxMm, page: &PageSpec) -> Result<CanvasLayout, TargetGenerationError> {
    let margin_mm = validated_margin(page.margin_mm)?;
    let span_x = content.width();
    let span_y = content.height();

    // `FitContent` sizes the page from the content: a square box, so a printed
    // sheet can be turned without changing which markers fit. Every other size
    // is fixed, and the content is centered in what the margin leaves.
    let (printable_w_mm, printable_h_mm) = match page.fixed_dimensions_mm() {
        None => {
            if let PageSize::Custom {
                width_mm,
                height_mm,
            } = page.size
            {
                return Err(TargetGenerationError::InvalidPageSize {
                    width_mm,
                    height_mm,
                });
            }
            let side_mm = span_x.max(span_y);
            (side_mm, side_mm)
        }
        Some((page_w_mm, page_h_mm)) => {
            let printable_w_mm = page_w_mm - 2.0 * margin_mm;
            let printable_h_mm = page_h_mm - 2.0 * margin_mm;
            if printable_w_mm <= 0.0 || printable_h_mm <= 0.0 {
                return Err(TargetGenerationError::EmptyPrintableArea {
                    page_mm: [page_w_mm, page_h_mm],
                    margin_mm,
                });
            }
            if span_x > printable_w_mm || span_y > printable_h_mm {
                return Err(TargetGenerationError::ContentExceedsPage {
                    content_mm: [span_x, span_y],
                    printable_mm: [printable_w_mm, printable_h_mm],
                });
            }
            (printable_w_mm, printable_h_mm)
        }
    };

    Ok(CanvasLayout {
        canvas_w_mm: printable_w_mm + 2.0 * margin_mm,
        canvas_h_mm: printable_h_mm + 2.0 * margin_mm,
        offset_x_mm: margin_mm + 0.5 * (printable_w_mm - span_x) - content.min_x,
        offset_y_mm: margin_mm + 0.5 * (printable_h_mm - span_y) - content.min_y,
    })
}

/// Scale bar for a board whose drawn extent is `board`: about half the board
/// width, rounded to 10 mm and kept within 10..=100 mm, one bar height below
/// the board's lowest ink.
fn scale_bar_layout(target: &TargetLayout, board: BoxMm) -> ScaleBarLayout {
    let bar_h_mm = (0.4 * f64::from(target.pitch_mm())).clamp(2.0, 4.0);
    let bar_len_mm = (((0.5 * board.width()) / 10.0).round() as i32 * 10).clamp(10, 100);
    let tick_step_mm = if bar_len_mm >= 50 {
        10
    } else if bar_len_mm >= 20 {
        5
    } else {
        1
    };
    ScaleBarLayout {
        x0_mm: board.min_x,
        // One gap (a bar height, see `ScaleBarLayout::gap_mm`) below the board.
        y0_mm: board.max_y + bar_h_mm,
        bar_len_mm,
        bar_h_mm,
        tick_step_mm,
    }
}

fn append_scale_bar_svg(lines: &mut Vec<String>, layout: ScaleBarLayout, canvas: CanvasLayout) {
    let x0 = layout.x0_mm + canvas.offset_x_mm;
    let y0 = layout.y0_mm + canvas.offset_y_mm;
    let label_box = layout.label_box_mm();

    lines.push("<g id=\"scale_bar\">".to_string());
    lines.push(format!(
        "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"black\"/>",
        svg_fmt(x0),
        svg_fmt(y0),
        svg_fmt(f64::from(layout.bar_len_mm)),
        svg_fmt(layout.bar_h_mm)
    ));

    let n_ticks = layout.bar_len_mm / layout.tick_step_mm;
    for i in 0..=n_ticks {
        let tx = x0 + f64::from(i * layout.tick_step_mm);
        lines.push(format!(
            "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"white\" stroke-width=\"{}\"/>",
            svg_fmt(tx),
            svg_fmt(y0),
            svg_fmt(tx),
            svg_fmt(y0 + layout.bar_h_mm),
            svg_fmt(layout.tick_w_mm())
        ));
    }

    lines.push(format!(
        "<text x=\"{}\" y=\"{}\" fill=\"black\" font-size=\"{}\" font-family=\"monospace\">{}</text>",
        svg_fmt(label_box.min_x + canvas.offset_x_mm),
        svg_fmt(label_box.max_y + canvas.offset_y_mm),
        svg_fmt(layout.font_size_mm()),
        layout.label()
    ));
    lines.push("</g>".to_string());
}

/// Pixel geometry of a rasterized scale bar: the bar, its tick columns and
/// the 5x7 label, all as half-open pixel ranges.
#[derive(Debug, Clone, PartialEq)]
struct ScaleBarRaster {
    bar_x: (i32, i32),
    bar_y: (i32, i32),
    tick_xs: Vec<i32>,
    tick_w: i32,
    /// Label origin and glyph scale; `None` when the bar is under 7 pixels
    /// tall, too small for a legible 5x7 label.
    label: Option<(i32, i32, i32)>,
}

impl ScaleBarRaster {
    fn new(layout: ScaleBarLayout, canvas: CanvasLayout, pixels_per_mm: f64) -> Self {
        let px = |mm: f64| (mm * pixels_per_mm).round() as i32;
        let bar = layout.bar_box_mm();
        let x0 = px(bar.min_x + canvas.offset_x_mm);
        let y0 = px(bar.min_y + canvas.offset_y_mm);
        let x1 = px(bar.max_x + canvas.offset_x_mm);
        let y1 = px(bar.max_y + canvas.offset_y_mm).max(y0 + 1);
        let tick_xs = (0..=layout.bar_len_mm / layout.tick_step_mm)
            .map(|i| px(bar.min_x + f64::from(i * layout.tick_step_mm) + canvas.offset_x_mm))
            .collect();

        // Glyphs at most one bar height tall, vertically centred on the bar,
        // starting at the reserved label box.
        let scale = (y1 - y0) / 7;
        let label = (scale > 0).then(|| {
            let label_x = px(layout.label_box_mm().min_x + canvas.offset_x_mm);
            (label_x, y0 + (y1 - y0 - 7 * scale) / 2, scale)
        });

        Self {
            bar_x: (x0, x1),
            bar_y: (y0, y1),
            tick_xs,
            tick_w: px(layout.tick_w_mm()).max(1),
            label,
        }
    }
}

fn draw_scale_bar_raster(
    image: &mut GrayImage,
    layout: ScaleBarLayout,
    canvas: CanvasLayout,
    pixels_per_mm: f64,
) {
    let raster = ScaleBarRaster::new(layout, canvas, pixels_per_mm);
    let width = image.width() as i32;
    let height = image.height() as i32;
    let (x0, x1) = (raster.bar_x.0.max(0), raster.bar_x.1.min(width));
    let (y0, y1) = (raster.bar_y.0.max(0), raster.bar_y.1.min(height));

    for y in y0..y1 {
        for x in x0..x1 {
            image.put_pixel(x as u32, y as u32, Luma([0]));
        }
    }

    let half = raster.tick_w / 2;
    for &tx in &raster.tick_xs {
        for col in (tx - half)..(tx - half + raster.tick_w) {
            if (x0..x1).contains(&col) {
                for y in y0..y1 {
                    image.put_pixel(col as u32, y as u32, Luma([255]));
                }
            }
        }
    }

    if let Some((label_x, label_y, scale)) = raster.label {
        draw_text_5x7_u8(image, label_x, label_y, &layout.label(), scale, 0);
    }
}

fn draw_text_5x7_u8(image: &mut GrayImage, x0: i32, y0: i32, text: &str, scale: i32, value: u8) {
    if scale <= 0 {
        return;
    }

    let width = image.width() as i32;
    let height = image.height() as i32;
    let mut cursor_x = x0;

    for ch in text.chars() {
        let glyph = font_5x7(ch);
        for (row, bits) in glyph.iter().enumerate() {
            for col in 0..5 {
                if ((bits >> (4 - col)) & 1) == 0 {
                    continue;
                }

                let px0 = cursor_x + col * scale;
                let py0 = y0 + row as i32 * scale;
                let px1 = px0 + scale;
                let py1 = py0 + scale;
                if px1 <= 0 || py1 <= 0 || px0 >= width || py0 >= height {
                    continue;
                }

                let sx0 = px0.max(0);
                let sy0 = py0.max(0);
                let sx1 = px1.min(width);
                let sy1 = py1.min(height);
                for y in sy0..sy1 {
                    for x in sx0..sx1 {
                        image.put_pixel(x as u32, y as u32, Luma([value]));
                    }
                }
            }
        }
        cursor_x += 6 * scale;
    }
}

fn font_5x7(ch: char) -> &'static [u8; 7] {
    const ZERO: [u8; 7] = [
        0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110,
    ];
    const ONE: [u8; 7] = [
        0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
    ];
    const TWO: [u8; 7] = [
        0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111,
    ];
    const THREE: [u8; 7] = [
        0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
    ];
    const FOUR: [u8; 7] = [
        0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
    ];
    const FIVE: [u8; 7] = [
        0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
    ];
    const SIX: [u8; 7] = [
        0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
    ];
    const SEVEN: [u8; 7] = [
        0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
    ];
    const EIGHT: [u8; 7] = [
        0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
    ];
    const NINE: [u8; 7] = [
        0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
    ];
    const LOWER_M: [u8; 7] = [
        0b00000, 0b00000, 0b11010, 0b10101, 0b10101, 0b10101, 0b10101,
    ];
    const SPACE: [u8; 7] = [0; 7];

    match ch {
        '0' => &ZERO,
        '1' => &ONE,
        '2' => &TWO,
        '3' => &THREE,
        '4' => &FOUR,
        '5' => &FIVE,
        '6' => &SIX,
        '7' => &SEVEN,
        '8' => &EIGHT,
        '9' => &NINE,
        'm' => &LOWER_M,
        ' ' => &SPACE,
        _ => &SPACE,
    }
}

fn svg_fmt(x: f64) -> String {
    let trimmed = format!("{x:.4}");
    trimmed
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string()
}

fn svg_annulus_path(cx: f64, cy: f64, r_outer: f64, r_inner: f64) -> String {
    let ox = cx + r_outer;
    let ix = cx + r_inner;
    format!(
        "M {} {} A {} {} 0 1 1 {} {} A {} {} 0 1 1 {} {} Z M {} {} A {} {} 0 1 0 {} {} A {} {} 0 1 0 {} {} Z",
        svg_fmt(ox),
        svg_fmt(cy),
        svg_fmt(r_outer),
        svg_fmt(r_outer),
        svg_fmt(cx - r_outer),
        svg_fmt(cy),
        svg_fmt(r_outer),
        svg_fmt(r_outer),
        svg_fmt(ox),
        svg_fmt(cy),
        svg_fmt(ix),
        svg_fmt(cy),
        svg_fmt(r_inner),
        svg_fmt(r_inner),
        svg_fmt(cx - r_inner),
        svg_fmt(cy),
        svg_fmt(r_inner),
        svg_fmt(r_inner),
        svg_fmt(ix),
        svg_fmt(cy)
    )
}

fn svg_annular_sector_path(
    cx: f64,
    cy: f64,
    r_outer: f64,
    r_inner: f64,
    angle0_rad: f64,
    angle1_rad: f64,
) -> String {
    let x0o = cx + r_outer * angle0_rad.cos();
    let y0o = cy + r_outer * angle0_rad.sin();
    let x1o = cx + r_outer * angle1_rad.cos();
    let y1o = cy + r_outer * angle1_rad.sin();
    let x1i = cx + r_inner * angle1_rad.cos();
    let y1i = cy + r_inner * angle1_rad.sin();
    let x0i = cx + r_inner * angle0_rad.cos();
    let y0i = cy + r_inner * angle0_rad.sin();

    format!(
        "M {} {} A {} {} 0 0 1 {} {} L {} {} A {} {} 0 0 0 {} {} Z",
        svg_fmt(x0o),
        svg_fmt(y0o),
        svg_fmt(r_outer),
        svg_fmt(r_outer),
        svg_fmt(x1o),
        svg_fmt(y1o),
        svg_fmt(x1i),
        svg_fmt(y1i),
        svg_fmt(r_inner),
        svg_fmt(r_inner),
        svg_fmt(x0i),
        svg_fmt(y0i)
    )
}

fn square(x: f64) -> f64 {
    x * x
}

fn dpi_to_pixels_per_meter(dpi: f64) -> u32 {
    (dpi * 1000.0 / MM_PER_INCH).round() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::{CodedRingSpec, OriginDots};

    #[test]
    fn rejects_invalid_svg_margin() {
        let target = TargetLayout::default_hex();
        let err = target
            .render_target_svg(
                &TargetRenderOptions::default().with_page(PageSpec::default().with_margin_mm(-1.0)),
            )
            .expect_err("negative margin must fail");
        assert!(matches!(err, TargetGenerationError::InvalidMargin { .. }));
    }

    #[test]
    fn rejects_invalid_png_dpi() {
        let target = TargetLayout::default_hex();
        let err = target
            .render_target_png(&TargetRenderOptions::default().with_png_dpi(0.0))
            .expect_err("non-positive dpi must fail");
        assert!(matches!(err, TargetGenerationError::InvalidDpi { .. }));
    }

    #[test]
    fn render_geometry_uses_ring_edges_for_code_band() {
        let ring_width_mm = 1.152_f32;
        let target =
            TargetLayout::coded_hex(7.0, 3, 4, 4.8, 2.8, ring_width_mm).expect("valid geometry");
        let geometry = render_geometry(&target);

        let ring = target.ring();
        let half = 0.5 * f64::from(ring_width_mm);
        let (code_inner, code_outer) = geometry.code_band_mm.expect("coded band");
        assert!((code_inner - (f64::from(ring.inner_radius_mm) + half)).abs() < 1e-6);
        assert!((code_outer - (f64::from(ring.outer_radius_mm) - half)).abs() < 1e-6);
        assert!(
            (geometry.outer_draw_extent_mm - (f64::from(ring.outer_radius_mm) + half)).abs() < 1e-6
        );
    }

    #[test]
    fn svg_codewords_follow_id_assignment() {
        // A board whose first marker carries a non-sequential ID must render
        // that ID's codeword (regression: rendering used the cell index).
        let base = TargetLayout::coded_hex(8.0, 3, 4, 4.8, 3.2, 1.152).expect("valid geometry");
        let n = base.n_cells();
        // Reverse assignment: cell i gets ID n-1-i.
        let ids: Vec<usize> = (0..n).rev().collect();
        let target = TargetLayout::new(
            base.name().to_string(),
            *base.lattice(),
            base.ring(),
            MarkerCoding::Coded16(CodedRingSpec::new(1.152).with_id_assignment(ids)),
            None,
        )
        .expect("valid board");

        let svg = target
            .render_target_svg(&TargetRenderOptions::default())
            .expect("render");
        assert!(
            svg.contains(&format!("<g id=\"m0\" data-id=\"{}\">", n - 1)),
            "first cell must carry the assigned (reversed) ID"
        );
    }

    /// A 6×6 rect board coding every second row and column.
    fn sparse_rect() -> TargetLayout {
        TargetLayout::new(
            "sparse_rect",
            crate::LatticeGeometry::Rect(crate::RectGeometry {
                rows: 6,
                cols: 6,
                pitch_mm: 14.0,
            }),
            crate::RingGeometry {
                outer_radius_mm: 4.8,
                inner_radius_mm: 3.2,
            },
            MarkerCoding::Coded16(
                CodedRingSpec::new(1.152)
                    .with_code_period(std::num::NonZeroU32::new(2).expect("non-zero")),
            ),
            None,
        )
        .expect("valid sparse target")
    }

    /// Coded markers sit exactly on the coded cells; every other cell is a
    /// solid annulus from the coded hole edge (r − h = 2.624 mm) to the coded
    /// outer edge (R + h = 5.376 mm), so its code-band radius is all ink.
    #[test]
    fn sparse_png_draws_codes_on_coded_cells_and_filled_footprints_elsewhere() {
        let target = sparse_rect();
        assert_eq!(target.n_coded_cells(), 9);
        let png = target
            .render_target_png(
                &TargetRenderOptions::default()
                    .with_png_dpi(254.0) // 10 px per mm
                    .with_scale_bar(false),
            )
            .expect("render png");
        // FitContent, no margin: board mm map to page mm by the draw extent.
        let offset_mm = f64::from(target.outer_draw_radius_mm());
        let sample = |cell: &crate::TargetCell, radius_mm: f64, angle: f64| {
            let x = (f64::from(cell.xy_mm[0]) + offset_mm + radius_mm * angle.cos()) * 10.0;
            let y = (f64::from(cell.xy_mm[1]) + offset_mm + radius_mm * angle.sin()) * 10.0;
            // Off the page counts as paper.
            png.get_pixel_checked(x.round() as u32, y.round() as u32)
                .map_or(255, |p| p.0[0])
        };
        let angles: Vec<f64> = (0..64).map(|i| f64::from(i) * PI / 32.0 + 0.01).collect();
        for cell in target.cells() {
            // Shared by both kinds: white hole, inked hole edge, white outside.
            for &a in &angles {
                assert_eq!(sample(cell, 2.3, a), 255, "{:?} hole", cell.coord);
                assert_eq!(sample(cell, 2.9, a), 0, "{:?} inner ink", cell.coord);
                assert_eq!(sample(cell, 5.1, a), 0, "{:?} outer ink", cell.coord);
                assert_eq!(sample(cell, 5.7, a), 255, "{:?} outside", cell.coord);
            }
            // Code-band midline (4.0 mm): plain cells are solid, coded cells
            // show their codeword's bright sectors.
            let band: Vec<u8> = angles.iter().map(|&a| sample(cell, 4.0, a)).collect();
            match cell.id {
                Some(_) => assert!(band.contains(&255), "{:?} coded band", cell.coord),
                None => assert!(band.iter().all(|&v| v == 0), "{:?} filled", cell.coord),
            }
        }
    }

    #[test]
    fn sparse_svg_and_dxf_mark_coded_cells_and_fill_the_rest() {
        let target = sparse_rect();
        let n_plain = target.n_cells() - target.n_coded_cells();

        let svg = target
            .render_target_svg(&TargetRenderOptions::default())
            .expect("render svg");
        assert_eq!(svg.matches("data-id=").count(), target.n_coded_cells());
        assert_eq!(svg.matches("<g id=\"m").count(), target.n_cells());
        // Two stroked rings per coded cell; plain cells are one filled path
        // whose arcs run at the coded footprint's edges.
        assert_eq!(
            svg.matches("stroke=\"black\"").count(),
            2 * target.n_coded_cells()
        );
        assert_eq!(svg.matches("A 5.376 5.376 ").count(), 2 * n_plain);
        assert_eq!(svg.matches("A 2.624 2.624 ").count(), 2 * n_plain);

        let dxf = target.render_target_dxf();
        assert_eq!(dxf.matches("\nCIRCLE\n").count(), 2 * target.n_cells());
        assert_eq!(dxf.matches("\n40\n5.376000\n").count(), n_plain);
        assert_eq!(dxf.matches("\n40\n2.624000\n").count(), n_plain);
        assert_eq!(
            dxf.matches("\n40\n4.800000\n").count(),
            target.n_coded_cells()
        );
    }

    #[test]
    fn plain_target_renders_annuli_and_dots() {
        let target = TargetLayout::rect_24x24();

        let svg = target
            .render_target_svg(&TargetRenderOptions::default())
            .expect("render svg");
        assert!(svg.contains("<g id=\"fiducials\">"));
        assert!(!svg.contains("data-id"), "plain markers carry no IDs");
        assert!(
            !svg.contains("stroke=\"black\""),
            "plain rings are filled, not stroked"
        );

        // Low-DPI raster for speed: check center-line intensity profile.
        let png = target
            .render_target_png(
                &TargetRenderOptions::default()
                    .with_png_dpi(25.4) // 1 px per mm
                    .with_scale_bar(false),
            )
            .expect("render png");

        // First ring center is at (5.6, 5.6) mm from the page edge.
        let cx = 5.6f64;
        let probe = |dx: f64, dy: f64| {
            png.get_pixel((cx + dx).round() as u32, (cx + dy).round() as u32)
                .0[0]
        };
        assert_eq!(probe(0.0, 0.0), 255, "ring center is white");
        assert_eq!(probe(4.0, 0.0), 0, "annulus interior is black");
        assert_eq!(probe(6.5, 0.0), 255, "outside the ring is white");

        // Auto-placed origin dot triad clusters at the board center: one dot
        // sits in the central gap at (161, 161) board mm -> page (166.6, 166.6).
        let dot = png.get_pixel(167, 167).0[0];
        assert_eq!(dot, 0, "fiducial dot is black");
    }

    #[test]
    fn derived_fiducial_dots_render_inside_the_canvas() {
        // Dot positions are derived from the lattice and validated to sit
        // inside the marker field, so they can no longer be clipped off the
        // page. Render at 1 px/mm and check each dot is actually inked.
        let target = TargetLayout::plain_rect(14.0, 8, 8, 5.6, 2.8, OriginDots::Auto)
            .expect("valid plain rect");
        assert_eq!(
            target.fiducial_dots_mm(),
            [[49.0, 49.0], [35.0, 49.0], [49.0, 63.0]]
        );

        let png = target
            .render_target_png(
                &TargetRenderOptions::default()
                    .with_png_dpi(25.4) // 1 px per mm
                    .with_scale_bar(false),
            )
            .expect("render png");

        // Content box: cell centers 0..98 mm padded by the 5.6 mm draw extent,
        // so board mm map to page px with a +5.6 mm offset.
        for dot in target.fiducial_dots_mm() {
            let x = (dot[0] + 5.6).round() as u32;
            let y = (dot[1] + 5.6).round() as u32;
            assert!(x < png.width() && y < png.height(), "dot {dot:?} on canvas");
            assert_eq!(png.get_pixel(x, y).0[0], 0, "dot {dot:?} is drawn");
        }
    }

    #[test]
    fn plain_target_dxf_has_ring_and_dot_circles_only() {
        let target = TargetLayout::rect_24x24();
        let dxf = target.render_target_dxf();

        assert!(dxf.starts_with("0\nSECTION\n"), "DXF starts with a section");
        assert!(dxf.contains("\nENTITIES\n"), "has an entities section");
        assert!(dxf.contains("\n$INSUNITS\n70\n4\n"), "declares millimeters");
        assert!(dxf.ends_with("\nEOF\n"), "terminates with EOF");
        assert!(
            dxf.contains("\nfiducials\n"),
            "declares the fiducials layer"
        );

        // Plain markers: two boundary circles each, plus one circle per dot.
        let circles = dxf.matches("\nCIRCLE\n").count();
        assert_eq!(circles, 2 * target.n_cells() + 3);
        assert_eq!(
            dxf.matches("\nPOLYLINE\n").count(),
            0,
            "plain markers have no code-band sectors"
        );
    }

    #[test]
    fn coded_target_dxf_emits_ring_circles_and_dark_sectors() {
        let target = TargetLayout::coded_hex(8.0, 3, 4, 4.8, 3.2, 1.152).expect("valid geometry");
        let dxf = target.render_target_dxf();

        // Two ring circles per marker; no fiducials on the coded hex preset.
        assert_eq!(dxf.matches("\nCIRCLE\n").count(), 2 * target.n_cells());
        assert!(
            dxf.matches("\nPOLYLINE\n").count() > 0,
            "coded markers cut dark code-band sectors"
        );
    }

    fn scale_bar_targets() -> Vec<TargetLayout> {
        vec![
            TargetLayout::default_hex(),
            TargetLayout::rect_24x24(),
            sparse_rect(),
            TargetLayout::new(
                "tiny_hex",
                crate::LatticeGeometry::Hex(crate::HexGeometry {
                    rows: 3,
                    long_row_cols: 4,
                    pitch_mm: 8.0,
                }),
                crate::RingGeometry {
                    outer_radius_mm: 4.8,
                    inner_radius_mm: 3.2,
                },
                MarkerCoding::Coded16(CodedRingSpec::new(1.152)),
                None,
            )
            .expect("valid tiny target"),
        ]
    }

    /// The bar sits below every marker and dot, the label to the right of the
    /// bar, and the page holds all of it — for square boards with no margin,
    /// where a bar placed in the margin used to land on the last row.
    #[test]
    fn scale_bar_and_label_clear_the_board_and_each_other() {
        for target in scale_bar_targets() {
            let name = target.name().to_string();
            let options = TargetRenderOptions::default();
            let layout = page_layout(&target, &options).expect("layout");
            let bar = layout.scale_bar.expect("scale bar requested");
            let board = board_bounds_mm(&target, layout.geometry.outer_draw_extent_mm);
            let (bar_box, label_box) = (bar.bar_box_mm(), bar.label_box_mm());
            let eps = 1e-9;

            assert!(bar_box.min_y >= board.max_y + bar.gap_mm() - eps, "{name}");
            assert!(
                label_box.min_y >= board.max_y + bar.gap_mm() - eps,
                "{name}"
            );
            assert!(
                label_box.min_x >= bar_box.max_x + bar.gap_mm() - eps,
                "{name}"
            );
            assert!(
                label_box.width() > 0.0 && label_box.height() > 0.0,
                "{name}"
            );

            let canvas = layout.canvas;
            for b in [board, bar_box, label_box] {
                assert!(b.min_x + canvas.offset_x_mm >= -eps, "{name}");
                assert!(b.min_y + canvas.offset_y_mm >= -eps, "{name}");
                assert!(
                    b.max_x + canvas.offset_x_mm <= canvas.canvas_w_mm + eps,
                    "{name}"
                );
                assert!(
                    b.max_y + canvas.offset_y_mm <= canvas.canvas_h_mm + eps,
                    "{name}"
                );
            }
        }
    }

    /// Without a scale bar the page fits the board alone.
    #[test]
    fn disabled_scale_bar_reserves_no_strip() {
        let target = TargetLayout::rect_24x24();
        let options = TargetRenderOptions::default().with_scale_bar(false);
        let layout = page_layout(&target, &options).expect("layout");
        let board = board_bounds_mm(&target, layout.geometry.outer_draw_extent_mm);
        assert!(layout.scale_bar.is_none());
        assert!((layout.canvas.canvas_h_mm - board.height()).abs() < 1e-9);
    }

    /// In the raster the board's ink ends above the bar, the label's ink lies
    /// right of the bar with white columns between them, and the label is
    /// drawn within the bar's rows.
    #[test]
    fn raster_scale_bar_label_never_touches_bar_or_board() {
        for target in scale_bar_targets() {
            let name = target.name().to_string();
            let options = TargetRenderOptions::default().with_png_dpi(100.0);
            let image = target.render_target_png(&options).expect("png");
            let layout = page_layout(&target, &options).expect("layout");
            let bar = layout.scale_bar.expect("scale bar requested");
            let ppmm = 100.0 / MM_PER_INCH;
            let raster = ScaleBarRaster::new(bar, layout.canvas, ppmm);
            let ink = |x: i32, y: i32| image.get_pixel(x as u32, y as u32).0[0] < 128;
            let width = image.width() as i32;

            let board = board_bounds_mm(&target, layout.geometry.outer_draw_extent_mm);
            let board_bottom = ((board.max_y + layout.canvas.offset_y_mm) * ppmm).ceil() as i32;
            for y in board_bottom..raster.bar_y.0 {
                assert!((0..width).all(|x| !ink(x, y)), "{name}: ink in gap row {y}");
            }

            let (label_x, _, _) = raster.label.expect("legible label at 100 dpi");
            assert!(label_x > raster.bar_x.1, "{name}");
            let label_ink: Vec<(i32, i32)> = (raster.bar_x.1..width)
                .flat_map(|x| (raster.bar_y.0..raster.bar_y.1).map(move |y| (x, y)))
                .filter(|&(x, y)| ink(x, y))
                .collect();
            assert!(!label_ink.is_empty(), "{name}: label drawn");
            let first_label_col = label_ink.iter().map(|p| p.0).min().expect("label ink");
            assert!(
                first_label_col > raster.bar_x.1,
                "{name}: white gap after bar"
            );
            for y in (raster.bar_y.1)..(image.height() as i32) {
                assert!(
                    (0..width).all(|x| !ink(x, y)),
                    "{name}: ink below the bar row {y}"
                );
            }
        }
    }

    /// A raster too large to allocate is a typed error from both PNG paths,
    /// and an A0 sheet at 600 dpi is within the limit.
    #[test]
    fn oversized_rasters_are_rejected_before_allocation() {
        let target = TargetLayout::default_hex();
        let huge_page = PageSpec::new(PageSize::Custom {
            width_mm: 1e9,
            height_mm: 1e9,
        });
        for options in [
            TargetRenderOptions::default().with_png_dpi(1e6),
            TargetRenderOptions::default().with_png_dpi(f32::MAX),
            TargetRenderOptions::default().with_page(huge_page),
        ] {
            let png = target.render_target_png(&options);
            assert!(
                matches!(png, Err(TargetGenerationError::RasterTooLarge { .. })),
                "{options:?}"
            );
            assert!(matches!(
                target.render_target_artifacts(&options),
                Err(TargetGenerationError::RasterTooLarge { .. })
            ));
            assert!(target.render_target_svg(&options).is_ok());
        }
        let a0 = CanvasLayout {
            canvas_w_mm: 841.0,
            canvas_h_mm: 1189.0,
            offset_x_mm: 0.0,
            offset_y_mm: 0.0,
        };
        assert_eq!(
            raster_size_px(a0, 600.0, 600.0 / MM_PER_INCH).expect("A0 at 600 dpi"),
            [19_866, 28_087]
        );
    }
}
