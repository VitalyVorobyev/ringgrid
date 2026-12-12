//! Build targets in code, write their print artifacts, fit one to a screen.
//!
//! The book's Targets, Generate & Print and Screen Targets pages include this
//! file.
//!
//! ```bash
//! cargo run --example book_targets -- ./out/book_targets
//! ```

use std::error::Error;
use std::num::NonZeroU32;
use std::path::Path;

use ringgrid::{
    CodebookProfile, CodedRingSpec, LatticeGeometry, MarkerCoding, OriginDots, OriginFiducials,
    PageOrientation, PageSize, PageSpec, RectGeometry, RingGeometry, ScreenTargetOptions,
    TargetLayout, TargetRenderOptions,
};

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir = std::env::args().nth(1).unwrap_or_else(|| "out".to_string());
    let out_dir = Path::new(&out_dir);
    std::fs::create_dir_all(out_dir)?;

    // ANCHOR: constructors
    // Arguments: pitch_mm, rows, long_row_cols (hex) or cols (rect),
    // outer and inner ring radius (mm), then the coded ring stroke width (mm)
    // or the origin dots.
    let hex_coded = TargetLayout::coded_hex(8.0, 15, 14, 4.8, 3.2, 1.152)?;
    let rect_coded = TargetLayout::coded_rect(14.0, 20, 20, 4.8, 3.2, 1.152)?;
    let hex_plain_dots = TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, OriginDots::Auto)?;
    let hex_plain = TargetLayout::plain_hex(8.0, 15, 14, 4.8, 3.2, OriginDots::None)?;
    let rect_plain_dots = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::Auto)?;
    let rect_plain = TargetLayout::plain_rect(14.0, 24, 24, 5.6, 2.8, OriginDots::None)?;
    // ANCHOR_END: constructors

    // ANCHOR: sparse
    // A 100 x 100 rect board: 10 000 cells, more than any codebook holds.
    // Coding every 3rd row and column leaves 34 x 34 = 1 156 coded cells.
    let spec = CodedRingSpec::new(1.152)
        .with_codebook_profile(CodebookProfile::Extended)
        .with_code_period(NonZeroU32::new(3).unwrap());
    let sparse = TargetLayout::coded(
        LatticeGeometry::Rect(RectGeometry {
            rows: 100,
            cols: 100,
            pitch_mm: 14.0,
        }),
        RingGeometry {
            outer_radius_mm: 4.8,
            inner_radius_mm: 3.2,
        },
        spec,
    )?;
    assert_eq!((sparse.n_cells(), sparse.n_coded_cells()), (10_000, 1_156));
    // A built target can be re-coded too.
    let hex_k2 = hex_coded
        .clone()
        .with_code_period(NonZeroU32::new(2).unwrap())?;
    // ANCHOR_END: sparse

    // ANCHOR: compose
    // The general form, here to choose the origin-dot radius yourself.
    let custom = TargetLayout::new(
        "my_rect",
        LatticeGeometry::Rect(RectGeometry {
            rows: 12,
            cols: 12,
            pitch_mm: 14.0,
        }),
        RingGeometry {
            outer_radius_mm: 5.6,
            inner_radius_mm: 2.8,
        },
        MarkerCoding::Plain,
        Some(OriginFiducials { dot_radius_mm: 1.4 }),
    )?;
    // ANCHOR_END: compose

    // ANCHOR: write
    let target = hex_coded.clone().with_name("lab_hex_coded")?;
    let options = TargetRenderOptions::default()
        .with_page(PageSpec::default().with_margin_mm(5.0))
        .with_png_dpi(600.0);

    // Check the physical size before printing.
    let [width_mm, height_mm] = target.page_size_mm(&options)?;
    println!("{}: {width_mm:.1} x {height_mm:.1} mm", target.name());

    target.write_json_file(&out_dir.join("target_spec.json"))?;
    target.write_target_svg(&out_dir.join("target_print.svg"), &options)?;
    target.write_target_png(&out_dir.join("target_print.png"), &options)?;
    target.write_target_dxf(&out_dir.join("target_print.dxf"))?;
    // ANCHOR_END: write

    // ANCHOR: page
    // A fixed sheet: the content is centred inside the margin, and rendering
    // fails with `ContentExceedsPage` instead of cropping.
    let a4 = TargetRenderOptions::default().with_page(
        PageSpec::new(PageSize::A4)
            .with_orientation(PageOrientation::Landscape)
            .with_margin_mm(10.0),
    );
    let small = TargetLayout::coded_hex(8.0, 5, 5, 4.8, 3.2, 1.152)?;
    assert_eq!(small.page_size_mm(&a4)?, [297.0, 210.0]);
    // ANCHOR_END: page

    // ANCHOR: screen
    // An 825 x 1200 px e-reader at 150 ppi, markers 10.752 mm across.
    let screen_options = ScreenTargetOptions::new(825, 1200, 25.4 / 150.0, 10.752);
    let screen = TargetLayout::default_hex().render_fitted_screen_target(&screen_options)?;
    std::fs::write(out_dir.join("target_screen.png"), &screen.png_bytes)?;
    std::fs::write(out_dir.join("screen_target_spec.json"), &screen.json_text)?;

    // Where the first marker is drawn, in screen pixels (integer = pixel centre).
    let fitted = TargetLayout::from_json_str(&screen.json_text)?;
    let [x_mm, y_mm] = fitted.cells()[0].xy_mm;
    let origin = screen.metadata.board_origin_px;
    let x_px = f64::from(x_mm) / screen_options.pixel_pitch_mm + origin[0];
    let y_px = f64::from(y_mm) / screen_options.pixel_pitch_mm + origin[1];
    // ANCHOR_END: screen
    println!(
        "screen target: {} markers, first at ({x_px:.2}, {y_px:.2}) px",
        fitted.n_cells()
    );

    for t in [
        &rect_coded,
        &hex_plain_dots,
        &hex_plain,
        &rect_plain_dots,
        &rect_plain,
        &sparse,
        &hex_k2,
        &custom,
    ] {
        println!(
            "{}: {} cells, {} coded, {} origin dots",
            t.name(),
            t.n_cells(),
            t.n_coded_cells(),
            t.fiducial_dots_mm().len()
        );
    }
    Ok(())
}
