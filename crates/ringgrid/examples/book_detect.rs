//! Detect a target in one image and read the result.
//!
//! The book's Quick Start and Output Reference include this file.
//!
//! ```bash
//! cargo run --example book_detect -- testdata/board_ringgrid.json testdata/target_3_split_00.png
//! ```

use std::error::Error;
use std::path::Path;

use ringgrid::{BoardFrameKind, Detector, TargetLayout};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let (Some(target_path), Some(image_path)) = (args.get(1), args.get(2)) else {
        eprintln!("usage: book_detect <target_spec.json> <image>");
        std::process::exit(2);
    };

    // ANCHOR: detect
    let target = TargetLayout::from_json_file(Path::new(target_path))?;
    let image = image::open(image_path)?.to_luma8();

    let detector = Detector::new(target);
    let result = detector.detect(&image)?;
    // ANCHOR_END: detect

    // ANCHOR: read
    match result.board_frame {
        Some(frame) => println!(
            "board frame: {:?}, complete: {}",
            frame.kind, frame.complete
        ),
        None => println!("no marker was placed on the board"),
    }
    for m in &result.detected_markers {
        // `grid_coord` and `board_xy_mm` identify the cell; `id` is the
        // cell's codeword ID, `None` on a cell without a code.
        println!(
            "id {:?} cell {:?} at ({:.2}, {:.2}) px, board {:?} mm, confidence {:.2}",
            m.id, m.grid_coord, m.center[0], m.center[1], m.board_xy_mm, m.confidence
        );
    }
    // ANCHOR_END: read

    // ANCHOR: correspondences
    // Board-to-image correspondences for a calibration: every marker placed
    // in the absolute board frame.
    let absolute = result
        .board_frame
        .is_some_and(|f| f.kind == BoardFrameKind::Absolute);
    let pairs: Vec<([f64; 2], [f64; 2])> = result
        .detected_markers
        .iter()
        .filter(|_| absolute)
        .filter_map(|m| Some((m.board_xy_mm?, m.center)))
        .collect();
    // ANCHOR_END: correspondences
    println!("{} board-image correspondences", pairs.len());
    Ok(())
}
