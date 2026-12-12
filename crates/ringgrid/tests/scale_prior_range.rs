//! Study (ignored): the ring diameters each scale mode detects.
//!
//! A proposal pass blurs its votes in proportion to its largest radii, so a
//! scale prior or tier finds rings from about half its upper diameter bound
//! to that bound; rings much smaller than the bound merge into their
//! neighbours' vote peaks. These tables measure that window:
//!
//! - `synthetic_range`: recall of the default hex board's coded cells and
//!   wrong IDs, per ring diameter and blur, on synthetic 1280×960 views
//!   (tilt 20°, two seeds);
//! - `real_image_range`: IDs on `testdata/target_3_split_00.png` (45 px rings)
//!   rescaled to other ring diameters, per tier set.
//!
//! ```sh
//! cargo test --release -p ringgrid --test scale_prior_range -- --ignored --nocapture
//! ```
//!
//! Results: `docs/studies/negative-results.md`, "Resolving small rings in a
//! wide proposal pass".

mod support;

use image::imageops::{FilterType, resize};
use ringgrid::{
    DetectConfig, Detector, MarkerScalePrior, ScaleMode, ScaleTier, ScaleTiers, TargetLayout,
};
use support::blur_scene::{BoardRaster, SceneSpec, render};
use support::golden_scenes::real_scene;

fn tiers(bounds: &[(f32, f32)]) -> ScaleMode {
    ScaleMode::Tiers {
        tiers: ScaleTiers::new(bounds.iter().map(|&(a, b)| ScaleTier::new(a, b)).collect()),
    }
}

fn modes() -> Vec<(String, ScaleMode)> {
    vec![
        (
            "default [14, 66]".into(),
            ScaleMode::Fixed(MarkerScalePrior::default()),
        ),
        (
            "[14, 42] + [36, 100]".into(),
            tiers(&[(14.0, 42.0), (36.0, 100.0)]),
        ),
        (
            "two_tier_standard".into(),
            ScaleMode::Tiers {
                tiers: ScaleTiers::two_tier_standard(),
            },
        ),
        (
            "four_tier_wide".into(),
            ScaleMode::Tiers {
                tiers: ScaleTiers::four_tier_wide(),
            },
        ),
        (
            "adaptive".into(),
            ScaleMode::Adaptive {
                hint_diameter_px: None,
            },
        ),
    ]
}

const DIAMETERS_PX: [f64; 12] = [
    14.0, 16.0, 18.0, 20.0, 22.0, 26.0, 32.0, 40.0, 48.0, 56.0, 60.0, 66.0,
];

#[test]
#[ignore = "study: prints a table, minutes in release"]
fn synthetic_range() {
    let target = TargetLayout::default_hex();
    let board = BoardRaster::new(target.clone());
    let outer_mm = f64::from(target.outer_draw_radius_mm());
    let pitch_mm = f64::from(target.lattice().min_center_spacing_mm());
    let [w, h] = [1280u32, 960];
    for blur in [1.0, 2.0] {
        println!("\nblur σ {blur} px: recall of visible coded cells (wrong IDs)");
        println!(
            "| mode | {} |",
            DIAMETERS_PX.map(|d| d.to_string()).join(" | ")
        );
        // `None`: the exact diameter of each scene.
        let rows = modes()
            .into_iter()
            .map(|(name, mode)| (name, Some(mode)))
            .chain([("exact diameter".to_string(), None)]);
        for (name, mode) in rows {
            let mut row = format!("| {name} |");
            for d in DIAMETERS_PX {
                let mode = mode
                    .clone()
                    .unwrap_or_else(|| ScaleMode::fixed_diameter_px(d as f32));
                let detector = Detector::with_config(
                    DetectConfig::from_target(target.clone()).with_scale(mode),
                );
                let (mut visible, mut correct, mut wrong) = (0usize, 0usize, 0usize);
                for seed in [1, 2] {
                    let spec = SceneSpec {
                        image_size: [w, h],
                        focal_px: 2600.0,
                        ..SceneSpec::for_target(&target, 0.5 * d, blur, 20.0, 60.0, seed)
                    };
                    let scene = render(&board, &spec);
                    // Coded cells whose whole ring is in the image, projected.
                    let margin = 0.65 * d;
                    let cells: Vec<(usize, [f64; 2], bool)> = target
                        .cells()
                        .iter()
                        .filter_map(|c| {
                            let xy = target.cell_xy_mm(c.coord)?;
                            let p = scene.project([f64::from(xy[0]), f64::from(xy[1])]);
                            let inside = p[0] > margin
                                && p[1] > margin
                                && p[0] < f64::from(w) - margin
                                && p[1] < f64::from(h) - margin;
                            Some((target.id_of(c.coord)?, p, inside))
                        })
                        .collect();
                    visible += cells.iter().filter(|c| c.2).count();
                    let gate_px = 0.3 * pitch_mm * 0.5 * d / outer_mm;
                    let result = detector.detect(&scene.image).expect("detect");
                    for m in &result.detected_markers {
                        let Some(id) = m.id else { continue };
                        let nearest = cells.iter().min_by(|a, b| {
                            let da = (a.1[0] - m.center[0]).hypot(a.1[1] - m.center[1]);
                            let db = (b.1[0] - m.center[0]).hypot(b.1[1] - m.center[1]);
                            da.total_cmp(&db)
                        });
                        match nearest {
                            Some(c)
                                if c.0 == id
                                    && (c.1[0] - m.center[0]).hypot(c.1[1] - m.center[1])
                                        < gate_px =>
                            {
                                correct += 1;
                            }
                            _ => wrong += 1,
                        }
                    }
                }
                // Rings partly outside the margin also count when found.
                let recall = (correct as f64 / visible.max(1) as f64).min(1.0);
                row += &if wrong == 0 {
                    format!(" {recall:.2} |")
                } else {
                    format!(" {recall:.2} ({wrong}) |")
                };
            }
            println!("{row}");
        }
    }
}

#[test]
#[ignore = "study: prints a table"]
fn real_image_range() {
    let scene = real_scene();
    let ring_px = 45.0;
    let diameters = [
        16.0, 18.0, 20.0, 22.0, 26.0, 30.0, 36.0, 40.0, 45.0, 50.0, 56.0, 64.0, 72.0, 80.0, 90.0,
        100.0,
    ];
    println!("IDs on testdata/target_3_split_00.png rescaled to a ring diameter (px)");
    println!(
        "| mode | {} |",
        diameters.map(|d: f64| d.to_string()).join(" | ")
    );
    let single_tiers = [
        (10.0, 30.0),
        (12.0, 36.0),
        (14.0, 42.0),
        (16.0, 48.0),
        (20.0, 60.0),
        (24.0, 72.0),
        (28.0, 84.0),
        (36.0, 100.0),
    ]
    .map(|(a, b)| (format!("[{a}, {b}]"), tiers(&[(a, b)])));
    for (name, mode) in modes().into_iter().chain(single_tiers) {
        let detector =
            Detector::with_config(DetectConfig::from_target(scene.target.clone()).with_scale(mode));
        let mut row = format!("| {name} |");
        for d in diameters {
            let f = d / ring_px;
            let (iw, ih) = scene.image.dimensions();
            let filter = if f < 1.0 {
                FilterType::Lanczos3
            } else {
                FilterType::CatmullRom
            };
            let image = resize(
                &scene.image,
                (f64::from(iw) * f).round() as u32,
                (f64::from(ih) * f).round() as u32,
                filter,
            );
            let result = detector.detect(&image).expect("detect");
            let ids = result
                .detected_markers
                .iter()
                .filter(|m| m.id.is_some())
                .count();
            row += &format!(" {ids} |");
        }
        println!("{row}");
    }
}
