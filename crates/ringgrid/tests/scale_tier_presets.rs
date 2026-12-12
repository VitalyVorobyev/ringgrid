//! `ScaleTiers::two_tier_standard` finds the rings in its documented range
//! (about 20–66 px) on the real image.
//!
//! A tier finds rings from about half its upper bound to its upper bound: its
//! proposal stage blurs the votes in proportion to the tier's largest radii,
//! which merges the vote peaks of neighbouring rings much smaller than that.
//! With tiers `[14, 42]` and `[36, 100]` px, the preset reported 4 markers and
//! no IDs on `testdata/target_3_split_00.png` (45 px rings): too large for the
//! lower tier, too small for the upper one.

mod support;

use image::GrayImage;
use image::imageops::{FilterType, resize};
use ringgrid::{DetectConfig, DetectionResult, Detector, ScaleMode, ScaleTiers, TargetLayout};
use std::collections::HashMap;
use support::golden_scenes::real_scene;

fn two_tier(target: &TargetLayout, image: &GrayImage) -> DetectionResult {
    let config = DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Tiers {
        tiers: ScaleTiers::two_tier_standard(),
    });
    Detector::with_config(config).detect(image).expect("detect")
}

fn centres_by_id(result: &DetectionResult) -> HashMap<usize, [f64; 2]> {
    result
        .detected_markers
        .iter()
        .filter_map(|m| Some((m.id?, m.center)))
        .collect()
}

/// On the real image (45 px rings) and on it scaled to 22 px rings, the
/// preset reports the board (90 and 86 IDs) with unique IDs, each where the
/// default single pass puts it on the full-size image.
#[test]
fn two_tier_standard_detects_the_real_image_across_its_range() {
    let scene = real_scene();
    let reference = centres_by_id(
        &Detector::with_config(DetectConfig::from_target(scene.target.clone()))
            .detect(&scene.image)
            .expect("detect"),
    );
    assert!(reference.len() >= 95, "reference: {} IDs", reference.len());

    for (width, min_ids) in [(720, 85), (352, 75)] {
        let height = scene.image.height() * width / scene.image.width();
        let image = resize(&scene.image, width, height, FilterType::Triangle);
        let scale = f64::from(width) / f64::from(scene.image.width());
        let result = two_tier(&scene.target, &image);
        let ids = centres_by_id(&result);
        assert!(ids.len() >= min_ids, "width {width}: {} IDs", ids.len());
        assert_eq!(
            ids.len(),
            result.detected_markers.len(),
            "width {width}: unique IDs"
        );
        for (id, c) in &ids {
            let Some(r) = reference.get(id) else { continue };
            let d = (c[0] / scale - r[0]).hypot(c[1] / scale - r[1]);
            assert!(
                d < 3.0,
                "width {width}, id {id}: {d:.2} px from the reference"
            );
        }
    }
}
