//! End to end: detection output does not depend on the order of the lattice
//! symmetry table (see [`super::symmetry`]). The golden-snapshot scenes run
//! through the public entry points under every [`TEST_ORDERS`] order and must
//! serialize byte-identically.

#[path = "../../tests/support/blur_scene.rs"]
mod blur_scene;
#[path = "../../tests/support/golden_scenes.rs"]
mod golden_scenes;

use golden_scenes::{SceneData, real_scene, synthetic_coded_scene, synthetic_plain_scene};

use super::symmetry::{SymmetryOrder, TEST_ORDERS, with_symmetry_order};
use crate::{BoardFrameKind, DetectionResult, Detector};

/// Run `detect` under every order: the result must be anchored to the board
/// (so the symmetry selections were exercised, not skipped) and serialize
/// identically.
fn check(case: &str, detect: impl Fn() -> DetectionResult) {
    let run = |order| {
        let result = with_symmetry_order(order, &detect);
        assert_eq!(
            result.board_frame.map(|f| f.kind),
            Some(BoardFrameKind::Absolute),
            "{case} {order:?}: origin must resolve"
        );
        serde_json::to_string(&result).expect("serialize result")
    };
    let natural = run(SymmetryOrder::Natural);
    for order in TEST_ORDERS.into_iter().skip(1) {
        assert!(
            run(order) == natural,
            "{case}: output under {order:?} differs from Natural"
        );
    }
}

/// Single-pass detection (default projective-center refinement) for every
/// scene, the camera-mapper entry for the distorted coded scene, and — in
/// optimized builds only (CI's release test job) — adaptive detection for the
/// coded scenes: unoptimized, it alone takes ~2 minutes over all orders.
#[test]
fn detection_is_independent_of_symmetry_order() {
    let scenes: [(&str, SceneData); 3] = [
        ("real", real_scene()),
        ("synth_coded", synthetic_coded_scene()),
        ("synth_plain", synthetic_plain_scene()),
    ];
    for (name, scene) in &scenes {
        let detector = Detector::new(scene.target.clone());
        let adaptive = Detector::with_config(
            crate::DetectConfig::from_target(scene.target.clone()).with_scale(
                crate::ScaleMode::Adaptive {
                    hint_diameter_px: None,
                },
            ),
        );
        check(&format!("{name} single"), || {
            detector.detect(&scene.image).expect("detect")
        });
        if scene.target.is_coded() && !cfg!(debug_assertions) {
            check(&format!("{name} adaptive"), || {
                adaptive.detect(&scene.image).expect("adaptive detect")
            });
        }
        if let Some(camera) = scene.camera {
            check(&format!("{name} mapper"), || {
                detector
                    .detect_with_mapper(&scene.image, &camera)
                    .expect("detect_with_mapper")
            });
        }
    }
}
