//! Whole detection calls on rendered scenes the fixture benches do not cover:
//! a 12-megapixel frame full of rings, and the two-pass runs with a lens model.

use criterion::{Criterion, criterion_group, criterion_main};
use image::GrayImage;
use ringgrid::config::SelfUndistortConfig;
use ringgrid::{DetectConfig, Detector, ScaleMode, TargetLayout};
use std::hint::black_box;

#[path = "../tests/support/mod.rs"]
mod support;
use support::blur_scene::{BoardRaster, SceneSpec, render};
use support::golden_scenes::synthetic_coded_scene;

/// A coded hex board of 851 rings, 40 px across, filling most of a 4096×3000
/// frame under a slight tilt.
fn large_scene() -> (TargetLayout, GrayImage) {
    let target = TargetLayout::coded_hex(8.0, 37, 23, 4.8, 3.2, 0.8).expect("valid coded hex");
    let spec = SceneSpec {
        image_size: [4096, 3000],
        focal_px: 6000.0,
        ..SceneSpec::for_target(&target, 40.0, 1.2, 15.0, 90.0, 3)
    };
    let scene = render(&BoardRaster::with_dpi(target.clone(), 300.0), &spec);
    (target, scene.image)
}

fn bench_large(c: &mut Criterion) {
    let (target, image) = large_scene();
    let fixed = DetectConfig::from_target(target).with_scale(ScaleMode::fixed_diameter_px(80.0));
    let adaptive = fixed.clone().with_scale(ScaleMode::Adaptive {
        hint_diameter_px: None,
    });

    let mut group = c.benchmark_group("scene_12mp");
    group.sample_size(10);
    let detector = Detector::with_config(fixed);
    group.bench_function("propose", |b| {
        b.iter(|| {
            black_box(
                detector
                    .propose(black_box(&image))
                    .expect("fixed scale")
                    .len(),
            )
        })
    });
    for (name, detector) in [
        ("detect", detector),
        ("detect_adaptive", Detector::with_config(adaptive)),
    ] {
        report(name, &detector.detect(&image).expect("supported mode"));
        group.bench_function(name, |b| {
            b.iter(|| black_box(detector.detect(black_box(&image)).expect("supported mode")))
        });
    }
    group.finish();
}

fn bench_two_pass(c: &mut Criterion) {
    let scene = synthetic_coded_scene();
    let camera = scene.camera.expect("the scene has a lens");
    let mut config =
        DetectConfig::from_target(scene.target).with_scale(ScaleMode::fixed_diameter_px(32.0));

    let mut group = c.benchmark_group("scene_lens");
    group.sample_size(20);
    let detector = Detector::with_config(config.clone());
    group.bench_function("mapper", |b| {
        b.iter(|| {
            let image = black_box(&scene.image);
            black_box(detector.detect_with_mapper(image, &camera).expect("mode"))
        })
    });

    config.self_undistort = Some(SelfUndistortConfig::default());
    let detector = Detector::with_config(config);
    let result = detector.detect(&scene.image).expect("supported mode");
    // Otherwise the run would time a single pass.
    assert!(result.self_undistort.as_ref().is_some_and(|s| s.applied));
    report("self_undistort", &result);
    group.bench_function("self_undistort", |b| {
        b.iter(|| {
            let image = black_box(&scene.image);
            black_box(detector.detect(image).expect("supported mode"))
        })
    });
    group.finish();
}

/// What a run detects: a timing of a run that finds nothing says nothing.
fn report(name: &str, result: &ringgrid::DetectionResult) {
    let n_ids = result
        .detected_markers
        .iter()
        .filter(|m| m.id.is_some())
        .count();
    assert!(n_ids > 50, "{name}: only {n_ids} rings with an ID");
    eprintln!("{name}: {n_ids} rings with an ID");
}

criterion_group!(detect_scenes, bench_large, bench_two_pass);
criterion_main!(detect_scenes);
