use criterion::{Criterion, criterion_group, criterion_main};
use image::ImageReader;
use ringgrid::{CircleRefinementMethod, DetectConfig, Detector, ScaleMode, TargetLayout};
use std::hint::black_box;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture_image_path() -> PathBuf {
    repo_root().join("testdata/target_3_split_00.png")
}

fn fixture_target_path() -> PathBuf {
    repo_root().join("testdata/board_ringgrid.json")
}

fn load_fixture_image() -> image::GrayImage {
    ImageReader::open(fixture_image_path())
        .expect("open fixture image")
        .decode()
        .expect("decode fixture image")
        .to_luma8()
}

fn load_fixture_target() -> TargetLayout {
    let path = fixture_target_path();
    let raw = std::fs::read_to_string(&path).expect("read fixture target json");
    TargetLayout::from_json_str(&raw).expect("fixture target json must parse (v6)")
}

fn bench_detect_fixture(c: &mut Criterion) {
    let image = load_fixture_image();
    let detector = Detector::new(load_fixture_target());

    c.bench_function("propose_target_3_split_00", |b| {
        b.iter(|| {
            let proposals = detector.propose(black_box(&image)).expect("fixed scale");
            black_box(proposals.len())
        })
    });

    c.bench_function("detect_target_3_split_00", |b| {
        b.iter(|| {
            let result = detector
                .detect(black_box(&image))
                .expect("supported target");
            black_box(result.detected_markers.len())
        })
    });
}

/// The same fixture with photometric centre refinement; the difference to
/// the projective runs above is the cost of the photometric stage.
fn bench_detect_fixture_photometric(c: &mut Criterion) {
    let image = load_fixture_image();
    let mut detector = Detector::new(load_fixture_target());
    detector.update_config(|cfg| cfg.circle_refinement = CircleRefinementMethod::Photometric);

    // The photometric fits cost seconds per call on this fixture: few samples.
    let mut group = c.benchmark_group("detect_target_3_split_00_photometric");
    group.sample_size(10);
    group.bench_function("detect", |b| {
        b.iter(|| {
            let result = detector
                .detect(black_box(&image))
                .expect("supported target");
            black_box(result.detected_markers.len())
        })
    });
    group.finish();
}

/// Adaptive detection runs every candidate tier set, so it is far slower than
/// a single pass: fewer samples.
fn bench_detect_adaptive_fixture(c: &mut Criterion) {
    let image = load_fixture_image();
    let mut detector = Detector::with_config(
        DetectConfig::from_target(load_fixture_target()).with_scale(ScaleMode::Adaptive {
            hint_diameter_px: None,
        }),
    );
    let mut group = c.benchmark_group("detect_adaptive_target_3_split_00");
    group.sample_size(10);

    for (name, method) in [
        ("projective", CircleRefinementMethod::ProjectiveCenter),
        ("photometric", CircleRefinementMethod::Photometric),
    ] {
        detector.update_config(|cfg| cfg.circle_refinement = method);
        group.bench_function(name, |b| {
            b.iter(|| {
                let result = detector
                    .detect(black_box(&image))
                    .expect("supported target");
                black_box(result.detected_markers.len())
            })
        });
    }
    group.finish();
}

criterion_group!(
    detect_fixture,
    bench_detect_fixture,
    bench_detect_fixture_photometric,
    bench_detect_adaptive_fixture
);
criterion_main!(detect_fixture);
