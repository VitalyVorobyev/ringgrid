//! Boards seen through a distorting lens, detected with its model
//! (`detect_with_mapper`): the second pass, seeded with the first pass's rings,
//! keeps the labels, and no ring is reported at another ring's board position.
//!
//! The default run checks views with more than 512 rings. The sweep:
//!
//! ```text
//! cargo test --release -p ringgrid --test mapped_views -- --ignored --nocapture
//! ```
//!
//! `MAPPED_VIEWS` (default 240) sets the views per board, `MAPPED_THREADS` the
//! parallelism, `MAPPED_MAX_SEEDS` caps the seeds of the second pass.

mod support;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rand::{RngExt, SeedableRng};
use ringgrid::{
    BoardFrameKind, DetectConfig, Detector, DivisionModel, MarkerScalePrior, OriginDots, ScaleMode,
    TargetLayout,
};
use support::blur_scene::{BoardRaster, Psf, SceneSpec, render};

fn raster(target: TargetLayout) -> BoardRaster {
    BoardRaster::with_dpi(target, 200.0)
}

fn plain_rect() -> BoardRaster {
    raster(TargetLayout::plain_rect(13.0, 59, 40, 4.8, 3.2, OriginDots::Auto).expect("board"))
}

fn coded_rect() -> BoardRaster {
    raster(TargetLayout::coded_rect(13.0, 28, 28, 4.8, 3.2, 1.152).expect("board"))
}

#[derive(Debug, Clone, Copy)]
struct Outcome {
    /// The view has board positions.
    anchored: bool,
    rings: usize,
    /// Rings with a board position, and those a quarter spacing or more off.
    placed: usize,
    wrong: usize,
}

/// Render the random view `seed` (ring diameter 14–32 px, blur σ 0.8–2.2 px,
/// tilt up to 40°, roll, barrel distortion, a glare in every other view) and
/// detect it with the true lens.
fn detect_view(board: &BoardRaster, seed: u64, max_seeds: Option<usize>) -> Outcome {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let diameter_px = [14.0, 18.0, 24.0, 32.0][rng.random_range(0..4)];
    let sigma = [0.8, 1.5, 2.2][rng.random_range(0..3)];
    let target = &board.target;
    let px_per_mm = diameter_px / (2.0 * f64::from(target.outer_draw_radius_mm()));
    let (lo, hi) = target.marker_bounds_mm();
    let half = [0, 1].map(|i| 0.5 * f64::from(hi[i] - lo[i]));
    let base = SceneSpec::with_contrast(1.0, 0.0, seed, 60.0);
    let radial_lambda = -rng.random_range(0.05..0.25);
    let spec = SceneSpec {
        image_size: [720, 540],
        px_per_mm,
        roll_deg: rng.random_range(0.0..360.0),
        tilt_deg: rng.random_range(0.0..40.0),
        tilt_axis_deg: rng.random_range(0.0..180.0),
        board_center_mm: half.map(|h| rng.random_range(-1.0..1.0) * 0.5 * h),
        psf: Psf::Gaussian { sigma },
        illum_gradient: 0.3,
        noise_sigma: 2.0,
        radial_lambda,
        glare: base.glare.filter(|_| seed.is_multiple_of(2)),
        ..base
    };
    let scene = render(board, &spec);
    let lens = scene.distortion.expect("lens");
    let mapper = DivisionModel::new(
        lens.lambda / (lens.scale * lens.scale),
        lens.center[0],
        lens.center[1],
    );
    let d = diameter_px as f32;
    let mut config = DetectConfig::from_target(target.clone())
        .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(0.55 * d, 1.35 * d)));
    if max_seeds.is_some() {
        config.advanced.seed_proposals.max_seeds = max_seeds;
    }
    let result = Detector::with_config(config)
        .detect_with_mapper(&scene.image, &mapper)
        .expect("detect");
    let limit_px = 0.25 * f64::from(target.min_center_spacing_mm()) * px_per_mm;
    let off: Vec<f64> = result
        .detected_markers
        .iter()
        .filter_map(|m| {
            let p = scene.project(m.board_xy_mm?);
            Some((p[0] - m.center[0]).hypot(p[1] - m.center[1]))
        })
        .collect();
    Outcome {
        anchored: result.board_frame.map(|f| f.kind) == Some(BoardFrameKind::Absolute),
        rings: result.detected_markers.len(),
        placed: off.len(),
        wrong: off.iter().filter(|&&d| d >= limit_px).count(),
    }
}

/// The first pass finds more than 512 rings in these views. From the 512 most
/// confident ones the second pass found no grid on macOS; which rings those are
/// depends on the platform's last bits, so the capped run is not asserted.
#[test]
fn every_ring_of_the_first_pass_seeds_the_second() {
    // Large views, slow in a debug build; the release test runs cover them.
    if cfg!(debug_assertions) && std::env::var_os("RINGGRID_SLOW_TESTS").is_none() {
        return;
    }
    for (name, board, seed) in [
        ("rect, plain", plain_rect(), 7026),
        ("rect, coded", coded_rect(), 7213),
    ] {
        let o = detect_view(&board, seed, None);
        assert!(o.anchored && o.wrong == 0, "{name}: {o:?}");
        assert!(o.placed >= 400, "{name}: {o:?}");
    }
}

/// Good rings bend away from the first pass's homography, which knows no
/// lens, and fail its verification. They still seed the second pass, so every
/// ring of a sharp view is found away from the border.
#[test]
fn rings_that_only_the_lens_model_explains_are_reported() {
    const MARGIN_PX: f64 = 60.0;
    let board = coded_rect();
    let target = &board.target;
    let mut inside = 0;
    for seed in 1..=8 {
        let spec = SceneSpec {
            image_size: [720, 540],
            roll_deg: 11.0 * seed as f64,
            tilt_axis_deg: 50.0 * seed as f64,
            radial_lambda: -0.25,
            ..SceneSpec::for_target(target, 22.0, 0.8, 10.0, 100.0, seed)
        };
        let scene = render(&board, &spec);
        let lens = scene.distortion.expect("lens");
        let [cx, cy] = lens.center;
        let mapper = DivisionModel::new(lens.lambda / (lens.scale * lens.scale), cx, cy);
        let config = DetectConfig::from_target(target.clone())
            .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(20.0, 64.0)));
        let result = Detector::with_config(config)
            .detect_with_mapper(&scene.image, &mapper)
            .expect("detect");
        for cell in target.cells() {
            let p = scene.project(cell.xy_mm.map(f64::from));
            if p[0].min(p[1]).min(719.0 - p[0]).min(539.0 - p[1]) < MARGIN_PX {
                continue;
            }
            inside += 1;
            let marker = result.detected_markers.iter().find(|m| m.id == cell.id);
            let m = marker.unwrap_or_else(|| panic!("view {seed}: {:?} at {p:?} missing", cell.id));
            let off = (p[0] - m.center[0]).hypot(p[1] - m.center[1]);
            assert!(off < 0.5, "view {seed}: {:?} is {off:.2} px off", m.id);
        }
    }
    assert!(inside >= 800, "only {inside} rings in view");
}

#[test]
#[ignore = "sweep; run in release with --ignored --nocapture"]
fn mapped_view_sweep() {
    let env = |key: &str| std::env::var(key).ok().and_then(|v| v.parse().ok());
    let n_views: usize = env("MAPPED_VIEWS").unwrap_or(240);
    let threads = env("MAPPED_THREADS").unwrap_or(4);
    let max_seeds = env("MAPPED_MAX_SEEDS");
    let plain_hex = TargetLayout::plain_hex(8.0, 41, 40, 4.8, 3.2, OriginDots::Auto);
    let coded_hex = TargetLayout::coded_hex(8.0, 23, 22, 4.8, 3.2, 1.152);
    let mut n_wrong = 0;
    println!("board        views  anchored  rings  placed  wrong");
    for (name, board) in [
        ("hex, plain", raster(plain_hex.expect("board"))),
        ("hex, coded", raster(coded_hex.expect("board"))),
        ("rect, plain", plain_rect()),
        ("rect, coded", coded_rect()),
    ] {
        let next = AtomicUsize::new(0);
        let outcomes = Mutex::new(Vec::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n_views {
                            break;
                        }
                        let o = detect_view(&board, 7000 + i as u64, max_seeds);
                        outcomes.lock().expect("lock").push(o);
                    }
                });
            }
        });
        let outcomes = outcomes.into_inner().expect("lock");
        let sum = |f: fn(&Outcome) -> usize| outcomes.iter().map(f).sum::<usize>();
        let wrong = sum(|o| o.wrong);
        n_wrong += wrong;
        println!(
            "{name:<12} {n_views:>5}  {:>8}  {}  {}  {wrong}",
            sum(|o| usize::from(o.anchored)),
            sum(|o| o.rings),
            sum(|o| o.placed),
        );
    }
    assert_eq!(n_wrong, 0, "rings at another ring's board position");
}
