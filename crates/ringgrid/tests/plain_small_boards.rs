//! Small plain boards with origin dots, printed by the crate's own renderer
//! and blurred, in full view: the common case of a small printed board.
//! Frontal renders on a page sized to the board (no scale bar), so the
//! paper is clipped white unless a variant dims it; the frontal, axis-aligned
//! view is also where the grid finder's choice of lattice axes is least
//! determined (see `pipeline::assign`). Every view is checked against the
//! render's exact board → image map: a reported board position a quarter
//! pitch or more from where the render drew that cell is a *wrong anchor*.
//!
//! The default run checks the four boards a downstream detector test uses
//! (20 mm pitch, 6 / 3 mm rings, 100 dpi) at blur σ 0.5–3 px, and a few
//! corners of the matrix; the full matrix is `#[ignore]`d:
//!
//! ```text
//! cargo test --release -p ringgrid --test plain_small_boards -- --ignored --nocapture
//! ```

use std::collections::BTreeMap;
use std::sync::Mutex;

use image::GrayImage;
use rand::{RngExt, SeedableRng};
use ringgrid::{DetectConfig, Detector, OriginDots, ScaleMode, TargetLayout, TargetRenderOptions};

const PITCH_MM: f32 = 20.0;
const OUTER_MM: f32 = 6.0;
const INNER_MM: f32 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Lattice {
    Rect,
    Hex,
}

/// Photometry applied after the blur.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Variant {
    /// The render as is: noise-free, paper clipped at 255.
    Clean,
    /// Gaussian noise σ 2 grey levels, clipped: half the paper at 255.
    Noisy,
    /// Paper at ~200, ink at ~20, noise σ 2: nothing clipped.
    Dim,
}

#[derive(Debug, Clone, Copy)]
struct View {
    lattice: Lattice,
    rows: usize,
    cols: usize,
    ring_diameter_px: f32,
    blur_px: f32,
    variant: Variant,
}

#[derive(Debug, Clone, Copy)]
struct Outcome {
    labeled: usize,
    anchored: bool,
    wrong: bool,
}

fn layout(v: &View) -> TargetLayout {
    match v.lattice {
        Lattice::Rect => TargetLayout::plain_rect(
            PITCH_MM,
            v.rows,
            v.cols,
            OUTER_MM,
            INNER_MM,
            OriginDots::Auto,
        ),
        Lattice::Hex => TargetLayout::plain_hex(
            PITCH_MM,
            v.rows,
            v.cols,
            OUTER_MM,
            INNER_MM,
            OriginDots::Auto,
        ),
    }
    .expect("valid board")
}

fn photometry(img: &mut GrayImage, variant: Variant, seed: u64) {
    let (gain, offset, sigma) = match variant {
        Variant::Clean => return,
        Variant::Noisy => (1.0, 0.0, 2.0),
        Variant::Dim => (180.0 / 255.0, 20.0, 2.0),
    };
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    for p in img.pixels_mut() {
        // Box–Muller.
        let (u1, u2): (f64, f64) = (rng.random_range(1e-12..1.0), rng.random());
        let n = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        let v = offset + gain * f64::from(p[0]) + sigma * n;
        p[0] = v.round().clamp(0.0, 255.0) as u8;
    }
}

fn run(v: &View, seed: u64) -> Outcome {
    let target = layout(v);
    let dpi = v.ring_diameter_px / (2.0 * OUTER_MM) * 25.4;
    // No scale bar: the page is the board alone, centred, which `to_px`
    // below relies on.
    let options = TargetRenderOptions::default()
        .with_png_dpi(dpi)
        .with_scale_bar(false);
    let sharp = target.render_target_png(&options).expect("render");
    let mut img = if v.blur_px > 0.0 {
        image::imageops::blur(&sharp, v.blur_px)
    } else {
        sharp
    };
    photometry(&mut img, v.variant, seed);
    let config = DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Adaptive {
        hint_diameter_px: None,
    });
    let result = Detector::with_config(config).detect(&img).expect("detect");

    // The render centres the markers' extent on a square page and samples
    // pixel `i` at `i`.
    let (min, max) = target.marker_bounds_mm();
    let px_per_mm = f64::from(dpi) / 25.4;
    let to_px = |xy: [f64; 2], axis: usize, size: u32| {
        0.5 * f64::from(size) + (xy[axis] - 0.5 * f64::from(min[axis] + max[axis])) * px_per_mm
    };
    let tolerance = 0.25 * f64::from(PITCH_MM) * px_per_mm;
    let labeled = result
        .detected_markers
        .iter()
        .filter(|m| m.grid_coord.is_some())
        .count();
    let mut wrong = false;
    for m in &result.detected_markers {
        let Some(xy) = m.board_xy_mm else {
            continue;
        };
        let want = [to_px(xy, 0, img.width()), to_px(xy, 1, img.height())];
        wrong |= (m.center[0] - want[0]).hypot(m.center[1] - want[1]) >= tolerance;
    }
    Outcome {
        labeled,
        anchored: result.board_frame.is_some_and(|f| f.kind.origin_resolved()),
        wrong,
    }
}

/// Run `views` in parallel and check that each anchors, correctly.
fn assert_all_anchor(views: &[View]) {
    std::thread::scope(|scope| {
        let handles: Vec<_> = views
            .iter()
            .enumerate()
            .map(|(seed, v)| scope.spawn(move || (*v, run(v, seed as u64))))
            .collect();
        for h in handles {
            let (v, o) = h.join().expect("view thread");
            assert!(o.anchored && !o.wrong, "{v:?}: {o:?}");
        }
    });
}

/// The boards of a downstream detector test, at its 100 dpi (47 px rings):
/// every blur from sharp to σ 3 px anchors, correctly.
#[test]
fn small_printed_boards_anchor_through_blur() {
    let boards = [
        (Lattice::Rect, 6, 7),
        (Lattice::Rect, 10, 12),
        (Lattice::Hex, 5, 5),
        (Lattice::Hex, 9, 9),
    ];
    let mut views = Vec::new();
    for (lattice, rows, cols) in boards {
        for blur_px in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
            views.push(View {
                lattice,
                rows,
                cols,
                ring_diameter_px: 2.0 * OUTER_MM * 100.0 / 25.4,
                blur_px,
                variant: Variant::Clean,
            });
        }
    }
    assert_all_anchor(&views);
}

/// Corners of the matrix: small and large rings, noise, unclipped paper.
#[test]
fn small_boards_anchor_across_scale_and_photometry() {
    let views = [
        (Lattice::Rect, 5, 5, 20.0, 2.0, Variant::Noisy),
        (Lattice::Hex, 5, 5, 20.0, 2.0, Variant::Dim),
        (Lattice::Rect, 12, 12, 60.0, 3.0, Variant::Clean),
        (Lattice::Hex, 8, 8, 45.0, 1.0, Variant::Noisy),
    ]
    .map(
        |(lattice, rows, cols, ring_diameter_px, blur_px, variant)| View {
            lattice,
            rows,
            cols,
            ring_diameter_px,
            blur_px,
            variant,
        },
    );
    assert_all_anchor(&views);
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Boards 5 × 5 to 12 × 12, rings 12–60 px, blur σ 0.5–3 px, clean, noisy
/// and dim: anchored counts per board size × ring size and photometry, and
/// no wrong anchor anywhere.
#[test]
#[ignore = "matrix; run in release with --ignored --nocapture"]
fn small_boards_matrix() {
    let mut views = Vec::new();
    for lattice in [Lattice::Rect, Lattice::Hex] {
        for size in [5, 8, 12] {
            for ring_diameter_px in [12.0, 20.0, 30.0, 45.0, 60.0] {
                for blur_px in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0] {
                    for variant in [Variant::Clean, Variant::Noisy, Variant::Dim] {
                        views.push(View {
                            lattice,
                            rows: size,
                            cols: size,
                            ring_diameter_px,
                            blur_px,
                            variant,
                        });
                    }
                }
            }
        }
    }
    let next = Mutex::new(views.iter().enumerate());
    let outcomes = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..env_usize("ANCHOR_THREADS", 8) {
            scope.spawn(|| {
                loop {
                    let Some((i, v)) = next.lock().expect("lock").next() else {
                        break;
                    };
                    let o = run(v, i as u64);
                    outcomes.lock().expect("lock").push((*v, o));
                }
            });
        }
    });
    let outcomes = outcomes.into_inner().expect("lock");
    // (lattice, size, ring px, variant) → (views, labeled, anchored, wrong).
    let mut table: BTreeMap<(Lattice, usize, u32, Variant), [usize; 4]> = BTreeMap::new();
    for (v, o) in &outcomes {
        let row = table
            .entry((v.lattice, v.rows, v.ring_diameter_px as u32, v.variant))
            .or_default();
        row[0] += 1;
        row[1] += usize::from(o.labeled >= 4);
        row[2] += usize::from(o.anchored);
        row[3] += usize::from(o.wrong);
        if o.wrong || (o.labeled >= 4 && !o.anchored) {
            println!("{v:?}: {o:?}");
        }
    }
    println!("lattice size  D  variant  labeled  anchored  wrong");
    for ((lattice, size, d, variant), [n, labeled, anchored, wrong]) in &table {
        println!(
            "{lattice:?} {size:>2} {d:>2} {variant:?}  {labeled}/{n}  {anchored}/{n}  {wrong}"
        );
    }
    let wrong: usize = table.values().map(|r| r[3]).sum();
    let anchored: usize = table.values().map(|r| r[2]).sum();
    println!(
        "views {}, anchored {anchored}, wrong {wrong}",
        outcomes.len()
    );
    assert_eq!(wrong, 0, "wrong anchors");
}
