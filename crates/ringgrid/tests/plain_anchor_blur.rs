//! Plain-board anchoring under blur: the origin dots are read as evidence at
//! every candidate dot site (a disc fit normalized against equivalent empty
//! sites), and a view anchors only when one board placement wins with a stated
//! error rate. Swept over blur (Gaussian σ 0.6–4 px and a focus gradient
//! across the image), marker scale (ring diameter 12–40 px), perspective,
//! roll, display rasterization, noise, triads cut by the image border and
//! triads out of view. Every view is scored against the scene's exact
//! board → image map: a view whose reported board positions are off by a
//! quarter spacing or more is a *wrong anchor*.
//!
//! The default run checks a few representative views; the full sweep is
//! `#[ignore]`d:
//!
//! ```text
//! cargo test --release -p ringgrid --test plain_anchor_blur -- --ignored --nocapture
//! ```
//!
//! `ANCHOR_VIEWS` (default 6) sets the views per cell, `ANCHOR_THREADS` the
//! parallelism.

mod support;

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

use rand::{RngExt, SeedableRng};
use ringgrid::{
    BoardFrameKind, DetectConfig, DetectionResult, Detector, OriginDots, ScaleMode, TargetLayout,
};
use support::blur_scene::{
    BlurForm, BoardRaster, DisplayRaster, DisplaySpec, Glare, Psf, Scene, SceneSpec, apply_h,
    render, scene_homography,
};

/// A 59 × 40 plain rect board at 3.39 mm pitch with automatic origin dots
/// (dot radius 0.34 mm, a quarter of the ring's outer radius): the geometry of
/// a board shown on a 150 dpi screen.
fn rect_board() -> &'static BoardRaster {
    static BOARD: OnceLock<BoardRaster> = OnceLock::new();
    BOARD.get_or_init(|| {
        let target = TargetLayout::plain_rect(
            3.386_666_8,
            59,
            40,
            1.354_666_7,
            0.677_333_3,
            OriginDots::Auto,
        )
        .expect("plain rect");
        BoardRaster::with_dpi(target, 760.0)
    })
}

/// The same board shown on a display of 0.17 mm pixels (binary raster).
fn displayed_rect_board() -> &'static BoardRaster {
    static BOARD: OnceLock<BoardRaster> = OnceLock::new();
    BOARD.get_or_init(|| {
        rect_board().displayed(DisplaySpec {
            pitch_mm: 25.4 / 150.0,
            raster: DisplayRaster::Binary,
        })
    })
}

/// A 1,640-cell plain hex board with automatic origin dots.
fn hex_board() -> &'static BoardRaster {
    static BOARD: OnceLock<BoardRaster> = OnceLock::new();
    BOARD.get_or_init(|| {
        let target =
            TargetLayout::plain_hex(2.0, 41, 40, 1.2, 0.6, OriginDots::Auto).expect("plain hex");
        BoardRaster::with_dpi(target, 1100.0)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    Rect,
    RectDisplayed,
    Hex,
}

impl Kind {
    fn board(self) -> &'static BoardRaster {
        match self {
            Self::Rect => rect_board(),
            Self::RectDisplayed => displayed_rect_board(),
            Self::Hex => hex_board(),
        }
    }
}

/// Where the triad sits in the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Placement {
    /// All three dots well inside the image.
    InView,
    /// All three dots inside the image, at least one within a lattice
    /// spacing of its border (the rings beyond it are cut).
    NearBorder,
    /// The image border cuts through the triad.
    CutByBorder,
    /// The triad is out of view.
    OutOfView,
}

/// Blur of a view.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Blur {
    Gaussian(f64),
    /// σ from `0.6` px at the top of the image to `max` at the bottom.
    Gradient(f64),
}

impl Blur {
    fn psf(self, height: u32) -> Psf {
        match self {
            Self::Gaussian(sigma) => Psf::Gaussian { sigma },
            Self::Gradient(max) => Psf::VaryingGaussian {
                sigma0: 0.6,
                gradient: (max - 0.6) / f64::from(height),
                y0: 0.0,
                sigma_range: [0.5, max],
                form: BlurForm::Scatter,
            },
        }
    }

    fn label(self) -> String {
        match self {
            Self::Gaussian(s) => format!("σ {s:.1}"),
            Self::Gradient(m) => format!("0.6→{m:.1}"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ViewSpec {
    kind: Kind,
    /// Outer ring diameter at the image centre, px.
    ring_diameter_px: f64,
    blur: Blur,
    placement: Placement,
    seed: u64,
    lamp: Lamp,
}

/// Where the glare blob of a view sits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lamp {
    /// Every other view, at a fixed image position.
    Fixed,
    /// Every view, up to eight spacings from an origin dot in view (or anywhere
    /// in an image without one), with a random size and strength: beside the
    /// dots, and beside the sites where a wrong placement expects one.
    NearDots,
}

/// The [`Lamp::NearDots`] glare of a view, and the print contrast.
fn lamp_near_dots(rng: &mut impl RngExt, spec: &SceneSpec, target: &TargetLayout) -> (Glare, f64) {
    let h = scene_homography(spec, board_mid_mm(target));
    let spacing_px = f64::from(target.min_center_spacing_mm()) * spec.px_per_mm;
    let size = IMAGE.map(f64::from);
    let dots: Vec<[f64; 2]> = target
        .fiducial_dots_mm()
        .iter()
        .map(|d| apply_h(&h, [f64::from(d[0]), f64::from(d[1])]))
        .filter(|p| (0..2).all(|i| p[i] >= 0.0 && p[i] < size[i]))
        .collect();
    let center_px = if dots.is_empty() {
        size.map(|n| rng.random_range(0.0..n))
    } else {
        let dot = dots[rng.random_range(0..dots.len())];
        // Half of the views within two spacings of the dot.
        let reach = if rng.random_bool(0.5) { 2.0 } else { 8.0 };
        let (r, a) = (
            spacing_px * rng.random_range(0.0..reach),
            rng.random_range(0.0..std::f64::consts::TAU),
        );
        [dot[0] + r * a.cos(), dot[1] + r * a.sin()]
    };
    let glare = Glare {
        center_px,
        sigma_px: spacing_px * rng.random_range(0.15..1.2),
        peak: rng.random_range(100.0..900.0),
    };
    (glare, [60.0, 100.0, 150.0][rng.random_range(0..3)])
}

#[derive(Debug, Clone, Copy, Default)]
struct Outcome {
    /// The view was grid-labeled (the precondition of anchoring).
    labeled: bool,
    anchored: bool,
    wrong: bool,
}

const IMAGE: [u32; 2] = [720, 540];

fn board_mid_mm(target: &TargetLayout) -> [f64; 2] {
    let (lo, hi) = target.marker_bounds_mm();
    [
        0.5 * f64::from(lo[0] + hi[0]),
        0.5 * f64::from(lo[1] + hi[1]),
    ]
}

fn origin_mm(target: &TargetLayout) -> [f64; 2] {
    let xy = target
        .cells()
        .iter()
        .find(|c| c.coord.u == 0 && c.coord.v == 0)
        .expect("origin cell")
        .xy_mm;
    [f64::from(xy[0]), f64::from(xy[1])]
}

/// Render the view: a random roll, tilt and look point that puts the triad
/// where `placement` says (checked on the rendered scene, re-drawn otherwise).
fn scene(v: &ViewSpec) -> Scene {
    let board = v.kind.board();
    let target = &board.target;
    let px_per_mm = v.ring_diameter_px / (2.0 * f64::from(target.outer_draw_radius_mm()));
    let mid = board_mid_mm(target);
    let origin = origin_mm(target);
    let mut rng = rand::rngs::StdRng::seed_from_u64(v.seed);
    let half_mm = [
        0.5 * f64::from(IMAGE[0]) / px_per_mm,
        0.5 * f64::from(IMAGE[1]) / px_per_mm,
    ];
    let margin_px = 2.0 * v.ring_diameter_px;
    for _ in 0..200 {
        let (fx, fy): (f64, f64) = match v.placement {
            Placement::InView => (rng.random_range(-0.6..0.6), rng.random_range(-0.6..0.6)),
            Placement::CutByBorder => {
                let edge: f64 = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                let along = rng.random_range(-0.5..0.5);
                if rng.random_bool(0.5) {
                    (edge * rng.random_range(0.95..1.05), along)
                } else {
                    (along, edge * rng.random_range(0.95..1.05))
                }
            }
            Placement::NearBorder => {
                let edge: f64 = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
                let along = rng.random_range(-0.6..0.6);
                if rng.random_bool(0.5) {
                    (edge * rng.random_range(0.8..0.95), along)
                } else {
                    (along, edge * rng.random_range(0.8..0.95))
                }
            }
            Placement::OutOfView => (rng.random_range(1.6..2.5), rng.random_range(-1.0..1.0)),
        };
        let look = [origin[0] - fx * half_mm[0], origin[1] - fy * half_mm[1]];
        let spec = SceneSpec {
            image_size: IMAGE,
            px_per_mm,
            roll_deg: rng.random_range(0.0..360.0),
            tilt_deg: rng.random_range(0.0..35.0),
            tilt_axis_deg: rng.random_range(0.0..180.0),
            board_center_mm: [look[0] - mid[0], look[1] - mid[1]],
            psf: v.blur.psf(IMAGE[1]),
            illum_gradient: 0.3,
            noise_sigma: 2.0,
            // Every other view carries a glare blob, the saturated clutter
            // closest to a dot triad.
            glare: if v.seed.is_multiple_of(2) {
                SceneSpec::with_contrast(1.0, 0.0, v.seed, 60.0).glare
            } else {
                None
            },
            ..SceneSpec::with_contrast(1.0, 0.0, v.seed, 60.0)
        };
        let spec = match v.lamp {
            Lamp::Fixed => spec,
            Lamp::NearDots => {
                let (glare, contrast) = lamp_near_dots(&mut rng, &spec, target);
                SceneSpec {
                    glare: Some(glare),
                    contrast,
                    white: 70.0 + contrast,
                    ..spec
                }
            }
        };
        let s = render(board, &spec);
        let n_in = dots_in_view(target, &s, 0.0);
        let n_deep = dots_in_view(target, &s, margin_px);
        let spacing_px = f64::from(target.min_center_spacing_mm()) * px_per_mm;
        let n_whole = dots_in_view(
            target,
            &s,
            f64::from(target.fiducials().map_or(0.0, |f| f.dot_radius_mm)) * px_per_mm + 1.0,
        );
        let ok = match v.placement {
            Placement::InView => n_deep == 3,
            Placement::NearBorder => n_whole == 3 && dots_in_view(target, &s, spacing_px) < 3,
            Placement::CutByBorder => n_in > 0 && n_in < 3,
            Placement::OutOfView => n_in == 0,
        };
        if ok {
            return s;
        }
    }
    panic!("no view satisfies {v:?}");
}

fn dots_in_view(target: &TargetLayout, s: &Scene, margin_px: f64) -> usize {
    target
        .fiducial_dots_mm()
        .iter()
        .filter(|d| {
            let p = s.project([f64::from(d[0]), f64::from(d[1])]);
            p[0] >= margin_px
                && p[1] >= margin_px
                && p[0] <= f64::from(IMAGE[0]) - 1.0 - margin_px
                && p[1] <= f64::from(IMAGE[1]) - 1.0 - margin_px
        })
        .count()
}

fn detect(target: &TargetLayout, s: &Scene, ring_diameter_px: f64) -> DetectionResult {
    Detector::with_config(
        DetectConfig::from_target(target.clone())
            .with_scale(ScaleMode::fixed_diameter_px(ring_diameter_px as f32)),
    )
    .detect(&s.image)
    .expect("detect")
}

/// A reported board position more than a quarter spacing from the projection
/// of the true one.
fn is_wrong(result: &DetectionResult, s: &Scene, spacing_px: f64) -> bool {
    result.detected_markers.iter().any(|m| {
        m.board_xy_mm.is_some_and(|xy| {
            let p = s.project(xy);
            (p[0] - m.center[0]).hypot(p[1] - m.center[1]) >= 0.25 * spacing_px
        })
    })
}

fn run(v: &ViewSpec) -> Outcome {
    let s = scene(v);
    let target = &v.kind.board().target;
    let result = detect(target, &s, v.ring_diameter_px);
    let px_per_mm = v.ring_diameter_px / (2.0 * f64::from(target.outer_draw_radius_mm()));
    let spacing_px = f64::from(target.min_center_spacing_mm()) * px_per_mm;
    let anchored = result.board_frame.map(|f| f.kind) == Some(BoardFrameKind::Absolute);
    Outcome {
        labeled: result.board_frame.is_some(),
        anchored,
        wrong: anchored && is_wrong(&result, &s, spacing_px),
    }
}

/// Representative views: blur 1 px and 3 px, a 0.6 → 3 px focus gradient,
/// small and large rings, a displayed board, a hex board — all anchor; a
/// triad cut by the border and one out of view never anchor wrongly.
#[test]
fn plain_views_anchor_under_blur_and_never_wrongly() {
    let anchors = [
        (Kind::Rect, 20.0, Blur::Gaussian(1.0), 1),
        (Kind::Rect, 20.0, Blur::Gaussian(3.0), 2),
        (Kind::Rect, 28.0, Blur::Gradient(3.0), 3),
        (Kind::RectDisplayed, 20.0, Blur::Gaussian(2.0), 4),
        (Kind::Hex, 28.0, Blur::Gaussian(1.5), 5),
    ];
    for (kind, d, blur, seed) in anchors {
        let v = ViewSpec {
            kind,
            ring_diameter_px: d,
            blur,
            placement: Placement::InView,
            seed,
            lamp: Lamp::Fixed,
        };
        let o = run(&v);
        assert!(o.anchored && !o.wrong, "{v:?}: {o:?}");
    }
    for (placement, seed) in [(Placement::CutByBorder, 6), (Placement::OutOfView, 7)] {
        let v = ViewSpec {
            kind: Kind::Rect,
            ring_diameter_px: 20.0,
            blur: Blur::Gaussian(1.5),
            placement,
            seed,
            lamp: Lamp::Fixed,
        };
        let o = run(&v);
        assert!(!o.wrong, "{v:?}: {o:?}");
        if placement == Placement::OutOfView {
            assert!(!o.anchored, "{v:?}: anchored without dots in view");
        }
    }
    // A dot beside a glare, clearly visible but clipped unlike its reference
    // sites, completes a placement its other two dots show.
    for (kind, ring_diameter_px, sigma, seed) in [
        (Kind::Rect, 28.0, 1.0, 100_193),
        (Kind::RectDisplayed, 28.0, 1.5, 100_642),
        (Kind::Hex, 20.0, 1.0, 100_961),
    ] {
        let v = ViewSpec {
            kind,
            ring_diameter_px,
            blur: Blur::Gaussian(sigma),
            placement: Placement::InView,
            seed,
            lamp: Lamp::NearDots,
        };
        let o = run(&v);
        assert!(o.anchored && !o.wrong, "{v:?}: {o:?}");
    }
    // Views the sweep once anchored wrongly: a glare halo's flank reading as
    // a false triad (hex) and two false presents next to an unmeasured site
    // (rect, triad out of view or cut by the border). All have glare.
    for (kind, placement, seed) in [
        (Kind::Hex, Placement::CutByBorder, 2332),
        (Kind::Rect, Placement::OutOfView, 1404),
        (Kind::RectDisplayed, Placement::CutByBorder, 1880),
    ] {
        let v = ViewSpec {
            kind,
            ring_diameter_px: 40.0,
            blur: Blur::Gaussian(if kind == Kind::Hex { 0.6 } else { 1.5 }),
            placement,
            seed,
            lamp: Lamp::Fixed,
        };
        let o = run(&v);
        assert!(!o.anchored, "{v:?}: {o:?}");
    }
    // A view that anchored wrongly while the empty-site level was a median, not
    // a plane.
    let v = ViewSpec {
        kind: Kind::Hex,
        ring_diameter_px: 20.0,
        blur: Blur::Gaussian(3.0),
        placement: Placement::NearBorder,
        seed: 3295,
        lamp: Lamp::Fixed,
    };
    let o = run(&v);
    assert!(o.labeled && !o.wrong, "{v:?}: {o:?}");
    // A view with the right anchor whose completion labeled a third of the rings
    // with their neighbours' cells.
    let v = ViewSpec {
        kind: Kind::Rect,
        ring_diameter_px: 12.0,
        blur: Blur::Gaussian(1.5),
        placement: Placement::InView,
        seed: 1035,
        lamp: Lamp::Fixed,
    };
    let o = run(&v);
    assert!(o.anchored && !o.wrong, "{v:?}: {o:?}");
}

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Run every view, `ANCHOR_THREADS` at a time.
fn run_all(views: &[ViewSpec]) -> Vec<(ViewSpec, Outcome)> {
    let threads = env_usize(
        "ANCHOR_THREADS",
        std::thread::available_parallelism().map_or(4, |n| n.get()),
    );
    let next = std::sync::atomic::AtomicUsize::new(0);
    let outcomes: Mutex<Vec<(ViewSpec, Outcome)>> = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(v) = views.get(i) else { break };
                    let o = run(v);
                    outcomes.lock().expect("lock").push((*v, o));
                }
            });
        }
    });
    outcomes.into_inner().expect("lock")
}

#[test]
#[ignore = "sweep; run in release with --ignored --nocapture"]
fn plain_anchor_blur_sweep() {
    let n_views = env_usize("ANCHOR_VIEWS", 6);
    let blurs = [
        Blur::Gaussian(0.6),
        Blur::Gaussian(1.0),
        Blur::Gaussian(1.5),
        Blur::Gaussian(2.0),
        Blur::Gaussian(3.0),
        Blur::Gaussian(4.0),
        Blur::Gradient(2.5),
        Blur::Gradient(4.0),
    ];
    let mut views = Vec::new();
    let mut seed = 1000u64;
    for kind in [Kind::Rect, Kind::RectDisplayed, Kind::Hex] {
        for d in [12.0, 20.0, 28.0, 40.0] {
            for blur in blurs {
                for placement in [
                    Placement::InView,
                    Placement::NearBorder,
                    Placement::CutByBorder,
                    Placement::OutOfView,
                ] {
                    // Partial and absent triads: fewer views, every blur.
                    let n = if placement == Placement::InView {
                        n_views
                    } else {
                        n_views.div_ceil(2)
                    };
                    for _ in 0..n {
                        seed += 1;
                        views.push(ViewSpec {
                            kind,
                            ring_diameter_px: d,
                            blur,
                            placement,
                            seed,
                            lamp: Lamp::Fixed,
                        });
                    }
                }
            }
        }
    }
    let outcomes = run_all(&views);

    // (kind, placement, diameter, blur label) → (views, labeled, anchored,
    // wrong).
    let mut cells: BTreeMap<(Kind, Placement, u32, String), [usize; 4]> = BTreeMap::new();
    for (v, o) in &outcomes {
        let c = cells
            .entry((
                v.kind,
                v.placement,
                v.ring_diameter_px as u32,
                v.blur.label(),
            ))
            .or_default();
        c[0] += 1;
        c[1] += usize::from(o.labeled);
        c[2] += usize::from(o.anchored);
        c[3] += usize::from(o.wrong);
    }
    println!("kind           placement     D  blur      labeled  anchored  wrong");
    for ((kind, placement, d, blur), [n, l, a, w]) in &cells {
        println!(
            "{:<14} {:<12} {d:>3}  {blur:<9} {l:>3}/{n:<3}  {a:>3}/{n:<3}    {w}",
            format!("{kind:?}"),
            format!("{placement:?}")
        );
    }
    let n_wrong: usize = outcomes.iter().filter(|(_, o)| o.wrong).count();
    let n_out_anchored = outcomes
        .iter()
        .filter(|(v, o)| v.placement == Placement::OutOfView && o.anchored)
        .count();
    for placement in [
        Placement::InView,
        Placement::NearBorder,
        Placement::CutByBorder,
        Placement::OutOfView,
    ] {
        let of: Vec<_> = outcomes
            .iter()
            .filter(|(v, _)| v.placement == placement)
            .collect();
        println!(
            "{placement:?}: {} views, {} labeled, {} anchored",
            of.len(),
            of.iter().filter(|(_, o)| o.labeled).count(),
            of.iter().filter(|(_, o)| o.anchored).count(),
        );
    }
    println!("wrong anchors: {n_wrong}");
    assert_eq!(n_wrong, 0, "wrong anchors");
    assert_eq!(n_out_anchored, 0, "anchored without dots in view");
}

/// Glare beside the dots and beside the sites a wrong placement would read.
#[test]
#[ignore = "sweep; run in release with --ignored --nocapture"]
fn plain_anchor_glare_sweep() {
    let n_views = env_usize("ANCHOR_VIEWS", 40);
    let mut views = Vec::new();
    let mut seed = env_usize("ANCHOR_SEED", 100_000) as u64;
    for kind in [Kind::Rect, Kind::RectDisplayed, Kind::Hex] {
        for d in [20.0, 28.0, 40.0] {
            for placement in [
                Placement::InView,
                Placement::NearBorder,
                Placement::CutByBorder,
                Placement::OutOfView,
            ] {
                for _ in 0..n_views {
                    seed += 1;
                    views.push(ViewSpec {
                        kind,
                        ring_diameter_px: d,
                        blur: Blur::Gaussian([0.6, 1.0, 1.5, 2.0][(seed % 4) as usize]),
                        placement,
                        seed,
                        lamp: Lamp::NearDots,
                    });
                }
            }
        }
    }
    let mut outcomes = run_all(&views);
    outcomes.sort_by_key(|(v, _)| v.seed);
    let mut cells: BTreeMap<(Kind, Placement), [usize; 4]> = BTreeMap::new();
    for (v, o) in &outcomes {
        let c = cells.entry((v.kind, v.placement)).or_default();
        c[0] += 1;
        c[1] += usize::from(o.labeled);
        c[2] += usize::from(o.anchored);
        c[3] += usize::from(o.wrong);
        if o.wrong {
            println!("wrong: {v:?}");
        }
    }
    println!("board, triad: views labeled anchored wrong");
    for (key, c) in &cells {
        println!("{key:?}: {c:?}");
    }
    let n_wrong = outcomes.iter().filter(|(_, o)| o.wrong).count();
    assert_eq!(n_wrong, 0, "wrong anchors");
}
