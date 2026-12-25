//! No ring is ever reported on another ring's cell. The scenes are views in
//! which completion, or the decode-anchored fallback, once labeled rings
//! wrongly; every reported board position is checked against the scene's exact
//! board → image map.

mod support;

use std::num::NonZeroU32;

use rand::{RngExt, SeedableRng};
use ringgrid::{
    CodedRingSpec, DetectConfig, Detector, HexGeometry, LatticeGeometry, MarkerCoding, OriginDots,
    RectGeometry, RingGeometry, ScaleMode, TargetLayout,
};
use support::blur_scene::{BoardRaster, Psf, SceneSpec, render};

const ADAPTIVE: ScaleMode = ScaleMode::Adaptive {
    hint_diameter_px: None,
};

/// A board of 16-sector coded rings with a code on every `k`-th cell.
fn coded(lattice: LatticeGeometry, k: u32) -> BoardRaster {
    let period = NonZeroU32::new(k).expect("period");
    let ring = RingGeometry {
        outer_radius_mm: 4.8,
        inner_radius_mm: 3.2,
    };
    let coding = MarkerCoding::Coded16(CodedRingSpec::new(1.152).with_code_period(period));
    let target = TargetLayout::new("coded", lattice, ring, coding, None).expect("coded board");
    BoardRaster::with_dpi(target, 200.0)
}

fn rect(rows: usize, cols: usize) -> LatticeGeometry {
    LatticeGeometry::Rect(RectGeometry {
        rows,
        cols,
        pitch_mm: 13.0,
    })
}

/// Detect a random view (roll, tilt up to 40°, a look point within `reach` half
/// sizes of the board's centre) and return how many rings have a board position and
/// how many of those are off by a quarter spacing or more.
fn labeled_and_wrong(
    board: &BoardRaster,
    diameter_px: f64,
    blur_px: f64,
    seed: u64,
    reach: f64,
    scale: ScaleMode,
) -> (usize, usize) {
    let target = &board.target;
    let px_per_mm = diameter_px / (2.0 * f64::from(target.outer_draw_radius_mm()));
    let (lo, hi) = target.marker_bounds_mm();
    let half = [0, 1].map(|i| 0.5 * f64::from(hi[i] - lo[i]));
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let base = SceneSpec::with_contrast(1.0, 0.0, seed, 60.0);
    let spec = SceneSpec {
        image_size: [720, 540],
        px_per_mm,
        roll_deg: rng.random_range(0.0..360.0),
        tilt_deg: rng.random_range(0.0..40.0),
        tilt_axis_deg: rng.random_range(0.0..180.0),
        board_center_mm: half.map(|h| rng.random_range(-1.0..1.0) * reach * h),
        psf: Psf::Gaussian { sigma: blur_px },
        illum_gradient: 0.3,
        noise_sigma: 2.0,
        glare: base.glare.filter(|_| seed.is_multiple_of(2)),
        ..base
    };
    let scene = render(board, &spec);
    let result = Detector::with_config(DetectConfig::from_target(target.clone()).with_scale(scale))
        .detect(&scene.image)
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
    (off.len(), off.iter().filter(|&&d| d >= limit_px).count())
}

/// Completion of a slanted or broken patch: refits of cells far from it ran
/// onto neighbouring rings, and the final checks took their limits from them.
#[test]
fn completion_never_labels_a_ring_with_another_cell() {
    let hex = |k| {
        let lattice = LatticeGeometry::Hex(HexGeometry {
            rows: 41,
            long_row_cols: 40,
            pitch_mm: 8.0,
        });
        coded(lattice, k)
    };
    for (name, board, d, blur, seed, at_least) in [
        (
            "rect, code period 3",
            coded(rect(59, 40), 3),
            24.0,
            0.8,
            7276,
            450,
        ),
        ("hex, code period 2", hex(2), 18.0, 1.5, 7163, 330),
        ("hex, code period 3", hex(3), 18.0, 1.5, 7163, 340),
    ] {
        let scale = ScaleMode::fixed_diameter_px(d as f32);
        let (labeled, wrong) = labeled_and_wrong(&board, d, blur, seed, 1.0, scale);
        assert_eq!(wrong, 0, "{name}, seed {seed}: of {labeled}");
        assert!(labeled >= at_least, "{name}, seed {seed}: only {labeled}");
    }
}

/// The same on a plain board at the default scale mode: half the rings once came
/// out on their neighbours' cells.
#[test]
fn completion_labels_plain_rings_correctly_at_adaptive_scale() {
    let target = TargetLayout::plain_rect(
        3.386_666_8,
        59,
        40,
        1.354_666_7,
        0.677_333_3,
        OriginDots::Auto,
    )
    .expect("plain rect");
    let board = BoardRaster::with_dpi(target, 760.0);
    let (labeled, wrong) = labeled_and_wrong(&board, 18.0, 0.8, 7131, 0.25, ADAPTIVE);
    assert_eq!(wrong, 0, "of {labeled}");
    assert!(labeled >= 700, "only {labeled}");
}

/// Six misread codes that agree on a board pose by chance: verification drops
/// some of them, and the rest must not stay on the board.
#[test]
fn a_chance_pose_leaves_no_ring_on_the_board() {
    let board = coded(rect(29, 30), 1);
    for (d, blur, seed, scale) in [
        (18.0, 1.5, 7178, ScaleMode::fixed_diameter_px(18.0)),
        (18.0, 2.2, 7203, ADAPTIVE),
    ] {
        let (labeled, wrong) = labeled_and_wrong(&board, d, blur, seed, 1.0, scale);
        assert_eq!(wrong, 0, "seed {seed}: of {labeled}");
    }
}
