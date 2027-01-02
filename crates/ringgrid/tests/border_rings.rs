//! Rings near the image border: most that are completely visible are found,
//! with and without a lens model, and none is reported with a wrong centre,
//! rings that the border cuts included.

mod support;

use ringgrid::{
    DetectConfig, DetectionResult, Detector, DivisionModel, MarkerScalePrior, ScaleMode,
    TargetLayout,
};
use support::blur_scene::{BoardRaster, Scene, SceneSpec, render};

const IMAGE: [u32; 2] = [720, 540];
const OUTER_RADIUS_PX: f64 = 16.0;

struct Tally {
    /// Complete rings whose outer edge is at most 20 px from the border, and
    /// those of them that are reported.
    near: usize,
    near_found: usize,
    /// Reported centres beyond 0.5 px, rings cut by the border included.
    wrong: Vec<(usize, f64)>,
}

fn tally(scene: &Scene, target: &TargetLayout, result: &DetectionResult) -> Tally {
    let mut t = Tally {
        near: 0,
        near_found: 0,
        wrong: Vec::new(),
    };
    let r_mm = f64::from(target.outer_draw_radius_mm());
    for cell in target.cells() {
        let id = cell.id.expect("coded target");
        let xy = cell.xy_mm.map(f64::from);
        let found = result.detected_markers.iter().find(|m| m.id == Some(id));
        if let Some(m) = found {
            let p = scene.project(xy);
            let off = (p[0] - m.center[0]).hypot(p[1] - m.center[1]);
            if off > 0.5 {
                t.wrong.push((id, off));
            }
        }
        let edge = (0..64)
            .map(|k| {
                let (s, c) = (f64::from(k) * std::f64::consts::TAU / 64.0).sin_cos();
                let p = scene.project([xy[0] + r_mm * c, xy[1] + r_mm * s]);
                let [w, h] = IMAGE.map(|v| f64::from(v - 1));
                p[0].min(p[1]).min(w - p[0]).min(h - p[1])
            })
            .fold(f64::INFINITY, f64::min);
        if (0.5..20.0).contains(&edge) {
            t.near += 1;
            t.near_found += usize::from(found.is_some());
        }
    }
    t
}

/// A coded board larger than the image, tilted, sharp.
fn view(radial_lambda: f64, seed: u64) -> (TargetLayout, Scene) {
    let target = TargetLayout::coded_rect(14.0, 28, 31, 4.8, 3.2, 1.152).expect("board");
    let spec = SceneSpec {
        image_size: IMAGE,
        roll_deg: 11.0 * seed as f64,
        tilt_axis_deg: 50.0 * seed as f64,
        radial_lambda,
        ..SceneSpec::for_target(&target, OUTER_RADIUS_PX, 0.8, 20.0, 100.0, seed)
    };
    let board = BoardRaster::with_dpi(target.clone(), 200.0);
    (target, render(&board, &spec))
}

/// Rings are 32 px wide, and one proposal pass covers diameters of 2:1.
const PRIOR: [f32; 2] = [22.0, 44.0];
/// With this prior proposals miss many rings, so completion must find them.
const WIDE_PRIOR: [f32; 2] = [22.0, 64.0];

fn detector(target: &TargetLayout, [min, max]: [f32; 2]) -> Detector {
    let scale = ScaleMode::Fixed(MarkerScalePrior::new(min, max));
    Detector::with_config(DetectConfig::from_target(target.clone()).with_scale(scale))
}

fn check(name: &str, tallies: &[Tally], min_share: f64) {
    let near: usize = tallies.iter().map(|t| t.near).sum();
    let found: usize = tallies.iter().map(|t| t.near_found).sum();
    let wrong: Vec<_> = tallies.iter().flat_map(|t| &t.wrong).collect();
    println!("{name}: {found} of {near} complete rings near the border, wrong {wrong:?}");
    assert!(wrong.is_empty(), "{name}: wrong centres {wrong:?}");
    assert!(near >= 60, "{name}: only {near} rings near the border");
    let share = found as f64 / near as f64;
    assert!(share >= min_share, "{name}: {found} of {near} found");
}

#[test]
fn complete_rings_at_the_border_are_found() {
    let tallies: Vec<Tally> = (1..=4)
        .map(|seed| {
            let (target, scene) = view(0.0, seed);
            let result = detector(&target, WIDE_PRIOR)
                .detect(&scene.image)
                .expect("detect");
            tally(&scene, &target, &result)
        })
        .collect();
    check("no lens", &tallies, 0.9);
}

/// The bounds are those of the image, not of the undistorted frame, which
/// reaches far beyond it under this barrel distortion.
#[test]
fn complete_rings_at_the_border_are_found_with_a_lens_model() {
    let tallies: Vec<Tally> = (1..=4)
        .map(|seed| {
            let (target, scene) = view(-0.2, seed);
            let lens = scene.distortion.expect("lens");
            let [cx, cy] = lens.center;
            let mapper = DivisionModel::new(lens.lambda / (lens.scale * lens.scale), cx, cy);
            let result = detector(&target, PRIOR)
                .detect_with_mapper(&scene.image, &mapper)
                .expect("detect");
            tally(&scene, &target, &result)
        })
        .collect();
    check("lens model", &tallies, 0.9);
}
