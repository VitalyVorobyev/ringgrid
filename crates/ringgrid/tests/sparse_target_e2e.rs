//! Sparse coded targets end to end (ADR-030): only the cells on a period-`k`
//! sublattice carry a code; every other cell prints the coded marker's filled
//! footprint. Each scene is rendered by the crate's own PNG renderer, imaged
//! through a perspective camera (tilt, in-plane rotation — never a flip),
//! blurred and noised, and detected.
//!
//! What every scene must show (precision first): no marker labeled with a
//! cell it is not the ring of, no ID on a cell that carries none, no wrong ID.
//! What an anchored view must show: every reported marker identified by its
//! cell — `grid_coord` and `board_xy_mm` — coded cells with their ID, plain
//! cells without one, in the absolute frame. A view with too few codes to
//! anchor comes back without labels (a target with codes defines its frame by
//! them; there is no relative frame for it).
//!
//! The scene tests take seconds each in an optimized build and are skipped in
//! an unoptimized one unless `RINGGRID_SLOW_TESTS` is set:
//! `cargo test --release -p ringgrid --test sparse_target_e2e -- --nocapture`
//! prints the per-scene table.

mod support;

use std::num::NonZeroU32;

use ringgrid::diagnostics::PhotometricStatus;
use ringgrid::{
    BoardFrameKind, CircleRefinementMethod, CodedRingSpec, DetectConfig, DetectionResult, Detector,
    GridCoord, HexGeometry, LatticeGeometry, MarkerCoding, MarkerScalePrior, RectGeometry,
    RingGeometry, ScaleMode, TargetLayout,
};
use support::blur_scene::{BoardRaster, Psf, Scene, SceneSpec, expose, radiance_from_reflectance};

fn run_slow() -> bool {
    !cfg!(debug_assertions) || std::env::var_os("RINGGRID_SLOW_TESTS").is_some()
}

/// Code-band ring width (mm) of the sparse boards.
const RING_WIDTH_MM: f32 = 1.152;

fn coding(k: u32, ring_width_mm: f32) -> MarkerCoding {
    MarkerCoding::Coded16(
        CodedRingSpec::new(ring_width_mm)
            .with_code_period(NonZeroU32::new(k).expect("non-zero period")),
    )
}

const RING: RingGeometry = RingGeometry {
    outer_radius_mm: 4.8,
    inner_radius_mm: 3.2,
};

/// The default hex board (15 rows × 14, 203 cells) coding every `k`-th cell:
/// 56 coded cells at `k = 2`, 23 at `k = 3`.
fn sparse_hex(k: u32) -> TargetLayout {
    sparse_hex_printed(k, 0.0)
}

/// [`sparse_hex`] as printed with every ink edge moved `gain_mm` into the
/// paper (dot gain; negative: thinner strokes).
fn sparse_hex_printed(k: u32, gain_mm: f32) -> TargetLayout {
    let lattice = LatticeGeometry::Hex(HexGeometry {
        rows: 15,
        long_row_cols: 14,
        pitch_mm: 8.0,
    });
    let coding = coding(k, RING_WIDTH_MM + 2.0 * gain_mm);
    TargetLayout::new(format!("sparse_hex_k{k}"), lattice, RING, coding, None)
        .expect("valid sparse hex")
}

/// A 20 × 20 rect board at 11 mm pitch coding every `k`-th cell: 100 coded
/// cells at `k = 2`, 49 at `k = 3`.
fn sparse_rect(k: u32) -> TargetLayout {
    sparse_rect_printed(k, 0.0)
}

/// [`sparse_rect`] as printed with dot gain `gain_mm` ([`sparse_hex_printed`]).
fn sparse_rect_printed(k: u32, gain_mm: f32) -> TargetLayout {
    let lattice = LatticeGeometry::Rect(RectGeometry {
        rows: 20,
        cols: 20,
        pitch_mm: 11.0,
    });
    let coding = coding(k, RING_WIDTH_MM + 2.0 * gain_mm);
    TargetLayout::new(format!("sparse_rect_k{k}"), lattice, RING, coding, None)
        .expect("valid sparse rect")
}

/// One synthetic view.
#[derive(Clone, Copy)]
struct View {
    /// Drawn outer radius (px) at the image centre for a frontal view.
    outer_radius_px: f64,
    tilt_deg: f64,
    roll_deg: f64,
    blur_sigma_px: f64,
    /// Board point (mm, from the board centre) imaged at the principal point.
    look_mm: [f64; 2],
    seed: u64,
}

impl View {
    fn new(outer_radius_px: f64, tilt_deg: f64, roll_deg: f64, blur_sigma_px: f64) -> Self {
        Self {
            outer_radius_px,
            tilt_deg,
            roll_deg,
            blur_sigma_px,
            look_mm: [0.0, 0.0],
            seed: 11,
        }
    }

    fn looking_at(self, look_mm: [f64; 2]) -> Self {
        Self { look_mm, ..self }
    }
}

const IMAGE_SIZE: [u32; 2] = [1280, 960];

fn spec(target: &TargetLayout, view: View) -> SceneSpec {
    SceneSpec {
        image_size: IMAGE_SIZE,
        tilt_axis_deg: 25.0,
        roll_deg: view.roll_deg,
        board_center_mm: view.look_mm,
        psf: Psf::Gaussian {
            sigma: view.blur_sigma_px,
        },
        ..SceneSpec::for_target(
            target,
            view.outer_radius_px,
            view.blur_sigma_px,
            view.tilt_deg,
            60.0,
            view.seed,
        )
    }
}

/// Render `board` under `view`; `reflectance` may alter the printed board
/// (an unreadable code band).
fn render_with(board: &BoardRaster, view: View, reflectance: impl Fn([f64; 2]) -> f64) -> Scene {
    let spec = spec(&board.target, view);
    expose(
        &radiance_from_reflectance(&board.target, &spec, [0.0; 2], reflectance),
        &spec,
        spec.seed,
    )
}

fn render(board: &BoardRaster, view: View) -> Scene {
    render_with(board, view, |xy| board.reflectance(xy))
}

fn detector(target: &TargetLayout, view: View) -> Detector {
    let d = 2.0 * view.outer_radius_px as f32;
    Detector::with_config(
        DetectConfig::from_target(target.clone())
            .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(0.5 * d, 1.6 * d))),
    )
}

/// A board cell as imaged.
struct TruthCell {
    coord: GridCoord,
    id: Option<usize>,
    /// Projected centre (px).
    center: [f64; 2],
    /// Distance (px) to the nearest neighbouring cell's projection.
    pitch_px: f64,
}

/// Every board cell as imaged, and which are in view.
struct Truth {
    cells: Vec<TruthCell>,
    /// Cells whose whole outer ring lies inside the image (and inside the
    /// printed disc of an isolated board).
    visible: Vec<GridCoord>,
}

impl Truth {
    fn of(scene: &Scene, target: &TargetLayout, printed: Option<([f64; 2], f64)>) -> Self {
        let spacing = f64::from(target.min_center_spacing_mm());
        let r = f64::from(target.outer_draw_radius_mm());
        let [w, h] = IMAGE_SIZE.map(f64::from);
        let mut cells = Vec::new();
        let mut visible = Vec::new();
        for c in target.cells() {
            let xy = [f64::from(c.xy_mm[0]), f64::from(c.xy_mm[1])];
            let p = scene.project(xy);
            let pitch = (0..6)
                .map(|k| {
                    let a = f64::from(k) * std::f64::consts::FRAC_PI_3;
                    let q = scene.project([xy[0] + spacing * a.cos(), xy[1] + spacing * a.sin()]);
                    (q[0] - p[0]).hypot(q[1] - p[1])
                })
                .fold(f64::INFINITY, f64::min);
            cells.push(TruthCell {
                coord: c.coord,
                id: c.id,
                center: p,
                pitch_px: pitch,
            });
            let in_view = (0..32).all(|k| {
                let a = f64::from(k) * std::f64::consts::TAU / 32.0;
                let q = scene.project([xy[0] + r * a.cos(), xy[1] + r * a.sin()]);
                q[0] >= 2.0 && q[1] >= 2.0 && q[0] <= w - 3.0 && q[1] <= h - 3.0
            });
            let printed = printed.is_none_or(|(centre, radius)| {
                (xy[0] - centre[0]).hypot(xy[1] - centre[1]) + r <= radius
            });
            if in_view && printed {
                visible.push(c.coord);
            }
        }
        Self { cells, visible }
    }

    /// The cell whose ring a centre is (within half a pitch), with its ID.
    fn cell_at(&self, center: [f64; 2]) -> Option<(GridCoord, Option<usize>)> {
        self.truth_cell(center).map(|c| (c.coord, c.id))
    }

    fn truth_cell(&self, center: [f64; 2]) -> Option<&TruthCell> {
        let dist = |c: &TruthCell| (c.center[0] - center[0]).hypot(c.center[1] - center[1]);
        self.cells
            .iter()
            .filter(|c| dist(c) < 0.5 * c.pitch_px)
            .min_by(|a, b| dist(a).total_cmp(&dist(b)))
    }
}

/// Per-scene outcome.
#[derive(Debug, Default)]
struct Tally {
    visible: usize,
    visible_coded: usize,
    reported: usize,
    /// Labeled markers on their true cell, with the cell's ID (or none) and
    /// board position.
    correct: usize,
    correct_coded: usize,
    correct_plain: usize,
    /// Labeled markers whose ring is another cell's (or no cell's).
    wrong_cell: usize,
    /// Markers carrying an ID their ring's cell does not carry, or a
    /// correctly labeled marker without its cell's ID.
    wrong_id: usize,
    /// Correctly labeled markers whose `board_xy_mm` is not their cell's.
    wrong_board_xy: usize,
    /// Markers without a label.
    unlabeled: usize,
    frame: Option<BoardFrameKind>,
    complete: Option<bool>,
}

fn tally(truth: &Truth, target: &TargetLayout, result: &DetectionResult) -> Tally {
    let mut t = Tally {
        visible: truth.visible.len(),
        visible_coded: truth
            .visible
            .iter()
            .filter(|&&c| target.id_of(c).is_some())
            .count(),
        reported: result.detected_markers.len(),
        frame: result.board_frame.map(|f| f.kind),
        complete: result.board_frame.map(|f| f.complete),
        ..Tally::default()
    };
    for m in &result.detected_markers {
        let truth_cell = truth.cell_at(m.center);
        let expected_id = truth_cell.and_then(|(_, id)| id);
        if m.id.is_some() && m.id != expected_id {
            t.wrong_id += 1;
        }
        let Some(label) = m.grid_coord else {
            t.unlabeled += 1;
            continue;
        };
        match truth_cell {
            Some((coord, id)) if coord == label => {
                t.correct += 1;
                if id.is_some() {
                    t.correct_coded += 1;
                } else {
                    t.correct_plain += 1;
                }
                if m.id.is_none() && id.is_some() {
                    t.wrong_id += 1;
                }
                let xy = target
                    .cell_xy_mm(label)
                    .map(|xy| [f64::from(xy[0]), f64::from(xy[1])]);
                if m.board_xy_mm != xy {
                    t.wrong_board_xy += 1;
                }
            }
            _ => t.wrong_cell += 1,
        }
    }
    t
}

fn print_row(name: &str, t: &Tally) {
    println!(
        "| {name} | {} ({} coded) | {} | {} ({} coded / {} plain) | {} | {} | {} | {:?} | {:?} |",
        t.visible,
        t.visible_coded,
        t.reported,
        t.correct,
        t.correct_coded,
        t.correct_plain,
        t.wrong_cell,
        t.wrong_id,
        t.unlabeled,
        t.frame,
        t.complete,
    );
}

/// The precision contract every scene meets, anchored or not.
fn assert_precise(name: &str, t: &Tally) {
    assert_eq!(t.wrong_cell, 0, "{name}: markers labeled with a wrong cell");
    assert_eq!(t.wrong_id, 0, "{name}: wrong or missing IDs");
    assert_eq!(t.wrong_board_xy, 0, "{name}: wrong board positions");
}

/// An anchored view: absolute frame, every reported marker identified, at
/// least `min_recall` of the visible cells, plain cells among them.
fn assert_anchored(name: &str, t: &Tally, min_recall: f64) {
    assert_precise(name, t);
    assert_eq!(
        t.frame,
        Some(BoardFrameKind::Absolute),
        "{name}: not anchored"
    );
    assert_eq!(
        t.unlabeled, 0,
        "{name}: unlabeled markers on an anchored board"
    );
    assert!(
        t.correct as f64 >= min_recall * t.visible as f64,
        "{name}: identified {} of {} visible cells",
        t.correct,
        t.visible
    );
    assert!(t.correct_plain > 0, "{name}: no plain cell identified");
}

fn detect_scene(target: &TargetLayout, scene: &Scene, view: View) -> DetectionResult {
    detector(target, view).detect(&scene.image).expect("detect")
}

/// Run a full-board view of `target` and return its tally.
fn full_view(name: &str, target: &TargetLayout, view: View) -> Tally {
    let board = BoardRaster::new(target.clone());
    let scene = render(&board, view);
    let result = detect_scene(target, &scene, view);
    let t = tally(&Truth::of(&scene, target, None), target, &result);
    print_row(name, &t);
    t
}

fn targets() -> Vec<(&'static str, TargetLayout)> {
    vec![
        ("hex k2", sparse_hex(2)),
        ("hex k3", sparse_hex(3)),
        ("rect k2", sparse_rect(2)),
        ("rect k3", sparse_rect(3)),
    ]
}

/// Outer radius (px) that puts the whole board well inside the frame.
fn fitting_radius(target: &TargetLayout) -> f64 {
    let (lo, hi) = target.marker_bounds_mm();
    let r = f64::from(target.outer_draw_radius_mm());
    let span = f64::from(hi[0] - lo[0]).max(f64::from(hi[1] - lo[1])) + 2.0 * r;
    // The board's diagonal fits the shorter image side at any rotation.
    0.8 * f64::from(IMAGE_SIZE[1]) / (span * std::f64::consts::SQRT_2) * r
}

#[test]
fn full_views_identify_every_cell() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    println!(
        "| scene | visible | reported | correct | wrong cell | wrong ID | unlabeled | frame | complete |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for (name, target) in targets() {
        let r = fitting_radius(&target);
        // Near-frontal: the whole board in view, so the board is complete.
        let t = full_view(
            &format!("{name} frontal"),
            &target,
            View::new(r, 8.0, 0.0, 0.8),
        );
        assert_anchored(name, &t, 1.0);
        assert_eq!(t.visible, target.n_cells(), "{name}: whole board in view");
        assert_eq!(t.complete, Some(true), "{name}: complete board");
        // Tilted, blurred, rotated by an arbitrary angle.
        let view = View {
            seed: 23,
            ..View::new(r, 35.0, 37.0, 1.2)
        };
        let t = full_view(&format!("{name} tilt 35 roll 37 blur 1.2"), &target, view);
        // Recall here is the view's (blur at ~13 px rings), not the
        // sparsity's: a fully coded board identifies as many (rect: 359 of
        // 400 at k = 1, 2 and 356 at k = 3).
        assert_anchored(name, &t, 0.85);
    }
}

#[test]
fn lattice_rotations_anchor_the_true_placement() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    // Rotations by the lattice angle map the coded sublattice onto itself:
    // only the codes tell the placements apart.
    for (name, target, angles) in [
        ("hex k2", sparse_hex(2), [60.0, 120.0, 180.0]),
        ("hex k3", sparse_hex(3), [60.0, 240.0, 300.0]),
        ("rect k2", sparse_rect(2), [90.0, 180.0, 270.0]),
        ("rect k3", sparse_rect(3), [90.0, 180.0, 270.0]),
    ] {
        let r = fitting_radius(&target);
        for angle in angles {
            let t = full_view(
                &format!("{name} roll {angle}"),
                &target,
                View::new(r, 20.0, angle, 1.0),
            );
            assert_anchored(name, &t, 0.95);
        }
    }
}

/// A crop around board point `look_mm`, at a scale showing about `cells`
/// cells across the shorter image side.
fn crop_view(target: &TargetLayout, look_mm: [f64; 2], cells: f64, roll_deg: f64) -> View {
    let spacing = f64::from(target.min_center_spacing_mm());
    let r = f64::from(target.outer_draw_radius_mm());
    let px_per_mm = f64::from(IMAGE_SIZE[1]) / (cells * spacing);
    View::new(px_per_mm * r, 15.0, roll_deg, 1.0).looking_at(look_mm)
}

/// Board point (mm from the board centre) of the cell nearest the board
/// centre that carries an ID (`coded`), or that neither carries one nor has
/// a lattice neighbour that does.
fn board_point(target: &TargetLayout, coded: bool) -> [f64; 2] {
    let (lo, hi) = target.marker_bounds_mm();
    let mid = [
        0.5 * f64::from(lo[0] + hi[0]),
        0.5 * f64::from(lo[1] + hi[1]),
    ];
    let reach = 1.05 * f64::from(target.min_center_spacing_mm());
    let near_code = |c: &ringgrid::TargetCell| {
        target.cells().iter().any(|o| {
            o.id.is_some()
                && f64::from(o.xy_mm[0] - c.xy_mm[0]).hypot(f64::from(o.xy_mm[1] - c.xy_mm[1]))
                    <= reach
        })
    };
    let c = target
        .cells()
        .iter()
        .filter(|c| if coded { c.id.is_some() } else { !near_code(c) })
        .min_by(|a, b| {
            let da = (f64::from(a.xy_mm[0]) - mid[0]).hypot(f64::from(a.xy_mm[1]) - mid[1]);
            let db = (f64::from(b.xy_mm[0]) - mid[0]).hypot(f64::from(b.xy_mm[1]) - mid[1]);
            da.total_cmp(&db)
        })
        .expect("cell");
    [
        f64::from(c.xy_mm[0]) - mid[0],
        f64::from(c.xy_mm[1]) - mid[1],
    ]
}

#[test]
fn partial_views_with_a_few_codes_anchor() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    // About 2k × 2k cells around a central coded cell: four or more codes in
    // view (more where the crop's corners reach further).
    for (name, target, k) in [
        ("hex k2", sparse_hex(2), 2.0),
        ("hex k3", sparse_hex(3), 3.0),
        ("rect k2", sparse_rect(2), 2.0),
        ("rect k3", sparse_rect(3), 3.0),
    ] {
        let look = board_point(&target, true);
        let view = crop_view(&target, look, 2.0 * k + 1.0, 21.0);
        let board = BoardRaster::new(target.clone());
        let scene = render(&board, view);
        let result = detect_scene(&target, &scene, view);
        let t = tally(&Truth::of(&scene, &target, None), &target, &result);
        print_row(
            &format!("{name} crop {}x{}", 2.0 * k + 1.0, 2.0 * k + 1.0),
            &t,
        );
        assert_precise(name, &t);
        assert!(
            t.visible_coded >= 4,
            "{name}: crop shows {} codes",
            t.visible_coded
        );
        assert_anchored(name, &t, 0.8);
    }
}

#[test]
fn views_with_too_few_codes_are_not_labeled() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    // Only a disc of the board is printed (k = 3): one lattice ring around a
    // plain cell without coded neighbours — no code in view — or two lattice
    // rings around a coded cell — exactly one code, the next ones are three
    // steps away. One code is never evidence (ADR-027): the view comes back
    // without IDs, labels or board positions — never with a guessed
    // placement. An isolated patch has no lattice context for completion, so
    // its rings come from proposals alone; a tight scale prior keeps enough of
    // them for the labeling and anchor to run.
    for (name, target) in [("hex k3", sparse_hex(3)), ("rect k3", sparse_rect(3))] {
        for coded_centre in [false, true] {
            let spacing = f64::from(target.min_center_spacing_mm());
            let r = f64::from(target.outer_draw_radius_mm());
            let (lo, hi) = target.marker_bounds_mm();
            let mid = [
                0.5 * f64::from(lo[0] + hi[0]),
                0.5 * f64::from(lo[1] + hi[1]),
            ];
            let look = board_point(&target, coded_centre);
            let centre_mm = [look[0] + mid[0], look[1] + mid[1]];
            let (rings, cells_across) = if coded_centre {
                (2.1, 15.0)
            } else {
                (1.05, 12.0)
            };
            let keep = (centre_mm, rings * spacing + r);
            let board = BoardRaster::new(target.clone()).isolated(keep.0, keep.1);
            let view = crop_view(&target, look, cells_across, 33.0);
            let scene = render(&board, view);
            let d = 2.0 * view.outer_radius_px as f32;
            let result = Detector::with_config(
                DetectConfig::from_target(target.clone())
                    .with_scale(ScaleMode::Fixed(MarkerScalePrior::new(0.8 * d, 1.25 * d))),
            )
            .detect(&scene.image)
            .expect("detect");
            let truth = Truth::of(&scene, &target, Some(keep));
            let t = tally(&truth, &target, &result);
            let n_codes = t.visible_coded;
            print_row(&format!("{name} isolated, {n_codes} code(s)"), &t);
            assert_eq!(n_codes, usize::from(coded_centre), "{name}: codes in view");
            assert!(t.visible >= 5, "{name}: {} cells printed", t.visible);
            // Enough rings fitted for the anchor to have had a chance.
            assert!(t.reported >= 4, "{name}: {} rings fitted", t.reported);
            assert_precise(name, &t);
            assert!(
                result
                    .detected_markers
                    .iter()
                    .all(|m| m.id.is_none() && m.grid_coord.is_none() && m.board_xy_mm.is_none()),
                "{name}: a view with {n_codes} code(s) must not be labeled"
            );
            assert_ne!(t.frame, Some(BoardFrameKind::Absolute), "{name}");
            assert!(result.homography.is_none(), "{name}: no homography");
        }
    }
}

#[test]
fn an_unreadable_coded_cell_takes_its_id_from_the_lattice() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    for (name, target) in [("hex k2", sparse_hex(2)), ("rect k3", sparse_rect(3))] {
        let (lo, hi) = target.marker_bounds_mm();
        let mid = [
            0.5 * f64::from(lo[0] + hi[0]),
            0.5 * f64::from(lo[1] + hi[1]),
        ];
        let look = board_point(&target, true);
        let centre_mm = [look[0] + mid[0], look[1] + mid[1]];
        let (b0, b1) = target.code_band_bounds_mm().expect("coded target");
        let board = BoardRaster::new(target.clone());
        // The central coded cell's code band printed a uniform grey.
        let smudge = |xy: [f64; 2]| {
            let d = (xy[0] - centre_mm[0]).hypot(xy[1] - centre_mm[1]);
            if d >= f64::from(b0) && d <= f64::from(b1) {
                0.5
            } else {
                board.reflectance(xy)
            }
        };
        let view = View::new(fitting_radius(&target), 20.0, 13.0, 0.8);
        let scene = render_with(&board, view, smudge);
        let result = detect_scene(&target, &scene, view);
        let t = tally(&Truth::of(&scene, &target, None), &target, &result);
        print_row(&format!("{name} one code band unreadable"), &t);
        assert_anchored(name, &t, 0.95);
        let cell = target
            .cells()
            .iter()
            .find(|c| {
                (f64::from(c.xy_mm[0]) - centre_mm[0]).hypot(f64::from(c.xy_mm[1]) - centre_mm[1])
                    < 1e-3
            })
            .expect("centre cell");
        let marker = result
            .detected_markers
            .iter()
            .find(|m| m.grid_coord == Some(cell.coord))
            .expect("the unreadable coded cell is reported");
        assert_eq!(marker.id, cell.id, "{name}: ID from the cell");
    }
}

#[test]
fn plain_cell_decodes_are_rare_and_never_reported() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    // Raw fit-decode output (`use_global_filter = false`: no grid, anchor or
    // completion) against the full pipeline on the same scenes. A filled
    // footprint has no code band and mostly reads as `LowContrast`, but not
    // always: an ellipse fitted a little small or off-shape samples the hole
    // edge on part of the band, and a random 16-bit word is one of the 893
    // base codewords at some rotation about one time in five. Such a decode
    // is a misread — the pipeline takes the ring out of the labeling — and
    // must never reach the output.
    let mut n_plain_fits = 0usize;
    let mut n_plain_decodes = 0usize;
    let mut n_coded_decodes = 0usize;
    for (name, target) in targets() {
        let r = fitting_radius(&target);
        for (i, blur) in [0.6, 1.2, 2.0].into_iter().enumerate() {
            let view = View {
                seed: 40 + i as u64,
                ..View::new(r, 30.0, 17.0 + 40.0 * i as f64, blur)
            };
            let board = BoardRaster::new(target.clone());
            let scene = render(&board, view);
            let truth = Truth::of(&scene, &target, None);
            let detector = detector(&target, view);
            let mut raw_config = detector.config().clone();
            raw_config.advanced.use_global_filter = false;
            let raw = Detector::with_config(raw_config)
                .detect(&scene.image)
                .expect("detect");
            for m in &raw.detected_markers {
                match truth.cell_at(m.center) {
                    Some((_, None)) => {
                        n_plain_fits += 1;
                        n_plain_decodes += usize::from(m.id.is_some());
                    }
                    Some((_, Some(_))) => n_coded_decodes += usize::from(m.id.is_some()),
                    None => {}
                }
            }
            let result = detector.detect(&scene.image).expect("detect");
            let t = tally(&truth, &target, &result);
            print_row(&format!("{name} tilt 30 blur {blur}"), &t);
            assert_precise(&format!("{name} blur {blur}"), &t);
        }
    }
    println!(
        "raw fit-decode: {n_plain_decodes} decodes on {n_plain_fits} plain-cell fits, \
         {n_coded_decodes} on coded cells"
    );
    assert!(n_plain_fits > 1000, "plain-cell fits: {n_plain_fits}");
    assert!(
        n_plain_decodes * 200 <= n_plain_fits,
        "plain-cell decodes: {n_plain_decodes} of {n_plain_fits}"
    );
}

/// Centre errors (px) against the truth of the labelled markers of one
/// result, by marker kind.
#[derive(Debug, Default)]
struct CentreErrors {
    coded: Vec<f64>,
    plain: Vec<f64>,
    /// Labelled markers per kind and how many of them have a photometric
    /// centre: `[coded, plain]`.
    labelled: [usize; 2],
    photometric: [usize; 2],
}

impl CentreErrors {
    fn of(truth: &Truth, result: &DetectionResult) -> Self {
        let mut e = Self::default();
        for m in &result.detected_markers {
            let (Some(label), Some(cell)) = (m.grid_coord, truth.truth_cell(m.center)) else {
                continue;
            };
            if label != cell.coord {
                continue;
            }
            let err = (m.center[0] - cell.center[0]).hypot(m.center[1] - cell.center[1]);
            let k = usize::from(cell.id.is_none());
            e.labelled[k] += 1;
            e.photometric[k] += usize::from(m.center_source.photometric().is_some());
            if k == 0 {
                e.coded.push(err);
            } else {
                e.plain.push(err);
            }
        }
        e
    }
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|e| e * e).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

fn photometric_detector(target: &TargetLayout, view: View) -> Detector {
    let mut config = detector(target, view).config().clone();
    config.circle_refinement = CircleRefinementMethod::Photometric;
    Detector::with_config(config)
}

/// One scene detected with projective and photometric centres.
struct CentreRun {
    tally: Tally,
    projective: CentreErrors,
    photometric: CentreErrors,
    radii: Option<[f64; 4]>,
}

fn centre_run(target: &TargetLayout, printed: &TargetLayout, view: View) -> CentreRun {
    let board = BoardRaster::new(printed.clone());
    let scene = render(&board, view);
    let truth = Truth::of(&scene, target, None);
    let projective = detect_scene(target, &scene, view);
    let (photometric, diag) = photometric_detector(target, view)
        .detect_with_diagnostics(&scene.image, None)
        .expect("detect");
    CentreRun {
        tally: tally(&truth, target, &photometric),
        projective: CentreErrors::of(&truth, &projective),
        photometric: CentreErrors::of(&truth, &photometric),
        radii: diag.photometric_print_radii_mm,
    }
}

fn print_centre_row(name: &str, r: &CentreRun) {
    let (p, q) = (&r.photometric, &r.projective);
    println!(
        "| {name} | {}/{} | {}/{} | {:.4} | {:.4} | {:.4} | {:.4} | {} |",
        p.photometric[0],
        p.labelled[0],
        p.photometric[1],
        p.labelled[1],
        rms(&q.coded),
        rms(&p.coded),
        rms(&q.plain),
        rms(&p.plain),
        r.radii.map_or("nominal".into(), |r| format!(
            "{:.4} {:.4} {:.4}",
            r[0], r[1], r[2]
        )),
    );
}

const CENTRE_HEADER: &str = "| scene | photometric / labelled coded | photometric / labelled plain | projective RMS coded | photometric RMS coded | projective RMS plain | photometric RMS plain | print radii r0 r1 r2 |\n|---|---|---|---|---|---|---|---|";

/// Every labelled cell of a sparse board is refined photometrically with its
/// own print — coded cells with their code band, the others with the filled
/// footprint — and the centres beat the projective ones of the same scene.
#[test]
fn photometric_refines_every_labelled_cell() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    println!("{CENTRE_HEADER}");
    for (name, target) in targets() {
        let r = fitting_radius(&target);
        let mut views = vec![View::new(r, 20.0, 13.0, 1.0)];
        // At blur 2.5 the rect k3 board (rings of 13 px) is not anchored:
        // too few codes are read.
        if name != "rect k3" {
            views.push(View::new(r, 20.0, 13.0, 2.5));
        }
        for view in views {
            let scene = format!("{name} tilt 20 blur {}", view.blur_sigma_px);
            let run = centre_run(&target, &target, view);
            print_centre_row(&scene, &run);
            assert_anchored(&scene, &run.tally, 0.9);
            let (p, q) = (&run.photometric, &run.projective);
            assert_eq!(p.photometric, p.labelled, "{scene}: unrefined cells");
            // Require a twofold improvement down to the sharp-view error budget.
            // A better projective estimate can already be within twice that
            // budget, even in a blurred view. Still require a strict improvement.
            let sharp_budget = 0.025;
            let bound = sharp_budget * view.blur_sigma_px.max(1.0);
            for (kind, phot, proj) in [("coded", &p.coded, &q.coded), ("plain", &p.plain, &q.plain)]
            {
                assert!(
                    rms(phot) <= bound
                        && rms(phot) < rms(proj)
                        && (rms(phot) <= sharp_budget || rms(phot) < 0.5 * rms(proj)),
                    "{scene}: {kind} cells photometric RMS {:.4} px, projective {:.4} px",
                    rms(phot),
                    rms(proj)
                );
            }
        }
    }
}

/// A sparse board seen through fewer codes than a print-radii consensus
/// needs, printed with every ink edge 0.1 mm into the paper: the hole edge,
/// which every cell prints, is estimated from the cells without a code; the
/// code band keeps its nominal edges.
#[test]
fn too_few_codes_for_a_consensus_take_the_hole_edge_from_the_plain_cells() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    let gain = 0.1f32;
    let target = sparse_hex(3);
    let view = crop_view(&target, board_point(&target, true), 5.5, 21.0);
    let run = centre_run(&target, &sparse_hex_printed(3, gain), view);
    println!("{CENTRE_HEADER}");
    print_centre_row("hex k3 crop 5.5 cells, printed +0.1 mm", &run);
    assert_precise("crop", &run.tally);
    assert_eq!(run.tally.frame, Some(BoardFrameKind::Absolute), "anchored");
    let p = &run.photometric;
    // A consensus needs six coded fits.
    assert!(p.labelled[0] < 6, "{} coded cells", p.labelled[0]);
    assert!(p.labelled[1] >= 20, "{} plain cells", p.labelled[1]);
    assert_eq!(p.photometric, p.labelled, "unrefined cells");

    // Radii in units of the nominal outer edge (the fit's scale reference).
    let [r, rr, half] = [
        RING.inner_radius_mm,
        RING.outer_radius_mm,
        0.5 * RING_WIDTH_MM,
    ]
    .map(f64::from);
    let nominal = [r - half, r + half, rr - half, rr + half];
    let radii = run.radii.expect("the hole edge is estimated");
    assert_eq!(radii[1..], nominal[1..], "the code band stays nominal");
    let g = f64::from(gain);
    let printed_r0 = (r - half - g) * nominal[3] / (rr + half + g);
    assert!(
        (radii[0] - printed_r0).abs() < 0.01,
        "hole edge {:.4} mm, printed {printed_r0:.4} mm",
        radii[0]
    );
    for (kind, errors) in [("coded", &p.coded), ("plain", &p.plain)] {
        assert!(
            rms(errors) <= 0.03,
            "{kind} cells: RMS {:.4} px",
            rms(errors)
        );
    }
}

/// A view with too few codes to anchor (no frame, no labels) is not refined:
/// every marker keeps its projective centre and reports that it has no board
/// position.
#[test]
fn an_unanchored_view_is_not_refined() {
    if !run_slow() {
        eprintln!("skipped in an unoptimized build (set RINGGRID_SLOW_TESTS=1)");
        return;
    }
    for (name, target) in [("hex k3", sparse_hex(3)), ("rect k3", sparse_rect(3))] {
        let view = crop_view(&target, board_point(&target, true), 4.0, 21.0);
        let scene = render(&BoardRaster::new(target.clone()), view);
        let (result, diag) = photometric_detector(&target, view)
            .detect_with_diagnostics(&scene.image, None)
            .expect("detect");
        let t = tally(&Truth::of(&scene, &target, None), &target, &result);
        print_row(&format!("{name} crop 4 cells, photometric"), &t);
        assert_precise(name, &t);
        assert!(t.reported >= 4, "{name}: {} rings fitted", t.reported);
        assert_eq!(t.frame, None, "{name}: anchored");
        assert!(result.homography.is_none(), "{name}: no homography");
        for (m, d) in result.detected_markers.iter().zip(&diag.markers) {
            assert!(m.grid_coord.is_none() && m.id.is_none(), "{name}: labelled");
            assert!(m.photometric().is_none(), "{name}");
            assert!(
                m.photometric().map(|p| p.cov).is_none(),
                "{name}: covariance"
            );
            assert_eq!(
                d.photometric.as_ref().map(|p| p.status),
                Some(PhotometricStatus::NoBoardPosition),
                "{name}"
            );
        }
    }
}

/// Print-radii study: photometric centres of the coded and plain cells of
/// sparse boards printed with dot gain, full views and crops with a few codes.
#[test]
#[ignore = "study; run in release with --ignored --nocapture"]
fn photometric_print_radii_study() {
    println!("{CENTRE_HEADER}");
    let gains: Vec<f32> = std::env::var("STUDY_GAINS").map_or(vec![0.0, 0.1, -0.1], |v| {
        v.split(',')
            .map(|g| g.trim().parse().expect("gain"))
            .collect()
    });
    for gain in gains {
        for (name, k, rect) in [
            ("hex k2", 2, false),
            ("hex k3", 3, false),
            ("rect k2", 2, true),
            ("rect k3", 3, true),
        ] {
            let (target, printed) = if rect {
                (sparse_rect(k), sparse_rect_printed(k, gain))
            } else {
                (sparse_hex(k), sparse_hex_printed(k, gain))
            };
            let r = fitting_radius(&target);
            let look = board_point(&target, true);
            let kf = f64::from(k);
            for (view_name, view) in [
                ("full blur 1", View::new(r, 20.0, 13.0, 1.0)),
                ("full blur 2.5", View::new(r, 20.0, 13.0, 2.5)),
                ("crop 2k+1", crop_view(&target, look, 2.0 * kf + 1.0, 21.0)),
                (
                    "crop 1.5k+1",
                    crop_view(&target, look, 1.5 * kf + 1.0, 21.0),
                ),
                ("crop k+1", crop_view(&target, look, kf + 1.0, 21.0)),
            ] {
                let run = centre_run(&target, &printed, view);
                print_centre_row(&format!("{name} gain {gain:+} {view_name}"), &run);
                assert_precise(name, &run.tally);
            }
        }
    }
}

/// Projective centres of the hex `k = 3` board against the fully coded and
/// the plain filled-footprint board of its geometry, by cell kind, detection
/// origin and whether the ring decoded (ADR-030, Photometric refinement).
#[test]
#[ignore = "study; run in release with --ignored --nocapture"]
fn projective_centres_by_origin_study() {
    let footprint = TargetLayout::plain_hex(8.0, 15, 14, 5.376, 2.624, ringgrid::OriginDots::None)
        .expect("valid footprint board");
    for (name, target) in [
        ("sparse k3", sparse_hex(3)),
        ("coded", sparse_hex(1)),
        ("footprint", footprint),
    ] {
        let mut groups: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        let r = fitting_radius(&target);
        for tilt in [0.0, 30.0] {
            for blur in [1.0, 2.0] {
                for seed in 0..4u64 {
                    let view = View {
                        seed: 100 + seed,
                        ..View::new(r, tilt, 13.0 + 7.0 * seed as f64, blur)
                    };
                    let scene = render(&BoardRaster::new(target.clone()), view);
                    let truth = Truth::of(&scene, &target, None);
                    let (result, diag) = detector(&target, view)
                        .detect_with_diagnostics(&scene.image, None)
                        .expect("detect");
                    for (m, d) in result.detected_markers.iter().zip(&diag.markers) {
                        let Some(c) = truth.truth_cell(m.center) else {
                            continue;
                        };
                        let err = (m.center[0] - c.center[0]).hypot(m.center[1] - c.center[1]);
                        let kind = if c.id.is_some() { "coded" } else { "plain" };
                        let origin = format!("{:?} decoded {}", d.source, d.decode.is_some());
                        for key in [
                            format!("tilt {tilt} {kind} {origin}"),
                            format!("tilt {tilt} {kind} all"),
                        ] {
                            groups.entry(key).or_default().push(err);
                        }
                    }
                }
            }
        }
        for (key, errors) in &groups {
            println!(
                "{name:10} {key:40} n {:5} rms {:.4}",
                errors.len(),
                rms(errors)
            );
        }
    }
}
