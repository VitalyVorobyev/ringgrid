//! Is a photometric centre's reported error honest?
//!
//! A consumer that weights centres by what the detector reports needs two
//! things to hold: the statistical covariance `center_cov` must match the
//! scatter of the centre under sensor noise, and the predicted systematic
//! displacement `center_systematic_px` (the blur-gradient bias, rank one
//! along the local blur gradient) must cover the error the covariance does
//! not, so that the total `center_error_cov()` is honest under a focus
//! gradient.
//!
//! The ignored matrix measures, per target kind, marker radius, PSF (uniform
//! Gaussian or defocus disc; a varying Gaussian in scatter or gather form or
//! a varying disc in scatter form), blur sigma and gradient:
//!
//! ```text
//! cargo test --release -p ringgrid --test center_error_model -- --ignored --nocapture
//! ```
//!
//! - `chi2_white`: χ²/dof of the centre's scatter about its per-marker mean
//!   across noise seeds against `center_cov` (uniform blur);
//! - `chi2_cov` / `chi2_total`: χ²/dof of the error against the true centre,
//!   against `center_cov` and against the total;
//! - `kappa`: the blur-gradient bias coefficient in the detector's own units,
//!   `bias = κ σ ∇σ` along `+∇σ`, `σ` the fitted blur and `∇σ` its gradient
//!   (the true gradient times the fitted-to-true sigma ratio at the marker),
//!   from the odd part `(e(+g) − e(−g)) / 2` with the same noise seeds;
//! - `kappa_pred`: the same ratio for the reported `center_systematic_px`;
//! - `cover`: fraction of markers whose error along the gradient is within
//!   two total standard deviations;
//! - `n_beyond`: released photometric centres whose fitted blur exceeds the
//!   model's validity limit (must be 0).
//!
//! Markers are matched to the nearest true centre (no IDs needed, so plain
//! markers count under heavy blur). Knobs: `CEM_KINDS`, `CEM_RADII`,
//! `CEM_SIGMAS`, `CEM_PSFS` (`gauss,disc,gauss_scatter,gauss_gather,
//! disc_scatter`), `CEM_G` (gradient, px per px), `CEM_TILT`, `CEM_SEEDS`,
//! `CEM_THREADS`, `CEM_FLOOR` (`center_floor_rel`; the default otherwise);
//! `CEM_CSV=<path>` writes the per-marker κ samples
//! (`odd / scale` is κ, `pred / scale` the predicted one).

mod support;

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use ringgrid::{
    CenterSource, CircleRefinementMethod, DetectConfig, DetectedMarker, Detector, OriginDots,
    ScaleMode, TargetLayout,
};
use support::blur_scene::{BlurForm, BoardRaster, Psf, SceneSpec, apply_h, expose, radiance};

/// Paper minus ink, grey levels (real captures show about 60).
const CONTRAST: f64 = 60.0;
/// Smallest sigma the linear field may reach inside the band of interest.
const SIGMA_FLOOR: f64 = 0.25;
/// Largest distance (px) from a detection to the true centre it is matched to.
const MATCH_PX: f64 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    CodedHex,
    PlainRect,
    PlainHex,
    /// A plain hex board whose annulus is the filled footprint of the sparse
    /// coded board's marker (ADR-030: the cells without a code), from the
    /// hole edge `r − h` to the outer edge `R + h` of a 4.8 / 3.2 mm marker
    /// with a 1.152 mm stroke. Not in the default matrix (`CEM_KINDS`).
    PlainHexFootprint,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::CodedHex => "coded_hex",
            Kind::PlainRect => "plain_rect",
            Kind::PlainHex => "plain_hex",
            Kind::PlainHexFootprint => "plain_hex_footprint",
        }
    }

    fn target(self) -> TargetLayout {
        match self {
            Kind::CodedHex => TargetLayout::coded_hex(8.0, 15, 14, 4.9565, 2.966, 0.839),
            Kind::PlainRect => TargetLayout::plain_rect(14.0, 12, 12, 5.6, 2.8, OriginDots::Auto),
            Kind::PlainHex => TargetLayout::plain_hex(8.0, 13, 12, 4.8, 2.4, OriginDots::Auto),
            Kind::PlainHexFootprint => {
                TargetLayout::plain_hex(8.0, 13, 12, 5.376, 2.624, OriginDots::Auto)
            }
        }
        .expect("valid target")
    }

    fn radii(self) -> &'static [f64] {
        match self {
            Kind::CodedHex => &[12.0, 17.0, 33.0],
            Kind::PlainRect | Kind::PlainHex | Kind::PlainHexFootprint => &[8.5, 12.0, 17.0],
        }
    }
}

const KINDS: [Kind; 3] = [Kind::CodedHex, Kind::PlainRect, Kind::PlainHex];

/// The PSF families of the matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Family {
    /// Uniform Gaussian.
    Gauss,
    /// Uniform defocus disc of per-axis sigma `σ` (radius `2σ`).
    Disc,
    /// Gaussian whose sigma varies along y, in the given form.
    VaryingGauss(BlurForm),
    /// Defocus disc whose sigma varies along y, scatter form.
    VaryingDisc,
}

impl Family {
    fn name(self) -> &'static str {
        match self {
            Family::Gauss => "gauss",
            Family::Disc => "disc",
            Family::VaryingGauss(BlurForm::Scatter) => "gauss_scatter",
            Family::VaryingGauss(BlurForm::Gather) => "gauss_gather",
            Family::VaryingDisc => "disc_scatter",
        }
    }

    fn varying(self) -> bool {
        matches!(self, Family::VaryingGauss(_) | Family::VaryingDisc)
    }

    /// The PSF for a signed gradient `g` around row `y0`, linear within
    /// `half` px of it.
    fn psf(self, sigma0: f64, g: f64, y0: f64, half: f64) -> Psf {
        let span = g.abs() * half;
        let sigma_range = [sigma0 - span, sigma0 + span];
        match self {
            Family::Gauss => Psf::Gaussian { sigma: sigma0 },
            Family::Disc => Psf::Disc {
                radius: 2.0 * sigma0,
            },
            Family::VaryingGauss(form) => Psf::VaryingGaussian {
                sigma0,
                gradient: g,
                y0,
                sigma_range,
                form,
            },
            Family::VaryingDisc => Psf::VaryingDisc {
                sigma0,
                gradient: g,
                y0,
                sigma_range,
            },
        }
    }
}

const FAMILIES: [Family; 5] = [
    Family::Gauss,
    Family::Disc,
    Family::VaryingGauss(BlurForm::Scatter),
    Family::VaryingGauss(BlurForm::Gather),
    Family::VaryingDisc,
];

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn env_list(key: &str) -> Option<Vec<f64>> {
    std::env::var(key)
        .ok()
        .map(|s| s.split(',').filter_map(|v| v.trim().parse().ok()).collect())
}

fn env_names(key: &str) -> Option<Vec<String>> {
    std::env::var(key)
        .ok()
        .map(|s| s.split(',').map(|v| v.trim().to_string()).collect())
}

fn image_size(outer_radius_px: f64) -> [u32; 2] {
    if outer_radius_px <= 10.0 {
        [480, 360]
    } else if outer_radius_px <= 20.0 {
        [720, 540]
    } else {
        [960, 720]
    }
}

/// One cell of the matrix.
#[derive(Debug, Clone, Copy)]
struct Cell {
    kind: Kind,
    radius: f64,
    family: Family,
    sigma0: f64,
    g: f64,
    tilt: f64,
    image: [u32; 2],
    /// `center_floor_rel`; the detector's default when `None`.
    floor: Option<f64>,
}

/// A matched photometric centre.
#[derive(Debug, Clone, Copy)]
struct Hit {
    err: [f64; 2],
    cov: [[f64; 2]; 2],
    total: [[f64; 2]; 2],
    systematic: Option<[f64; 2]>,
    sigma: Option<f64>,
}

/// Per true marker: every seed's photometric hit (if any); how many
/// detections were not photometric, and how many photometric ones lie beyond
/// the model's validity limit (fitted blur above a quarter of the outer
/// radius, or no blur).
struct Run {
    truth: Vec<[f64; 2]>,
    hits: Vec<Vec<Option<Hit>>>,
    n_other: usize,
    n_beyond: usize,
}

fn quad(e: [f64; 2], c: [[f64; 2]; 2]) -> f64 {
    let det = c[0][0] * c[1][1] - c[0][1] * c[1][0];
    (e[0] * e[0] * c[1][1] - 2.0 * e[0] * e[1] * c[0][1] + e[1] * e[1] * c[0][0]) / det
}

fn hit_of(m: &DetectedMarker, truth: [f64; 2]) -> Option<Hit> {
    let cov = m.photometric.map(|p| p.cov)?;
    Some(Hit {
        err: [m.center[0] - truth[0], m.center[1] - truth[1]],
        cov,
        total: m.center_error_cov()?,
        systematic: m.photometric.and_then(|p| p.systematic_px),
        sigma: m.photometric.map(|p| p.blur).map(|b| b.sigma_px),
    })
}

fn run(cell: &Cell, board: &BoardRaster, detector: &Detector, g: f64, seeds: u64) -> Run {
    let target = &board.target;
    let mut spec = SceneSpec::for_target(target, cell.radius, cell.sigma0, cell.tilt, CONTRAST, 1);
    spec.image_size = cell.image;
    let (w, h) = (f64::from(spec.image_size[0]), f64::from(spec.image_size[1]));
    let y0 = 0.5 * (h - 1.0);
    let half = band_half(cell, h);
    spec.psf = cell.family.psf(cell.sigma0, g, y0, half);
    let rad = radiance(board, &spec);
    let truth: Vec<[f64; 2]> = target
        .cells()
        .iter()
        .map(|c| apply_h(&rad.h, [f64::from(c.xy_mm[0]), f64::from(c.xy_mm[1])]))
        .collect();
    let margin = cell.radius + 4.0 * cell.sigma0 + 2.0;
    let inside = |t: [f64; 2]| {
        t[0] >= margin
            && t[0] <= w - margin
            && t[1] >= margin
            && t[1] <= h - margin
            && (t[1] - y0).abs() <= half - margin
    };
    let mut out = Run {
        hits: vec![vec![None; truth.len()]; seeds as usize],
        truth: truth.clone(),
        n_other: 0,
        n_beyond: 0,
    };
    for s in 0..seeds {
        let scene = expose(&rad, &spec, 7000 + s);
        let result = detector.detect(&scene.image).expect("detect");
        for m in &result.detected_markers {
            let Some((i, t)) = truth
                .iter()
                .enumerate()
                .map(|(i, t)| (i, (t[0] - m.center[0]).hypot(t[1] - m.center[1])))
                .filter(|&(_, d)| d < MATCH_PX)
                .min_by(|a, b| a.1.total_cmp(&b.1))
            else {
                continue;
            };
            let _ = t;
            if !inside(truth[i]) {
                continue;
            }
            if m.center_source != CenterSource::Photometric {
                out.n_other += 1;
                continue;
            }
            // 2 % slack for the perspective scale change across the frame.
            if m.photometric
                .map(|p| p.blur)
                .is_none_or(|b| b.sigma_px > 0.25 * 1.02 * cell.radius)
            {
                out.n_beyond += 1;
            }
            out.hits[s as usize][i] = hit_of(m, truth[i]);
        }
    }
    out
}

/// Half-width (px) of the band around the image's middle row where the
/// sigma field stays linear and at least [`SIGMA_FLOOR`].
fn band_half(cell: &Cell, height: f64) -> f64 {
    if cell.family.varying() && cell.g != 0.0 {
        ((cell.sigma0 - SIGMA_FLOOR) / cell.g.abs()).min(height)
    } else {
        height
    }
}

/// Mean and standard error.
fn mean_se(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    if v.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let m = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (m, (var / n).sqrt())
}

#[derive(Debug, Default)]
struct Summary {
    n_markers: usize,
    n_hits: usize,
    n_other: usize,
    n_beyond: usize,
    sigma_det: f64,
    chi2_white: f64,
    chi2_cov: f64,
    chi2_total: f64,
    kappa: (f64, f64),
    kappa_pred: f64,
    cover: f64,
}

/// Summary of a cell; with `rows`, also one CSV row per true marker with a
/// κ estimate: `sigma_true,sigma_det,odd_along,scale,pred_along`.
fn summarize(
    cell: &Cell,
    plus: &Run,
    minus: Option<&Run>,
    rows: Option<&mut Vec<String>>,
) -> Summary {
    let mut rows = rows;
    let mut s = Summary {
        n_other: plus.n_other,
        n_beyond: plus.n_beyond,
        ..Summary::default()
    };
    let seeds = plus.hits.len();
    let (mut white, mut nw) = (0.0, 0usize);
    let (mut cov2, mut tot2, mut nc) = (0.0, 0.0, 0usize);
    let (mut sig, mut ns) = (0.0, 0usize);
    let (mut covered, mut ncover) = (0usize, 0usize);
    let mut kappas = Vec::new();
    let mut kappa_pred = Vec::new();
    for i in 0..plus.truth.len() {
        let hits: Vec<Hit> = (0..seeds).filter_map(|k| plus.hits[k][i]).collect();
        if hits.is_empty() {
            continue;
        }
        s.n_markers += 1;
        s.n_hits += hits.len();
        for h in &hits {
            cov2 += quad(h.err, h.cov);
            tot2 += quad(h.err, h.total);
            nc += 1;
            if let Some(v) = h.sigma {
                sig += v;
                ns += 1;
            }
            if cell.g != 0.0 && cell.family.varying() {
                // Error along +∇σ (the image y axis for g > 0) against the
                // total's standard deviation along it.
                let along = h.err[1] * cell.g.signum();
                covered += usize::from(along.abs() <= 2.0 * h.total[1][1].sqrt());
                ncover += 1;
            }
        }
        if hits.len() >= 3 {
            let k = hits.len() as f64;
            let mean = [
                hits.iter().map(|h| h.err[0]).sum::<f64>() / k,
                hits.iter().map(|h| h.err[1]).sum::<f64>() / k,
            ];
            for h in &hits {
                white += quad([h.err[0] - mean[0], h.err[1] - mean[1]], h.cov) * k / (k - 1.0);
                nw += 1;
            }
        }
        // κ in detector units from the odd part.
        if let Some(minus) = minus {
            let pairs: Vec<(Hit, Hit)> = (0..seeds)
                .filter_map(|k| Some((plus.hits[k][i]?, minus.hits[k][i]?)))
                .collect();
            if pairs.len() + 1 < seeds || pairs.is_empty() {
                continue;
            }
            let n = pairs.len() as f64;
            let odd = pairs
                .iter()
                .map(|(a, b)| 0.5 * (a.err[1] - b.err[1]))
                .sum::<f64>()
                / n;
            let sig_det: Vec<f64> = pairs.iter().filter_map(|(a, _)| a.sigma).collect();
            if sig_det.len() < pairs.len() {
                continue;
            }
            let sd = sig_det.iter().sum::<f64>() / n;
            let ty = plus.truth[i][1];
            let h = f64::from(cell.image[1]);
            let sigma_true = cell.sigma0 + cell.g * (ty - 0.5 * (h - 1.0));
            // ∇σ_det ≈ g · σ_det / σ_true.
            let scale = sd * cell.g * sd / sigma_true;
            kappas.push(odd / scale);
            let pred: Vec<f64> = pairs
                .iter()
                .filter_map(|(a, _)| a.systematic.map(|b| b[1]))
                .collect();
            let pred_mean = pred.iter().sum::<f64>() / pred.len().max(1) as f64;
            if !pred.is_empty() {
                kappa_pred.push(pred_mean / scale);
            }
            if let Some(rows) = rows.as_deref_mut() {
                rows.push(format!(
                    "{},{},{},{},{},{},{sigma_true:.4},{sd:.4},{odd:.6},{scale:.6},{pred_mean:.6}",
                    cell.kind.name(),
                    cell.radius,
                    cell.family.name(),
                    cell.sigma0,
                    cell.g,
                    cell.tilt
                ));
            }
        }
    }
    s.sigma_det = sig / ns.max(1) as f64;
    s.chi2_white = white / nw.max(1) as f64 / 2.0;
    s.chi2_cov = cov2 / nc.max(1) as f64 / 2.0;
    s.chi2_total = tot2 / nc.max(1) as f64 / 2.0;
    s.kappa = mean_se(&kappas);
    s.kappa_pred = mean_se(&kappa_pred).0;
    s.cover = if ncover > 0 {
        covered as f64 / ncover as f64
    } else {
        f64::NAN
    };
    s
}

fn detector_for(target: &TargetLayout, radius: f64, floor: Option<f64>) -> Detector {
    // Adaptive scale search, as a calibration wrapper runs it; the marker
    // size is not handed over.
    let _ = radius;
    let mut config = DetectConfig::from_target(target.clone()).with_scale(ScaleMode::Adaptive {
        hint_diameter_px: None,
    });
    config.circle_refinement = CircleRefinementMethod::Photometric;
    if let Some(floor) = floor {
        config.advanced.photometric.center_floor_rel = floor;
    }
    Detector::with_config(config)
}

fn raster(target: &TargetLayout, radius: f64) -> BoardRaster {
    let px_per_mm = radius / f64::from(target.outer_draw_radius_mm());
    let dpi = (7.0 * 25.4 * px_per_mm).clamp(600.0, 1200.0) as f32;
    BoardRaster::with_dpi(target.clone(), dpi)
}

fn evaluate(cell: &Cell, seeds: u64, rows: Option<&mut Vec<String>>) -> Summary {
    let target = cell.kind.target();
    let board = raster(&target, cell.radius);
    let detector = detector_for(&target, cell.radius, cell.floor);
    if cell.family.varying() && cell.g != 0.0 {
        let plus = run(cell, &board, &detector, cell.g, seeds);
        let minus = run(cell, &board, &detector, -cell.g, seeds);
        summarize(cell, &plus, Some(&minus), rows)
    } else {
        let plus = run(cell, &board, &detector, 0.0, seeds);
        summarize(cell, &plus, None, rows)
    }
}

/// A small cell for the default run: fit covariance only (no floor).
fn quick_cell(kind: Kind, radius: f64, family: Family, sigma0: f64) -> Cell {
    Cell {
        kind,
        radius,
        family,
        sigma0,
        g: if family.varying() { 0.01 } else { 0.0 },
        tilt: 0.0,
        image: [480, 360],
        floor: Some(0.0),
    }
}

/// Without a blur gradient the fit's covariance matches the centre error
/// (matrix: χ²/dof 0.9–1.5 below a fifth of the outer radius).
#[test]
fn center_cov_matches_the_centre_error_under_uniform_blur() {
    let cell = quick_cell(Kind::CodedHex, 17.0, Family::Gauss, 1.5);
    let s = evaluate(&cell, 2, None);
    assert!(s.n_hits >= 60, "{} photometric centres", s.n_hits);
    assert!(
        (0.6..=1.6).contains(&s.chi2_cov),
        "χ²/dof against center_cov {}",
        s.chi2_cov
    );
}

/// Under a blur gradient (geometric defocus) the centre error exceeds the
/// covariance; the predicted systematic displacement makes the total honest
/// (matrix: χ² 4.0 → 1.05 on this cell, 98 % covered).
#[test]
fn the_total_covers_the_blur_gradient_bias() {
    let cell = Cell {
        image: [720, 540],
        ..quick_cell(Kind::PlainRect, 12.0, Family::VaryingDisc, 1.5)
    };
    let target = cell.kind.target();
    let board = raster(&target, cell.radius);
    let detector = detector_for(&target, cell.radius, cell.floor);
    let s = summarize(&cell, &run(&cell, &board, &detector, cell.g, 1), None, None);
    assert!(s.n_hits >= 30, "{} photometric centres", s.n_hits);
    assert!(s.chi2_cov > 2.0, "χ²/dof against center_cov {}", s.chi2_cov);
    assert!(
        s.chi2_total <= 2.0,
        "χ²/dof against the total {}",
        s.chi2_total
    );
    assert!(s.cover >= 0.9, "along-gradient coverage {}", s.cover);
}

/// Fail closed: a marker blurred beyond a quarter of its outer radius keeps
/// its previous centre (no photometric centre, covariance or blur).
#[test]
fn no_photometric_centre_beyond_the_validity_limit() {
    let cell = quick_cell(Kind::PlainRect, 8.5, Family::Gauss, 3.0);
    let s = evaluate(&cell, 1, None);
    assert_eq!(s.n_beyond, 0, "photometric centres beyond the limit");
    assert_eq!(s.n_hits, 0, "photometric centres at σ ≈ 0.35 R");
    assert!(s.n_other > 0, "markers are still reported");
}

#[test]
#[ignore = "study: minutes in release"]
fn center_error_model_matrix() {
    let seeds = env_or("CEM_SEEDS", 6u64);
    let kinds: Vec<Kind> = match env_names("CEM_KINDS") {
        Some(names) => KINDS
            .into_iter()
            .chain([Kind::PlainHexFootprint])
            .filter(|k| names.iter().any(|n| n == k.name()))
            .collect(),
        None => KINDS.to_vec(),
    };
    let families: Vec<Family> = match env_names("CEM_PSFS") {
        Some(names) => FAMILIES
            .into_iter()
            .filter(|f| names.iter().any(|n| n == f.name()))
            .collect(),
        None => FAMILIES.to_vec(),
    };
    let sigmas = env_list("CEM_SIGMAS").unwrap_or(vec![0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]);
    let radii = env_list("CEM_RADII");
    let g = env_or("CEM_G", 0.01f64);
    let tilts = env_list("CEM_TILT").unwrap_or(vec![0.0]);
    let floor = std::env::var("CEM_FLOOR").ok().and_then(|v| v.parse().ok());
    let mut cells = Vec::new();
    for &kind in &kinds {
        let rs = radii.clone().unwrap_or_else(|| kind.radii().to_vec());
        for &radius in &rs {
            for &family in &families {
                for &sigma0 in &sigmas {
                    for &tilt in &tilts {
                        cells.push(Cell {
                            kind,
                            radius,
                            family,
                            sigma0,
                            g: if family.varying() { g } else { 0.0 },
                            tilt,
                            image: image_size(radius),
                            floor,
                        });
                    }
                }
            }
        }
    }
    let results: Mutex<Vec<Option<Summary>>> = Mutex::new(cells.iter().map(|_| None).collect());
    let marker_rows: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let csv = std::env::var("CEM_CSV").ok();
    let next = AtomicUsize::new(0);
    let threads = env_or("CEM_THREADS", 10usize).max(1);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(cell) = cells.get(i) else { break };
                    let mut rows = Vec::new();
                    let s = evaluate(cell, seeds, csv.as_ref().map(|_| &mut rows));
                    results.lock().unwrap()[i] = Some(s);
                    marker_rows.lock().unwrap().extend(rows);
                }
            });
        }
    });
    if let Some(path) = csv {
        let mut text =
            String::from("kind,radius,psf,sigma0,g,tilt,sigma_true,sigma_det,odd,scale,pred\n");
        for row in marker_rows.into_inner().unwrap() {
            text.push_str(&row);
            text.push('\n');
        }
        std::fs::write(path, text).expect("write CEM_CSV");
    }
    println!(
        "kind,radius,psf,sigma0,g,tilt,n_markers,n_hits,n_other,n_beyond,sigma_det,chi2_white,chi2_cov,chi2_total,kappa,kappa_se,kappa_pred,cover"
    );
    for (cell, s) in cells.iter().zip(results.into_inner().unwrap()) {
        let s = s.expect("evaluated");
        println!(
            "{},{},{},{},{},{},{},{},{},{},{:.3},{:.2},{:.2},{:.2},{:.3},{:.3},{:.3},{:.3}",
            cell.kind.name(),
            cell.radius,
            cell.family.name(),
            cell.sigma0,
            cell.g,
            cell.tilt,
            s.n_markers,
            s.n_hits,
            s.n_other,
            s.n_beyond,
            s.sigma_det,
            s.chi2_white,
            s.chi2_cov,
            s.chi2_total,
            s.kappa.0,
            s.kappa.1,
            s.kappa_pred,
            s.cover
        );
    }
}
