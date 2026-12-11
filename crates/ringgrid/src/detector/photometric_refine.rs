//! Photometric centre refinement stage.
//!
//! Runs once on the final marker set of any target with a board homography:
//! every marker with a position on the board (a decoded id on a coded target,
//! a lattice label on a plain one) is re-fitted with the blurred-pattern model
//! of [`crate::ring::photometric_center`], seeded from its current
//! (projective) centre and the board homography. The printed pattern — ink
//! annulus, code band, neighbouring markers, origin dots — is derived from the
//! target definition, so coded and plain markers on hex and rect lattices go
//! through the same model. Accepted fits replace the centre and attach a
//! covariance; every other marker keeps its centre and records why.

use image::GrayImage;
use projective_grid::Coord;

use crate::detector::marker_build::marker_confidence;
use crate::detector::{
    CenterSource, DetectConfig, MarkerRecord, PhotometricMetrics, PhotometricStatus,
};
use crate::homography::homography_project_rows;
use crate::marker::codec::Codebook;
use crate::pipeline::BoardFrame;
use crate::pipeline::stats::median_f64;
use crate::pixelmap::PixelMapper;
use crate::ring::MAD_TO_SIGMA;
use crate::ring::photometric_center::{
    InkDisc, Mat3, PhotometricFailure, PhotometricFit, PhotometricProblem, PrintRadii, fit_marker,
};
use crate::target::{MarkerCoding, TargetLayout};

#[cfg(feature = "study")]
mod residuals;
#[cfg(feature = "study")]
use residuals::record_residuals;
#[cfg(feature = "study")]
pub use residuals::{PhotometricResidualMarker, PhotometricStudyOptions, ResidualAutocorrelation};
#[cfg(feature = "study")]
pub(crate) use residuals::{ResidualSink, StudySink};

/// Where the stage sends each fitted marker's residuals: nowhere without the
/// `study` feature (the sink can only be `None`).
#[cfg(not(feature = "study"))]
pub(crate) type ResidualSink<'a> = Option<&'a mut std::convert::Infallible>;

/// Print radii a study run fixes instead of estimating them (`study`
/// feature); never any without it.
#[cfg(feature = "study")]
fn fixed_radii(sink: &ResidualSink<'_>) -> Option<PrintRadii> {
    sink.as_deref()
        .and_then(|sink| sink.options.fixed_radii_mm())
}

#[cfg(not(feature = "study"))]
fn fixed_radii(sink: &ResidualSink<'_>) -> Option<PrintRadii> {
    sink.as_deref().map(|sink| match *sink {})
}

#[cfg(not(feature = "study"))]
fn record_residuals(
    sink: &mut std::convert::Infallible,
    _: &Stage<'_>,
    _: &Task,
    _: [f64; 2],
    _: PrintRadii,
    _: &PhotometricFit,
) {
    match *sink {}
}

/// Minimum number of converged free-radii fits for a print-radii consensus.
const MIN_RADII_SAMPLES: usize = 6;
/// Fits whose residual exceeds this multiple of the image median are retried
/// with a cubic paper level.
const CUBIC_RETRY_RATIO: f64 = 1.5;
/// A cubic refit replaces the first fit only when it lowers the residual
/// standard deviation below this fraction: four more background terms always
/// lower it a little, at a cost in centre precision.
const CUBIC_ADOPT_RATIO: f64 = 0.85;
/// Markers fitted with free radii for the print-radii consensus.
const MAX_RADII_MARKERS: usize = 16;
/// Iteration budget of a free-radii fit, in multiples of the configured
/// per-marker budget. Where the blur is comparable to the ink stroke, stroke
/// width and blur trade off along a shallow valley that the fit descends
/// slowly, and the fits still descending after the centre-fit budget are the
/// thin-stroke ones: leaving them out biased the consensus low (photometric
/// target matrix, thin ring at 17 px, blur 1.5: −0.3 … −0.8 %).
const RADII_FIT_ITERATION_FACTOR: usize = 4;
/// Largest standard error of a consensus radius (from the scatter of its
/// samples), as a fraction of the outer radius: the precision six samples
/// of 2 % each give.
const MAX_RADIUS_SE_REL: f64 = 0.008;
/// Radius samples further from their median than this many robust standard
/// deviations are outliers.
const RADII_OUTLIER_CUT: f64 = 4.0;
/// Plausible fitted PSF sigma range (pixels).
const SIGMA_RANGE_PX: (f64, f64) = (0.2, 15.0);
/// Largest fitted PSF sigma, as a fraction of the marker's outer radius in
/// pixels, at which the blur is reported (and print radii are estimated, see
/// [`radii_consensus`]). Above it the ring's own features blur together and
/// σ is overestimated: on the photometric target matrix
/// (24 noise seeds, Gaussian PSF) σ ≈ 0.19 R is within ±0.5 % of the true
/// width, σ ≈ 0.375 R (outer radius 8 px, blur 3) +18 … +41 %.
const MAX_BLUR_OUTER_RADIUS_RATIO: f64 = 0.25;
/// Minimum fitted contrast in units of the residual noise.
const MIN_CONTRAST_SNR: f64 = 3.0;
/// A fit whose residual standard deviation exceeds this multiple of the
/// image-wide median is a model misfit (a glare halo, an occluder, a print
/// defect); its centre is not trusted.
const MAX_RESIDUAL_RATIO: f64 = 3.0;
/// Saturation gate, with [`SATURATED_MAX_CENTER_SIGMA_PX`]. A fit whose
/// patch is more than this fraction masked as saturated is rejected as
/// [`PhotometricStatus::InsufficientPixels`] when its centre σ
/// (`√(tr Σ / 2)`) exceeds that limit. The marker then keeps its previous
/// (projective) centre.
///
/// Evidence: `photometric_exposure_series` (ALGO-022,
/// `tests/photometric_target_matrix.rs`) exposes one radiance at gains 0.25
/// to 3 under responses γ 1, 0.8 and 1.25. Without the gate, 316 accepted
/// centres were more than 0.5 px off (up to 2.2 px), all on patches more than
/// 80 % masked. On patches more than half masked, the photometric centre
/// beats the projective centre of the same marker while σ ≤ 0.08 px (RMS
/// 0.085 vs 0.119 px at σ 0.065–0.08). It ties at σ 0.08–0.1 (0.123 vs
/// 0.116 px) and loses above that (0.259 vs 0.133 px). The gate removes
/// every centre beyond 0.5 px and loses 136 of 131,117 accepted fits under
/// 0.05 px error. A masked-fraction cut alone loses 10,794 at 0.8. Fits with
/// at most half the patch masked are untouched.
const SATURATED_PATCH_FRACTION: f64 = 0.5;
/// Largest centre σ (px per axis) of an accepted fit on a patch more than
/// [`SATURATED_PATCH_FRACTION`] masked: about where it stops beating the
/// projective centre (see there).
const SATURATED_MAX_CENTER_SIGMA_PX: f64 = 0.08;
/// Board-mm reach of a blurred edge for selecting the ink discs of a patch,
/// in PSF sigmas at the largest plausible blur.
const DISC_REACH_SIGMAS: f64 = 6.0;
/// Ink discs are looked for no further than this many lattice spacings away.
const MAX_DISC_SPACINGS: f64 = 3.0;
/// The blur-gradient law `b = κ σ ∇σ`: knots `(σ / r, κ)` of its coefficient
/// over the fitted blur `σ` relative to the marker's outer radius `r` (both
/// px), linear in between and held beyond the ends. `∇σ` is the gradient of
/// the fitted blur across the image ([`blur_gradients`]), `b` the centre's
/// displacement (px) along it: negative, towards the sharper side.
///
/// The conservative envelope of the coefficient over target kind (coded hex,
/// plain rect and hex; outer radius 8.5–33 px) and PSF (Gaussian and
/// geometric-defocus disc, blur growing with depth: the scatter form; the
/// gather form gives smaller coefficients), measured against this stage's
/// own `σ` and `∇σ` (`tests/center_error_model.rs`, see the centre error
/// model study). The coefficient grows towards sharp markers (pixel-scale
/// edges) and, on coded markers, again near the validity limit
/// [`MAX_BLUR_OUTER_RADIUS_RATIO`].
const BLUR_GRADIENT_COEFFICIENT: [(f64, f64); 5] = [
    (0.025, -3.0),
    (0.075, -2.0),
    (0.15, -1.5),
    (0.19, -1.4),
    (0.25, -1.85),
];

/// Coefficient `κ` of the blur-gradient law `b = κ σ ∇σ` at a fitted blur
/// `σ` on a marker of outer radius `r` px ([`BLUR_GRADIENT_COEFFICIENT`]).
fn blur_gradient_coefficient(sigma_px: f64, outer_radius_px: f64) -> f64 {
    let x = sigma_px / outer_radius_px;
    let knots = &BLUR_GRADIENT_COEFFICIENT;
    let (first, last) = (knots[0], knots[knots.len() - 1]);
    if x.is_nan() || x <= first.0 {
        return first.1;
    }
    if x >= last.0 {
        return last.1;
    }
    let i = knots.partition_point(|k| k.0 <= x);
    let (x0, k0) = knots[i - 1];
    let (x1, k1) = knots[i];
    k0 + (k1 - k0) * (x - x0) / (x1 - x0)
}

/// Predicted blur-gradient displacement (px) of a photometric centre with
/// fitted blur `σ` on a marker of outer radius `r` px under the local blur
/// gradient `∇σ`: `κ σ ∇σ`.
fn blur_gradient_displacement(sigma_px: f64, outer_radius_px: f64, gradient: [f64; 2]) -> [f64; 2] {
    let k = blur_gradient_coefficient(sigma_px, outer_radius_px) * sigma_px;
    [k * gradient[0], k * gradient[1]]
}

/// An accepted photometric fit, as the blur-gradient stage needs it.
#[derive(Debug, Clone, Copy)]
struct AcceptedFit {
    /// Index of the marker.
    index: usize,
    /// Fitted blur sigma (px).
    sigma_px: f64,
    /// The marker's nominal outer radius in image px.
    outer_radius_px: f64,
}

/// Accepted fits nearest a marker (besides its own) its local blur gradient
/// is fitted over.
const BLUR_GRADIENT_NEIGHBOURS: usize = 8;

fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// Board-local (mm relative to `cell_mm`) → image-pixel projective map.
///
/// Without a mapper the board homography is already board → image and the
/// map is exact. With a mapper the homography is board → working frame; the
/// image-space map is then the best projective fit to the mapped marker
/// neighbourhood (the per-marker affine correction of the fit absorbs the rest).
fn local_map(
    h: &Mat3,
    cell_mm: [f64; 2],
    r_outer_mm: f64,
    mapper: Option<&dyn PixelMapper>,
) -> Option<Mat3> {
    let shift = [
        [1.0, 0.0, cell_mm[0]],
        [0.0, 1.0, cell_mm[1]],
        [0.0, 0.0, 1.0],
    ];
    let to_working = mat3_mul(h, &shift);
    let Some(mapper) = mapper else {
        return Some(to_working);
    };
    let mut src = Vec::with_capacity(25);
    let mut dst = Vec::with_capacity(25);
    for i in -2..=2 {
        for j in -2..=2 {
            let u = [
                0.65 * r_outer_mm * f64::from(i),
                0.65 * r_outer_mm * f64::from(j),
            ];
            let w = homography_project_rows(&to_working, u)?;
            let x = mapper.working_to_image_pixel(w)?;
            src.push(u);
            dst.push(x);
        }
    }
    let m = crate::homography::estimate_homography_dlt(&src, &dst).ok()?;
    Some(crate::homography::matrix3_to_array(&m))
}

/// Where markers sit in the source plane of the result homography (board mm
/// in the absolute frame, assignment-frame mm in a plain target's relative
/// frame) and what else is printed around them there.
struct PrintedBoard<'a> {
    target: &'a TargetLayout,
    /// The homography's source plane is the physical board frame.
    absolute: bool,
    codebook: Option<Codebook>,
    /// Centres of every printed marker in the frame.
    cells_mm: Vec<[f64; 2]>,
    /// Fiducial dots in the frame (absolute frame only: the relative frame
    /// does not know where they are).
    dots: Vec<InkDisc>,
}

impl<'a> PrintedBoard<'a> {
    /// `None` when the markers have no frame position (a plain target whose
    /// grid assignment did not run).
    fn new(
        target: &'a TargetLayout,
        board_frame: Option<BoardFrame>,
        markers: &[MarkerRecord],
    ) -> Option<Self> {
        let f32_pair = |p: [f32; 2]| [f64::from(p[0]), f64::from(p[1])];
        let (absolute, codebook) = match target.coding() {
            MarkerCoding::Coded16(spec) => {
                (true, Some(Codebook::from_profile(spec.codebook_profile)))
            }
            MarkerCoding::Plain => (board_frame?.origin_resolved(), None),
        };
        let mut board = Self {
            target,
            absolute,
            codebook,
            cells_mm: Vec::new(),
            dots: Vec::new(),
        };
        if absolute {
            board.cells_mm = target.cells().iter().map(|c| f32_pair(c.xy_mm)).collect();
            if let Some(f) = target.fiducials() {
                let radius = f64::from(f.dot_radius_mm);
                board.dots = target
                    .fiducial_dots_mm()
                    .iter()
                    .map(|&d| InkDisc {
                        center: f32_pair(d),
                        radius,
                    })
                    .collect();
            }
        } else {
            // Relative frame: only the labelled markers are known to exist.
            board.cells_mm = markers.iter().filter_map(|m| board.frame_xy(m)).collect();
        }
        Some(board)
    }

    /// Lattice cell of a plain marker's label.
    fn coord(m: &MarkerRecord) -> Option<Coord> {
        m.grid_coord.map(|c| Coord::new(c[0], c[1]))
    }

    /// The marker's centre in the frame.
    fn frame_xy(&self, m: &MarkerRecord) -> Option<[f64; 2]> {
        let xy = match (&self.codebook, self.absolute) {
            (Some(_), _) => self.target.xy_mm_of_id(m.id?)?,
            (None, true) => self.target.cell_xy_mm(Self::coord(m)?)?,
            (None, false) => {
                return Some(crate::pipeline::frame_xy_mm(self.target, Self::coord(m)?));
            }
        };
        Some([f64::from(xy[0]), f64::from(xy[1])])
    }

    /// The marker's codeword; `Ok(None)` for a plain marker, `Err` when a
    /// coded marker's id has no word.
    fn codeword(&self, m: &MarkerRecord) -> Result<Option<u16>, ()> {
        match &self.codebook {
            Some(cb) => m.id.and_then(|id| cb.word(id)).map(Some).ok_or(()),
            None => Ok(None),
        }
    }

    /// Ink discs within reach of a patch of radius `r_patch_mm` around
    /// `center_mm`, relative to it.
    fn ink_discs(
        &self,
        center_mm: [f64; 2],
        r_patch_mm: f64,
        r_outer_mm: f64,
        px_per_mm: f64,
    ) -> Vec<InkDisc> {
        let spacing = f64::from(self.target.min_center_spacing_mm());
        let edge_reach = DISC_REACH_SIGMAS * SIGMA_RANGE_PX.1 / px_per_mm;
        let neighbours = self.cells_mm.iter().map(|&c| InkDisc {
            center: c,
            radius: r_outer_mm,
        });
        neighbours
            .chain(self.dots.iter().copied())
            .filter_map(|d| {
                let rel = [d.center[0] - center_mm[0], d.center[1] - center_mm[1]];
                let dist = rel[0].hypot(rel[1]);
                let reach = (r_patch_mm + d.radius + edge_reach).min(MAX_DISC_SPACINGS * spacing);
                (dist > 1e-6 && dist <= reach).then_some(InkDisc {
                    center: rel,
                    radius: d.radius,
                })
            })
            .collect()
    }
}

/// One marker's fit inputs.
struct Task {
    index: usize,
    local_map: Mat3,
    codeword: Option<u16>,
    ink_discs: Vec<InkDisc>,
    /// Image px per board mm at the marker (geometric mean).
    px_per_mm: f64,
}

/// Image px per board mm of a local map at the marker centre.
fn local_scale(map: &Mat3) -> Option<f64> {
    let c0 = homography_project_rows(map, [0.0, 0.0])?;
    let cx = homography_project_rows(map, [1.0, 0.0])?;
    let cy = homography_project_rows(map, [0.0, 1.0])?;
    let det = ((cx[0] - c0[0]) * (cy[1] - c0[1]) - (cx[1] - c0[1]) * (cy[0] - c0[0])).abs();
    (det.is_finite() && det > 0.0).then(|| det.sqrt())
}

fn build_tasks(
    markers: &[MarkerRecord],
    h: &Mat3,
    mapper: Option<&dyn PixelMapper>,
    board: &PrintedBoard<'_>,
    r_outer_mm: f64,
    r_patch_mm: f64,
) -> Vec<Task> {
    let mut tasks = Vec::new();
    for (index, m) in markers.iter().enumerate() {
        if !(m.center[0].is_finite() && m.center[1].is_finite()) {
            continue;
        }
        let Some(cell) = board.frame_xy(m) else {
            continue;
        };
        let Ok(codeword) = board.codeword(m) else {
            continue;
        };
        let Some(map) = local_map(h, cell, r_outer_mm, mapper) else {
            continue;
        };
        let Some(px_per_mm) = local_scale(&map) else {
            continue;
        };
        tasks.push(Task {
            index,
            local_map: map,
            codeword,
            ink_discs: board.ink_discs(cell, r_patch_mm, r_outer_mm, px_per_mm),
            px_per_mm,
        });
    }
    tasks
}

/// `f` over `items`, results in input order: on rayon's global thread pool
/// with the `parallel` feature, sequentially without.
///
/// Every call must be independent of the others (here: one marker's fit,
/// reading only shared inputs), so both builds return bit-identical results;
/// anything folded over the results is folded afterwards, in input order.
fn map_ordered<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    #[cfg(feature = "parallel")]
    {
        use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
        items.par_iter().map(f).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        items.iter().map(f).collect()
    }
}

/// How a marker is fitted.
#[derive(Clone, Copy)]
struct FitMode {
    fit_radii: bool,
    cubic_background: bool,
}

/// Inputs shared by every fit of one detection.
struct Stage<'a> {
    gray: &'a GrayImage,
    config: &'a DetectConfig,
    tasks: Vec<Task>,
    patch_margin_mm: f64,
    /// Whether the markers carry a code band (radii `r1`, `r2` exist).
    coded: bool,
}

impl Stage<'_> {
    fn problem<'a>(
        &'a self,
        task: &'a Task,
        seed: [f64; 2],
        radii: PrintRadii,
        mode: FitMode,
    ) -> PhotometricProblem<'a> {
        let photometric = &self.config.advanced.photometric;
        PhotometricProblem {
            gray: self.gray,
            local_map: task.local_map,
            center_seed: seed,
            codeword: task.codeword,
            radii,
            fit_radii: mode.fit_radii,
            cubic_background: mode.cubic_background,
            ink_discs: &task.ink_discs,
            // Real lenses are often astigmatic: an isotropic PSF leaves a
            // structured residual there; the two extra parameters cost little
            // and are held at zero by their prior where the blur is too small
            // to tell.
            anisotropic_blur: true,
            patch_margin_mm: self.patch_margin_mm,
            saturation_level: photometric.saturation_level,
            max_iterations: photometric.max_iterations.max(1)
                * if mode.fit_radii {
                    RADII_FIT_ITERATION_FACTOR
                } else {
                    1
                },
        }
    }

    fn fit(
        &self,
        task: &Task,
        seed: [f64; 2],
        radii: PrintRadii,
        mode: FitMode,
    ) -> Result<PhotometricFit, PhotometricFailure> {
        fit_marker(&self.problem(task, seed, radii, mode))
    }

    /// Printed radii from free-radii fits of an evenly spread subset of the
    /// markers (a handful of shared radii needs no more).
    fn estimate_print_radii(
        &self,
        markers: &[MarkerRecord],
        nominal: PrintRadii,
    ) -> Option<PrintRadii> {
        let stride = self.tasks.len().div_ceil(MAX_RADII_MARKERS).max(1);
        let mode = FitMode {
            fit_radii: true,
            cubic_background: false,
        };
        let subset: Vec<&Task> = self.tasks.iter().step_by(stride).collect();
        let samples: Vec<RadiiSample> = map_ordered(&subset, |&t| {
            let fit = self.fit(t, markers[t.index].center, nominal, mode).ok()?;
            fit.converged.then(|| RadiiSample {
                radii: fit.radii,
                blur_measured: blur_is_measured(fit.blur.sigma_px, nominal[3] * t.px_per_mm),
            })
        })
        .into_iter()
        .flatten()
        .collect();
        let n_free = if self.coded { 3 } else { 1 };
        let estimated = radii_consensus(&samples, nominal, n_free);
        tracing::debug!(
            ?estimated,
            n_samples = samples.len(),
            "photometric print radii"
        );
        estimated
    }

    /// Centre fits with fixed radii, plus the image's typical fit residual.
    ///
    /// An affine paper level cannot follow a steep glare halo, so markers
    /// whose residual is well above the typical one are refitted with a cubic
    /// paper level and keep whichever fit explains the pixels better.
    fn fit_centres(
        &self,
        markers: &[MarkerRecord],
        radii: PrintRadii,
    ) -> (Vec<Result<PhotometricFit, PhotometricFailure>>, f64) {
        let mode = |cubic_background| FitMode {
            fit_radii: false,
            cubic_background,
        };
        let mut fits = map_ordered(&self.tasks, |t| {
            self.fit(t, markers[t.index].center, radii, mode(false))
        });
        let mut residuals: Vec<f64> = fits
            .iter()
            .filter_map(|f| f.as_ref().ok())
            .filter(|f| f.converged && f.residual_sigma.is_finite())
            .map(|f| f.residual_sigma)
            .collect();
        residuals.sort_by(|a, b| a.total_cmp(b));
        let typical = residuals
            .get(residuals.len() / 2)
            .copied()
            .unwrap_or(f64::INFINITY);
        // Markers to retry: decided on the collected first fits, in order. A
        // NaN residual is retried too.
        let retry: Vec<usize> = (0..fits.len())
            .filter(|&k| match &fits[k] {
                Ok(first) if first.residual_sigma <= CUBIC_RETRY_RATIO * typical => false,
                Ok(_) => true,
                Err(_) => false,
            })
            .collect();
        let cubic_fits = map_ordered(&retry, |&k| {
            let t = &self.tasks[k];
            self.fit(t, markers[t.index].center, radii, mode(true))
        });
        for (k, cubic) in retry.into_iter().zip(cubic_fits) {
            if let (Ok(first), Ok(cubic)) = (&fits[k], cubic)
                && cubic.converged
                && cubic.residual_sigma < CUBIC_ADOPT_RATIO * first.residual_sigma
            {
                fits[k] = Ok(cubic);
            }
        }
        (fits, typical)
    }
}

/// One converged free-radii fit.
struct RadiiSample {
    radii: PrintRadii,
    /// Whether its blur is within the range the model measures it in
    /// ([`blur_is_measured`]).
    blur_measured: bool,
}

/// Consensus of the per-marker estimates of the first `n_free` radii: the
/// plain mean of the samples within [`RADII_OUTLIER_CUT`] robust standard
/// deviations of their median.
///
/// The samples are neither weighted nor gated by their own covariance: where
/// the blur is comparable to the stroke, a fit's radius uncertainty grows with
/// the radius it found (blur and stroke width trade off), so precision
/// weights and per-sample precision gates both favour thick-stroke fits and
/// biased the consensus low (photometric target matrix, thin ring at 17 px,
/// blur 1.5: −1 … −2.7 %). The consensus itself must be precise instead: its
/// standard error, from the scatter of its samples, within
/// [`MAX_RADIUS_SE_REL`] of the outer radius.
///
/// `None` (keep the nominal radii) with fewer than [`MIN_RADII_SAMPLES`]
/// samples, when most samples' blur is outside the range the model measures
/// it in (there the fitted radii absorb the model error: −15 … −18 % at an
/// outer radius of 8 px and blur 3), when a consensus is not precise enough,
/// or when the radii come out unordered.
fn radii_consensus(
    samples: &[RadiiSample],
    nominal: PrintRadii,
    n_free: usize,
) -> Option<PrintRadii> {
    let n_measured = samples.iter().filter(|s| s.blur_measured).count();
    if samples.len() < MIN_RADII_SAMPLES || 2 * n_measured <= samples.len() {
        return None;
    }
    let max_se = MAX_RADIUS_SE_REL * nominal[3];
    let mut out = nominal;
    for k in 0..n_free {
        let values: Vec<f64> = samples.iter().map(|s| s.radii[k]).collect();
        let centre = median_f64(values.clone())?;
        let spread =
            MAD_TO_SIGMA * median_f64(values.iter().map(|r| (r - centre).abs()).collect())?;
        let kept: Vec<f64> = values
            .into_iter()
            .filter(|r| (r - centre).abs() <= RADII_OUTLIER_CUT * spread)
            .collect();
        let n = kept.len();
        if n < MIN_RADII_SAMPLES {
            return None;
        }
        let mean = kept.iter().sum::<f64>() / n as f64;
        let variance = kept.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        let standard_error = (variance / n as f64).sqrt();
        // Also rejects a non-finite mean or spread.
        if !standard_error.is_finite() || standard_error > max_se {
            return None;
        }
        out[k] = mean;
    }
    // Plain markers keep r1 = r2 = r3, hence the non-strict comparisons.
    let ordered = out[0] > 0.0 && out[0] < out[1] && out[1] <= out[2] && out[2] <= out[3];
    ordered.then_some(out)
}

fn failure_status(f: PhotometricFailure) -> PhotometricStatus {
    match f {
        PhotometricFailure::InsufficientPixels => PhotometricStatus::InsufficientPixels,
        PhotometricFailure::DegenerateMap | PhotometricFailure::SingularSystem => {
            PhotometricStatus::Degenerate
        }
    }
}

/// Metrics of a marker that has no fit.
fn status_only(status: PhotometricStatus) -> PhotometricMetrics {
    PhotometricMetrics {
        status,
        contrast: None,
        residual_sigma: None,
        n_pixels: 0,
        masked_fraction: 0.0,
        center_shift_px: None,
    }
}

/// Whether a fit's patch is too saturated to constrain its centre: more
/// than [`SATURATED_PATCH_FRACTION`] masked and a centre σ above
/// [`SATURATED_MAX_CENTER_SIGMA_PX`].
fn too_saturated(masked_fraction: f64, center_cov: [[f64; 2]; 2]) -> bool {
    masked_fraction > SATURATED_PATCH_FRACTION
        && (0.5 * (center_cov[0][0] + center_cov[1][1])).sqrt() > SATURATED_MAX_CENTER_SIGMA_PX
}

/// Accept or reject one fit and summarize it.
fn judge(
    fit: &PhotometricFit,
    seed: [f64; 2],
    max_shift_px: f64,
    typical_residual: f64,
    outer_radius_px: f64,
) -> PhotometricMetrics {
    let shift = (fit.center[0] - seed[0]).hypot(fit.center[1] - seed[1]);
    let cov_ok = fit.center_cov[0][0] > 0.0
        && fit.center_cov[1][1] > 0.0
        && fit.center_cov.iter().flatten().all(|v| v.is_finite());
    let status = if !fit.converged {
        PhotometricStatus::NotConverged
    } else if !(shift.is_finite() && shift <= max_shift_px) {
        PhotometricStatus::ShiftTooLarge
    } else if !(SIGMA_RANGE_PX.0..=SIGMA_RANGE_PX.1).contains(&fit.blur.sigma_px)
        || fit.contrast < MIN_CONTRAST_SNR * fit.residual_sigma
        || !cov_ok
    {
        PhotometricStatus::Implausible
    } else if !blur_is_measured(fit.blur.sigma_px, outer_radius_px) {
        PhotometricStatus::TooBlurred
    } else if fit.residual_sigma > MAX_RESIDUAL_RATIO * typical_residual {
        PhotometricStatus::PoorFit
    } else if too_saturated(fit.masked_fraction, fit.center_cov) {
        PhotometricStatus::InsufficientPixels
    } else {
        PhotometricStatus::Accepted
    };
    PhotometricMetrics {
        status,
        contrast: Some(fit.contrast),
        residual_sigma: Some(fit.residual_sigma),
        n_pixels: fit.n_pixels,
        masked_fraction: fit.masked_fraction,
        center_shift_px: Some(shift),
    }
}

/// The local blur gradient `∇σ` (px per px, image frame) at every accepted
/// photometric centre, aligned with `accepted`: the gradient of the
/// least-squares plane through the fitted blur of it and its
/// [`BLUR_GRADIENT_NEIGHBOURS`] nearest accepted neighbours (ties by index);
/// `None` when the plane is undetermined.
///
/// The markers' centres are the accepted (image-pixel) ones.
fn blur_gradients(markers: &[MarkerRecord], accepted: &[AcceptedFit]) -> Vec<Option<[f64; 2]>> {
    let points: Vec<([f64; 2], f64)> = accepted
        .iter()
        .map(|a| (markers[a.index].center, a.sigma_px))
        .collect();
    let dist2 = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
    let mut order: Vec<usize> = (0..points.len()).collect();
    points
        .iter()
        .map(|&(c, _)| {
            // The K + 1 nearest (the marker itself included), by distance then
            // index: a partial selection, O(n) per marker, then the few sorted.
            let nearer = |&a: &usize, &b: &usize| {
                dist2(points[a].0, c)
                    .total_cmp(&dist2(points[b].0, c))
                    .then(a.cmp(&b))
            };
            let k = BLUR_GRADIENT_NEIGHBOURS.min(order.len() - 1);
            order.select_nth_unstable_by(k, nearer);
            order[..=k].sort_unstable_by(nearer);
            plane_gradient(order[..=k].iter().map(|&j| points[j]))
        })
        .collect()
}

/// Attach to every accepted photometric centre the blur-gradient
/// displacement its fit does not model
/// ([`MarkerRecord::center_systematic_px`], [`blur_gradient_displacement`]),
/// `∇σ` its local blur gradient ([`blur_gradients`], aligned with
/// `accepted`). `None` (no displacement known) when the gradient is
/// undetermined.
fn attach_blur_gradient_bias(
    markers: &mut [MarkerRecord],
    accepted: &[AcceptedFit],
    gradients: &[Option<[f64; 2]>],
) {
    for (a, g) in accepted.iter().zip(gradients) {
        markers[a.index].center_systematic_px =
            g.map(|g| blur_gradient_displacement(a.sigma_px, a.outer_radius_px, g));
    }
}

/// Gradient `g` of the least-squares plane `v = a + g · p` through `(p, v)`
/// samples; `None` for fewer than four samples or positions too close to a
/// line to determine it.
fn plane_gradient(samples: impl Iterator<Item = ([f64; 2], f64)>) -> Option<[f64; 2]> {
    let samples: Vec<([f64; 2], f64)> = samples.collect();
    if samples.len() < 4 {
        return None;
    }
    let n = samples.len() as f64;
    let [mx, my, mv] = samples
        .iter()
        .fold([0.0; 3], |m, (p, v)| [m[0] + p[0], m[1] + p[1], m[2] + v])
        .map(|sum| sum / n);
    let (mut sxx, mut sxy, mut syy, mut sxv, mut syv) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, v) in &samples {
        let (x, y, v) = (p[0] - mx, p[1] - my, v - mv);
        sxx += x * x;
        sxy += x * y;
        syy += y * y;
        sxv += x * v;
        syv += y * v;
    }
    let det = sxx * syy - sxy * sxy;
    // Both principal spreads must be a fair fraction of the total (also
    // rejects NaN positions).
    if det.is_nan() || det <= 1e-3 * (sxx + syy).powi(2) {
        return None;
    }
    let gx = (syy * sxv - sxy * syv) / det;
    let gy = (sxx * syv - sxy * sxv) / det;
    Some([gx, gy])
}

/// Record [`PhotometricStatus::NoBoardPosition`] on every marker the stage
/// did not reach, so a requested refinement never leaves a marker silent.
pub(crate) fn mark_unrefined(markers: &mut [MarkerRecord]) {
    for m in markers.iter_mut().filter(|m| m.photometric.is_none()) {
        m.photometric = Some(status_only(PhotometricStatus::NoBoardPosition));
    }
}

/// Refine the centres of every marker with a board position in place.
/// `residuals`, when given (`study` feature), receives every fitted marker's
/// per-pixel residuals; nothing is computed for it otherwise.
///
/// `homography` maps the result's board frame (`board_frame`; absolute board
/// mm for coded targets) to the working frame; `mapper` maps that frame to
/// image pixels and must be `Some` exactly when the two differ. Marker
/// centres are image pixels on entry and on exit. Returns the print radii the
/// final fits used when they were estimated from the image.
pub(crate) fn apply_photometric_centers(
    gray: &GrayImage,
    markers: &mut [MarkerRecord],
    homography: Option<&Mat3>,
    board_frame: Option<BoardFrame>,
    mapper: Option<&dyn PixelMapper>,
    config: &DetectConfig,
    residuals: ResidualSink<'_>,
) -> Option<PrintRadii> {
    if !config.circle_refinement.uses_photometric() {
        return None;
    }
    let estimated = refine(
        gray,
        markers,
        homography,
        board_frame,
        mapper,
        config,
        residuals,
    );
    mark_unrefined(markers);
    estimated
}

fn refine(
    gray: &GrayImage,
    markers: &mut [MarkerRecord],
    homography: Option<&Mat3>,
    board_frame: Option<BoardFrame>,
    mapper: Option<&dyn PixelMapper>,
    config: &DetectConfig,
    mut residuals: ResidualSink<'_>,
) -> Option<PrintRadii> {
    let target = &config.target;
    let h = homography?;
    let board = PrintedBoard::new(target, board_frame, markers)?;
    let fixed = fixed_radii(&residuals);
    let nominal = fixed.unwrap_or_else(|| target.coding().ink_radii_mm_f64(&target.ring()));
    let spacing = f64::from(target.min_center_spacing_mm());
    let patch_margin_mm =
        (0.5 * (spacing - 2.0 * nominal[3])).clamp(0.04 * nominal[3], 0.5 * nominal[3]);
    let tasks = build_tasks(
        markers,
        h,
        mapper,
        &board,
        nominal[3],
        nominal[3] + patch_margin_mm,
    );
    if tasks.is_empty() {
        return None;
    }
    let stage = Stage {
        gray,
        config,
        tasks,
        patch_margin_mm,
        coded: target.is_coded(),
    };

    let estimated = if fixed.is_none() && config.advanced.photometric.estimate_print_radii {
        stage.estimate_print_radii(markers, nominal)
    } else {
        None
    };
    let final_radii = estimated.unwrap_or(nominal);
    let (fits, typical_residual) = stage.fit_centres(markers, final_radii);

    let mut accepted: Vec<AcceptedFit> = Vec::new();
    let mut iterations = 0usize;
    for (t, fit) in stage.tasks.iter().zip(fits) {
        let m = &mut markers[t.index];
        let max_shift_px = config
            .advanced
            .photometric
            .max_center_shift_px
            .unwrap_or(0.5 * nominal[3] * t.px_per_mm);
        let metrics = match fit {
            Err(f) => status_only(failure_status(f)),
            Ok(fit) => {
                iterations += fit.iterations;
                if let Some(sink) = residuals.as_deref_mut() {
                    // The seed is still the pre-fit centre.
                    record_residuals(sink, &stage, t, m.center, final_radii, &fit);
                }
                let outer_radius_px = nominal[3] * t.px_per_mm;
                let metrics = judge(
                    &fit,
                    m.center,
                    max_shift_px,
                    typical_residual,
                    outer_radius_px,
                );
                tracing::trace!(
                    marker = t.index,
                    status = ?metrics.status,
                    covariance_inflation = fit.covariance_inflation(),
                    residual_acf = ?fit.residual_acf,
                    "photometric fit"
                );
                if metrics.status == PhotometricStatus::Accepted {
                    m.center = fit.center;
                    let floor_px =
                        config.advanced.photometric.center_floor_rel.max(0.0) * outer_radius_px;
                    m.center_cov = Some(with_floor(fit.center_cov, floor_px));
                    m.blur = Some(fit.blur);
                    m.center_source = CenterSource::Photometric;
                    if let Some(mapper) = mapper {
                        m.center_mapped = mapper.image_to_working_pixel(fit.center);
                    }
                    accepted.push(AcceptedFit {
                        index: t.index,
                        sigma_px: fit.blur.sigma_px,
                        outer_radius_px,
                    });
                }
                metrics
            }
        };
        m.photometric = Some(metrics);
    }
    let gradients = blur_gradients(markers, &accepted);
    attach_blur_gradient_bias(markers, &accepted, &gradients);
    #[cfg(feature = "study")]
    if let Some(sink) = residuals {
        residuals::record_blur_gradient_bias(&mut sink.rows, markers, &accepted);
    }
    for a in &accepted {
        markers[a.index].confidence = marker_confidence(&markers[a.index]);
    }
    tracing::debug!(
        n_markers = stage.tasks.len(),
        n_accepted = accepted.len(),
        iterations,
        typical_residual,
        "photometric centre refinement summary"
    );
    estimated
}

/// Whether a fitted blur is within the width the model measures it in
/// ([`MAX_BLUR_OUTER_RADIUS_RATIO`]).
fn blur_is_measured(sigma_px: f64, outer_radius_px: f64) -> bool {
    sigma_px <= MAX_BLUR_OUTER_RADIUS_RATIO * outer_radius_px
}

/// A fit's centre covariance plus the isotropic floor `floor_px²`
/// ([`PhotometricConfig::center_floor_rel`](crate::PhotometricConfig::center_floor_rel)).
fn with_floor(cov: [[f64; 2]; 2], floor_px: f64) -> [[f64; 2]; 2] {
    let f2 = floor_px * floor_px;
    [[cov[0][0] + f2, cov[0][1]], [cov[1][0], cov[1][1] + f2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blur_is_measured_up_to_a_quarter_of_the_outer_radius() {
        // Outer radius 17 px: up to 4.25 px.
        assert!(blur_is_measured(1.5, 17.0));
        assert!(blur_is_measured(4.25, 17.0));
        assert!(!blur_is_measured(4.3, 17.0));
        // Outer radius 8 px at blur 3 (σ ≈ 0.375 R): beyond it.
        assert!(!blur_is_measured(3.0, 8.0));
    }

    #[test]
    fn blur_gradient_coefficient_interpolates_its_knots() {
        let k = |x: f64| blur_gradient_coefficient(x * 20.0, 20.0);
        assert!((k(0.01) + 3.0).abs() < 1e-12);
        assert!((k(0.05) + 2.5).abs() < 1e-12);
        assert!((k(0.17) + 1.45).abs() < 1e-12);
        assert!((k(0.25) + 1.85).abs() < 1e-12);
        assert!((k(0.4) + 1.85).abs() < 1e-12);
        assert_eq!(blur_gradient_coefficient(f64::NAN, 20.0), -3.0);
    }

    #[test]
    fn the_floor_is_isotropic_and_added_in_quadrature() {
        let c = with_floor([[1e-4, 2e-5], [2e-5, 4e-4]], 0.02);
        assert_eq!(c, [[1e-4 + 4e-4, 2e-5], [2e-5, 4e-4 + 4e-4]]);
    }

    #[test]
    fn only_a_mostly_saturated_imprecise_fit_is_too_saturated() {
        // Centre σ per axis `s`: covariance `s² I`.
        let cov = |s: f64| [[s * s, 0.0], [0.0, s * s]];
        let (f, s) = (SATURATED_PATCH_FRACTION, SATURATED_MAX_CENTER_SIGMA_PX);
        assert!(too_saturated(f + 0.01, cov(1.01 * s)));
        // Either condition alone keeps the fit.
        assert!(!too_saturated(f, cov(10.0 * s)));
        assert!(!too_saturated(1.0, cov(s)));
        // σ is the per-axis RMS, √(tr Σ / 2).
        let elongated = [[2.0 * s * s - 1e-6, 0.0], [0.0, 1e-6]];
        assert!(!too_saturated(1.0, elongated));
        assert!(too_saturated(1.0, [[2.1 * s * s, 0.0], [0.0, 0.0]]));
    }

    fn accepted_fit(index: usize, sigma_px: f64) -> AcceptedFit {
        AcceptedFit {
            index,
            sigma_px,
            outer_radius_px: 17.0,
        }
    }

    /// A hex patch of fitted blur sigmas on the plane `1.5 + 0.01 x − 0.02 y`.
    fn blur_plane_markers() -> (Vec<MarkerRecord>, Vec<AcceptedFit>) {
        let mut markers = Vec::new();
        let mut accepted = Vec::new();
        for row in -3i32..=3 {
            for col in -3i32..=3 {
                let x = 40.0 * f64::from(col) + 20.0 * f64::from(row.rem_euclid(2));
                let y = 35.0 * f64::from(row);
                accepted.push(accepted_fit(markers.len(), 1.5 + 0.01 * x - 0.02 * y));
                markers.push(MarkerRecord {
                    center: [300.0 + x, 200.0 + y],
                    ..MarkerRecord::default()
                });
            }
        }
        (markers, accepted)
    }

    #[test]
    fn blur_gradient_bias_follows_the_bias_law() {
        let (mut markers, accepted) = blur_plane_markers();
        let gradients = blur_gradients(&markers, &accepted);
        attach_blur_gradient_bias(&mut markers, &accepted, &gradients);
        for (k, a) in accepted.iter().enumerate() {
            let b = markers[a.index].center_systematic_px.expect("bias");
            let kappa = blur_gradient_coefficient(a.sigma_px, a.outer_radius_px);
            let expected = [kappa * a.sigma_px * 0.01, -kappa * a.sigma_px * 0.02];
            assert!(
                (b[0] - expected[0]).abs() < 1e-9 && (b[1] - expected[1]).abs() < 1e-9,
                "{b:?}"
            );
            let v = gradients[k].expect("gradient");
            assert!(
                (v[0] - 0.01).abs() < 1e-12 && (v[1] + 0.02).abs() < 1e-12,
                "{v:?}"
            );
        }
    }

    #[test]
    fn blur_gradient_needs_a_two_dimensional_neighbourhood() {
        // Three fits, then four on one line: no plane.
        let line =
            |n: usize| (0..n).map(|k| ([10.0 * k as f64, 5.0 * k as f64], 1.0 + 0.1 * k as f64));
        assert_eq!(plane_gradient(line(3)), None);
        assert_eq!(plane_gradient(line(4)), None);
        let square = [
            ([0.0, 0.0], 1.0),
            ([1.0, 0.0], 1.5),
            ([0.0, 1.0], 1.0),
            ([1.0, 1.0], 1.5),
        ];
        let g = plane_gradient(square.into_iter()).expect("plane");
        assert!((g[0] - 0.5).abs() < 1e-12 && g[1].abs() < 1e-12, "{g:?}");
    }

    /// Accepted fits of a `side × side` plate (58 × 58: the IPGS plate),
    /// jittered off the lattice, with a curved blur field.
    fn plate_markers(side: usize) -> (Vec<MarkerRecord>, Vec<AcceptedFit>) {
        let mut markers = Vec::new();
        let mut accepted = Vec::new();
        for k in 0..side * side {
            let (r, c) = ((k / side) as f64, (k % side) as f64);
            // Deterministic sub-pixel jitter, so no two distances tie.
            let j = ((k as f64) * 0.618_034).fract() - 0.5;
            let p = [30.0 * c + 3.0 * j, 30.0 * r - 2.0 * j];
            accepted.push(accepted_fit(
                k,
                1.0 + 1e-3 * p[0] + 2e-6 * p[1] * p[1] + 0.05 * j,
            ));
            markers.push(MarkerRecord {
                center: p,
                ..MarkerRecord::default()
            });
        }
        (markers, accepted)
    }

    /// The neighbour selection is the plain `K + 1` nearest by a full sort.
    #[test]
    fn blur_gradient_bias_matches_a_full_sort() {
        let (mut markers, accepted) = plate_markers(12);
        let gradients = blur_gradients(&markers, &accepted);
        attach_blur_gradient_bias(&mut markers, &accepted, &gradients);
        for a in &accepted {
            let c = markers[a.index].center;
            let mut all: Vec<(f64, usize)> = accepted
                .iter()
                .map(|b| {
                    let j = b.index;
                    let p = markers[j].center;
                    ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2), j)
                })
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let near = all[..=BLUR_GRADIENT_NEIGHBOURS].iter().map(|&(_, j)| {
                let s = accepted.iter().find(|b| b.index == j).unwrap().sigma_px;
                (markers[j].center, s)
            });
            let expected = plane_gradient(near)
                .map(|g| blur_gradient_displacement(a.sigma_px, a.outer_radius_px, g));
            assert_eq!(
                markers[a.index].center_systematic_px, expected,
                "marker {}",
                a.index
            );
        }
    }

    const PLAIN_NOMINAL: PrintRadii = [2.4, 4.8, 4.8, 4.8];

    fn plain_samples(r0: &[f64]) -> Vec<RadiiSample> {
        r0.iter()
            .map(|&r| RadiiSample {
                radii: [r, 4.8, 4.8, 4.8],
                blur_measured: true,
            })
            .collect()
    }

    #[test]
    fn radii_consensus_is_the_plain_mean_after_the_outlier_cut() {
        let samples = plain_samples(&[2.30, 2.32, 2.34, 2.36, 2.38, 2.40, 2.42, 2.44, 3.4]);
        let r = radii_consensus(&samples, PLAIN_NOMINAL, 1).expect("consensus");
        assert!((r[0] - 2.37).abs() < 1e-12, "r0 {}", r[0]);
        assert_eq!(r[1..], PLAIN_NOMINAL[1..]);
    }

    #[test]
    fn radii_consensus_needs_enough_precise_samples_with_measurable_blur() {
        let five = plain_samples(&[2.38, 2.39, 2.40, 2.41, 2.42]);
        assert_eq!(radii_consensus(&five, PLAIN_NOMINAL, 1), None);
        // Standard error 0.06 mm against the 0.008 × 4.8 = 0.038 mm limit.
        let scattered = plain_samples(&[2.2, 2.6, 2.25, 2.55, 2.3, 2.5, 2.35, 2.45]);
        assert_eq!(radii_consensus(&scattered, PLAIN_NOMINAL, 1), None);
        let mut blurred = plain_samples(&[2.38, 2.39, 2.40, 2.41, 2.42, 2.40]);
        for s in &mut blurred[..3] {
            s.blur_measured = false;
        }
        assert_eq!(radii_consensus(&blurred, PLAIN_NOMINAL, 1), None);
        blurred[0].blur_measured = true;
        assert!(radii_consensus(&blurred, PLAIN_NOMINAL, 1).is_some());
    }

    #[test]
    #[ignore = "timing probe"]
    fn blur_gradient_bias_time_on_a_plate() {
        let (mut markers, accepted) = plate_markers(58);
        let t = std::time::Instant::now();
        let gradients = blur_gradients(&markers, &accepted);
        attach_blur_gradient_bias(&mut markers, &accepted, &gradients);
        println!(
            "{} accepted fits: {:.1} ms",
            accepted.len(),
            1e3 * t.elapsed().as_secs_f64()
        );
    }
}
