//! Photometric (intensity-model) refinement of one ring marker.
//!
//! The marker patch is explained pixel by pixel as
//!
//! ```text
//! I(x) = B(x) - A(x) * P(u(x); sigma)
//! ```
//!
//! - `u(x)` is the board-local position (mm, relative to the marker centre)
//!   that pixel `x` sees, through a local projective map seeded from the board
//!   homography and corrected per marker by a free translation `p` and a free
//!   2×2 matrix `C`: `y = h0 + C (x - p)`, `u = H_loc^-1(y)`. The marker centre
//!   (`u = 0`) is imaged exactly at `p`, so the reported centre is `p` — no
//!   ellipse-centre or two-conic construction is involved. Behind a known lens
//!   `y` has one more term, the fixed bend `R(x - p)` that no homography holds
//!   ([`LensRemainder`]); left out, it would pull `p` along the radius by an
//!   amount that grows with the squared marker size. A plain marker,
//!   symmetric under rotation, keeps the board homography's rotation: its `C`
//!   has three free directions instead of four (see [`CBasis`]).
//! - `P` is the dark-ink coverage of the printed pattern around the marker,
//!   blurred by a Gaussian PSF of standard deviation `sigma` px (optionally
//!   anisotropic, two more parameters, see [`Blur`]):
//!   the marker's ink annulus `[r0, r3]`, minus the paper sectors of its code
//!   band `[r1, r2]` when the target is coded, plus the ink discs around it
//!   (the outer edges of neighbouring markers, origin fiducial dots). Each
//!   edge contributes a normal-CDF step of its signed image-space distance
//!   (the board-space distance divided by the local gradient norm); code
//!   sectors use radial and angular steps with a first-order correction
//!   for correlated blur across their boundaries. A plain marker has no
//!   code band.
//! - `B` (paper) and `A` (paper minus ink) are affine in the image, which absorbs
//!   vignetting and illumination gradients.
//!
//! The parameters are fitted by Levenberg–Marquardt on the pixel residuals with
//! Huber weights; saturated pixels (and their immediate neighbours) are
//! masked. The covariance of the centre and of the PSF (`sigma` and its
//! anisotropy) is a sandwich estimate that stays honest when the residuals
//! are spatially correlated (see [`covariance::FitUncertainty`]); it reduces to
//! the corresponding block of the inverse Fisher information
//! `(J^T W J / s^2 + prior)^-1` when they are white.

use image::GrayImage;
use nalgebra::{DMatrix, DVector};

mod covariance;
use covariance::{FitUncertainty, N_REPORTED, ResidualAcf};
mod remainder;
pub(crate) use remainder::LensRemainder;

use super::MAD_TO_SIGMA;
use crate::homography::homography_project_rows;

/// Number of sectors in the coded band.
const CODE_SECTORS: usize = 16;
/// Nonlinear geometric parameters of a coded marker: p (2), C (4), log sigma
/// (1). A plain marker fits one fewer (see [`CBasis`]).
const N_GEOM: usize = 7;
/// PSF anisotropy parameters, when fitted.
const N_ANISO: usize = 2;
/// Largest PSF anisotropy `|[a, b]|` (axis ratio `sqrt((1 + r) / (1 - r))`).
const MAX_ANISO: f64 = 0.9;
/// Prior standard deviation of the PSF anisotropy: keeps it at zero where the
/// pattern cannot tell (blur far below a pixel) without limiting real
/// astigmatism.
const ANISO_PRIOR_SIGMA: f64 = 0.5;
/// Linear photometric coefficients: B up to cubic (10) and A affine (3).
const N_LIN: usize = 13;
/// Active linear coefficients with an affine background.
const LIN_AFFINE: [usize; 6] = [0, 1, 2, 10, 11, 12];
/// Active linear coefficients with a cubic background.
const LIN_CUBIC: [usize; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
/// Index of the constant term of `A` (the contrast) in the linear block.
const CONTRAST: usize = 10;
/// Beyond this many PSF sigmas an edge's contribution is exactly 0 or 1.
const EDGE_REACH_SIGMAS: f64 = 6.0;
/// Largest blur-to-radius ratio `σ / R` at which the curvature terms of a
/// blurred circular edge ([`step_curved`]) are evaluated. At `σ = R` neither
/// order is accurate (profile error 0.2–0.3 of the contrast against the exact
/// blurred disc); beyond it the second-order width `1 − (σ/R)²/4` would
/// shrink to zero at `σ = 2R`.
const MAX_EDGE_CURVATURE: f64 = 1.0;
/// Prior standard deviation of `C - I` (dimensionless). Keeps the rotation of
/// a coded marker whose code band is blurred away well-posed (a plain marker
/// does not fit its rotation, see [`CBasis`]); far wider than the error of a
/// board-homography seed.
const C_PRIOR_SIGMA: f64 = 0.15;
/// Prior standard deviation of free print radii, as a fraction of the outer
/// radius `r3` (scale-free, so any marker size gets the same prior).
const RADIUS_PRIOR_SIGMA_REL: f64 = 0.1;
/// Huber threshold in units of the robust residual scale.
const HUBER_K: f64 = 2.0;
/// Blur search grid for the initial sigma (px).
const SIGMA_GRID: [f64; 4] = [0.7, 1.4, 2.6, 4.5];
/// Iterations during which the robust residual scale is re-estimated.
const SCALE_UPDATE_ITERATIONS: usize = 3;
/// Board → image projective map, row-major.
pub(crate) type Mat3 = [[f64; 3]; 3];

/// Radial print geometry of a marker, board mm, from the centre out:
/// `[hole edge, inner ring outer edge, outer ring inner edge, outer edge]`.
/// Ink covers `[r0, r3]` except the paper sectors of the code band `[r1, r2]`.
/// A plain marker (a filled annulus, no code band) has `r1 = r2 = r3`.
pub(crate) type PrintRadii = [f64; 4];

/// A filled ink disc near the marker, board mm relative to the marker centre:
/// the outer edge of a neighbouring marker (whose interior never reaches the
/// patch) or an origin fiducial dot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InkDisc {
    pub center: [f64; 2],
    pub radius: f64,
}

/// Everything the fitter needs for one marker.
pub(crate) struct PhotometricProblem<'a> {
    pub gray: &'a GrayImage,
    /// Board-local mm (relative to this marker's centre) → image px.
    pub local_map: Mat3,
    /// What a known lens adds to `local_map` within the patch.
    pub remainder: Option<LensRemainder>,
    /// Initial centre estimate, image px.
    pub center_seed: [f64; 2],
    /// Codeword of a coded marker (bit `s` set ⇔ sector `s` is paper);
    /// `None` for a plain marker, which has no code band.
    pub codeword: Option<u16>,
    pub radii: PrintRadii,
    /// Free the inner radii: `r0`, and `r1`, `r2` when there is a code band.
    /// `r3` stays fixed: a common scale of all radii is indistinguishable
    /// from the scale in `C`.
    pub fit_radii: bool,
    /// Model the paper level `B` as a cubic instead of an affine function of
    /// the image position, for patches where a smooth but strongly curved additive term
    /// (a glare halo) is present. Costs precision elsewhere.
    pub cubic_background: bool,
    /// Other ink near the marker (neighbours' outer edges, fiducial dots).
    pub ink_discs: &'a [InkDisc],
    /// Fit an anisotropic Gaussian PSF (two more parameters) instead of an
    /// isotropic one.
    pub anisotropic_blur: bool,
    /// Pixels up to `r3 + patch_margin_mm` (board mm) enter the fit.
    pub patch_margin_mm: f64,
    /// Grey level at or above which a pixel counts as saturated.
    pub saturation_level: u8,
    pub max_iterations: usize,
}

/// Fitted parameters and their uncertainty.
#[derive(Debug, Clone)]
pub(crate) struct PhotometricFit {
    pub center: [f64; 2],
    /// Covariance of `center`, px², honest under spatially correlated
    /// residuals.
    pub center_cov: [[f64; 2]; 2],
    /// The same covariance assuming white residuals (the inverse Fisher
    /// information); `center_cov` reduces to it when the residuals are white.
    pub center_cov_white: [[f64; 2]; 2],
    /// Residual autocorrelation (diagnostic).
    pub residual_acf: ResidualAcf,
    /// The fitted PSF and its uncertainty.
    pub blur: BlurEstimate,
    /// [`BlurEstimate::cov`] assuming white residuals (diagnostic).
    #[cfg(any(test, feature = "study"))]
    pub blur_cov_white: [[f64; 3]; 3],
    /// Paper minus ink at the marker centre, grey levels.
    pub contrast: f64,
    /// Robust residual standard deviation, grey levels.
    pub residual_sigma: f64,
    pub n_pixels: usize,
    /// Fraction of the patch masked as saturated.
    pub masked_fraction: f64,
    pub iterations: usize,
    pub converged: bool,
    /// Fitted radii (equal to the input unless `fit_radii`).
    pub radii: PrintRadii,
    /// The fitted parameter vector, kept so the residual probe can re-evaluate
    /// the model ([`residual_samples`]).
    #[cfg(feature = "study")]
    pub params: Params,
}

/// The blur of one marker as the photometric fit measured it: a Gaussian
/// point spread function of covariance `sigma_px² [[1 + a, b], [b, 1 − a]]`
/// in image pixels, `[a, b]` = [`anisotropy`](Self::anisotropy).
///
/// **`sigma_px`** is the Gaussian edge width *including the pixel's area
/// integration*: for a Gaussian PSF of σ_psf it estimates
/// `√(σ_psf² + 1/12)`. Under a non-Gaussian PSF it is the width of the
/// Gaussian edge that best matches the image, not the PSF's second moment
/// (the core of a PSF with a wide halo; ≈ 0.6 R for a uniform defocus disc of
/// radius R). Measured on synthetic scenes against `√(σ_psf² + 1/12)`:
///
/// | Condition | Bias |
/// |---|---|
/// | Gaussian PSF, σ 0.7–3 px, outer radius ≥ 17 px, correct print radii | within ±0.5 % |
/// | σ_psf 0.5 / 0.6 / 0.7 px | −13 / −4.5 / −1.5 % |
/// | thin or small plain rings (σ up to 0.19 of the outer radius), print radii estimated from the image | −3.4 … +0.9 % (−2 … −3.4 % on a 5.6 / 2.8 mm plain rect annulus) |
/// | pixel-snapped binary display target | +1 … +3.5 % (grey-level display up to +7 %) |
///
/// The ordering of `sigma_px` across markers and its differences are
/// reliable wherever it is reported; its absolute scale carries a
/// target-dependent factor of a few percent.
///
/// **`cov`** is the covariance of `(sigma_px, a, b)` given the image's print
/// radii: a sandwich estimate from the fit's residuals that accounts for
/// their spatial correlation, like
/// [`PhotometricCenter::cov`](crate::PhotometricCenter::cov). It is
/// honest for *differences between markers of one image* (reported over
/// Monte-Carlo scatter: no cell understated, median 1.005). When print radii
/// are estimated per image (the default,
/// [`PhotometricConfig::estimate_print_radii`](crate::config::PhotometricConfig::estimate_print_radii)),
/// all markers of an image additionally share one σ offset that `cov` does
/// not contain: ≈ 0.001 px on coded targets, 0.008–0.05 px on plain rings
/// (largest on thin strokes and at low contrast). A consumer fitting blur
/// across images should carry one offset per image, or compare within an
/// image. `cov` does not cover the PSF-model bias above.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct BlurEstimate {
    /// Gaussian edge width in image pixels, including pixel integration.
    pub sigma_px: f64,
    /// PSF anisotropy `[a, b]`: the PSF covariance is
    /// `sigma_px² [[1 + a, b], [b, 1 − a]]`, with `|[a, b]| ≤ 0.9`.
    pub anisotropy: [f64; 2],
    /// Covariance of `(sigma_px, a, b)`, row-major, given the image's print
    /// radii (see the type documentation).
    pub cov: [[f64; 3]; 3],
}

/// Why a fit was not produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhotometricFailure {
    /// Too few unmasked pixels inside the image.
    InsufficientPixels,
    /// The local map is singular at the marker.
    DegenerateMap,
    /// The normal equations could not be solved.
    SingularSystem,
}

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;

/// Standard normal CDF and density at `z` with a single exponential:
/// Abramowitz & Stegun 7.1.26 for erfc (absolute error below 1.5e-7).
#[inline]
fn norm_cdf_pdf(z: f64) -> (f64, f64) {
    let e = (-0.5 * z * z).exp();
    let x = z.abs() * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let tail = 0.5 * poly * e; // Phi(-|z|)
    let cdf = if z >= 0.0 { 1.0 - tail } else { tail };
    (cdf, INV_SQRT_2PI * e)
}

/// Standard normal CDF at `z` (absolute error below 1.5e-7, see
/// [`norm_cdf_pdf`]).
#[inline]
pub(crate) fn norm_cdf(z: f64) -> f64 {
    norm_cdf_pdf(z).0
}

/// Value and first derivatives of a blurred step `Phi(d / s)`.
#[derive(Clone, Copy)]
struct Step {
    value: f64,
    /// d value / d d
    slope: f64,
    /// d value / d log(sigma)
    dlog_sigma: f64,
    /// d value / d radius at fixed `d`: the curvature terms only.
    dradius: f64,
}

/// Blurred step across a circular edge of radius `R = 1 / inv_radius`
/// (`inv_radius = 0` for a straight edge), at signed distance `d` from it
/// (positive outside the circle), blurred by a Gaussian of standard deviation
/// `s` (`inv_s = 1 / s`) across it; `d`, `s` and `R` in one unit (the fit
/// uses board mm). `Phi(z (1 - ε²/4) + ε/2)` with `z = d / s` and
/// `ε = s / R`, the blurred disc to second order in ε (the same for a dark
/// disc and a light hole).
///
/// Across the edge the disc boundary bends away by `t² / 2R` at tangential
/// offset `t`, so the outside fraction is `E[Phi(z + ε τ² / 2 + O(ε³))]`
/// over `τ ~ N(0, 1)`. Expanding `Phi` in the bend and averaging
/// (`E τ² = 1`, `E τ⁴ = 3`) gives `Phi(z) + φ(z) (ε/2 − 3 z ε² / 8) + O(ε³)`;
/// the half-level contour moves inward by `σ² / 2R` (first order) and the
/// edge widens by `1 + ε²/4` (second order). Fitted to the exact blurred
/// annulus without noise, the free inner radius is within 0.03 % up to
/// `σ = 0.3 r0` (first order alone: −0.26 %; −3 % at `σ = 0.4 r0` either
/// way, where the hole is blurred as a whole and no local expansion holds).
///
/// `D` selects the derivatives in the blur and the radius; without them
/// (`D = false`) they are zero and the value and slope are the same.
#[inline]
fn step_curved<const D: bool>(d: f64, s: f64, inv_s: f64, inv_radius: f64) -> Step {
    // Beyond `MAX_EDGE_CURVATURE` the expansion carries no accuracy; holding
    // ε there keeps the edge width positive.
    let curvature = s * inv_radius;
    let curved = curvature <= MAX_EDGE_CURVATURE;
    let eps = curvature.min(MAX_EDGE_CURVATURE);
    let width = 1.0 - 0.25 * eps * eps;
    let z = d * inv_s;
    let arg = z * width + 0.5 * eps;
    if arg > EDGE_REACH_SIGMAS {
        return Step {
            value: 1.0,
            slope: 0.0,
            dlog_sigma: 0.0,
            dradius: 0.0,
        };
    }
    if arg < -EDGE_REACH_SIGMAS {
        return Step {
            value: 0.0,
            slope: 0.0,
            dlog_sigma: 0.0,
            dradius: 0.0,
        };
    }
    let (cdf, pdf) = norm_cdf_pdf(arg);
    let slope = pdf * width * inv_s;
    if !D {
        return Step {
            value: cdf,
            slope,
            dlog_sigma: 0.0,
            dradius: 0.0,
        };
    }
    // d arg / d log sigma and d arg / d radius (ε = sigma / radius when not held).
    let (darg_dls, darg_dr) = if curved {
        (
            0.5 * eps - z * (1.0 + 0.25 * eps * eps),
            0.5 * eps * inv_radius * (z * eps - 1.0),
        )
    } else {
        (-z * width, 0.0)
    };
    Step {
        value: cdf,
        slope,
        dlog_sigma: pdf * darg_dls,
        dradius: pdf * darg_dr,
    }
}

/// Derivatives of the radial step's slope for the mixed edge term.
/// The radius derivative includes the change in signed distance.
struct SlopeGradient {
    distance: f64,
    log_sigma: f64,
    radius: f64,
}

fn slope_gradient(step: Step, d: f64, edge: &Edge, inv_radius: f64) -> SlopeGradient {
    let curvature = edge.s * inv_radius;
    let eps = curvature.min(MAX_EDGE_CURVATURE);
    let width = 1.0 - 0.25 * eps * eps;
    let z = d * edge.inv_s;
    let arg = z * width + 0.5 * eps;
    let distance = -step.slope * arg * width * edge.inv_s;
    // d log(slope) / d log(eps), holding z and the leading 1/s fixed.
    let bend = if curvature <= MAX_EDGE_CURVATURE {
        -0.5 * eps * (eps / width + arg * (1.0 - z * eps))
    } else {
        0.0
    };
    SlopeGradient {
        distance,
        log_sigma: step.slope * (bend - 1.0) - d * distance,
        radius: -distance - step.slope * bend * inv_radius,
    }
}

pub(crate) fn mat3_inverse(m: &Mat3) -> Option<Mat3> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    Some([
        [
            c(1, 2, 1, 2) / det,
            -c(0, 2, 1, 2) / det,
            c(0, 1, 1, 2) / det,
        ],
        [
            -c(1, 2, 0, 2) / det,
            c(0, 2, 0, 2) / det,
            -c(0, 1, 0, 2) / det,
        ],
        [
            c(1, 2, 0, 1) / det,
            -c(0, 2, 0, 1) / det,
            c(0, 1, 0, 1) / det,
        ],
    ])
}

/// Current parameter vector, unpacked.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    p: [f64; 2],
    c: [[f64; 2]; 2],
    log_sigma: f64,
    /// PSF anisotropy `[a, b]`, see [`Blur`]; zero unless fitted.
    aniso: [f64; 2],
    /// `B` then `A` coefficients, see [`lin_row`]; inactive ones stay zero.
    lin: [f64; N_LIN],
    radii: PrintRadii,
}

/// One patch pixel.
#[derive(Clone, Copy)]
struct PatchPixel {
    x: [f64; 2],
    /// Normalized offset from the seed centre used by the affine B and A.
    xi: [f64; 2],
    value: f64,
}

/// Linear-parameter regressors at a pixel with ink coverage `p`:
/// `B` on the monomials of `(xi, eta)` up to degree 3, `A` on `[1, xi, eta]`,
/// with the model `B - A p`.
#[inline]
fn lin_row(xi: [f64; 2], p: f64) -> [f64; N_LIN] {
    let [u, v] = xi;
    [
        1.0,
        u,
        v,
        u * u,
        u * v,
        v * v,
        u * u * u,
        u * u * v,
        u * v * v,
        v * v * v,
        -p,
        -p * u,
        -p * v,
    ]
}

/// Photometric model value and the local amplitude `A` at a pixel.
#[inline]
fn photometry(l: &[f64; N_LIN], xi: [f64; 2], p: f64) -> (f64, f64) {
    let row = lin_row(xi, p);
    let value = row.iter().zip(l).map(|(r, c)| r * c).sum();
    let a = l[CONTRAST] + l[CONTRAST + 1] * xi[0] + l[CONTRAST + 2] * xi[1];
    (value, a)
}

/// Value and gradient of the ink-coverage pattern at one pixel.
struct PatternEval {
    p: f64,
    /// dP/dy (the pre-image coordinate `y = h0 + C d + R(d)`, `d = x - p`).
    grad_y: [f64; 2],
    /// dy/dd = `C + R'(d)`.
    dy_dd: [[f64; 2]; 2],
    dlog_sigma: f64,
    /// dP/d(anisotropy) of the PSF.
    d_aniso: [f64; 2],
    /// dP/dr0, dP/dr1, dP/dr2.
    d_radii: [f64; 3],
}

impl PatternEval {
    /// Add `dls` (a derivative in log sigma of an edge's step) to the blur
    /// derivatives, splitting it onto the anisotropy through the edge's
    /// direction.
    #[inline]
    fn add_dlog_sigma(&mut self, dls: f64, e: &Edge) {
        self.dlog_sigma += dls;
        self.d_aniso[0] += dls * e.dlog_aniso[0];
        self.d_aniso[1] += dls * e.dlog_aniso[1];
    }
}

/// The PSF: a Gaussian of covariance `sigma^2 [[1 + a, b], [b, 1 - a]]`,
/// `aniso = [a, b]` (isotropic when zero). Across a straight edge with image
/// normal `g` it blurs like a 1-D Gaussian of `sigma sqrt(g^T S g / |g|^2)`
/// px (see [`Local::edge`]).
#[derive(Clone, Copy)]
struct Blur {
    sigma: f64,
    aniso: [f64; 2],
}

impl Blur {
    /// The largest effective sigma over directions.
    fn max_sigma(&self) -> f64 {
        self.sigma * (1.0 + self.aniso[0].hypot(self.aniso[1])).sqrt()
    }
}

/// A board-space edge at one pixel: its covector `v = dq/dy` (`q` the board
/// distance across the edge) and the PSF's blur across it, in board mm.
#[derive(Clone, Copy)]
struct Edge {
    v: [f64; 2],
    /// Standard deviation of the blur across the edge, board mm: the
    /// effective PSF sigma (px) times the image gradient norm `|dq/dx|` (mm
    /// per px).
    s: f64,
    inv_s: f64,
    /// d log(s) / d aniso.
    dlog_aniso: [f64; 2],
}

/// The local geometry of one pixel: `du/dy` and `c = dy/dx` (the correction
/// `C`, plus the lens remainder's Jacobian), with the PSF of the pass.
struct Local<'a> {
    j: [[f64; 2]; 2],
    c: &'a [[f64; 2]; 2],
    blur: &'a Blur,
}

impl Local<'_> {
    /// The covector `v = J^T n` of a board-space edge with unit normal `n`,
    /// its image gradient `g = C^T v` (mm per px), `|g|^2`, and
    /// `|g|^2 q = g^T S g / sigma^2` (`q` the PSF's variance factor along
    /// `g`): `s = sigma sqrt(|g|^2 q)`.
    #[inline]
    fn edge_parts(&self, n: [f64; 2]) -> ([f64; 2], [f64; 2], f64, f64) {
        let (j, c) = (&self.j, self.c);
        let v = [
            j[0][0] * n[0] + j[1][0] * n[1],
            j[0][1] * n[0] + j[1][1] * n[1],
        ];
        let g = [
            c[0][0] * v[0] + c[1][0] * v[1],
            c[0][1] * v[0] + c[1][1] * v[1],
        ];
        let (g00, g11, g01) = (g[0] * g[0], g[1] * g[1], g[0] * g[1]);
        let gsq = g00 + g11;
        let a = self.blur.aniso;
        let gq = gsq + a[0] * (g00 - g11) + 2.0 * a[1] * g01;
        (v, g, gsq, gq)
    }

    /// The edge from its parts; `None` when the map is degenerate across it
    /// (`|g|` below 1e-12 mm per px). `dlog_aniso` only when `D`.
    #[inline]
    fn finish<const D: bool>(&self, v: [f64; 2], g: [f64; 2], gsq: f64, gq: f64) -> Option<Edge> {
        if gsq < 1e-24 {
            return None;
        }
        let sigma = self.blur.sigma;
        let s = sigma * gq.sqrt();
        let inv_s = 1.0 / s;
        // d log s / d a = (g0^2 - g1^2) / (2 |g|^2 q), d log s / d b =
        // g0 g1 / (|g|^2 q), and 1 / (|g|^2 q) = sigma^2 / s^2.
        let dlog_aniso = if D {
            let inv_gq = sigma * sigma * inv_s * inv_s;
            [
                0.5 * (g[0] * g[0] - g[1] * g[1]) * inv_gq,
                g[0] * g[1] * inv_gq,
            ]
        } else {
            [0.0; 2]
        };
        Some(Edge {
            v,
            s,
            inv_s,
            dlog_aniso,
        })
    }

    #[inline]
    fn edge<const D: bool>(&self, n: [f64; 2]) -> Option<Edge> {
        let (v, g, gsq, gq) = self.edge_parts(n);
        self.finish::<D>(v, g, gsq, gq)
    }
}

/// Transition of the angular code indicator at a sector boundary.
#[derive(Clone, Copy)]
struct Transition {
    /// Unit direction of the boundary ray (board frame).
    dir: [f64; 2],
    /// White(after) - white(before), counter-clockwise.
    delta: f64,
}

/// The paper sectors of a coded marker's code band.
struct CodeBand {
    bits: [f64; CODE_SECTORS],
    /// Normal `[-sin a, cos a]` of the boundary ray of sector `s`, at angle
    /// `a = -pi + s 2pi / 16`: positive counter-clockwise of the ray.
    normals: [[f64; 2]; CODE_SECTORS],
    transitions: Vec<Transition>,
}

impl CodeBand {
    fn new(codeword: u16) -> Self {
        let mut bits = [0.0; CODE_SECTORS];
        for (s, b) in bits.iter_mut().enumerate() {
            *b = f64::from((codeword >> s) & 1);
        }
        let dtheta = 2.0 * std::f64::consts::PI / CODE_SECTORS as f64;
        let dirs: [[f64; 2]; CODE_SECTORS] = std::array::from_fn(|s| {
            let a = -std::f64::consts::PI + s as f64 * dtheta;
            [a.cos(), a.sin()]
        });
        let transitions = (0..CODE_SECTORS)
            .filter_map(|s| {
                let before = bits[(s + CODE_SECTORS - 1) % CODE_SECTORS];
                let delta = bits[s] - before;
                (delta != 0.0).then_some(Transition {
                    dir: dirs[s],
                    delta,
                })
            })
            .collect();
        Self {
            bits,
            normals: dirs.map(|d| [-d[1], d[0]]),
            transitions,
        }
    }

    /// Index of the code sector containing board point `u` (sectors start at
    /// angle `-pi`, counter-clockwise): a binary search over the boundary
    /// rays by the side of each ray `u` lies on. The same sector as
    /// `floor((atan2(u) + pi) 16 / 2pi)` except within rounding of a
    /// boundary, where it agrees with the sign of the boundary distance the
    /// angular indicator uses.
    #[inline]
    fn sector(&self, u: [f64; 2]) -> usize {
        let ccw = |s: usize| {
            let n = self.normals[s];
            n[0] * u[0] + n[1] * u[1] >= 0.0
        };
        // The ray at angle 0 (sector 8's boundary) splits the circle in
        // halves; within a half, each boundary splits the remaining range.
        let mut s = if ccw(CODE_SECTORS / 2) {
            CODE_SECTORS / 2
        } else {
            0
        };
        for step in [4, 2, 1] {
            if ccw(s + step) {
                s += step;
            }
        }
        s
    }
}

struct Model {
    h_inv: Mat3,
    h0: [f64; 2],
    remainder: Option<LensRemainder>,
    code: Option<CodeBand>,
    ink_discs: Vec<Disc>,
}

/// An [`InkDisc`] with its curvature.
#[derive(Clone, Copy)]
struct Disc {
    center: [f64; 2],
    radius: f64,
    inv_radius: f64,
}

impl Model {
    /// `y = h0 + C d + R(d)` at the offset `d = x - p`, and `dy/dd`.
    #[inline]
    fn pre_image(&self, c: &[[f64; 2]; 2], d: [f64; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let mut y = [
            self.h0[0] + c[0][0] * d[0] + c[0][1] * d[1],
            self.h0[1] + c[1][0] * d[0] + c[1][1] * d[1],
        ];
        let mut dy_dd = *c;
        if let Some(remainder) = &self.remainder {
            let (r, dr) = remainder.at(d);
            for i in 0..2 {
                y[i] += r[i];
                for j in 0..2 {
                    dy_dd[i][j] += dr[i][j];
                }
            }
        }
        (y, dy_dd)
    }

    /// `u = H^-1(y)` and its Jacobian `du/dy`.
    #[inline]
    fn unproject(&self, y: [f64; 2]) -> Option<([f64; 2], [[f64; 2]; 2])> {
        let h = &self.h_inv;
        let uu = h[0][0] * y[0] + h[0][1] * y[1] + h[0][2];
        let vv = h[1][0] * y[0] + h[1][1] * y[1] + h[1][2];
        let ww = h[2][0] * y[0] + h[2][1] * y[1] + h[2][2];
        if ww.abs() < 1e-12 {
            return None;
        }
        let u = [uu / ww, vv / ww];
        let j = [
            [
                (h[0][0] - u[0] * h[2][0]) / ww,
                (h[0][1] - u[0] * h[2][1]) / ww,
            ],
            [
                (h[1][0] - u[1] * h[2][0]) / ww,
                (h[1][1] - u[1] * h[2][1]) / ww,
            ],
        ];
        Some((u, j))
    }

    /// The pattern at parameters `prm`, ready to evaluate pixel by pixel.
    fn at<'p>(&'p self, prm: &'p Params) -> PatternAt<'p> {
        let blur = Blur {
            sigma: prm.log_sigma.exp(),
            aniso: prm.aniso,
        };
        let reach = EDGE_REACH_SIGMAS * blur.sigma;
        PatternAt {
            model: self,
            prm,
            blur,
            reach_sigmas: EDGE_REACH_SIGMAS * blur.max_sigma(),
            reach_sq: reach * reach,
            inv_radii: prm.radii.map(|r| 1.0 / r),
        }
    }
}

/// The pattern model at one parameter point, with everything that depends on
/// the parameters alone computed once per pass over the patch.
struct PatternAt<'p> {
    model: &'p Model,
    prm: &'p Params,
    blur: Blur,
    /// `EDGE_REACH_SIGMAS` times the largest PSF sigma over directions (px).
    reach_sigmas: f64,
    /// `(EDGE_REACH_SIGMAS sigma)^2`: an edge is out of reach where its
    /// distance `d` has `d^2 > reach_sq |g|^2 q` (see [`Local::edge_parts`]).
    reach_sq: f64,
    /// `1 / r` of the print radii.
    inv_radii: [f64; 4],
}

impl PatternAt<'_> {
    /// Ink coverage at pixel `x` (the value of [`Self::eval`] without its
    /// derivatives, to the bit).
    #[inline]
    fn value(&self, x: [f64; 2]) -> Option<f64> {
        self.pattern::<false>(x).map(|pe| pe.p)
    }

    /// Ink coverage and derivatives at pixel `x`.
    #[inline]
    fn eval(&self, x: [f64; 2]) -> Option<PatternEval> {
        self.pattern::<true>(x)
    }

    /// Ink coverage at pixel `x`, with its derivatives when `D` (zero
    /// otherwise). One implementation for both, so the value cannot diverge.
    fn pattern<const D: bool>(&self, x: [f64; 2]) -> Option<PatternEval> {
        let (model, prm, blur) = (self.model, self.prm, self.blur);
        let dx = [x[0] - prm.p[0], x[1] - prm.p[1]];
        let (y, dy_dd) = model.pre_image(&prm.c, dx);
        let (u, j) = model.unproject(y)?;
        let local = Local {
            j,
            c: &dy_dd,
            blur: &blur,
        };

        let rho = (u[0] * u[0] + u[1] * u[1]).sqrt();
        let mut out = PatternEval {
            p: 0.0,
            grad_y: [0.0; 2],
            dy_dd,
            dlog_sigma: 0.0,
            d_aniso: [0.0; 2],
            d_radii: [0.0; 3],
        };
        if rho < 1e-9 {
            // At the exact centre the pattern is flat paper.
            return Some(out);
        }
        let inv_rho = 1.0 / rho;
        let (v, g, gsq, gq) = local.edge_parts([u[0] * inv_rho, u[1] * inv_rho]);
        let er = local.finish::<D>(v, g, gsq, gq)?;
        let r = &prm.radii;
        let s = |k: usize| step_curved::<D>(rho - r[k], er.s, er.inv_s, self.inv_radii[k]);

        // Ink annulus [r0, r3]: Phi(d0) - Phi(d3).
        let s0 = s(0);
        let s3 = s(3);
        out.p = s0.value - s3.value;
        let mut radial_slope = s0.slope - s3.slope;
        let mut radial_dls = s0.dlog_sigma - s3.dlog_sigma;
        if D {
            out.d_radii[0] = s0.dradius - s0.slope;
        }

        // Board-mm reach of a blurred edge (|g| is mm per image px), with
        // slack for the anisotropy of the local map.
        let reach_mm = self.reach_sigmas * gsq.sqrt() * 1.5;

        // Code band [r1, r2] times the angular paper indicator.
        if let Some(code) = &model.code {
            let s1 = s(1);
            let s2 = s(2);
            let band = s1.value - s2.value;
            if band > 1e-9 || s1.slope != 0.0 || s2.slope != 0.0 {
                let ang = code.angular::<D>(u, reach_mm, self.reach_sq, &local, g);
                let db = s1.slope - s2.slope;
                let cross = &ang.cross;
                out.p -= band * ang.theta + db * cross.value;
                if D {
                    let q1 = slope_gradient(s1, rho - r[1], &er, self.inv_radii[1]);
                    let q2 = slope_gradient(s2, rho - r[2], &er, self.inv_radii[2]);
                    radial_slope -= db * ang.theta + (q1.distance - q2.distance) * cross.value;
                    radial_dls -= (q1.log_sigma - q2.log_sigma) * cross.value;
                    radial_dls -= (s1.dlog_sigma - s2.dlog_sigma) * ang.theta;
                    out.dlog_sigma -= band * ang.dlog_sigma + db * cross.dlog_sigma;
                    for k in 0..2 {
                        out.grad_y[k] -= band * ang.grad_y[k] + db * cross.grad_y[k];
                        out.d_aniso[k] -= band * ang.d_aniso[k] + db * cross.d_aniso[k];
                    }
                    out.d_radii[1] = (s1.slope - s1.dradius) * ang.theta - q1.radius * cross.value;
                    out.d_radii[2] = (s2.dradius - s2.slope) * ang.theta + q2.radius * cross.value;
                }
            }
        }
        if D {
            out.grad_y[0] += radial_slope * er.v[0];
            out.grad_y[1] += radial_slope * er.v[1];
            out.add_dlog_sigma(radial_dls, &er);
        }

        add_ink_discs::<D>(&model.ink_discs, u, reach_mm, &local, &mut out);
        Some(out)
    }
}

/// Add the blurred coverage of the surrounding ink discs (and its
/// derivatives when `D`).
fn add_ink_discs<const D: bool>(
    ink_discs: &[Disc],
    u: [f64; 2],
    reach_mm: f64,
    local: &Local<'_>,
    out: &mut PatternEval,
) {
    for disc in ink_discs {
        let un = [u[0] - disc.center[0], u[1] - disc.center[1]];
        let rho_sq = un[0] * un[0] + un[1] * un[1];
        let outer = disc.radius + reach_mm;
        if rho_sq > outer * outer {
            continue;
        }
        let inner = disc.radius - reach_mm;
        if inner > 0.0 && rho_sq < inner * inner {
            // Deep inside the disc: solid ink.
            out.p += 1.0;
            continue;
        }
        if rho_sq < 1e-18 {
            continue;
        }
        let rho_n = rho_sq.sqrt();
        let inv_rho_n = 1.0 / rho_n;
        let Some(e) = local.edge::<D>([un[0] * inv_rho_n, un[1] * inv_rho_n]) else {
            continue;
        };
        let sn = step_curved::<D>(rho_n - disc.radius, e.s, e.inv_s, disc.inv_radius);
        out.p += 1.0 - sn.value;
        if D {
            out.grad_y[0] -= sn.slope * e.v[0];
            out.grad_y[1] -= sn.slope * e.v[1];
            out.add_dlog_sigma(-sn.dlog_sigma, &e);
        }
    }
}

/// First-order term of the bivariate Gaussian CDF in the correlation
/// between a radial edge and a sector boundary. For straight edges this
/// is covariance times the two marginal slopes. Accumulate the angular
/// half here, then multiply by the difference of radial slopes once.
/// As for the independent steps, spatial derivatives freeze the local map.
#[derive(Default)]
struct MixedEdge {
    value: f64,
    grad_y: [f64; 2],
    dlog_sigma: f64,
    d_aniso: [f64; 2],
}

impl MixedEdge {
    fn add<const D: bool>(
        &mut self,
        blur: &Blur,
        radial: [f64; 2],
        angular: [f64; 2],
        edge: &Edge,
        distance: f64,
        signed_slope: f64,
    ) {
        let [x, y] = radial;
        let [u, v] = angular;
        let dc = [x * u - y * v, x * v + y * u];
        let [a, b] = blur.aniso;
        let scale = blur.sigma.powi(2) * signed_slope;
        let term = scale * (x * u + y * v + a * dc[0] + b * dc[1]);
        self.value += term;
        if D {
            let z = distance * edge.inv_s;
            let dls = term * (z * z - 1.0);
            self.dlog_sigma += 2.0 * term + dls;
            for (k, dc_k) in dc.into_iter().enumerate() {
                self.grad_y[k] -= term * z * edge.inv_s * edge.v[k];
                self.d_aniso[k] += scale * dc_k + dls * edge.dlog_aniso[k];
            }
        }
    }
}

/// The blurred paper indicator of a code band at one board point.
struct Angular {
    cross: MixedEdge,
    theta: f64,
    grad_y: [f64; 2],
    dlog_sigma: f64,
    d_aniso: [f64; 2],
}

impl CodeBand {
    /// Blurred paper indicator of the code sectors at board point `u`, with its
    /// gradient in `y` and derivatives in the blur parameters when `D`.
    fn angular<const D: bool>(
        &self,
        u: [f64; 2],
        reach_mm: f64,
        reach_sq: f64,
        local: &Local<'_>,
        radial: [f64; 2],
    ) -> Angular {
        let mut out = Angular {
            cross: MixedEdge::default(),
            theta: self.bits[self.sector(u)],
            grad_y: [0.0; 2],
            dlog_sigma: 0.0,
            d_aniso: [0.0; 2],
        };
        for tr in &self.transitions {
            // Only the boundary ray on this side of the centre.
            if tr.dir[0] * u[0] + tr.dir[1] * u[1] <= 0.0 {
                continue;
            }
            // Signed board distance, positive counter-clockwise of the ray.
            let n = [-tr.dir[1], tr.dir[0]];
            let t_mm = n[0] * u[0] + n[1] * u[1];
            if t_mm.abs() > reach_mm {
                continue;
            }
            let (v, g, gsq, gq) = local.edge_parts(n);
            // Beyond EDGE_REACH_SIGMAS blur widths, before the square root.
            if t_mm * t_mm > reach_sq * gq {
                continue;
            }
            let Some(e) = local.finish::<D>(v, g, gsq, gq) else {
                continue;
            };
            let st = step_curved::<D>(t_mm, e.s, e.inv_s, 0.0);
            out.cross
                .add::<D>(local.blur, radial, g, &e, t_mm, tr.delta * st.slope);
            let heaviside = if t_mm >= 0.0 { 1.0 } else { 0.0 };
            out.theta += tr.delta * (st.value - heaviside);
            if !D {
                continue;
            }
            out.grad_y[0] += tr.delta * st.slope * e.v[0];
            out.grad_y[1] += tr.delta * st.slope * e.v[1];
            let dls = tr.delta * st.dlog_sigma;
            out.dlog_sigma += dls;
            out.d_aniso[0] += dls * e.dlog_aniso[0];
            out.d_aniso[1] += dls * e.dlog_aniso[1];
        }
        out
    }
}

/// Jacobian of `map` at the board origin (px per board mm).
fn local_jacobian(map: &Mat3) -> [[f64; 2]; 2] {
    let w = map[2][2];
    let x = [map[0][2] / w, map[1][2] / w];
    let mut j = [[0.0; 2]; 2];
    for (i, row) in j.iter_mut().enumerate() {
        for (k, v) in row.iter_mut().enumerate() {
            *v = (map[i][k] - x[i] * map[2][k]) / w;
        }
    }
    j
}

fn build_model(problem: &PhotometricProblem<'_>) -> Option<Model> {
    let h_inv = mat3_inverse(&problem.local_map)?;
    let h0 = homography_project_rows(&problem.local_map, [0.0, 0.0])?;
    Some(Model {
        h_inv,
        h0,
        remainder: problem.remainder,
        code: problem.codeword.map(CodeBand::new),
        ink_discs: problem
            .ink_discs
            .iter()
            .map(|d| Disc {
                center: d.center,
                radius: d.radius,
                inv_radius: 1.0 / d.radius,
            })
            .collect(),
    })
}

/// Gather the patch: pixels whose seed board radius is within the marker plus
/// margin, minus saturated pixels and their 8-neighbours.
fn collect_patch(problem: &PhotometricProblem<'_>, model: &Model) -> (Vec<PatchPixel>, f64) {
    let gray = problem.gray;
    let (w, h) = gray.dimensions();
    let r_max = problem.radii[3] + problem.patch_margin_mm;
    // Image extent of the patch from the seed map.
    let mut reach = 0.0f64;
    for k in 0..16 {
        let a = k as f64 * std::f64::consts::PI / 8.0;
        if let Some(q) =
            homography_project_rows(&problem.local_map, [r_max * a.cos(), r_max * a.sin()])
        {
            reach = reach.max((q[0] - model.h0[0]).hypot(q[1] - model.h0[1]));
        }
    }
    let reach = reach + 1.0;
    let c = problem.center_seed;
    let x0 = (c[0] - reach).floor().max(0.0) as i64;
    let x1 = (c[0] + reach).ceil().min(f64::from(w) - 1.0) as i64;
    let y0 = (c[1] - reach).floor().max(0.0) as i64;
    let y1 = (c[1] + reach).ceil().min(f64::from(h) - 1.0) as i64;
    let sat = problem.saturation_level;
    let saturated_near = |x: i64, y: i64| {
        for yy in (y - 1).max(0)..=(y + 1).min(i64::from(h) - 1) {
            for xx in (x - 1).max(0)..=(x + 1).min(i64::from(w) - 1) {
                if gray.get_pixel(xx as u32, yy as u32)[0] >= sat {
                    return true;
                }
            }
        }
        false
    };
    let mut pixels = Vec::new();
    let mut n_masked = 0usize;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let xy = [x as f64, y as f64];
            // Seed pre-image: y = h0 + (x - c). Without the lens remainder,
            // which moves only the patch's edge, by a fraction of a pixel.
            let pre = [model.h0[0] + xy[0] - c[0], model.h0[1] + xy[1] - c[1]];
            let Some((u, _)) = model.unproject(pre) else {
                continue;
            };
            if u[0].hypot(u[1]) > r_max {
                continue;
            }
            if saturated_near(x, y) {
                n_masked += 1;
                continue;
            }
            pixels.push(PatchPixel {
                x: xy,
                xi: [(xy[0] - c[0]) / reach, (xy[1] - c[1]) / reach],
                value: f64::from(gray.get_pixel(x as u32, y as u32)[0]),
            });
        }
    }
    let masked_fraction = n_masked as f64 / (n_masked + pixels.len()).max(1) as f64;
    (pixels, masked_fraction)
}

/// The free directions of the local correction `C`: an orthonormal basis
/// (Frobenius inner product) of the 2×2 matrices the fit may move `C` along,
/// with `C = sum_k v_k E_k`.
///
/// A coded marker frees all four entries (the standard basis, so `v` is `C`
/// itself). A plain marker is a rotationally symmetric annulus: rotating the
/// board about its centre, `C -> M R(t) M^-1 C` with `M` the local map's
/// Jacobian at the centre, leaves the pattern's image unchanged up to the
/// projective terms and the far-away neighbour ink. Free, that direction is
/// held by the weak `C` prior alone; it forms a long curved valley in which
/// Levenberg–Marquardt creeps by thousandths per iteration (slower the larger
/// the marker), dragging the centre along. The plain basis spans the
/// complement of its generator `M Omega M^-1` at `C = I`, so the marker keeps
/// the board homography's rotation, which the whole board determines far
/// better. The identity lies in that complement (the generator is
/// traceless), so the seed `C = I` stays representable.
#[derive(Clone, Copy)]
struct CBasis {
    e: [[[f64; 2]; 2]; 4],
    n: usize,
}

impl CBasis {
    fn full() -> Self {
        Self {
            e: [
                [[1.0, 0.0], [0.0, 0.0]],
                [[0.0, 1.0], [0.0, 0.0]],
                [[0.0, 0.0], [1.0, 0.0]],
                [[0.0, 0.0], [0.0, 1.0]],
            ],
            n: 4,
        }
    }

    /// The complement of the in-plane rotation of a symmetric pattern imaged
    /// through `m` (board mm -> px at the centre); `None` when `m` is
    /// singular.
    fn without_rotation(m: [[f64; 2]; 2]) -> Option<Self> {
        let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
        if !det.is_finite() || det.abs() < 1e-300 {
            return None;
        }
        // M Omega M^-1, Omega = [[0, -1], [1, 0]].
        let mo = [[m[0][1], -m[0][0]], [m[1][1], -m[1][0]]];
        let inv = [
            [m[1][1] / det, -m[0][1] / det],
            [-m[1][0] / det, m[0][0] / det],
        ];
        let mut g = [[0.0; 2]; 2];
        for (i, row) in g.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = mo[i][0] * inv[0][j] + mo[i][1] * inv[1][j];
            }
        }
        let dot = |a: &[[f64; 2]; 2], b: &[[f64; 2]; 2]| {
            a[0][0] * b[0][0] + a[0][1] * b[0][1] + a[1][0] * b[1][0] + a[1][1] * b[1][1]
        };
        let norm = dot(&g, &g).sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        let g = g.map(|r| r.map(|v| v / norm));
        // Gram-Schmidt of the standard basis against g, dropping the unit
        // matrix most aligned with g (deterministic).
        let units = Self::full().e;
        let drop = (0..4)
            .max_by(|&a, &b| {
                dot(&units[a], &g)
                    .abs()
                    .total_cmp(&dot(&units[b], &g).abs())
            })
            .unwrap_or(0);
        let mut out = Self {
            e: [[[0.0; 2]; 2]; 4],
            n: 0,
        };
        for (k, u) in units.iter().enumerate() {
            if k == drop {
                continue;
            }
            let mut v = *u;
            for b in std::iter::once(&g).chain(out.e[..out.n].iter()) {
                let c = dot(&v, b);
                for i in 0..2 {
                    for j in 0..2 {
                        v[i][j] -= c * b[i][j];
                    }
                }
            }
            let nv = dot(&v, &v).sqrt();
            out.e[out.n] = v.map(|r| r.map(|x| x / nv));
            out.n += 1;
        }
        Some(out)
    }

    /// Coordinates of `c` in the basis.
    fn coords(&self, c: &[[f64; 2]; 2], k: usize) -> f64 {
        let e = &self.e[k];
        e[0][0] * c[0][0] + e[0][1] * c[0][1] + e[1][0] * c[1][0] + e[1][1] * c[1][1]
    }

    /// The matrix with coordinates `v`.
    fn matrix(&self, v: &[f64]) -> [[f64; 2]; 2] {
        let mut c = [[0.0; 2]; 2];
        for (e, vk) in self.e[..self.n].iter().zip(v) {
            for i in 0..2 {
                for j in 0..2 {
                    c[i][j] += vk * e[i][j];
                }
            }
        }
        c
    }
}

/// Layout of the full parameter vector: centre, the free directions of `C`,
/// log sigma, the PSF anisotropy when fitted, the active linear coefficients,
/// then the free radii.
struct Layout {
    c_basis: CBasis,
    /// Fit the PSF anisotropy (two more geometric parameters).
    aniso: bool,
    /// Number of free radii: 0, 1 (`r0` of a plain marker) or 3 (`r0..r2`).
    n_radii: usize,
    lin: &'static [usize],
}

impl Layout {
    fn new(c_basis: CBasis, fit_radii: bool, coded: bool, cubic: bool, aniso: bool) -> Self {
        Self {
            c_basis,
            aniso,
            n_radii: match (fit_radii, coded) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 3,
            },
            lin: if cubic { &LIN_CUBIC } else { &LIN_AFFINE },
        }
    }
    /// Index of log sigma (after the centre and `C`).
    fn sigma_index(&self) -> usize {
        2 + self.c_basis.n
    }
    /// Index of the first anisotropy parameter, when fitted.
    fn aniso_base(&self) -> usize {
        self.sigma_index() + 1
    }
    /// Index of the first linear coefficient (after the geometry).
    fn lin_base(&self) -> usize {
        self.aniso_base() + if self.aniso { N_ANISO } else { 0 }
    }
    fn radii_base(&self) -> usize {
        self.lin_base() + self.lin.len()
    }
    /// The parameters whose sampling covariance is reported (see
    /// [`sandwich_covariance`]): the centre, log sigma, and the anisotropy
    /// when fitted. Returns the indices and their count.
    fn reported(&self) -> ([usize; N_REPORTED], usize) {
        let s = self.sigma_index();
        if self.aniso {
            ([0, 1, s, s + 1, s + 2], N_REPORTED)
        } else {
            ([0, 1, s, 0, 0], 3)
        }
    }
    fn n(&self) -> usize {
        self.radii_base() + self.n_radii
    }
    fn pack(&self, prm: &Params) -> DVector<f64> {
        let mut v = DVector::zeros(self.n());
        v[0] = prm.p[0];
        v[1] = prm.p[1];
        for k in 0..self.c_basis.n {
            v[2 + k] = self.c_basis.coords(&prm.c, k);
        }
        v[self.sigma_index()] = prm.log_sigma;
        if self.aniso {
            v[self.aniso_base()] = prm.aniso[0];
            v[self.aniso_base() + 1] = prm.aniso[1];
        }
        for (k, &li) in self.lin.iter().enumerate() {
            v[self.lin_base() + k] = prm.lin[li];
        }
        for k in 0..self.n_radii {
            v[self.radii_base() + k] = prm.radii[k];
        }
        v
    }
    fn unpack(&self, v: &DVector<f64>, template: &Params) -> Params {
        let mut prm = *template;
        prm.p = [v[0], v[1]];
        prm.c = self.c_basis.matrix(&v.as_slice()[2..2 + self.c_basis.n]);
        prm.log_sigma = v[self.sigma_index()];
        if self.aniso {
            // Keep the PSF covariance positive definite (axis ratio ≤ 4.4).
            let a = [v[self.aniso_base()], v[self.aniso_base() + 1]];
            let r = a[0].hypot(a[1]);
            let k = if r > MAX_ANISO { MAX_ANISO / r } else { 1.0 };
            prm.aniso = [k * a[0], k * a[1]];
        }
        for (k, &li) in self.lin.iter().enumerate() {
            prm.lin[li] = v[self.lin_base() + k];
        }
        for k in 0..self.n_radii {
            prm.radii[k] = v[self.radii_base() + k];
        }
        prm
    }
}

/// Maximum parameter count (geometry with anisotropy, photometry, three free
/// radii).
const N_MAX: usize = N_GEOM + N_ANISO + N_LIN + 3;

/// Residual and Jacobian row (`d model / d params`, active entries first) of
/// one pixel.
fn pixel_row(
    pat: &PatternAt<'_>,
    px: &PatchPixel,
    layout: &Layout,
    row: &mut [f64; N_MAX],
) -> Option<f64> {
    let prm = pat.prm;
    let pe = pat.eval(px.x)?;
    let (value, a) = photometry(&prm.lin, px.xi, pe.p);
    let c = &pe.dy_dd;
    let gy = pe.grad_y;
    let dx = [px.x[0] - prm.p[0], px.x[1] - prm.p[1]];
    // dy/dp = -dy/dd  =>  dI/dp = A * (dy/dd)^T grad_y.
    row[0] = a * (c[0][0] * gy[0] + c[1][0] * gy[1]);
    row[1] = a * (c[0][1] * gy[0] + c[1][1] * gy[1]);
    // dy_i/dC_ij = dx_j, projected on the free directions of C.
    let d_c = [
        [-a * gy[0] * dx[0], -a * gy[0] * dx[1]],
        [-a * gy[1] * dx[0], -a * gy[1] * dx[1]],
    ];
    for k in 0..layout.c_basis.n {
        row[2 + k] = layout.c_basis.coords(&d_c, k);
    }
    row[layout.sigma_index()] = -a * pe.dlog_sigma;
    if layout.aniso {
        row[layout.aniso_base()] = -a * pe.d_aniso[0];
        row[layout.aniso_base() + 1] = -a * pe.d_aniso[1];
    }
    let full = lin_row(px.xi, pe.p);
    let lin_base = layout.lin_base();
    for (k, &li) in layout.lin.iter().enumerate() {
        row[lin_base + k] = full[li];
    }
    let base = layout.radii_base();
    for k in 0..layout.n_radii {
        row[base + k] = -a * pe.d_radii[k];
    }
    Some(px.value - value)
}

/// Huber loss of a residual.
#[inline]
fn huber_cost(r: f64, k_huber: f64) -> f64 {
    let ar = r.abs();
    if ar <= k_huber {
        0.5 * r * r
    } else {
        k_huber * (ar - 0.5 * k_huber)
    }
}

/// Huber IRLS weight of a residual.
#[inline]
fn huber_weight(r: f64, k_huber: f64) -> f64 {
    let ar = r.abs();
    if ar <= k_huber { 1.0 } else { k_huber / ar }
}

/// The model's residuals and Jacobian over the patch at one parameter point,
/// and the robust normal equations at one residual scale.
///
/// The rows are kept, so a new scale re-weights them ([`Self::weigh`])
/// without evaluating the model again, and the covariance reads them; the
/// buffers are reused from one evaluation to the next.
struct Accumulated {
    residuals: Vec<f64>,
    /// Jacobian rows, `n` per pixel in patch order.
    rows: Vec<f64>,
    /// `J^T W J` (no noise scaling).
    jtwj: DMatrix<f64>,
    /// `J^T W r`.
    jtwr: DVector<f64>,
    /// `sum huber(r)` at the scale used for the weights.
    robust_cost: f64,
    /// `sum w r^2` and `sum w`, for the residual variance.
    wrss: f64,
    wsum: f64,
}

impl Accumulated {
    fn new() -> Self {
        Self {
            residuals: Vec::new(),
            rows: Vec::new(),
            jtwj: DMatrix::zeros(0, 0),
            jtwr: DVector::zeros(0),
            robust_cost: 0.0,
            wrss: 0.0,
            wsum: 0.0,
        }
    }

    /// Evaluate the model over the patch at `prm` (residuals and Jacobian
    /// rows; the normal equations are left to [`Self::weigh`]); `None` where
    /// the map is degenerate.
    fn evaluate(
        &mut self,
        model: &Model,
        pixels: &[PatchPixel],
        prm: &Params,
        layout: &Layout,
    ) -> Option<()> {
        let n = layout.n();
        self.residuals.clear();
        self.rows.clear();
        let mut row = [0.0f64; N_MAX];
        let pat = model.at(prm);
        for px in pixels {
            self.residuals.push(pixel_row(&pat, px, layout, &mut row)?);
            self.rows.extend_from_slice(&row[..n]);
        }
        Some(())
    }

    /// The Huber-weighted normal equations of the stored rows at `scale`.
    fn weigh(&mut self, n: usize, scale: f64) {
        let k_huber = HUBER_K * scale;
        let mut normal = NormalEquations::new(n);
        let (mut robust_cost, mut wrss, mut wsum) = (0.0, 0.0, 0.0);
        let mut row = [0.0f64; N_MAX];
        for (&r, jac) in self.residuals.iter().zip(self.rows.chunks_exact(n)) {
            let w = huber_weight(r, k_huber);
            robust_cost += huber_cost(r, k_huber);
            wrss += w * r * r;
            wsum += w;
            row[..n].copy_from_slice(jac);
            normal.add(&row, w, r);
        }
        (self.jtwj, self.jtwr) = normal.finish();
        self.robust_cost = robust_cost;
        self.wrss = wrss;
        self.wsum = wsum;
    }

    /// Residual and Jacobian row of patch pixel `k`.
    fn pixel(&self, k: usize, n: usize) -> (f64, &[f64]) {
        (self.residuals[k], &self.rows[k * n..(k + 1) * n])
    }
}

/// Lane width of the tiles of [`NormalEquations`].
const LANES: usize = 8;
/// [`N_MAX`] rounded up to whole tiles.
const N_PAD: usize = N_MAX.div_ceil(LANES) * LANES;
/// Pixels whose rows are buffered before they are added to the sums.
const ROW_BLOCK: usize = 8;

/// `J^T W J` (lower triangle) and `J^T W r`, summed pixel by pixel.
///
/// Rows are buffered [`ROW_BLOCK`] at a time and added tile by tile, each
/// tile of `J^T W J` held in registers across the block instead of being
/// loaded and stored for every pixel. Every entry still receives the same
/// products in pixel order, so the sums are those of the plain rank-1
/// updates to the bit.
struct NormalEquations {
    n: usize,
    /// Rows `i`, columns `j <= i` hold the sums; the rest of each tile is
    /// scratch.
    h: [[f64; N_PAD]; N_MAX],
    g: [f64; N_MAX],
    /// `w row_i` and `row_j` of the buffered pixels.
    w_rows: [[f64; N_PAD]; ROW_BLOCK],
    rows: [[f64; N_PAD]; ROW_BLOCK],
    buffered: usize,
}

impl NormalEquations {
    fn new(n: usize) -> Self {
        Self {
            n,
            h: [[0.0; N_PAD]; N_MAX],
            g: [0.0; N_MAX],
            w_rows: [[0.0; N_PAD]; ROW_BLOCK],
            rows: [[0.0; N_PAD]; ROW_BLOCK],
            buffered: 0,
        }
    }

    /// Add one pixel: Jacobian row `row` (first `n` entries), weight `w`,
    /// residual `r`.
    #[inline]
    fn add(&mut self, row: &[f64; N_MAX], w: f64, r: f64) {
        let n = self.n;
        let b = self.buffered;
        for i in 0..n {
            let wi = w * row[i];
            self.g[i] += wi * r;
            self.w_rows[b][i] = wi;
        }
        self.rows[b][..n].copy_from_slice(&row[..n]);
        self.buffered += 1;
        if self.buffered == ROW_BLOCK {
            self.flush();
        }
    }

    /// Add the buffered rows to the sums.
    fn flush(&mut self) {
        let (n, nb) = (self.n, self.buffered);
        for i in 0..n {
            // Tiles covering columns 0..=i.
            for j0 in (0..=i).step_by(LANES) {
                let mut acc: [f64; LANES] = self.h[i][j0..j0 + LANES].try_into().unwrap();
                for p in 0..nb {
                    let wi = self.w_rows[p][i];
                    let rj = &self.rows[p][j0..j0 + LANES];
                    for l in 0..LANES {
                        acc[l] += wi * rj[l];
                    }
                }
                self.h[i][j0..j0 + LANES].copy_from_slice(&acc);
            }
        }
        self.buffered = 0;
    }

    /// `J^T W J` (symmetric) and `J^T W r`.
    fn finish(mut self) -> (DMatrix<f64>, DVector<f64>) {
        self.flush();
        let (n, h, g) = (self.n, &self.h, &self.g);
        (
            DMatrix::from_fn(n, n, |i, j| if j <= i { h[i][j] } else { h[j][i] }),
            DVector::from_fn(n, |i, _| g[i]),
        )
    }
}

/// The robust cost `sum huber(r)` of [`Accumulated::evaluate`] (to the bit), from the
/// model value alone: what a Levenberg–Marquardt trial step needs to be
/// accepted or rejected. Not used by the solver: a value-only pass costs
/// 0.31–0.58 of a full one (`value_pass_cost_ratio`), more than the share of
/// trial steps that are rejected (about 0.3), so evaluating trials value
/// first and the Jacobian only on acceptance would be slower.
#[cfg(test)]
fn robust_cost(model: &Model, pixels: &[PatchPixel], prm: &Params, scale: f64) -> Option<f64> {
    let k_huber = HUBER_K * scale;
    let pat = model.at(prm);
    let mut cost = 0.0;
    for px in pixels {
        let (value, _) = photometry(&prm.lin, px.xi, pat.value(px.x)?);
        cost += huber_cost(px.value - value, k_huber);
    }
    Some(cost)
}

fn median_abs(v: &[f64]) -> f64 {
    let mut a: Vec<f64> = v.iter().map(|x| x.abs()).collect();
    if a.is_empty() {
        return 0.0;
    }
    let mid = a.len() / 2;
    a.select_nth_unstable_by(mid, |x, y| x.total_cmp(y));
    a[mid]
}

/// Prior information (diagonal) and mean for the regularized parameters.
fn prior_terms(layout: &Layout, prior: &Params) -> (DVector<f64>, DVector<f64>) {
    let n = layout.n();
    let mut info = DVector::zeros(n);
    let mean = layout.pack(prior);
    let ic = 1.0 / (C_PRIOR_SIGMA * C_PRIOR_SIGMA);
    // Isotropic in the entries of C, so the same in any orthonormal basis.
    for k in 0..layout.c_basis.n {
        info[2 + k] = ic;
    }
    if layout.aniso {
        let ia = 1.0 / (ANISO_PRIOR_SIGMA * ANISO_PRIOR_SIGMA);
        info[layout.aniso_base()] = ia;
        info[layout.aniso_base() + 1] = ia;
    }
    let sigma_r = RADIUS_PRIOR_SIGMA_REL * prior.radii[3];
    let ir = 1.0 / (sigma_r * sigma_r);
    for k in 0..layout.n_radii {
        info[layout.radii_base() + k] = ir;
    }
    (info, mean)
}

/// Solve the linear photometric parameters for a fixed geometry by least
/// squares; returns the parameters with the solution and the residual sum of
/// squares.
fn solve_linear(
    model: &Model,
    pixels: &[PatchPixel],
    prm: &Params,
    layout: &Layout,
) -> Option<(Params, f64)> {
    // The normal equations of the active coefficients only.
    let active = layout.lin;
    let mut normal = NormalEquations::new(active.len());
    let mut row = [0.0f64; N_MAX];
    let mut btb = 0.0;
    let pat = model.at(prm);
    for px in pixels {
        let full = lin_row(px.xi, pat.value(px.x)?);
        for (r, &k) in row.iter_mut().zip(active) {
            *r = full[k];
        }
        normal.add(&row, 1.0, px.value);
        btb += px.value * px.value;
    }
    let (ata_active, atb_active) = normal.finish();
    // Inactive coefficients are pinned to zero.
    let mut ata = nalgebra::SMatrix::<f64, N_LIN, N_LIN>::identity();
    let mut atb = nalgebra::SVector::<f64, N_LIN>::zeros();
    for (a, &ka) in active.iter().enumerate() {
        atb[ka] = atb_active[a];
        for (b, &kb) in active.iter().enumerate() {
            ata[(ka, kb)] = ata_active[(a, b)];
        }
    }
    let sol = ata.cholesky()?.solve(&atb);
    let mut out = *prm;
    for k in 0..N_LIN {
        out.lin[k] = sol[k];
    }
    Some((out, btb - sol.dot(&atb)))
}

/// The fixed parts of one marker's fit.
struct Fitting {
    model: Model,
    pixels: Vec<PatchPixel>,
    layout: Layout,
    prior_info: DVector<f64>,
    prior_mean: DVector<f64>,
}

/// Optimizer state at an accepted point.
struct Solution {
    prm: Params,
    acc: Accumulated,
    /// Robust residual scale the final weights use.
    scale: f64,
    iterations: usize,
    converged: bool,
}

impl Fitting {
    /// Evaluate the model at `prm` into `acc`.
    fn evaluate(&self, acc: &mut Accumulated, prm: &Params) -> Result<(), PhotometricFailure> {
        acc.evaluate(&self.model, &self.pixels, prm, &self.layout)
            .ok_or(PhotometricFailure::DegenerateMap)
    }

    /// Evaluate the model at `prm` into `acc` and its normal equations at
    /// `scale`.
    fn accumulate(
        &self,
        acc: &mut Accumulated,
        prm: &Params,
        scale: f64,
    ) -> Result<(), PhotometricFailure> {
        self.evaluate(acc, prm)?;
        acc.weigh(self.layout.n(), scale);
        Ok(())
    }

    fn prior_cost(&self, v: &DVector<f64>) -> f64 {
        0.5 * (v - &self.prior_mean)
            .iter()
            .zip(self.prior_info.iter())
            .map(|(d, w)| d * d * w)
            .sum::<f64>()
    }

    /// Blur and photometry from a coarse search over sigma with the geometry
    /// at the seed (the linear parameters are solved exactly per sigma).
    fn initial_params(&self, seed: &Params) -> Result<Params, PhotometricFailure> {
        let mut best: Option<(Params, f64)> = None;
        for s in SIGMA_GRID {
            let trial = Params {
                log_sigma: s.ln(),
                ..*seed
            };
            if let Some((prm, cost)) = solve_linear(&self.model, &self.pixels, &trial, &self.layout)
                && best.as_ref().is_none_or(|b| cost < b.1)
            {
                best = Some((prm, cost));
            }
        }
        best.map(|b| b.0).ok_or(PhotometricFailure::SingularSystem)
    }

    /// Levenberg–Marquardt on the Huber-weighted, prior-regularized cost. The
    /// robust scale is re-estimated during the first iterations only, so the
    /// cost stays comparable between accepted steps afterwards.
    fn solve(
        &self,
        mut prm: Params,
        max_iterations: usize,
    ) -> Result<Solution, PhotometricFailure> {
        let n = self.layout.n();
        let mut acc = Accumulated::new();
        self.evaluate(&mut acc, &prm)?;
        let mut scale = (MAD_TO_SIGMA * median_abs(&acc.residuals)).max(0.5);
        acc.weigh(n, scale);
        // The trial point's evaluation; swapped with `acc` on acceptance.
        let mut trial = Accumulated::new();
        let mut x = self.layout.pack(&prm);
        let mut cost = acc.robust_cost / (scale * scale) + self.prior_cost(&x);
        let mut lambda = 1e-3;
        let mut iterations = 0;
        let mut converged = false;
        while iterations < max_iterations {
            iterations += 1;
            // (J^T W J / s^2 + P) dx = J^T W r / s^2 - P (x - m).
            let inv_s2 = 1.0 / (scale * scale);
            let mut hmat = &acc.jtwj * inv_s2;
            let mut grad = &acc.jtwr * inv_s2;
            for k in 0..n {
                hmat[(k, k)] += self.prior_info[k];
                grad[k] -= self.prior_info[k] * (x[k] - self.prior_mean[k]);
            }
            let mut accepted = false;
            for _ in 0..8 {
                let mut damped = hmat.clone();
                for k in 0..n {
                    damped[(k, k)] += lambda * hmat[(k, k)].max(1e-12);
                }
                let Some(chol) = damped.cholesky() else {
                    lambda *= 10.0;
                    continue;
                };
                let delta = chol.solve(&grad);
                let x_new = &x + &delta;
                let prm_new = self.layout.unpack(&x_new, &prm);
                if self.accumulate(&mut trial, &prm_new, scale).is_err() {
                    lambda *= 10.0;
                    continue;
                }
                let cost_new = trial.robust_cost * inv_s2 + self.prior_cost(&x_new);
                if cost_new.is_finite() && cost_new <= cost {
                    converged = delta[0].abs().max(delta[1].abs()) < 1e-4
                        && delta[self.layout.sigma_index()].abs() < 1e-4
                        && (cost - cost_new) <= 1e-9 * cost.max(1.0);
                    x = x_new;
                    prm = prm_new;
                    std::mem::swap(&mut acc, &mut trial);
                    cost = cost_new;
                    lambda = (lambda * 0.3).max(1e-7);
                    accepted = true;
                    break;
                }
                lambda *= 10.0;
            }
            if !accepted {
                // No downhill step: at a minimum to numerical precision.
                converged = true;
            }
            let new_scale = (MAD_TO_SIGMA * median_abs(&acc.residuals)).max(0.5);
            if iterations <= SCALE_UPDATE_ITERATIONS && (new_scale - scale).abs() > 0.02 * scale {
                scale = new_scale;
                acc.weigh(n, scale);
                cost = acc.robust_cost / (scale * scale) + self.prior_cost(&x);
                converged = false;
            }
            if converged {
                break;
            }
        }
        Ok(Solution {
            prm,
            acc,
            scale,
            iterations,
            converged,
        })
    }
}

impl PhotometricFit {
    /// Reported centre standard deviation over the one white residuals would
    /// give (`sqrt` of the covariance trace ratio).
    pub(crate) fn covariance_inflation(&self) -> Option<f64> {
        let trace = |c: &[[f64; 2]; 2]| c[0][0] + c[1][1];
        let inflation = (trace(&self.center_cov) / trace(&self.center_cov_white)).sqrt();
        inflation.is_finite().then_some(inflation)
    }
}

impl Fitting {
    /// The model, patch and parameter layout of a problem, with the seed
    /// parameters and the masked fraction of the patch.
    fn new(problem: &PhotometricProblem<'_>) -> Result<(Self, Params, f64), PhotometricFailure> {
        let model = build_model(problem).ok_or(PhotometricFailure::DegenerateMap)?;
        let (pixels, masked_fraction) = collect_patch(problem, &model);
        let c_basis = match problem.codeword {
            Some(_) => CBasis::full(),
            None => CBasis::without_rotation(local_jacobian(&problem.local_map))
                .ok_or(PhotometricFailure::DegenerateMap)?,
        };
        let layout = Layout::new(
            c_basis,
            problem.fit_radii,
            problem.codeword.is_some(),
            problem.cubic_background,
            problem.anisotropic_blur,
        );
        if pixels.len() < 4 * layout.n() + 32 {
            return Err(PhotometricFailure::InsufficientPixels);
        }
        let seed = Params {
            p: problem.center_seed,
            c: [[1.0, 0.0], [0.0, 1.0]],
            log_sigma: 0.0,
            aniso: [0.0; 2],
            lin: [0.0; N_LIN],
            radii: problem.radii,
        };
        let (prior_info, prior_mean) = prior_terms(&layout, &seed);
        Ok((
            Self {
                model,
                pixels,
                layout,
                prior_info,
                prior_mean,
            },
            seed,
            masked_fraction,
        ))
    }
}

/// Fit one marker.
pub(crate) fn fit_marker(
    problem: &PhotometricProblem<'_>,
) -> Result<PhotometricFit, PhotometricFailure> {
    let (fitting, seed, masked_fraction) = Fitting::new(problem)?;
    let start = fitting.initial_params(&seed)?;
    let sol = fitting.solve(start, problem.max_iterations)?;
    let sigma = sol.prm.log_sigma.exp();
    let uncertainty = FitUncertainty::estimate(&fitting, &sol, sigma)?;
    Ok(PhotometricFit {
        center: sol.prm.p,
        center_cov: uncertainty.center,
        center_cov_white: uncertainty.center_white,
        residual_acf: uncertainty.residual_acf,
        blur: BlurEstimate {
            sigma_px: sigma,
            anisotropy: sol.prm.aniso,
            cov: uncertainty.blur,
        },
        #[cfg(any(test, feature = "study"))]
        blur_cov_white: uncertainty.blur_white,
        contrast: sol.prm.lin[CONTRAST],
        residual_sigma: uncertainty.residual_sigma,
        n_pixels: fitting.pixels.len(),
        masked_fraction,
        iterations: sol.iterations,
        converged: sol.converged,
        radii: sol.prm.radii,
        #[cfg(feature = "study")]
        params: sol.prm,
    })
}

#[cfg(feature = "study")]
mod moment;
#[cfg(feature = "study")]
pub(crate) use moment::ink_moment_center;

#[cfg(feature = "study")]
mod residuals;
#[cfg(feature = "study")]
pub use residuals::PhotometricResidualSample;
#[cfg(feature = "study")]
pub(crate) use residuals::residual_samples;

#[cfg(any(test, feature = "study"))]
pub(crate) mod fixtures;

#[cfg(test)]
mod tests {
    use super::fixtures::{SyntheticFit, *};
    use super::*;

    #[test]
    fn coded_blur_and_radius_derivatives_match_finite_differences() {
        let scene = SyntheticFit::new(true, 2.0, true, false, 1.1);
        let (fit, mut prm, _) = Fitting::new(&scene.problem()).unwrap();
        prm.log_sigma = 2.0_f64.ln();
        prm.aniso = [0.35, -0.27];
        let h = 1e-5;
        let pat = fit.model.at(&prm);
        for px in fit.pixels.iter().step_by(7) {
            let eval = pat.eval(px.x).unwrap();
            let check = |analytic: f64, perturb: &dyn Fn(&mut Params, f64)| {
                let value = |d| {
                    let mut trial = prm;
                    perturb(&mut trial, d);
                    fit.model.at(&trial).value(px.x).unwrap()
                };
                let numeric = (value(h) - value(-h)) / (2.0 * h);
                assert!(
                    (analytic - numeric).abs() < 2e-5,
                    "{analytic} vs {numeric} at {:?}",
                    px.x
                );
            };
            check(eval.dlog_sigma, &|p, d| p.log_sigma += d);
            for k in 0..2 {
                check(eval.d_aniso[k], &|p, d| p.aniso[k] += d);
            }
            for k in 0..3 {
                check(eval.d_radii[k], &|p, d| p.radii[k] += d);
            }
        }
    }

    /// Through a bend several times a strong lens's (2 px at the marker's
    /// edge), the Jacobian in the centre and in `C` is as close to finite
    /// differences as without one: the local map's own change across the
    /// blurred edge is left out either way (1 % in the centre, 7 % in `C`).
    /// Without `R'` the centre's would be 10 % off.
    #[test]
    fn centre_derivatives_include_the_lens_remainder() {
        let scene = SyntheticFit::new(true, 1.5, false, false, 1.1);
        let mut problem = scene.problem();
        problem.remainder = Some(strong_bend());
        let (fit, mut prm, _) = Fitting::new(&problem).unwrap();
        prm.p = [prm.p[0] - 0.5, prm.p[1] + 0.4];
        prm.c = [[1.01, 0.02], [-0.01, 0.98]];
        prm.log_sigma = 1.5_f64.ln();
        prm.lin[CONTRAST] = 1.0;
        let at = |prm: &Params, px: &PatchPixel| {
            let mut row = [0.0; N_MAX];
            let residual = pixel_row(&fit.model.at(prm), px, &fit.layout, &mut row).unwrap();
            (px.value - residual, row)
        };
        let h = 1e-5;
        let v = fit.layout.pack(&prm);
        for (k, limit) in [0.02, 0.02, 0.1, 0.1, 0.1, 0.1].into_iter().enumerate() {
            let shifted = |by: f64| {
                let mut v = v.clone();
                v[k] += by;
                fit.layout.unpack(&v, &prm)
            };
            let (ahead, behind) = (shifted(h), shifted(-h));
            let (mut error, mut total) = (0.0, 0.0);
            for px in &fit.pixels {
                let fd = (at(&ahead, px).0 - at(&behind, px).0) / (2.0 * h);
                error += (at(&prm, px).1[k] - fd).powi(2);
                total += fd * fd;
            }
            let relative = (error / total).sqrt();
            assert!(relative < limit, "parameter {k}: {relative}");
        }
        // The blur across an edge is scaled by the same dy/dd.
        let d = [11.0, -7.0];
        let (_, dy_dd) = fit.model.pre_image(&prm.c, d);
        for j in 0..2 {
            let shifted = |by: f64| {
                let mut d = d;
                d[j] += by;
                fit.model.pre_image(&prm.c, d).0
            };
            let (ahead, behind) = (shifted(h), shifted(-h));
            for i in 0..2 {
                let fd = (ahead[i] - behind[i]) / (2.0 * h);
                assert!((dy_dd[i][j] - fd).abs() < 1e-8, "{dy_dd:?}");
            }
        }
    }

    #[test]
    fn step_curved_derivatives_match_finite_differences() {
        let h = 1e-6;
        for &(d, sigma, radius) in &[
            (0.3, 1.5, 4.0),
            (-1.2, 2.0, 6.0),
            (0.0, 3.0, 4.0),
            (2.5, 1.0, 20.0),
            (-0.4, 0.8, f64::INFINITY),
        ] {
            let step = |d: f64, sigma: f64, radius: f64| {
                step_curved::<true>(d, sigma, 1.0 / sigma, 1.0 / radius)
            };
            let s = step(d, sigma, radius);
            let central = |f: &dyn Fn(f64) -> f64| (f(h) - f(-h)) / (2.0 * h);
            let fd_d = central(&|e| step(d + e, sigma, radius).value);
            let fd_ls = central(&|e| step(d, sigma * e.exp(), radius).value);
            assert!((s.slope - fd_d).abs() < 1e-6, "slope {} vs {fd_d}", s.slope);
            assert!(
                (s.dlog_sigma - fd_ls).abs() < 1e-6,
                "dlog_sigma {} vs {fd_ls}",
                s.dlog_sigma
            );
            if radius.is_finite() {
                let fd_r = central(&|e| step(d, sigma, radius + e).value);
                assert!(
                    (s.dradius - fd_r).abs() < 1e-6,
                    "dradius {} vs {fd_r}",
                    s.dradius
                );
            }
        }
    }

    /// The comparison-based sector lookup is the `atan2` one wherever a point
    /// is not within rounding of a sector boundary.
    #[test]
    fn sector_lookup_matches_atan2() {
        use rand::{RngExt, SeedableRng};
        let code = CodeBand::new(CODEWORD);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let tau = 2.0 * std::f64::consts::PI;
        for _ in 0..200_000 {
            let u: [f64; 2] = [rng.random_range(-6.0..6.0), rng.random_range(-6.0..6.0)];
            let pos = (u[1].atan2(u[0]) + std::f64::consts::PI) / tau * CODE_SECTORS as f64;
            if (pos - pos.round()).abs() < 1e-9 {
                continue;
            }
            let want = (pos.floor() as isize).rem_euclid(CODE_SECTORS as isize) as usize;
            assert_eq!(code.sector(u), want, "{u:?}");
        }
        // Points on the boundary rays themselves, slightly off.
        for s in 0..CODE_SECTORS {
            let a = -std::f64::consts::PI + (s as f64 + 0.5) * tau / CODE_SECTORS as f64;
            assert_eq!(code.sector([4.0 * a.cos(), 4.0 * a.sin()]), s);
        }
    }

    /// The value-only pattern is the full one's value to the bit, and the
    /// value-only robust cost is the normal equations' one.
    #[test]
    fn value_only_pattern_matches_the_full_one() {
        for (coded, blur, fit_radii) in [(true, 1.0, true), (true, 3.0, false), (false, 2.0, true)]
        {
            let scene = SyntheticFit::new(coded, blur, fit_radii, false, 1.1);
            let pb = scene.problem();
            let (f, seed, _) = Fitting::new(&pb).unwrap();
            let prm = f.initial_params(&seed).unwrap();
            let pat = f.model.at(&prm);
            for px in &f.pixels {
                assert_eq!(
                    pat.value(px.x).map(f64::to_bits),
                    pat.eval(px.x).map(|e| e.p.to_bits())
                );
            }
            let mut acc = Accumulated::new();
            f.accumulate(&mut acc, &prm, 1.7).unwrap();
            let cost = robust_cost(&f.model, &f.pixels, &prm, 1.7).unwrap();
            assert_eq!(cost.to_bits(), acc.robust_cost.to_bits());
        }
    }

    #[test]
    fn norm_cdf_matches_reference_values() {
        for (z, want) in [
            (0.0, 0.5),
            (1.0, 0.841_344_746_068_543),
            (-2.0, 0.022_750_131_948_179),
            (3.0, 0.998_650_101_968_37),
        ] {
            let (cdf, pdf) = norm_cdf_pdf(z);
            assert!((cdf - want).abs() < 2e-7, "Phi({z})");
            let want_pdf = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            assert!((pdf - want_pdf).abs() < 1e-15, "phi({z})");
        }
    }

    #[test]
    fn noiseless_fit_recovers_the_true_center_across_blur() {
        let nbs = neighbors();
        for (blur, tilt) in [
            (0.8, 0.0),
            (1.5, 20.0),
            (3.0, 0.0),
            (3.0, 30.0),
            (4.0, 0.0),
            (4.0, 30.0),
        ] {
            let truth = [40.3, 39.6];
            let map = true_map(tilt, truth);
            for code in [Some(CODEWORD), Some(0u16), Some(0xFFFF), None] {
                let gray = render(&map, 80, blur, 0.0, 1, code);
                let seed = [truth[0] + 0.6, truth[1] - 0.4];
                let mut pb = problem(&gray, perturbed(&map), seed, &nbs);
                pb.codeword = code;
                if code.is_none() {
                    pb.radii = [RADII[0], RADII[3], RADII[3], RADII[3]];
                }
                let fit = fit_marker(&pb).unwrap();
                let err = (fit.center[0] - truth[0]).hypot(fit.center[1] - truth[1]);
                eprintln!(
                    "blur {blur} tilt {tilt} code {code:?}: err {err:.4} px, sigma {:.3}, iters {}, conv {}",
                    fit.blur.sigma_px, fit.iterations, fit.converged
                );
                assert!(err < 0.5, "blur {blur}: centre error {err} px");
                assert!((fit.blur.sigma_px - blur.max(0.3)).abs() < 0.25 * blur + 0.15);
            }
        }
    }

    /// A noise-free plain annulus rendered with exact geometry: free-radii
    /// fits recover its hole radius while the blur stays within 0.3 of it
    /// (the curved-edge model to second order, [`step_curved`]). Measured:
    /// within 0.11 % (the first-order edge: −0.31 % at 0.3, −1.2 % at 0.35);
    /// the render's supersampled coverage and sampled kernel alone leave
    /// ≈ 0.05 %.
    #[test]
    fn noiseless_free_radii_fit_recovers_the_hole_radius() {
        let nbs = neighbors();
        let truth = [40.3, 39.6];
        let map = true_map(0.0, truth);
        let j = local_jacobian(&map);
        let px_per_mm = (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs().sqrt();
        let r0_px = RADII[0] * px_per_mm;
        for ratio in [0.1, 0.2, 0.25, 0.3] {
            // The fitted sigma includes the pixel's area integration.
            let sigma = ratio * r0_px;
            let psf = (sigma * sigma - 1.0 / 12.0).sqrt();
            let gray = render(&map, 80, psf, 0.0, 1, None);
            let seed = [truth[0] + 0.3, truth[1] - 0.2];
            let mut pb = problem(&gray, perturbed(&map), seed, &nbs);
            pb.codeword = None;
            pb.radii = [RADII[0], RADII[3], RADII[3], RADII[3]];
            pb.fit_radii = true;
            pb.max_iterations = 200;
            let fit = fit_marker(&pb).unwrap();
            let err = fit.radii[0] / RADII[0] - 1.0;
            eprintln!(
                "sigma/r0 {ratio}: r0 {:+.3} %, sigma {:+.3} %, iterations {}, converged {}",
                100.0 * err,
                100.0 * (fit.blur.sigma_px / sigma - 1.0),
                fit.iterations,
                fit.converged
            );
            assert!(fit.converged, "sigma/r0 {ratio}: not converged");
            assert!(err.abs() <= 1.5e-3, "sigma/r0 {ratio}: r0 error {err}");
        }
    }

    /// A tilted plain annulus at every size from 20 to 111 px across: the
    /// fit converges within a few iterations and lands within the noise of
    /// the truth. Its rotation about the centre is fixed by the seed map
    /// (here 2° off); fitted freely, it is held only by the `C` prior, and
    /// the solver crept along it on large markers (10–17 iterations, 1 of 4
    /// fits not converging at 111 px and blur 5, centre errors 2–3× the
    /// noise).
    #[test]
    fn plain_marker_converges_at_every_size() {
        let nbs = neighbors();
        let plain = [RADII[0], RADII[3], RADII[3], RADII[3]];
        for (k, blur) in [
            (0.54f64, 0.8),
            (0.54, 2.0),
            (2.0, 3.0),
            (3.0, 1.5),
            (3.0, 4.0),
        ] {
            let size = (80.0 * k).ceil() as u32;
            let truth = [f64::from(size) / 2.0 + 0.3, f64::from(size) / 2.0 - 0.4];
            let map = magnified(&true_map(30.0, truth), k, truth);
            let rad = radiance(&map, size, blur, None);
            for seed in 0..3 {
                let gray = quantize(&rad, size, 2.0, 100 + seed);
                let seed_xy = [truth[0] + 0.6, truth[1] - 0.4];
                let mut pb = problem(&gray, perturbed(&map), seed_xy, &nbs);
                pb.codeword = None;
                pb.radii = plain;
                let fit = fit_marker(&pb).unwrap();
                let err = (fit.center[0] - truth[0]).hypot(fit.center[1] - truth[1]);
                let sd = (fit.center_cov[0][0] + fit.center_cov[1][1]).sqrt();
                let diameter = 2.0 * RADII[3] * 3.45 * k;
                eprintln!(
                    "diameter {diameter:.0} px blur {blur}: {} iterations, error {err:.4} px, sd {sd:.4} px",
                    fit.iterations
                );
                assert!(
                    fit.converged,
                    "{diameter:.0} px, blur {blur}: not converged"
                );
                assert!(
                    fit.iterations <= 10,
                    "{diameter:.0} px, blur {blur}: {} iterations",
                    fit.iterations
                );
                assert!(
                    err <= 4.0 * sd,
                    "{diameter:.0} px, blur {blur}: error {err} px, sd {sd} px"
                );
            }
        }
    }
}

#[cfg(test)]
mod monte_carlo {
    use super::fixtures::*;
    use super::*;
    use rand::{RngExt, SeedableRng};

    /// Radiance plus Gaussian noise of standard deviation `noise` whose
    /// spatial correlation is a Gaussian of `corr_px` (0 = white), quantized.
    pub(super) fn noisy(
        radiance: &[f64],
        size: u32,
        noise: f64,
        corr_px: f64,
        seed: u64,
    ) -> GrayImage {
        if corr_px <= 0.0 {
            return quantize(radiance, size, noise, seed);
        }
        let n = size as usize;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut field: Vec<f64> = (0..n * n)
            .map(|_| {
                let u1: f64 = rng.random_range(f64::EPSILON..1.0);
                let u2: f64 = rng.random_range(0.0..1.0);
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            })
            .collect();
        let r = (4.0 * corr_px).ceil() as i64;
        let k: Vec<f64> = (-r..=r)
            .map(|i| (-((i * i) as f64) / (2.0 * corr_px * corr_px)).exp())
            .collect();
        // A unit-variance field after the separable blur.
        let norm = k.iter().map(|v| v * v).sum::<f64>();
        for pass in 0..2 {
            let src = field.clone();
            for y in 0..n as i64 {
                for x in 0..n as i64 {
                    let mut acc = 0.0;
                    for (j, kv) in k.iter().enumerate() {
                        let o = j as i64 - r;
                        let (xx, yy) = if pass == 0 { (x + o, y) } else { (x, y + o) };
                        if (0..n as i64).contains(&xx) && (0..n as i64).contains(&yy) {
                            acc += kv * src[(yy * n as i64 + xx) as usize];
                        }
                    }
                    field[(y * n as i64 + x) as usize] = acc / norm.sqrt();
                }
            }
        }
        let mut img = GrayImage::new(size, size);
        for (i, v) in radiance.iter().enumerate() {
            let q = (v + noise * field[i]).round().clamp(0.0, 255.0);
            img.put_pixel((i % n) as u32, (i / n) as u32, image::Luma([q as u8]));
        }
        img
    }

    /// Reported over empirical standard deviation of repeated fits, for the
    /// white-residual and the correlated-residual covariance.
    #[derive(Debug, Clone, Copy)]
    struct Ratios {
        white: f64,
        corr: f64,
    }

    /// Monte-Carlo honesty of one fit configuration.
    struct MonteCarlo {
        /// Centre (pooled over both axes).
        center: Ratios,
        /// `sigma`, `a`, `b` of the PSF.
        blur: [Ratios; 3],
        /// Mean fitted sigma and anisotropy over the seeds, and their
        /// empirical standard deviations.
        blur_mean: [f64; 3],
        blur_sd: [f64; 3],
        /// Correlations of `(sigma, a)`, `(sigma, b)`, `(a, b)`: from the mean
        /// reported covariance, and empirical over the seeds.
        corr_reported: [f64; 3],
        corr_empirical: [f64; 3],
    }

    /// The `(sigma, a)`, `(sigma, b)`, `(a, b)` pairs.
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

    /// Repeated fits of one noise-free radiance under independent noise.
    fn monte_carlo(blur: f64, tilt: f64, code: Option<u16>, corr_px: f64) -> MonteCarlo {
        let nbs = neighbors();
        let truth = [40.3, 39.6];
        let map = true_map(tilt, truth);
        let rad = radiance(&map, 80, blur, code);
        let n = 120;
        let mut centers = Vec::with_capacity(n);
        let mut blurs: Vec<[f64; 3]> = Vec::with_capacity(n);
        let (mut tr_white, mut tr_corr) = (0.0, 0.0);
        let (mut var_white, mut var_corr) = ([0.0; 3], [0.0; 3]);
        let mut cov_sum = [[0.0; 3]; 3];
        for seed in 0..n as u64 {
            let gray = noisy(&rad, 80, 2.0, corr_px, 1000 + seed);
            let mut pb = problem(&gray, perturbed(&map), [40.8, 39.2], &nbs);
            pb.codeword = code;
            if code.is_none() {
                pb.radii = [RADII[0], RADII[3], RADII[3], RADII[3]];
            }
            let fit = fit_marker(&pb).unwrap();
            centers.push(fit.center);
            tr_white += fit.center_cov_white[0][0] + fit.center_cov_white[1][1];
            tr_corr += fit.center_cov[0][0] + fit.center_cov[1][1];
            let b = &fit.blur;
            blurs.push([b.sigma_px, b.anisotropy[0], b.anisotropy[1]]);
            for k in 0..3 {
                var_white[k] += fit.blur_cov_white[k][k];
                var_corr[k] += b.cov[k][k];
                for l in 0..3 {
                    cov_sum[k][l] += b.cov[k][l];
                }
            }
        }
        let mean = |f: &dyn Fn(usize) -> f64| (0..n).map(f).sum::<f64>() / n as f64;
        let var = |f: &dyn Fn(usize) -> f64| {
            let m = mean(f);
            (0..n).map(|i| (f(i) - m).powi(2)).sum::<f64>() / (n - 1) as f64
        };
        let m = [mean(&|i| centers[i][0]), mean(&|i| centers[i][1])];
        let emp_tr = var(&|i| centers[i][0]) + var(&|i| centers[i][1]);
        let bias = (m[0] - truth[0]).hypot(m[1] - truth[1]);
        let ratio = |reported: f64, empirical: f64| (reported / n as f64 / empirical).sqrt();
        let center = Ratios {
            white: ratio(tr_white, emp_tr),
            corr: ratio(tr_corr, emp_tr),
        };
        let blur_mean: [f64; 3] = std::array::from_fn(|k| mean(&|i| blurs[i][k]));
        let blur_var: [f64; 3] = std::array::from_fn(|k| var(&|i| blurs[i][k]));
        let blur_ratios: [Ratios; 3] = std::array::from_fn(|k| Ratios {
            white: ratio(var_white[k], blur_var[k]),
            corr: ratio(var_corr[k], blur_var[k]),
        });
        // The renderer integrates over the pixel (a box, variance 1/12 per
        // axis) before the Gaussian blur.
        let effective = (blur * blur + 1.0 / 12.0).sqrt();
        eprintln!(
            "blur {blur} tilt {tilt} code {:?} noise corr {corr_px}: centre bias {bias:.4} px, empirical rms {:.4} px, reported/empirical white {:.3} correlated {:.3}",
            code.is_some(),
            emp_tr.sqrt(),
            center.white,
            center.corr
        );
        eprintln!(
            "    sigma mean {:.4} (effective {effective:.4}, bias {:+.4}) sd {:.4} ratio white {:.3} corr {:.3} | a mean {:+.4} sd {:.4} ratio {:.3} {:.3} | b mean {:+.4} sd {:.4} ratio {:.3} {:.3}",
            blur_mean[0],
            blur_mean[0] - effective,
            blur_var[0].sqrt(),
            blur_ratios[0].white,
            blur_ratios[0].corr,
            blur_mean[1],
            blur_var[1].sqrt(),
            blur_ratios[1].white,
            blur_ratios[1].corr,
            blur_mean[2],
            blur_var[2].sqrt(),
            blur_ratios[2].white,
            blur_ratios[2].corr,
        );
        let corr_reported =
            PAIRS.map(|(k, l)| cov_sum[k][l] / (cov_sum[k][k] * cov_sum[l][l]).sqrt());
        let corr_empirical = PAIRS.map(|(k, l)| {
            let (mk, ml) = (blur_mean[k], blur_mean[l]);
            let c = (0..n)
                .map(|i| (blurs[i][k] - mk) * (blurs[i][l] - ml))
                .sum::<f64>()
                / (n - 1) as f64;
            c / (blur_var[k] * blur_var[l]).sqrt()
        });
        MonteCarlo {
            center,
            blur: blur_ratios,
            blur_mean,
            blur_sd: blur_var.map(f64::sqrt),
            corr_reported,
            corr_empirical,
        }
    }

    /// With white noise (σ = 2 grey levels, 40 levels of contrast) both
    /// covariances match the scatter of repeated fits, for the centre and for
    /// the PSF `(sigma, a, b)`.
    #[test]
    fn reported_covariance_matches_monte_carlo_scatter() {
        for (blur, tilt, code) in [
            (1.0, 10.0, Some(CODEWORD)),
            (3.0, 30.0, Some(CODEWORD)),
            (1.5, 20.0, None),
        ] {
            let mc = monte_carlo(blur, tilt, code, 0.0);
            for (name, r) in [("centre", mc.center)]
                .into_iter()
                .chain(["sigma", "a", "b"].into_iter().zip(mc.blur))
            {
                for ratio in [r.white, r.corr] {
                    assert!(
                        (0.8..=1.25).contains(&ratio),
                        "blur {blur}: {name} sd ratio {ratio}"
                    );
                }
            }
        }
    }

    /// Spatially correlated noise: the white-residual covariance is
    /// overconfident; the correlated-residual one is not (centre and PSF).
    #[test]
    fn correlated_noise_covariance_matches_monte_carlo_scatter() {
        for (blur, tilt, code) in [(1.5, 20.0, Some(CODEWORD)), (1.5, 20.0, None)] {
            let mc = monte_carlo(blur, tilt, code, 1.0);
            for (name, r) in [("centre", mc.center)]
                .into_iter()
                .chain(["sigma", "a", "b"].into_iter().zip(mc.blur))
            {
                assert!(
                    r.white < 0.8,
                    "{name}: white covariance should be overconfident: {}",
                    r.white
                );
                assert!(
                    (0.8..=1.25).contains(&r.corr),
                    "blur {blur}: {name} sd ratio {}",
                    r.corr
                );
            }
        }
    }

    /// Honesty of the blur covariance `(sigma, a, b)` across blur, marker
    /// kind and noise correlation (study; prints the table).
    #[test]
    #[ignore = "study: blur covariance honesty sweep"]
    fn blur_covariance_sweep() {
        let cases: Vec<(f64, f64, Option<u16>, f64)> = [0.0, 1.0]
            .into_iter()
            .flat_map(|corr| {
                [Some(CODEWORD), None].into_iter().flat_map(move |code| {
                    [
                        (0.4, 10.0),
                        (0.5, 10.0),
                        (0.6, 10.0),
                        (0.7, 10.0),
                        (0.8, 10.0),
                        (1.5, 20.0),
                        (3.0, 30.0),
                    ]
                    .into_iter()
                    .map(move |(blur, tilt)| (blur, tilt, code, corr))
                })
            })
            .collect();
        let rows: Vec<String> = std::thread::scope(|scope| {
            let handles: Vec<_> = cases
                .iter()
                .map(|&(blur, tilt, code, corr)| {
                    scope.spawn(move || {
                        let mc = monte_carlo(blur, tilt, code, corr);
                        format!(
                            "| {} | {blur} | {tilt} | {corr} | {:.3}/{:.3} | {:.4} ± {:.4} | {:.3}/{:.3} | {:+.4} ± {:.4} | {:.3}/{:.3} | {:+.4} ± {:.4} | {:.3}/{:.3} | {:+.2}/{:+.2} {:+.2}/{:+.2} {:+.2}/{:+.2} |",
                            if code.is_some() { "coded" } else { "plain" },
                            mc.center.white,
                            mc.center.corr,
                            mc.blur_mean[0],
                            mc.blur_sd[0],
                            mc.blur[0].white,
                            mc.blur[0].corr,
                            mc.blur_mean[1],
                            mc.blur_sd[1],
                            mc.blur[1].white,
                            mc.blur[1].corr,
                            mc.blur_mean[2],
                            mc.blur_sd[2],
                            mc.blur[2].white,
                            mc.blur[2].corr,
                            mc.corr_reported[0],
                            mc.corr_empirical[0],
                            mc.corr_reported[1],
                            mc.corr_empirical[1],
                            mc.corr_reported[2],
                            mc.corr_empirical[2],
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        println!(
            "| kind | blur | tilt | noise corr | centre w/c | sigma | sigma w/c | a | a w/c | b | b w/c | rho reported/empirical: sigma-a sigma-b a-b |"
        );
        for r in rows {
            println!("{r}");
        }
    }
}

/// Pins the fit's numerical output on fixed synthetic problems, so that
/// performance work on the model and the optimizer can show it leaves the
/// result unchanged.
#[cfg(test)]
mod regression {
    use super::fixtures::SyntheticFit;
    use super::*;

    /// `(coded, blur px, free radii, cubic background, magnification)`.
    const CASES: [(bool, f64, bool, bool, f64); 18] = [
        (true, 1.0, false, false, 1.1),
        (true, 1.0, true, false, 1.1),
        (true, 3.0, false, false, 1.1),
        (true, 3.0, true, false, 1.1),
        (false, 1.0, false, false, 1.1),
        (false, 1.0, true, false, 1.1),
        (false, 3.0, false, false, 1.1),
        (false, 3.0, true, false, 1.1),
        (true, 1.5, false, true, 1.1),
        (true, 1.0, false, false, 2.45),
        (true, 1.0, true, false, 2.45),
        (true, 3.0, false, false, 2.45),
        (true, 3.0, true, false, 2.45),
        (false, 1.0, false, false, 2.45),
        (false, 1.0, true, false, 2.45),
        (false, 3.0, false, false, 2.45),
        (false, 3.0, true, false, 2.45),
        (false, 1.5, false, true, 2.45),
    ];

    /// What is pinned of one fit: centre x, y (px), sigma (px), anisotropy
    /// a, b, radii r0, r1, r2 (mm), centre covariance xx, xy, yy (px²), its
    /// white-residual counterpart xx, yy, the sigma variance (px²), and the
    /// iteration count.
    const N_OUT: usize = 15;

    fn outputs(fit: &PhotometricFit) -> [f64; N_OUT] {
        [
            fit.center[0],
            fit.center[1],
            fit.blur.sigma_px,
            fit.blur.anisotropy[0],
            fit.blur.anisotropy[1],
            fit.radii[0],
            fit.radii[1],
            fit.radii[2],
            fit.center_cov[0][0],
            fit.center_cov[0][1],
            fit.center_cov[1][1],
            fit.center_cov_white[0][0],
            fit.center_cov_white[1][1],
            fit.blur.cov[0][0],
            fit.iterations as f64,
        ]
    }

    /// Reference outputs, recorded on aarch64-apple-darwin
    /// (`PHOTOMETRIC_REGRESSION_PRINT=1` prints a fresh
    /// table).
    #[rustfmt::skip]
    const REFERENCE: [[f64; N_OUT]; 18] = [
        [44.309980195447764, 43.602649825324555, 1.0361973055451679, -0.018832722003372153, -0.022688571384033216, 2.624, 3.776, 4.224, 7.077855202679958e-5, 3.0602155107216916e-6, 7.195579781053123e-5, 7.354969729439926e-5, 7.477303499424068e-5, 6.590338912324221e-5, 6.0],
        [44.309980375893076, 43.60261760669344, 1.0412590370419352, -0.01843220144845696, -0.02290980530052129, 2.6274251152360333, 3.7738757080528194, 4.22686929783903, 7.139805042416765e-5, 3.2033072211812686e-6, 7.208095276361304e-5, 7.417451706103987e-5, 7.48839755256238e-5, 9.371351297794325e-5, 6.0],
        [44.283584089059154, 43.608794375962844, 3.0076020145803444, -0.005452762848897288, -0.00466368802120543, 2.624, 3.776, 4.224, 0.00048407319047028544, -2.7918004806084956e-5, 0.0004303842677714425, 0.0005020007396128479, 0.0004463234589155799, 0.0011746471135423032, 7.0],
        [44.285977474581856, 43.60941852953844, 3.0087560398882958, -0.007534996247959938, -0.002587392377003761, 2.6272642219800533, 3.799294133723536, 4.251429067362427, 0.0004914346002721572, -2.5085766793450514e-5, 0.0004303867224968776, 0.000511116540419507, 0.0004476236970764177, 0.001681568193266412, 7.0],
        [44.29678486868635, 43.60184684940982, 1.0343036766499483, -0.03133621000678353, -0.04046594502663094, 2.624, 5.376, 5.376, 9.433958396617065e-5, -9.837501613039414e-7, 9.169021098700942e-5, 9.80949427166042e-5, 9.534010662660264e-5, 0.00010753291176439769, 6.0],
        [44.29684987527698, 43.60187207372189, 1.034792253638033, -0.031521337614254075, -0.04040450595200367, 2.6259810727189974, 5.376, 5.376, 9.439555649689557e-5, -9.913931602381155e-7, 9.175547975860996e-5, 9.815636085318455e-5, 9.541110106956557e-5, 0.0001085432409545928, 6.0],
        [44.28996853208966, 43.605221300210594, 3.0210551706160915, -0.0026061919017145822, -0.0054019021733535035, 2.624, 5.376, 5.376, 0.0003593273451989516, -6.166055878443223e-7, 0.0003469408119607131, 0.00037354164583415175, 0.0003606651250966909, 0.0013189597528136124, 7.0],
        [44.28999552991523, 43.605142201967816, 3.0289561789477495, -0.0023910540562957464, -0.005437105031602022, 2.627044713695878, 5.376, 5.376, 0.0003590887669098791, -6.330932510481662e-7, 0.00034668814992542375, 0.0003734854149015034, 0.0003605876302692253, 0.0030892715754776505, 7.0],
        [44.30678191839519, 43.60947970827863, 1.5141412617447985, -0.010067735911465429, -0.0074133386484858, 2.624, 3.776, 4.224, 0.00014797994749082374, 2.8103969518812695e-6, 0.00014615007395234368, 0.00015481122021001234, 0.0001528968732993292, 0.00011512967138105755, 5.0],
        [98.30152836128954, 97.60821551533991, 1.0371781904332473, -0.0033304337286364917, -0.023428320748425213, 2.624, 3.776, 4.224, 1.826749176572239e-5, 1.2575481652701389e-6, 1.8288580284793468e-5, 1.8445387122788084e-5, 1.8466681009387353e-5, 1.8166185986709e-5, 7.0],
        [98.30184797454143, 97.60832962348589, 1.037090970555964, -0.0034339200022021014, -0.02321564301899831, 2.624432459237288, 3.7756195786742075, 4.22326040610517, 1.8380523038994284e-5, 1.2985376135240844e-6, 1.831223078564145e-5, 1.8559518342167602e-5, 1.8490561037414037e-5, 1.847455950835324e-5, 7.0],
        [98.29679413118441, 97.61338627869833, 3.017842310686316, -0.005327846138699457, -0.014427812121673224, 2.624, 3.776, 4.224, 7.734298718908729e-5, 1.8886064650628014e-6, 7.462696047293481e-5, 7.813912110012147e-5, 7.539513682698044e-5, 6.285667771772293e-5, 6.0],
        [98.2973132238104, 97.61351465112102, 3.0219916758740153, -0.005537100180698158, -0.0141403437947937, 2.6272030145456844, 3.774376413236603, 4.223785215601111, 7.793061117777601e-5, 1.979671404308467e-6, 7.468146263976799e-5, 7.869634907932952e-5, 7.54152747531655e-5, 9.823047467466638e-5, 6.0],
        [98.29553557265594, 97.60124834584735, 1.036576488285673, 0.008232119722041673, -0.018481338668689364, 2.624, 5.376, 5.376, 2.9051349996671426e-5, -1.1475698860524936e-7, 2.6925235373286204e-5, 2.9264102031697056e-5, 2.7122417212335577e-5, 2.8390958197047163e-5, 6.0],
        [98.29554999066278, 97.60127730500574, 1.0366869343195717, 0.008215004955281241, -0.018491309252109848, 2.6244829907404994, 5.376, 5.376, 2.90478060086822e-5, -1.1476565400839436e-7, 2.6921259464956267e-5, 2.9262128796671664e-5, 2.7119892001368574e-5, 2.8417695885310746e-5, 6.0],
        [98.296467826388, 97.60673472161535, 3.0160554680732234, -0.006858165442134246, -0.014799227731515041, 2.624, 5.376, 5.376, 9.155637616407109e-5, -3.283544983988474e-7, 8.580811434551175e-5, 9.255917499718685e-5, 8.674795360677021e-5, 0.0001098383995078222, 6.0],
        [98.29660035135836, 97.6068018838901, 3.0183446533843323, -0.0067383793532330444, -0.014850235672023312, 2.6268405802071997, 5.376, 5.376, 9.151327122279123e-5, -3.330924832782487e-7, 8.575495638041954e-5, 9.250305642999366e-5, 8.668246105963693e-5, 0.00011207822575393312, 6.0],
        [98.29937800966339, 97.60125013628377, 1.5274596310230468, -0.0017340591181116778, -0.018197787099412454, 2.624, 5.376, 5.376, 4.630687040335383e-5, -2.0556248250593347e-7, 4.309643042389531e-5, 4.662183521354198e-5, 4.338955882816912e-5, 4.576989218222437e-5, 6.0],
    ];

    #[test]
    fn fit_outputs_match_the_recorded_reference() {
        let print = std::env::var_os("PHOTOMETRIC_REGRESSION_PRINT").is_some();
        let mut worst = [0.0f64; N_OUT];
        for (case, &(coded, blur, fit_radii, cubic, k)) in CASES.iter().enumerate() {
            let scene = SyntheticFit::new(coded, blur, fit_radii, cubic, k);
            let fit = fit_marker(&scene.problem()).expect("synthetic fit");
            let out = outputs(&fit);
            if print {
                println!("        {out:?},");
                continue;
            }
            let want = &REFERENCE[case];
            for (i, (got, want)) in out.iter().zip(want).enumerate() {
                // Covariances relative, the rest absolute.
                let dev = if (8..14).contains(&i) {
                    (got / want - 1.0).abs()
                } else {
                    (got - want).abs()
                };
                worst[i] = worst[i].max(dev);
            }
        }
        if print {
            return;
        }
        eprintln!("largest deviation per output: {worst:?}");
        // The iteration count is exact; geometry within 1e-6 px / mm and
        // the covariances within 1e-4 relative. Changes that only reorder
        // floating-point operations (or another platform's libm) move the
        // fit by rounding, ~1e-12 px; a change of the optimizer's path or of
        // the model moves it by far more.
        assert_eq!(worst[14], 0.0, "iteration count changed");
        for (i, &w) in worst[..8].iter().enumerate() {
            assert!(w <= 1e-6, "output {i} deviates by {w}");
        }
        for (i, &w) in worst[8..14].iter().enumerate() {
            assert!(w <= 1e-4, "covariance output {} deviates by {w}", i + 8);
        }
    }
}

#[cfg(test)]
mod timing {
    use super::fixtures::*;
    use super::*;

    /// Cost of a value-only pass (the robust cost of a trial step) over a
    /// full pass (model, Jacobian and normal equations), min of interleaved
    /// repetitions.
    #[test]
    #[ignore = "timing probe"]
    fn value_pass_cost_ratio() {
        use super::fixtures::SyntheticFit;
        use std::hint::black_box;
        for (coded, blur, k) in [
            (true, 1.0, 1.1),
            (true, 3.0, 1.1),
            (false, 1.0, 1.1),
            (false, 3.0, 1.1),
            (true, 1.0, 2.45),
            (false, 3.0, 2.45),
        ] {
            let scene = SyntheticFit::new(coded, blur, false, false, k);
            let pb = scene.problem();
            let (f, seed, _) = Fitting::new(&pb).unwrap();
            let prm = f.initial_params(&seed).unwrap();
            let (mut full, mut value) = (f64::MAX, f64::MAX);
            let mut acc = Accumulated::new();
            for _ in 0..60 {
                let t = std::time::Instant::now();
                f.accumulate(&mut acc, &prm, 1.0).unwrap();
                black_box(&acc);
                full = full.min(t.elapsed().as_secs_f64());
                let t = std::time::Instant::now();
                black_box(robust_cost(&f.model, &f.pixels, &prm, 1.0).unwrap());
                value = value.min(t.elapsed().as_secs_f64());
            }
            eprintln!(
                "coded {coded} blur {blur} k {k}: full {:.3} ms, value {:.3} ms, ratio {:.3}",
                full * 1e3,
                value * 1e3,
                value / full
            );
        }
    }

    /// Split of one fit's time: setup (patch), initial blur search,
    /// Levenberg–Marquardt, uncertainty; min of interleaved repetitions.
    #[test]
    #[ignore = "timing probe"]
    fn fit_stage_split() {
        use super::fixtures::SyntheticFit;
        use std::hint::black_box;
        use std::time::Instant;
        for (coded, blur, fit_radii, cubic, k) in [
            (true, 1.0, false, false, 1.1),
            (true, 3.0, false, false, 1.1),
            (false, 1.0, false, false, 1.1),
            (false, 3.0, true, false, 1.1),
            (true, 1.5, false, true, 1.1),
            (true, 1.0, false, false, 2.45),
            (false, 3.0, false, false, 2.45),
        ] {
            let scene = SyntheticFit::new(coded, blur, fit_radii, cubic, k);
            let pb = scene.problem();
            let mut best = [f64::MAX; 4];
            for _ in 0..30 {
                let t = Instant::now();
                let (f, seed, _) = Fitting::new(&pb).unwrap();
                best[0] = best[0].min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                let start = f.initial_params(&seed).unwrap();
                best[1] = best[1].min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                let sol = f.solve(start, pb.max_iterations).unwrap();
                best[2] = best[2].min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                black_box(FitUncertainty::estimate(&f, &sol, 1.0).ok());
                best[3] = best[3].min(t.elapsed().as_secs_f64());
            }
            let total: f64 = best.iter().sum();
            eprintln!(
                "coded {coded} blur {blur} free radii {fit_radii} cubic {cubic} k {k}: {:.2} ms = setup {:.1} % + initial {:.1} % + solve {:.1} % + uncertainty {:.1} %",
                total * 1e3,
                100.0 * best[0] / total,
                100.0 * best[1] / total,
                100.0 * best[2] / total,
                100.0 * best[3] / total
            );
        }
    }

    #[test]
    #[ignore = "timing probe"]
    fn fit_time_per_marker() {
        let nbs = neighbors();
        let truth = [40.3, 39.6];
        for (blur, corr_px) in [(1.0, 0.0), (3.0, 0.0), (1.5, 1.0)] {
            let map = true_map(20.0, truth);
            let rad = radiance(&map, 80, blur, Some(CODEWORD));
            let gray = super::monte_carlo::noisy(&rad, 80, 2.0, corr_px, 7);
            for (fit_radii, aniso) in [(false, false), (false, true), (true, true)] {
                let mut pb = problem(&gray, perturbed(&map), [40.8, 39.2], &nbs);
                pb.fit_radii = fit_radii;
                pb.anisotropic_blur = aniso;
                let n = 200;
                let t0 = std::time::Instant::now();
                let mut it = 0;
                for _ in 0..n {
                    it += fit_marker(&pb).unwrap().iterations;
                }
                eprintln!(
                    "blur {blur} noise corr {corr_px} fit_radii {fit_radii} anisotropic {aniso}: {:.3} ms per fit, {:.1} iterations",
                    t0.elapsed().as_secs_f64() * 1e3 / n as f64,
                    it as f64 / n as f64
                );
            }
        }
    }
}
