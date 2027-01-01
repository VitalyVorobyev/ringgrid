//! Synthetic marker scenes with known geometry, for the fit's tests and its
//! benchmark (`study` feature). Exact-geometry render: supersampled coverage,
//! Gaussian blur, affine illumination, noise, 8-bit quantization.

use image::{GrayImage, Luma};
use rand::{RngExt, SeedableRng};

#[cfg(test)]
use super::LensRemainder;
use super::{InkDisc, Mat3, PhotometricProblem, PrintRadii, mat3_inverse};
use crate::homography::homography_project_rows;

/// Nominal default-board print: centerline radii 3.2 / 4.8 mm, 1.152 mm strokes.
pub(crate) const RADII: PrintRadii = [2.624, 3.776, 4.224, 5.376];
pub(crate) const CODEWORD: u16 = 0b1011_0010_1110_0100;
pub(crate) const PITCH_SPACING_MM: f64 = 13.856_406;

pub(crate) fn neighbors() -> Vec<InkDisc> {
    (0..6)
        .map(|k| {
            let a = k as f64 * std::f64::consts::PI / 3.0;
            InkDisc {
                center: [PITCH_SPACING_MM * a.cos(), PITCH_SPACING_MM * a.sin()],
                radius: RADII[3],
            }
        })
        .collect()
}

/// Board-local mm → image px for a board tilted by `tilt_deg`, ≈3.45 px/mm,
/// marker imaged near (40, 40) of the patch.
pub(crate) fn true_map(tilt_deg: f64, center: [f64; 2]) -> Mat3 {
    let f = 1400.0;
    let z = f / 3.45;
    let (st, ct) = tilt_deg.to_radians().sin_cos();
    // Rotation about the axis (cos 30°, sin 30°, 0), then a 10° roll.
    let (ax, ay) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
    let t = [
        [ct + ax * ax * (1.0 - ct), ax * ay * (1.0 - ct), ay * st],
        [ax * ay * (1.0 - ct), ct + ay * ay * (1.0 - ct), -ax * st],
        [-ay * st, ax * st, ct],
    ];
    let (sr, cr) = 10f64.to_radians().sin_cos();
    let r = [
        [cr * t[0][0] - sr * t[1][0], cr * t[0][1] - sr * t[1][1]],
        [sr * t[0][0] + cr * t[1][0], sr * t[0][1] + cr * t[1][1]],
        [t[2][0], t[2][1]],
    ];
    // The marker sits 60 mm off-axis so the projective terms are not zero.
    let off = [60.0, -40.0];
    let tx = r[0][0] * off[0] + r[0][1] * off[1];
    let ty = r[1][0] * off[0] + r[1][1] * off[1];
    let tz = z + r[2][0] * off[0] + r[2][1] * off[1];
    // Image of the marker centre: (f tx / tz, f ty / tz); shift it to `center`.
    let sx = center[0] - f * tx / tz;
    let sy = center[1] - f * ty / tz;
    [
        [
            f * r[0][0] + sx * r[2][0],
            f * r[0][1] + sx * r[2][1],
            f * tx + sx * tz,
        ],
        [
            f * r[1][0] + sy * r[2][0],
            f * r[1][1] + sy * r[2][1],
            f * ty + sy * tz,
        ],
        [r[2][0], r[2][1], tz],
    ]
}

/// `map` magnified `k` times about the image point `c`: the same marker
/// imaged `k` times larger.
pub(crate) fn magnified(map: &Mat3, k: f64, c: [f64; 2]) -> Mat3 {
    let s = [
        [k, 0.0, c[0] * (1.0 - k)],
        [0.0, k, c[1] * (1.0 - k)],
        [0.0, 0.0, 1.0],
    ];
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|m| s[i][m] * map[m][j]).sum();
        }
    }
    out
}

/// Printed ink at board point `u`; `code = None` is a plain annulus.
fn ink(u: [f64; 2], code: Option<u16>, nbs: &[InkDisc]) -> f64 {
    let rho = u[0].hypot(u[1]);
    for nb in nbs {
        if (u[0] - nb.center[0]).hypot(u[1] - nb.center[1]) <= nb.radius {
            return 1.0;
        }
    }
    if rho < RADII[0] || rho > RADII[3] {
        return 0.0;
    }
    if let Some(code) = code
        && rho > RADII[1]
        && rho < RADII[2]
    {
        let a = u[1].atan2(u[0]);
        let s = (((a + std::f64::consts::PI) / (2.0 * std::f64::consts::PI)) * 16.0).floor() as i64;
        let s = s.rem_euclid(16) as u16;
        return if (code >> s) & 1 == 1 { 0.0 } else { 1.0 };
    }
    1.0
}

/// Exact-geometry render: 8×8 supersampled coverage, Gaussian blur,
/// affine illumination, noise, 8-bit quantization.
#[cfg(test)]
pub(crate) fn render(
    map: &Mat3,
    size: u32,
    blur: f64,
    noise: f64,
    seed: u64,
    code: Option<u16>,
) -> GrayImage {
    quantize(&radiance(map, size, blur, code), size, noise, seed)
}

/// Noise-free radiance of the patch, row-major.
pub(crate) fn radiance(map: &Mat3, size: u32, blur: f64, code: Option<u16>) -> Vec<f64> {
    let inv = mat3_inverse(map).unwrap();
    let to_board = |x| homography_project_rows(&inv, x).unwrap();
    radiance_through(to_board, size, blur, code)
}

/// [`radiance`] of a patch whose image point `x` sees the board-local point
/// `to_board(x)` (mm): a marker behind any lens.
pub(crate) fn radiance_through(
    to_board: impl Fn([f64; 2]) -> [f64; 2],
    size: u32,
    blur: f64,
    code: Option<u16>,
) -> Vec<f64> {
    let nbs = neighbors();
    let pad = (5.0 * blur).ceil() as i64 + 2;
    let n = size as i64 + 2 * pad;
    let mut cov = vec![0.0f64; (n * n) as usize];
    let ss = 8;
    for y in 0..n {
        for x in 0..n {
            let mut acc = 0.0;
            for sy in 0..ss {
                for sx in 0..ss {
                    let px = (x - pad) as f64 + (sx as f64 + 0.5) / ss as f64 - 0.5;
                    let py = (y - pad) as f64 + (sy as f64 + 0.5) / ss as f64 - 0.5;
                    acc += ink(to_board([px, py]), code, &nbs);
                }
            }
            cov[(y * n + x) as usize] = acc / (ss * ss) as f64;
        }
    }
    if blur > 0.0 {
        let r = (4.0 * blur).ceil() as i64;
        let k: Vec<f64> = (-r..=r)
            .map(|i| (-((i * i) as f64) / (2.0 * blur * blur)).exp())
            .collect();
        let ks: f64 = k.iter().sum();
        let mut tmp = vec![0.0; cov.len()];
        for y in 0..n {
            for x in 0..n {
                let mut a = 0.0;
                for (j, kv) in k.iter().enumerate() {
                    let xx = (x + j as i64 - r).clamp(0, n - 1);
                    a += kv * cov[(y * n + xx) as usize];
                }
                tmp[(y * n + x) as usize] = a / ks;
            }
        }
        for y in 0..n {
            for x in 0..n {
                let mut a = 0.0;
                for (j, kv) in k.iter().enumerate() {
                    let yy = (y + j as i64 - r).clamp(0, n - 1);
                    a += kv * tmp[(yy * n + x) as usize];
                }
                cov[(y * n + x) as usize] = a / ks;
            }
        }
    }
    let mut out = Vec::with_capacity((size * size) as usize);
    for y in 0..size as i64 {
        for x in 0..size as i64 {
            let c = cov[((y + pad) * n + x + pad) as usize];
            let illum = 1.0 + 0.004 * (x as f64 - 40.0);
            out.push(105.0 * illum - 40.0 * illum * c);
        }
    }
    out
}

/// Add Gaussian noise and quantize to 8 bits.
pub(crate) fn quantize(radiance: &[f64], size: u32, noise: f64, seed: u64) -> GrayImage {
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut img = GrayImage::new(size, size);
    for y in 0..size {
        for x in 0..size {
            let v0 = radiance[(y * size + x) as usize];
            let u1: f64 = rng.random_range(f64::EPSILON..1.0);
            let u2: f64 = rng.random_range(0.0..1.0);
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let v = (v0 + noise * g).round().clamp(0.0, 255.0);
            img.put_pixel(x, y, Luma([v as u8]));
        }
    }
    img
}

/// A seed map with a 2 % scale and 2° rotation error, as a board
/// homography fitted over the whole image would carry locally.
pub(crate) fn perturbed(map: &Mat3) -> Mat3 {
    let (s, c) = (
        2f64.to_radians().sin() * 1.02,
        2f64.to_radians().cos() * 1.02,
    );
    let a = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = (0..3).map(|k| map[i][k] * a[k][j]).sum();
        }
    }
    out
}

/// The bend of an extreme lens: 2 px at 24 px from the marker centre, several
/// times that of k1 = −0.35 half a focal length from the image centre.
#[cfg(test)]
pub(crate) fn strong_bend() -> LensRemainder {
    let pairs: Vec<_> = (0..25)
        .map(|k| {
            let (x, y) = (
                12.0 * f64::from(k % 5) - 24.0,
                12.0 * f64::from(k / 5) - 24.0,
            );
            let bend = [
                3e-3 * x * x + 1e-3 * y * y,
                -2e-3 * x * y + 1e-5 * y * y * y,
            ];
            ([x, y], [x + bend[0], y + bend[1]])
        })
        .collect();
    LensRemainder::fit(&pairs).unwrap()
}

pub(crate) fn problem<'a>(
    gray: &'a GrayImage,
    map: Mat3,
    seed: [f64; 2],
    nbs: &'a [InkDisc],
) -> PhotometricProblem<'a> {
    PhotometricProblem {
        gray,
        local_map: map,
        remainder: None,
        center_seed: seed,
        codeword: Some(CODEWORD),
        radii: RADII,
        fit_radii: false,
        cubic_background: false,
        ink_discs: nbs,
        anisotropic_blur: true,
        patch_margin_mm: 1.5,
        saturation_level: 250,
        max_iterations: 30,
    }
}

/// One noisy synthetic marker scene and the fit configuration to run on it:
/// the benchmark's and the fit regression test's unit of work.
#[doc(hidden)]
pub struct SyntheticFit {
    gray: GrayImage,
    seed_map: Mat3,
    seed: [f64; 2],
    nbs: Vec<InkDisc>,
    codeword: Option<u16>,
    radii: PrintRadii,
    fit_radii: bool,
    cubic_background: bool,
}

impl SyntheticFit {
    /// A marker on a board tilted 20°, imaged `magnification` times the
    /// default scale (outer print radius ≈ 18.5 px at 1), blurred by a
    /// Gaussian PSF of `blur_px`, with white noise of 2 grey levels (40
    /// levels of contrast) from a fixed seed. Coded markers carry the test
    /// codeword; plain ones are a filled annulus. The fit starts 0.5 / 0.4 px
    /// off the true centre with a seed map 2 % and 2° off.
    pub fn new(
        coded: bool,
        blur_px: f64,
        fit_radii: bool,
        cubic_background: bool,
        magnification: f64,
    ) -> Self {
        let size = (80.0 * magnification).ceil() as u32;
        let half = f64::from(size) / 2.0;
        let truth = [half + 0.3, half - 0.4];
        let map = magnified(&true_map(20.0, truth), magnification, truth);
        let codeword = coded.then_some(CODEWORD);
        let gray = quantize(&radiance(&map, size, blur_px, codeword), size, 2.0, 7);
        Self {
            gray,
            seed_map: perturbed(&map),
            seed: [truth[0] + 0.5, truth[1] - 0.4],
            nbs: neighbors(),
            codeword,
            radii: if coded {
                RADII
            } else {
                [RADII[0], RADII[3], RADII[3], RADII[3]]
            },
            fit_radii,
            cubic_background,
        }
    }

    pub(crate) fn problem(&self) -> PhotometricProblem<'_> {
        let mut pb = problem(&self.gray, self.seed_map, self.seed, &self.nbs);
        pb.codeword = self.codeword;
        pb.radii = self.radii;
        pb.fit_radii = self.fit_radii;
        pb.cubic_background = self.cubic_background;
        pb
    }

    /// Run the fit; the fitted centre, or `None` when it failed.
    #[cfg(feature = "study")]
    pub fn fit(&self) -> Option<[f64; 2]> {
        super::fit_marker(&self.problem()).ok().map(|f| f.center)
    }
}
