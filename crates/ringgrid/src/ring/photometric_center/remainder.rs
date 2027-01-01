//! What a lens adds to a marker's local homography: the bend it cannot hold.

use nalgebra::{SMatrix, SVector};

/// Quadratic and cubic monomials of an offset.
const N_BEND: usize = 7;
/// The same with the two linear ones in front.
const N_FIT: usize = 2 + N_BEND;

/// The second- and third-order part `R(d)` of the map from an image offset `d`
/// (px, from the image of the marker centre) to the image plane of the local
/// homography, where the marker is its projective image: `y = h0 + C d + R(d)`.
///
/// Fixed for a marker. It has no constant and no linear term: those are the
/// fit's own parameters, the centre `p` and the correction `C`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LensRemainder {
    /// Coefficients of `[u², uv, v², u³, u²v, uv², v³]` per component,
    /// `(u, v) = d / reach`.
    coef: [[f64; N_BEND]; 2],
    inv_reach: f64,
}

impl LensRemainder {
    /// Fit `R` to pairs of an image offset `d` from the marker centre and the
    /// homography's offset `y - h0` at the same board point. A linear term is
    /// fitted along and dropped. `None` when the offsets do not determine it.
    pub(crate) fn fit(pairs: &[([f64; 2], [f64; 2])]) -> Option<Self> {
        let reach = pairs
            .iter()
            .map(|(d, _)| d[0].hypot(d[1]))
            .fold(0.0, f64::max);
        if !(reach.is_finite() && reach > 0.0) {
            return None;
        }
        let inv_reach = 1.0 / reach;
        let mut ata = SMatrix::<f64, N_FIT, N_FIT>::zeros();
        let mut atb = SMatrix::<f64, N_FIT, 2>::zeros();
        for (d, y) in pairs {
            let (u, v) = (d[0] * inv_reach, d[1] * inv_reach);
            let bend = monomials(u, v);
            let row = SVector::<f64, N_FIT>::from_fn(|k, _| match k {
                0 => u,
                1 => v,
                _ => bend[k - 2],
            });
            ata += row * row.transpose();
            atb += row * SMatrix::<f64, 1, 2>::new(y[0], y[1]);
        }
        let sol = ata.cholesky()?.solve(&atb);
        let coef = [0, 1].map(|i| std::array::from_fn(|k| sol[(2 + k, i)]));
        let finite = coef.iter().flatten().all(|c: &f64| c.is_finite());
        finite.then_some(Self { coef, inv_reach })
    }

    /// `R(d)` and its Jacobian `R'(d)`.
    #[inline]
    pub(super) fn at(&self, d: [f64; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
        let s = self.inv_reach;
        let (u, v) = (d[0] * s, d[1] * s);
        let m = monomials(u, v);
        let du = [2.0 * u, v, 0.0, 3.0 * u * u, 2.0 * u * v, v * v, 0.0];
        let dv = [0.0, u, 2.0 * v, 0.0, u * u, 2.0 * u * v, 3.0 * v * v];
        let dot = |c: &[f64; N_BEND], m: &[f64; N_BEND]| -> f64 {
            c.iter().zip(m).map(|(c, m)| c * m).sum()
        };
        let [a, b] = &self.coef;
        (
            [dot(a, &m), dot(b, &m)],
            [
                [s * dot(a, &du), s * dot(a, &dv)],
                [s * dot(b, &du), s * dot(b, &dv)],
            ],
        )
    }
}

#[inline]
fn monomials(u: f64, v: f64) -> [f64; N_BEND] {
    [
        u * u,
        u * v,
        v * v,
        u * u * u,
        u * u * v,
        u * v * v,
        v * v * v,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offsets on a 5 × 5 grid, slightly sheared.
    fn offsets() -> impl Iterator<Item = [f64; 2]> {
        (0..25).map(|k| {
            let (i, j) = (f64::from(k % 5) - 2.0, f64::from(k / 5) - 2.0);
            [6.0 * i + 0.7 * j, 5.5 * j]
        })
    }

    fn bend([x, y]: [f64; 2]) -> [f64; 2] {
        [
            1e-3 * x * x - 4e-4 * x * y + 2e-5 * y * y * y,
            5e-4 * y * y - 3e-5 * x * x * y,
        ]
    }

    #[test]
    fn the_linear_part_is_dropped_and_the_bend_is_kept() {
        let pairs: Vec<_> = offsets()
            .map(|d| {
                let b = bend(d);
                let linear = [1.02 * d[0] - 0.03 * d[1], 0.01 * d[0] + 0.97 * d[1]];
                (d, [linear[0] + b[0], linear[1] + b[1]])
            })
            .collect();
        let r = LensRemainder::fit(&pairs).unwrap();
        for d in offsets() {
            let (got, jac) = r.at(d);
            let want = bend(d);
            let h = 1e-4;
            for i in 0..2 {
                assert!((got[i] - want[i]).abs() < 1e-12, "{got:?} vs {want:?}");
                let fd = [
                    (bend([d[0] + h, d[1]])[i] - bend([d[0] - h, d[1]])[i]) / (2.0 * h),
                    (bend([d[0], d[1] + h])[i] - bend([d[0], d[1] - h])[i]) / (2.0 * h),
                ];
                for (a, b) in jac[i].iter().zip(fd) {
                    assert!((a - b).abs() < 1e-8, "{jac:?} vs {fd:?}");
                }
            }
        }
    }

    #[test]
    fn offsets_on_a_line_determine_no_remainder() {
        let line: Vec<_> = (-4..=4)
            .map(|k| ([f64::from(k), 0.0], [f64::from(k), 0.0]))
            .collect();
        assert_eq!(LensRemainder::fit(&line), None);
        assert_eq!(LensRemainder::fit(&[]), None);
    }
}
