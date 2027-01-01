//! Does a fitted outline follow the ring's outer edge on all sides?
//!
//! From a seed a few pixels off, the edge search can take the outer edge on
//! one side of the ring and the code band's inner edge on the other. The
//! ellipse through both is about 10 % too small and its centre 2–3 px off,
//! while its residual, coverage and decode look normal. What gives it away is
//! the image: on one side there is ink beyond the outline.

use crate::conic::Ellipse;
use crate::ring::edge_sample::DistortionAwareSampler;
use crate::target::TargetLayout;

/// Sampling directions around the outline.
const RAYS: usize = 64;
/// Where ink beyond the outline is looked for, in outline radii.
const OUTSIDE: f64 = 1.14;
/// Least such radius: closer to the outline, blur and pixel noise decide.
const MIN_OUTSIDE: f64 = 1.07;
/// Where the outer dark band is sampled, in outline radii.
const INSIDE: f64 = 0.9;
/// Dark paper: the least rise of a ray up to [`OUTSIDE`], as a share of the
/// outline's contrast, and the largest further rise, as a share of that rise.
const MIN_PAPER_RISE: f32 = 0.2;
const MAX_FURTHER_RISE: f32 = 0.5;
/// Largest first harmonic of the ink beyond the outline. Ink along one arc
/// that is the share `f` of the outline gives `sin(πf)/π`, so this is an arc
/// of 56°. Ink at two opposite ends cancels: that outline is too small, but
/// its centre is right.
pub(super) const MAX_ONE_SIDED_INK: f64 = 0.15;
/// The same for an outline that replaces a displaced one: an arc of 18°.
pub(super) const MAX_REPAIRED_ONE_SIDED_INK: f64 = 0.05;
/// How far out the end of the ink is searched, in outline radii.
const REACH: f64 = 1.4;
/// Sampling step of that search, px.
const STEP_PX: f64 = 0.5;

/// The radii a target's geometry allows to sample, in outer ring radii.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct RimCheck {
    inside: f64,
    outside: f64,
    reach: f64,
}

impl RimCheck {
    /// `None` when the rings are so close together that there is no paper to
    /// sample between them.
    pub(super) fn of(target: &TargetLayout) -> Option<Self> {
        let radius = f64::from(target.outer_draw_radius_mm());
        let spacing = f64::from(target.min_center_spacing_mm()) / radius;
        // Half way to the neighbouring ring at most.
        let outside = OUTSIDE.min(0.5 * spacing);
        // The middle of a thin outer stroke.
        let band = target.code_band_bounds_mm();
        let inside = band.map_or(INSIDE, |(_, top)| {
            INSIDE.max(0.5 * (1.0 + f64::from(top) / radius))
        });
        (outside >= MIN_OUTSIDE).then_some(Self {
            inside,
            outside,
            // Never into the neighbouring ring's hole.
            reach: REACH.min(spacing - 1.0).max(outside),
        })
    }

    /// First harmonic (0 to `1/π`) of the directions in which there is ink
    /// beyond `outline`: nearer to the ink inside it than to the paper
    /// outside, by the medians over all directions. 0 for an outline that
    /// separates no ink from paper over most of its length.
    pub(super) fn one_sided_ink(
        self,
        sampler: DistortionAwareSampler<'_>,
        outline: &Ellipse,
    ) -> f64 {
        let at = |k: f64| -> [Option<f32>; RAYS] {
            std::array::from_fn(|i| sample(sampler, outline, ray(outline, i), k))
        };
        let outside = at(self.outside);
        let (Some(ink), Some(paper)) = (median(&at(self.inside)), median(&outside)) else {
            return 0.0;
        };
        if paper <= ink {
            return 0.0;
        }
        let level = 0.5 * (ink + paper);
        let (mut x, mut y) = (0.0, 0.0);
        for (i, v) in outside.iter().enumerate() {
            if v.is_some_and(|v| v < level) && !self.is_dark_paper(sampler, outline, i, paper - ink)
            {
                let (s, c) = angle(i).sin_cos();
                x += c;
                y += s;
            }
        }
        x.hypot(y) / RAYS as f64
    }

    /// Whether ray `i` has passed its own edge before [`OUTSIDE`] although its
    /// value there is dark: paper in shade or next to a dark area. Not when a
    /// further rise follows, nor where the image ends before one could.
    /// `contrast` is that of the whole outline.
    fn is_dark_paper(
        self,
        sampler: DistortionAwareSampler<'_>,
        outline: &Ellipse,
        i: usize,
        contrast: f32,
    ) -> bool {
        const STEPS: usize = 8;
        let ray = ray(outline, i);
        let at = |from: f64, to: f64, j: usize| {
            let k = from + (to - from) * j as f64 / STEPS as f64;
            sample(sampler, outline, ray, k)
        };
        let Some(v) = sample(sampler, outline, ray, self.outside) else {
            return false;
        };
        let (mut ink, mut beyond) = (v, v);
        for j in 0..=STEPS {
            let Some(further) = at(self.outside, self.reach, j) else {
                return false;
            };
            beyond = beyond.max(further);
            ink = at(self.inside, self.outside, j).map_or(ink, |v| ink.min(v));
        }
        let rise = v - ink;
        rise >= MIN_PAPER_RISE * contrast && beyond - v <= MAX_FURTHER_RISE * rise
    }

    /// Where the ink ends on rays from the centre of `outline`: on each ray
    /// the largest step from ink to paper between the means of two windows as
    /// wide as the gap to [`OUTSIDE`]. The code band's light sectors are
    /// narrower than that, and the mean suppresses pixel noise.
    pub(super) fn ink_ends(
        self,
        sampler: DistortionAwareSampler<'_>,
        outline: &Ellipse,
    ) -> Vec<[f64; 2]> {
        let step = STEP_PX / outline.mean_axis();
        let width = ((self.outside - 1.0) / step).round().max(1.0) as usize;
        let n = ((self.reach - self.inside) / step) as usize + 2 * width;
        let k_at = |j: f64| self.inside + (j - width as f64) * step;
        (0..RAYS)
            .filter_map(|i| {
                let ray = ray(outline, i);
                // Sums of the samples before each position.
                let mut sums = vec![0.0f32; n + 1];
                for j in 0..n {
                    sums[j + 1] = sums[j] + sample(sampler, outline, ray, k_at(j as f64 + 0.5))?;
                }
                let rise = |j: usize| sums[j + width] - 2.0 * sums[j] + sums[j - width];
                let end = (width..=n - width).max_by(|&a, &b| rise(a).total_cmp(&rise(b)))?;
                let k = k_at(end as f64);
                (rise(end) > 0.0).then_some([outline.cx + k * ray[0], outline.cy + k * ray[1]])
            })
            .collect()
    }
}

fn angle(i: usize) -> f64 {
    i as f64 * std::f64::consts::TAU / RAYS as f64
}

/// From the centre of `outline` to its `i`-th point.
fn ray(outline: &Ellipse, i: usize) -> [f64; 2] {
    let (s, c) = angle(i).sin_cos();
    let (sa, ca) = outline.angle.sin_cos();
    let (u, v) = (outline.a * c, outline.b * s);
    [ca * u - sa * v, sa * u + ca * v]
}

fn sample(
    sampler: DistortionAwareSampler<'_>,
    outline: &Ellipse,
    ray: [f64; 2],
    k: f64,
) -> Option<f32> {
    sampler.sample_checked(
        (outline.cx + k * ray[0]) as f32,
        (outline.cy + k * ray[1]) as f32,
    )
}

/// Median of the samples inside the image; `None` when fewer than half are.
fn median(samples: &[Option<f32>]) -> Option<f32> {
    let mut v: Vec<f32> = samples.iter().flatten().copied().collect();
    v.sort_by(f32::total_cmp);
    (2 * v.len() >= samples.len()).then(|| v[v.len() / 2])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{blur_gray, draw_ring_image};

    fn outline(cx: f64, a: f64, b: f64) -> Ellipse {
        Ellipse {
            cx,
            cy: 48.0,
            a,
            b,
            angle: 0.0,
        }
    }

    /// Only ink on one side counts: a displaced outline shows it, the true
    /// one and one that is short at both ends do not.
    #[test]
    fn ink_beyond_one_side_gives_a_displaced_outline_away() {
        let img = draw_ring_image(96, 96, [48.0, 48.0], 20.0, 9.8, 80, 180);
        let img = blur_gray(&img, 1.0);
        let sampler = DistortionAwareSampler::new(&img, None);
        let check = RimCheck::of(&TargetLayout::default_hex()).unwrap();
        let ink = |e: &Ellipse| check.one_sided_ink(sampler, e);
        assert_eq!(ink(&outline(48.0, 20.0, 20.0)), 0.0);
        assert!(ink(&outline(48.0, 16.5, 20.0)) < 0.01);
        let displaced = outline(50.5, 17.5, 18.0);
        assert!(ink(&displaced) > MAX_ONE_SIDED_INK);

        let ends = check.ink_ends(sampler, &displaced);
        assert_eq!(ends.len(), RAYS);
        for [x, y] in ends {
            let r = (x - 48.0).hypot(y - 48.0);
            assert!((r - 20.0).abs() < 0.8, "ink ends at {r}");
        }
    }

    /// Shade over the paper on one side is not ink; a ring whose far side the
    /// image cuts off gets no benefit of the doubt.
    #[test]
    fn dark_paper_is_not_ink_but_the_image_border_may_hide_it() {
        let img = draw_ring_image(96, 96, [48.0, 48.0], 20.0, 9.8, 80, 180);
        let img = blur_gray(&img, 1.0);
        let check = RimCheck::of(&TargetLayout::default_hex()).unwrap();
        let shaded = image::GrayImage::from_fn(96, 96, |x, y| {
            let v = f32::from(img.get_pixel(x, y)[0]);
            let light = (1.0 - 0.02 * (x as f32 - 48.0)).clamp(0.5, 1.0);
            image::Luma([(v * light) as u8])
        });
        let sampler = DistortionAwareSampler::new(&shaded, None);
        assert_eq!(
            check.one_sided_ink(sampler, &outline(48.0, 20.0, 20.0)),
            0.0
        );

        let cut = image::imageops::crop_imm(&img, 0, 0, 69, 96).to_image();
        let sampler = DistortionAwareSampler::new(&cut, None);
        let displaced = outline(45.5, 17.5, 18.0);
        assert!(check.one_sided_ink(sampler, &displaced) > MAX_ONE_SIDED_INK);
    }

    #[test]
    fn samples_stay_between_the_rings_of_the_target() {
        let wide = RimCheck::of(&TargetLayout::default_hex()).unwrap();
        assert_eq!((wide.outside, wide.reach), (OUTSIDE, REACH));
        // 5.376 mm rings at 11.8 mm: half way to the next one is at 1.097.
        let close = TargetLayout::coded_rect(11.8, 6, 6, 4.8, 3.2, 1.152).unwrap();
        let close = RimCheck::of(&close).unwrap();
        assert!((close.outside - 1.0975).abs() < 1e-3, "{close:?}");
        assert!(close.reach < 1.2, "{close:?}");
        let touching = TargetLayout::coded_rect(10.9, 6, 6, 4.8, 3.2, 1.152).unwrap();
        assert_eq!(RimCheck::of(&touching), None);
    }
}
