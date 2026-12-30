//! Dot anchoring: the board placement of a plain target's labeled patch,
//! decided by the evidence its origin dots leave in the image.
//!
//! A placement is a lattice symmetry `g` plus the relative-frame cell that
//! carries the triad (board cell `(0, 0)`), so its dots sit at known
//! fractional lattice positions — *sites*. Every site near the labeled patch
//! is measured once and every admissible placement is scored by the evidence
//! at its own dots; one scoring function decides both whether the dots are
//! seen and which placement they support.
//!
//! **Measuring a site** ([`measure_site`]). The labeled rings around the site
//! fix a local homography (so lens distortion and perspective do not move the
//! prediction), which gives the dot's projected centre and shape. A
//! least-squares fit of a disc of the dot's projected radius over a plane
//! background, in the ink-free gap around the site, returns the dot's
//! darkness amplitude. The amplitude at an empty site is not zero — the blurred
//! tails of the surrounding rings reach into the gap — but it is the same at
//! every equivalent site (a lattice translate) up to a drift with blur and
//! illumination, so each site is compared with a plane fitted through its
//! equivalent neighbours: `z = (amplitude − plane) / robust spread` ([`null_z`]).
//! Blur, exposure, contrast and the ring tails all cancel in that ratio, which
//! is why the template stays sharp ([`TEMPLATE_SIGMA_PX`]) whatever the blur:
//! the clutter the comparison must reject is the smooth ring tails, and a
//! template matched to a wide blur correlates with them (on a focus-gradient
//! capture of a plain rect board the blur-matched template separated dots from
//! empty sites worse than the sharp one). A site is compared only with sites
//! clipped alike ([`MAX_SATURATION_MISMATCH`], [`CLIPPING_RADIUS_SPACINGS`]):
//! a glare's halo lifts a band of empty sites together. A site clipped unlike
//! its equivalents ([`Site::beside_glare`]) is no evidence of its own.
//!
//! **Deciding** ([`resolve_by_dots`]). A site reads *present* (`z ≥`
//! [`Z_PRESENT`]), *absent* (`z ≤` [`Z_ABSENT`]) or undecided; present and
//! absent readings carry log-likelihood ratios set by their stated error
//! rates ([`P_FALSE_PRESENT`], [`P_FALSE_ABSENT`]), undecided and unmeasured
//! dots carry none. The placements' posterior under a uniform prior over every
//! admissible placement — those with no measured dot (triad out of view)
//! included — must leave the best one an error probability of at most
//! [`MAX_ANCHOR_ERROR`], with at least two of its dots present and all of
//! them measured; otherwise the origin stays unresolved. A dot beside a glare
//! counts as measured when it is as dark as the present ones ([`confirms`]).
//! Two dots alone single out a placement only when the alternatives they leave
//! open are refuted by an absent reading.

use std::collections::HashMap;

use nalgebra::{Matrix3, Matrix4, Vector3, Vector4};
use projective_grid::{Coord, expert::lattice::GridTransform};

use super::{
    CoordMap, OriginResolution, PatchFrame, homography_jacobian, lattice_mm, placement_homography,
};
use crate::detector::completion::coord_bbox;
use crate::homography::{estimate_homography_dlt, homography_project};
use crate::pipeline::symmetry::symmetry_table;
use crate::ring::MAD_TO_SIGMA;
use crate::ring::edge_sample::DistortionAwareSampler;
use crate::ring::photometric_center::norm_cdf;
use crate::target::{OriginFiducials, TargetLayout};

/// Labeled rings within this distance (lattice spacings) of a site fix its
/// local homography: the smallest radius that gives a surrounded frame. Two
/// spacings hold a dozen rings on a fully labeled patch; the wider radii
/// serve a sparsely labeled one (large rings, missed detections), and the
/// RMS bound keeps their homography local enough.
const FRAME_RADII_SPACINGS: [f64; 3] = [2.0, 3.0, 4.0];
/// Smallest fraction of a site's background window inside the image: a
/// window cut by the border still fits the plane and the dot when the dot is
/// whole and most of its background is there.
const MIN_WINDOW_IN_IMAGE: f64 = 0.5;
/// Fewest labeled rings for a site's local homography; they must also
/// surround the site (one in each quadrant), so the site is interpolated, not
/// extrapolated.
const MIN_FRAME_RINGS: usize = 6;
/// Largest RMS residual (lattice spacings) of a site's local homography. A
/// mislabeled ring is off by a whole spacing and lifts the RMS of the dozen
/// rings around a site far above this; centre noise stays far below it.
const MAX_FRAME_RMS_SPACINGS: f64 = 0.1;
/// Gaussian edge width (px) of the dot template: the printed disc seen
/// through about one pixel's integration, independent of the image blur (see
/// the module docs).
const TEMPLATE_SIGMA_PX: f64 = 1.0;
/// Smallest projected dot radius (px) that is measured.
const MIN_DOT_RADIUS_PX: f64 = 1.0;
/// The background window must reach this multiple of the projected dot radius
/// (else the dot fills the gap and has no background to stand against).
const MIN_WINDOW_DOT_RADII: f64 = 1.5;
/// Equivalent sites within this distance (lattice spacings) of a site are its
/// null reference.
const NULL_RADIUS_SPACINGS: f64 = 3.5;
/// Fewest measured equivalent sites for a null reference.
const MIN_NULL_SITES: usize = 8;
/// Fewest reference sites on each side of the site along both lattice axes
/// (a side where the image ends is excused). A reference cut by the edge of
/// the labeled patch extrapolates the empty-site level across the blur or
/// illumination change that stopped the labeling: on a focus-gradient
/// capture of a plain rect board, 5,317 such empty sites read `z > 5` at
/// 3.2e-3 (max 7.9), against 2.6e-5 (max 5.2) for 38,259 two-sided ones.
const MIN_NULL_PER_SIDE: usize = 3;
/// A site reads *present* at or above this `z`.
const Z_PRESENT: f64 = 5.0;
/// A site reads *absent* at or below this `z`.
const Z_ABSENT: f64 = 2.0;
/// Stated probability that an empty site reads present. Measured on a
/// focus-gradient capture of a plain rect board (38,259 empty sites over 115
/// views, blur σ 0.7–3 px): 1 site reached `z ≥ 5` (2.6e-5), none `z ≥ 5.3`;
/// rounded up 4× for margin. Synthetic scenes have a lighter tail.
const P_FALSE_PRESENT: f64 = 1e-4;
/// Stated probability that a dot reads absent: none of the 274 measured dots
/// of that capture read `z ≤ 2` (the lowest 2.9), and none in the synthetic
/// sweep whose other dots read present.
const P_FALSE_ABSENT: f64 = 1e-4;
/// Largest posterior probability that the accepted placement is wrong.
const MAX_ANCHOR_ERROR: f64 = 1e-3;
/// Fewest present dots of an accepted placement; its other dots must be
/// measured too (see [`resolve_by_dots`]).
const MIN_PRESENT_DOTS: usize = 2;
/// Placements this far (log-likelihood) below the best are not checked for a
/// full embedding: they count in the posterior's odds whether or not they
/// embed, which can only make the decision more cautious.
const NEGLIGIBLE_LOG_LR: f64 = 50.0;
/// Sites are keyed by their lattice position in units of `1 / SITE_KEY_SCALE`
/// lattice steps.
const SITE_KEY_SCALE: f64 = 1024.0;
/// Normalized intensity at which a sample is clipped (255).
const SATURATED: f64 = 254.5 / 255.0;
/// Largest excess of a site's clipped background fraction over the median of
/// its reference sites'. Clipping changes what the amplitude measures, so a
/// site clipped more than its references is no evidence of its own
/// ([`Site::beside_glare`]): paper
/// clipped everywhere is fine, a glare blob is not (on a synthetic plain
/// board one read as three present sites, a full false triad). The test is
/// one-sided because a site's own dot lowers its fraction: on clipped white
/// paper a dot blurred by σ ≥ 2 px darkens enough of its background to fall
/// more than 0.05 below the empty sites, which left every dot of a small
/// printed board unread.
const MAX_SATURATION_MISMATCH: f64 = 0.05;
/// Radius (lattice spacings) of a site's neighbourhood checked for local
/// clipping. A glare's halo raises the background beyond its clipped core;
/// on a synthetic hex board its flank put a cluster of empty sites at
/// `z ≈ 4–6`, three of them a full false triad, with clipped pixels within
/// one spacing of each. Where a site's neighbourhood clips by more than
/// [`MAX_SATURATION_MISMATCH`] and its reference sites' (median) do not, the
/// clipping is local and the site is beside a glare; paper clipped
/// across the image (a clean render) clips every reference alike.
const CLIPPING_RADIUS_SPACINGS: f64 = 1.0;
/// Smallest amplitude, relative to the weakest present dot of a placement, of
/// a dot beside a glare that confirms the placement ([`Site::beside_glare`]).
/// All dots of a board are printed alike; a halo's flank is not a dot's
/// darkness. On rendered views of a plain board under point lights the dots
/// beside a glare keep 0.72 to 1.0 of the others' amplitude, and no empty site
/// exceeds 0.05 of it.
const MIN_CONFIRMING_AMPLITUDE: f64 = 0.5;
/// Samples per radius of the neighbourhood's clipped fraction.
const CLIPPING_GRID: f64 = 12.0;
/// Quantization noise of an 8-bit image, normalized intensity: the floor of a
/// site amplitude's standard error.
const QUANT_NOISE: f64 = 1.0 / (255.0 * 3.464_101_615_137_754_6);

/// Quantized lattice position of a site.
type SiteKey = [i64; 2];

fn site_key(p: [f64; 2]) -> SiteKey {
    [
        (p[0] * SITE_KEY_SCALE).round() as i64,
        (p[1] * SITE_KEY_SCALE).round() as i64,
    ]
}

/// A candidate dot position in the relative lattice frame and what was
/// measured there.
struct Site {
    /// Fractional relative-frame lattice coordinate.
    pos: [f64; 2],
    /// Fitted dot darkness and its standard error, when measurable.
    measurement: Option<Measurement>,
    /// Normalized amplitude against equivalent sites, when it has a reference.
    z: Option<f64>,
    /// The site has a reference but is clipped unlike it: its `z` is no
    /// evidence of its own, and can only confirm what the placement's other
    /// dots say ([`confirms`]).
    beside_glare: bool,
}

impl Site {
    /// What the site says on its own; `None` when it is not measured or
    /// beside a glare.
    fn reading(&self) -> Option<Reading> {
        self.z.filter(|_| !self.beside_glare).map(Reading::of)
    }
}

/// Whether a dot site beside a glare looks like the placement's present dots:
/// it stands out of its equivalent sites and is about as dark as the weakest of
/// them.
fn confirms(site: &Site, weakest_present: f64) -> bool {
    site.beside_glare
        && site.z.is_some_and(|z| z >= Z_PRESENT)
        && site
            .measurement
            .is_some_and(|m| m.amplitude >= MIN_CONFIRMING_AMPLITUDE * weakest_present)
}

#[derive(Clone, Copy)]
struct Measurement {
    /// Darkness amplitude of the dot template (normalized intensity).
    amplitude: f64,
    /// Standard error of `amplitude` from the fit's residual.
    std_error: f64,
    /// Fraction of the window's background samples that are clipped.
    saturated: f64,
    /// Fraction of clipped pixels within [`CLIPPING_RADIUS_SPACINGS`] of
    /// the site, rings included.
    clipped_nearby: f64,
}

/// What a dot of a placement says about it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Reading {
    Present,
    Absent,
    Undecided,
}

impl Reading {
    fn of(z: f64) -> Self {
        if z >= Z_PRESENT {
            Self::Present
        } else if z <= Z_ABSENT {
            Self::Absent
        } else {
            Self::Undecided
        }
    }

    /// Log-likelihood ratio (dot vs. empty site) of the reading.
    fn log_lr(self) -> f64 {
        match self {
            Self::Present => -P_FALSE_PRESENT.ln(),
            Self::Absent => P_FALSE_ABSENT.ln(),
            Self::Undecided => 0.0,
        }
    }
}

/// One admissible placement with measured evidence.
struct Scored {
    map: CoordMap,
    log_lr: f64,
    n_present: usize,
    /// Dots with a reading of their own, and those beside a glare that confirm
    /// the present ones ([`confirms`]).
    n_measured: usize,
}

/// Fixed geometry shared by every site measurement.
struct SiteGeometry<'a> {
    patch: &'a PatchFrame,
    /// Labeled ring centres (working px) by relative-frame coordinate.
    rings: HashMap<Coord, [f64; 2]>,
    spacing_mm: f64,
    dot_radius_mm: f64,
    outer_draw_radius_mm: f64,
    /// Upper bound on the background window radius (mm): half the distance
    /// to the nearest other site, so no neighbouring dot's ink enters it.
    max_window_mm: f64,
    /// Lattice steps covering a disc of the largest frame radius.
    frame_steps: i32,
}

/// Lattice steps (per axis) that cover a disc of `radius_mm` around any
/// point: `radius / σ_min(B)` for the lattice basis `B`.
fn lattice_steps_covering(basis: [[f64; 2]; 2], radius_mm: f64) -> i32 {
    let [a, b] = basis;
    // Singular values of the 2×2 matrix with columns a, b.
    let (p, q, r) = (
        a[0] * a[0] + a[1] * a[1],
        a[0] * b[0] + a[1] * b[1],
        b[0] * b[0] + b[1] * b[1],
    );
    let mean = 0.5 * (p + r);
    let dev = (0.25 * (p - r) * (p - r) + q * q).sqrt();
    let sigma_min = (mean - dev).max(0.0).sqrt();
    if sigma_min <= 0.0 {
        return 0;
    }
    (radius_mm / sigma_min).ceil() as i32 + 1
}

/// Resolve the board placement of the labeled patch from its origin dots
/// (module docs). `None` — the origin stays unresolved — when the patch is
/// degenerate, no placement embeds it, or the best placement does not leave
/// an error probability of at most [`MAX_ANCHOR_ERROR`] on at least
/// [`MIN_PRESENT_DOTS`] present dots with every dot measured.
///
/// The posterior treats the readings as independent; the false presents that
/// do occur are not — they cluster where the background departs from its
/// neighbours' (a glare halo's flank, the edge of the labeled patch). Two
/// adjacent false presents next to an unmeasurable site anchored a synthetic
/// view whose triad was out of view, so an unmeasured dot is not left to the
/// prior: every dot of the accepted placement must have been measured, or
/// confirm the others from beside a glare ([`confirms`]).
pub(super) fn resolve_by_dots(
    entries: &[(Coord, [f64; 2])],
    target: &TargetLayout,
    sampler: DistortionAwareSampler<'_>,
    fiducials: &OriginFiducials,
) -> Option<OriginResolution> {
    let Some(patch) = PatchFrame::fit(entries, target) else {
        tracing::info!("origin anchor: degenerate labeled patch");
        return None;
    };
    let symmetries = admissible_symmetries(target, &patch)?;
    let anchors = AnchorCells::around(entries, &symmetries)?;
    let sites = measure_sites(
        entries,
        target,
        &patch,
        fiducials,
        sampler,
        &symmetries,
        &anchors,
    );
    let (mut scored, n_quiet) = score_placements(entries, target, &symmetries, &anchors, &sites)?;

    // Best first; ties go to the smaller placement key (`CoordMap::key`), so
    // the ranking is a total order independent of the order the symmetries
    // were enumerated in. The bounding-box test of `score_placements` is
    // exact on rect boards; the full embedding test runs on every placement
    // that can still matter.
    scored.sort_by(|a, b| {
        b.log_lr
            .total_cmp(&a.log_lr)
            .then_with(|| a.map.key().cmp(&b.map.key()))
    });
    let embeds = |map: &CoordMap| {
        entries
            .iter()
            .all(|(c, _)| target.lattice_cell_xy_mm(map.apply(*c)).is_some())
    };
    let Some(best) = scored.iter().find(|s| embeds(&s.map)) else {
        tracing::info!(
            n_quiet,
            "origin anchor: no placement with a measured dot admits the labeled patch"
        );
        return None;
    };
    // Posterior odds against the best: every other admissible placement,
    // those without a measured dot at likelihood ratio 1.
    let others: f64 = scored
        .iter()
        .filter(|s| !std::ptr::eq(*s, best))
        .filter(|s| s.log_lr <= best.log_lr - NEGLIGIBLE_LOG_LR || embeds(&s.map))
        .map(|s| (s.log_lr - best.log_lr).exp())
        .sum::<f64>()
        + n_quiet as f64 * (-best.log_lr).exp();
    let p_error = others / (1.0 + others);
    let readings = || sites.values().filter_map(Site::reading);
    let n_measured_sites = readings().count();
    let n_present_sites = readings().filter(|r| *r == Reading::Present).count();
    let n_dots = symmetries.first().map_or(0, |(_, offsets)| offsets.len());
    let accepted = p_error <= MAX_ANCHOR_ERROR
        && best.n_present >= MIN_PRESENT_DOTS
        && best.n_measured == n_dots;
    tracing::info!(
        accepted,
        p_error,
        best_log_lr = best.log_lr,
        best_present = best.n_present,
        best_measured = best.n_measured,
        n_measured_sites,
        n_present_sites,
        n_quiet,
        "origin anchor: dot evidence"
    );
    if !accepted {
        return None;
    }
    let h = placement_homography(entries, best.map, target)?;
    Some(OriginResolution {
        coord_map: best.map,
        h,
    })
}

/// The lattice symmetries a placement may apply, each with the dots' offsets
/// from the anchor cell in the relative frame.
///
/// Board coords are `g·rel + t`, so a dot at board offset `d` from the anchor
/// cell sits at `g⁻¹·d` from it in the relative frame. board→image = patch
/// homography ∘ (board → relative), and the latter reverses orientation
/// exactly when `g` does, so only symmetries of the patch homography's
/// handedness are physical. This also admits the reflected placements when
/// canonicalization left the relative frame mirrored
/// (`assign::canonicalize_entries`, no `+u`/`+v` neighbour pair).
fn admissible_symmetries(
    target: &TargetLayout,
    patch: &PatchFrame,
) -> Option<Vec<(GridTransform, Vec<[f64; 2]>)>> {
    let triad = triad_offsets(target)?;
    Some(
        symmetry_table(target.lattice_kind())
            .iter()
            .filter(|g| g.determinant() * patch.orientation > 0)
            .filter_map(|&g| {
                let mi = g.inverse()?.matrix();
                let offsets = triad
                    .iter()
                    .map(|d| {
                        [
                            f64::from(mi[0][0]) * d[0] + f64::from(mi[0][1]) * d[1],
                            f64::from(mi[1][0]) * d[0] + f64::from(mi[1][1]) * d[1],
                        ]
                    })
                    .collect();
                Some((g, offsets))
            })
            .collect(),
    )
}

/// The relative-frame cells that may carry the triad: the labeled patch's
/// bounding box, expanded so far that any farther anchor cell puts every dot
/// outside it.
struct AnchorCells {
    min: Coord,
    max: Coord,
}

impl AnchorCells {
    fn around(
        entries: &[(Coord, [f64; 2])],
        symmetries: &[(GridTransform, Vec<[f64; 2]>)],
    ) -> Option<Self> {
        let (min, max) = coord_bbox(entries.iter().map(|(c, _)| *c))?;
        let margin = symmetries
            .iter()
            .flat_map(|(_, offs)| offs.iter().flat_map(|o| [o[0].abs(), o[1].abs()]))
            .fold(0.0f64, f64::max)
            .ceil() as i32
            + 1;
        Some(Self {
            min: Coord::new(min.u - margin, min.v - margin),
            max: Coord::new(max.u + margin, max.v + margin),
        })
    }

    fn iter(&self) -> impl Iterator<Item = (i32, i32)> + '_ {
        (self.min.u..=self.max.u).flat_map(move |u| (self.min.v..=self.max.v).map(move |v| (u, v)))
    }
}

/// Every candidate dot site of every placement, measured once and normalized
/// against its equivalent neighbours.
fn measure_sites(
    entries: &[(Coord, [f64; 2])],
    target: &TargetLayout,
    patch: &PatchFrame,
    fiducials: &OriginFiducials,
    sampler: DistortionAwareSampler<'_>,
    symmetries: &[(GridTransform, Vec<[f64; 2]>)],
    anchors: &AnchorCells,
) -> HashMap<SiteKey, Site> {
    let mut sites: HashMap<SiteKey, Site> = HashMap::new();
    for (_, offsets) in symmetries {
        for (au, av) in anchors.iter() {
            for o in offsets {
                let pos = [f64::from(au) + o[0], f64::from(av) + o[1]];
                // Symmetries reach one site with positions a few ULP apart;
                // keep the smallest, so the measured position does not
                // depend on the order they are enumerated in.
                sites
                    .entry(site_key(pos))
                    .and_modify(|s| {
                        let smaller = pos[0]
                            .total_cmp(&s.pos[0])
                            .then(pos[1].total_cmp(&s.pos[1]))
                            .is_lt();
                        if smaller {
                            s.pos = pos;
                        }
                    })
                    .or_insert(Site {
                        pos,
                        measurement: None,
                        z: None,
                        beside_glare: false,
                    });
            }
        }
    }
    let geometry = SiteGeometry::new(entries, target, patch, fiducials, symmetries);
    for site in sites.values_mut() {
        site.measurement = measure_site(&geometry, sampler, site.pos);
    }
    normalize_sites(&mut sites, &geometry, sampler);
    sites
}

/// Score every admissible placement that has a measured dot, and count the
/// admissible placements without one (their log-likelihood ratio is 0).
/// Admissible here: the mapped patch's bounding box lies on the board's,
/// which is exact on rect boards and an over-count elsewhere (the full
/// embedding test follows in [`resolve_by_dots`]).
fn score_placements(
    entries: &[(Coord, [f64; 2])],
    target: &TargetLayout,
    symmetries: &[(GridTransform, Vec<[f64; 2]>)],
    anchors: &AnchorCells,
    sites: &HashMap<SiteKey, Site>,
) -> Option<(Vec<Scored>, usize)> {
    let (board_min, board_max) =
        coord_bbox(target.cells().iter().map(|cell| cell.coord.lattice()))?;
    let mut scored: Vec<Scored> = Vec::new();
    let mut n_admissible = 0usize;
    for (g, offsets) in symmetries {
        let m = g.matrix();
        let (mapped_min, mapped_max) = coord_bbox(entries.iter().map(|(c, _)| g.apply(*c)))?;
        let fits = |extent_board: i32, extent_patch: i32| (extent_board - extent_patch + 1).max(0);
        n_admissible += (fits(board_max.u - board_min.u, mapped_max.u - mapped_min.u)
            * fits(board_max.v - board_min.v, mapped_max.v - mapped_min.v))
            as usize;
        for (au, av) in anchors.iter() {
            // c ↦ g·c + t with g·a + t = (0, 0): the anchor cell `a` carries
            // the triad.
            let t = [
                -(m[0][0] * au + m[0][1] * av),
                -(m[1][0] * au + m[1][1] * av),
            ];
            let fits_board = mapped_min.u + t[0] >= board_min.u
                && mapped_min.v + t[1] >= board_min.v
                && mapped_max.u + t[0] <= board_max.u
                && mapped_max.v + t[1] <= board_max.v;
            if !fits_board {
                continue;
            }
            let mut log_lr = 0.0;
            let (mut n_measured, mut n_present) = (0usize, 0usize);
            let mut weakest_present = f64::INFINITY;
            let dots = offsets
                .iter()
                .filter_map(|o| sites.get(&site_key([f64::from(au) + o[0], f64::from(av) + o[1]])));
            for site in dots.clone() {
                if let Some(r) = site.reading() {
                    n_measured += 1;
                    log_lr += r.log_lr();
                    if let (Reading::Present, Some(m)) = (r, site.measurement) {
                        n_present += 1;
                        weakest_present = weakest_present.min(m.amplitude);
                    }
                }
            }
            // A dot beside a glare adds no likelihood; it only completes a
            // placement its other dots already show.
            if n_present >= MIN_PRESENT_DOTS {
                n_measured += dots.filter(|s| confirms(s, weakest_present)).count();
            }
            if n_measured > 0 {
                scored.push(Scored {
                    map: CoordMap::new(*g, t),
                    log_lr,
                    n_present,
                    n_measured,
                });
            }
        }
    }
    let n_quiet = n_admissible.saturating_sub(scored.len());
    Some((scored, n_quiet))
}

impl<'a> SiteGeometry<'a> {
    /// Whether the ring a (fractional) relative lattice position would carry
    /// leaves the image: its projection through the patch homography,
    /// padded by the ring's outer radius, is not all inside it. Such a ring
    /// is missing from the labeling because the image ends, not because the
    /// detector failed there.
    fn off_image(&self, sampler: DistortionAwareSampler<'_>, pos: [f64; 2]) -> bool {
        let p_mm = self.patch.mm(pos);
        let p = homography_project(&self.patch.h, p_mm[0], p_mm[1]);
        let j = self.patch.jacobian(pos);
        let r = self.outer_draw_radius_mm * (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs().sqrt();
        [[r, 0.0], [-r, 0.0], [0.0, r], [0.0, -r]].iter().any(|d| {
            sampler
                .sample_checked((p[0] + d[0]) as f32, (p[1] + d[1]) as f32)
                .is_none()
        })
    }

    fn new(
        entries: &[(Coord, [f64; 2])],
        target: &TargetLayout,
        patch: &'a PatchFrame,
        fiducials: &OriginFiducials,
        symmetries: &[(GridTransform, Vec<[f64; 2]>)],
    ) -> Self {
        let spacing_mm = f64::from(target.min_center_spacing_mm());
        // Distinct site positions modulo the lattice: the nearest other site
        // is a lattice translate of one of them.
        let mut classes: Vec<[f64; 2]> = Vec::new();
        for (_, offsets) in symmetries {
            for o in offsets {
                let frac = [o[0].rem_euclid(1.0), o[1].rem_euclid(1.0)];
                if !classes.iter().any(|c| site_key(*c) == site_key(frac)) {
                    classes.push(frac);
                }
            }
        }
        let mut min_separation_mm = f64::INFINITY;
        for a in &classes {
            for b in &classes {
                for du in -2..=2 {
                    for dv in -2..=2 {
                        let d = lattice_mm(
                            patch.basis,
                            [b[0] - a[0] + f64::from(du), b[1] - a[1] + f64::from(dv)],
                        );
                        let dist = d[0].hypot(d[1]);
                        if dist > 1e-6 * spacing_mm {
                            min_separation_mm = min_separation_mm.min(dist);
                        }
                    }
                }
            }
        }
        Self {
            patch,
            rings: entries.iter().copied().collect(),
            spacing_mm,
            dot_radius_mm: f64::from(fiducials.dot_radius_mm),
            outer_draw_radius_mm: f64::from(target.outer_draw_radius_mm()),
            max_window_mm: 0.5 * min_separation_mm,
            frame_steps: lattice_steps_covering(
                patch.basis,
                FRAME_RADII_SPACINGS[FRAME_RADII_SPACINGS.len() - 1] * spacing_mm,
            ),
        }
    }
}

/// Fit the dot template at a site: the dot's darkness amplitude over a plane
/// background in the gap around it, with its standard error. `None` when the
/// site is not surrounded by labeled rings that agree on a local homography,
/// the projected dot is too small, the gap leaves no background, or the
/// image border cuts the dot or half of its window.
fn measure_site(
    geo: &SiteGeometry<'_>,
    sampler: DistortionAwareSampler<'_>,
    pos: [f64; 2],
) -> Option<Measurement> {
    let site_mm = geo.patch.mm(pos);
    let frame = local_frame(geo, sampler, pos)?;
    let j = homography_jacobian(&frame.h, site_mm);
    let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if !det.is_normal() {
        return None;
    }
    let scale = det.abs().sqrt(); // px per mm
    if frame.rms_px > MAX_FRAME_RMS_SPACINGS * geo.spacing_mm * scale {
        return None;
    }
    let r_px = geo.dot_radius_mm * scale;
    let window_px =
        (frame.nearest_cell_mm - geo.outer_draw_radius_mm).min(geo.max_window_mm) * scale;
    if r_px < MIN_DOT_RADIUS_PX || window_px < MIN_WINDOW_DOT_RADII * r_px {
        return None;
    }
    let dot = ProjectedDot {
        center: homography_project(&frame.h, site_mm[0], site_mm[1]),
        // Working px → board mm around the site, for the dot's projected
        // shape.
        px_to_mm: [
            [j[1][1] / det, -j[0][1] / det],
            [-j[1][0] / det, j[0][0] / det],
        ],
        scale,
        r_px,
    };
    let (amplitude, std_error, saturated) = fit_dot(sampler, &dot, window_px)?;
    Some(Measurement {
        amplitude,
        std_error,
        saturated,
        clipped_nearby: clipped_fraction(
            sampler,
            &frame.h,
            site_mm,
            CLIPPING_RADIUS_SPACINGS * geo.spacing_mm,
        ),
    })
}

/// A site's local board-mm → working-px homography.
struct LocalFrame {
    h: Matrix3<f64>,
    /// RMS residual (px) of the labeled rings it was fitted on.
    rms_px: f64,
    /// Distance (mm) from the site to the nearest lattice cell.
    nearest_cell_mm: f64,
}

/// A labeled ring near a site.
#[derive(Clone, Copy)]
struct FrameRing {
    dist_mm: f64,
    mm: [f64; 2],
    px: [f64; 2],
    quadrant: Option<usize>,
}

/// The local homography of a site from the labeled rings within the
/// smallest of [`FRAME_RADII_SPACINGS`] that holds [`MIN_FRAME_RINGS`] of
/// them surrounding the site.
fn local_frame(
    geo: &SiteGeometry<'_>,
    sampler: DistortionAwareSampler<'_>,
    pos: [f64; 2],
) -> Option<LocalFrame> {
    let site_mm = geo.patch.mm(pos);
    let base = [pos[0].floor() as i32, pos[1].floor() as i32];
    // Per quadrant the nearest cell (distance, lattice position).
    let mut near: Vec<FrameRing> = Vec::new();
    let mut nearest_in_quadrant = [(f64::INFINITY, [0.0f64; 2]); 4];
    let mut nearest_cell_mm = f64::INFINITY;
    for du in -geo.frame_steps..=geo.frame_steps {
        for dv in -geo.frame_steps..=geo.frame_steps {
            let c = Coord::new(base[0] + du, base[1] + dv);
            let c_pos = [f64::from(c.u), f64::from(c.v)];
            let c_mm = geo.patch.mm(c_pos);
            let d = [c_mm[0] - site_mm[0], c_mm[1] - site_mm[1]];
            let dist = d[0].hypot(d[1]);
            nearest_cell_mm = nearest_cell_mm.min(dist);
            let quadrant = (d[0] != 0.0 && d[1] != 0.0)
                .then(|| usize::from(d[0] > 0.0) + 2 * usize::from(d[1] > 0.0));
            if let Some(q) = quadrant
                && dist < nearest_in_quadrant[q].0
            {
                nearest_in_quadrant[q] = (dist, c_pos);
            }
            if let Some(&px) = geo.rings.get(&c) {
                near.push(FrameRing {
                    dist_mm: dist,
                    mm: c_mm,
                    px,
                    quadrant,
                });
            }
        }
    }
    // A quadrant without a labeled ring is excused only where the image ends
    // (the site is then extrapolated by at most half a spacing); a ring the
    // detector missed inside the image leaves the site unmeasured.
    let excused: [bool; 4] = std::array::from_fn(|q| {
        nearest_in_quadrant[q].0.is_finite() && geo.off_image(sampler, nearest_in_quadrant[q].1)
    });
    let radius_mm = FRAME_RADII_SPACINGS
        .iter()
        .map(|r| r * geo.spacing_mm)
        .find(|&radius_mm| {
            let mut quadrants = 0u8;
            let mut n = 0usize;
            for ring in near.iter().filter(|ring| ring.dist_mm <= radius_mm) {
                n += 1;
                if let Some(q) = ring.quadrant {
                    quadrants |= 1 << q;
                }
            }
            n >= MIN_FRAME_RINGS && (0..4).all(|q| quadrants & (1 << q) != 0 || excused[q])
        })?;
    let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = near
        .iter()
        .filter(|ring| ring.dist_mm <= radius_mm)
        .map(|ring| (ring.mm, ring.px))
        .unzip();
    let h = estimate_homography_dlt(&src, &dst).ok()?;
    let sq_err: f64 = src
        .iter()
        .zip(&dst)
        .map(|(s, d)| {
            let p = homography_project(&h, s[0], s[1]);
            (p[0] - d[0]).powi(2) + (p[1] - d[1]).powi(2)
        })
        .sum();
    Some(LocalFrame {
        h,
        rms_px: (sq_err / src.len() as f64).sqrt(),
        nearest_cell_mm,
    })
}

/// A dot's predicted image: centre (px), working px → board mm map, px per
/// mm and radius (px).
struct ProjectedDot {
    center: [f64; 2],
    px_to_mm: [[f64; 2]; 2],
    scale: f64,
    r_px: f64,
}

/// Least-squares fit of `[1, x, y, −template]` over the window around a
/// projected dot: the dot's amplitude, its standard error and the clipped
/// fraction of the window's background.
fn fit_dot(
    sampler: DistortionAwareSampler<'_>,
    dot: &ProjectedDot,
    window_px: f64,
) -> Option<(f64, f64, f64)> {
    let (c, ji, r_px) = (dot.center, dot.px_to_mm, dot.r_px);
    // The dot and its edge must be inside the image (checked again per
    // sample below); this rejects far-off sites before their window is
    // walked.
    let dot_reach = r_px + 2.0 * TEMPLATE_SIGMA_PX;
    let dot_in_image = [
        [0.0, 0.0],
        [dot_reach, 0.0],
        [-dot_reach, 0.0],
        [0.0, dot_reach],
        [0.0, -dot_reach],
    ]
    .iter()
    .all(|d| {
        sampler
            .sample_checked((c[0] + d[0]) as f32, (c[1] + d[1]) as f32)
            .is_some()
    });
    if !dot_in_image {
        return None;
    }
    // The window is sampled on the working-pixel grid around the dot, so
    // (without a distortion mapper) every sample is a pixel, not an
    // interpolation of four: interpolation smooths noise by an amount that
    // depends on the site's sub-pixel phase, which made the clipped fraction
    // of noisy white paper differ between equivalent sites.
    let reach = window_px.ceil() as i32 + 1;
    let grid = [c[0].round(), c[1].round()];
    let mut ata = Matrix4::<f64>::zeros();
    let mut atb = Vector4::<f64>::zeros();
    let (mut sum_sq, mut n, mut n_window) = (0.0f64, 0usize, 0usize);
    let (mut n_background, mut n_saturated) = (0usize, 0usize);
    for iy in -reach..=reach {
        for ix in -reach..=reach {
            let p = [grid[0] + f64::from(ix), grid[1] + f64::from(iy)];
            let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
            if dx * dx + dy * dy > window_px * window_px {
                continue;
            }
            n_window += 1;
            // Distance from the dot centre in "projected dot radii", scaled
            // back to px: an ellipse under perspective.
            let q = [ji[0][0] * dx + ji[0][1] * dy, ji[1][0] * dx + ji[1][1] * dy];
            let rho = q[0].hypot(q[1]) * dot.scale;
            // The window may be cut by the image border; the dot and its
            // edge may not.
            let Some(value) = sampler.sample_checked(p[0] as f32, p[1] as f32) else {
                if rho <= dot_reach {
                    return None;
                }
                continue;
            };
            let value = f64::from(value);
            let template = norm_cdf((r_px - rho) / TEMPLATE_SIGMA_PX)
                + norm_cdf((r_px + rho) / TEMPLATE_SIGMA_PX)
                - 1.0;
            // Clipping is counted on the background, where a dot and an
            // empty site see the same paper.
            if rho > dot_reach {
                n_background += 1;
                n_saturated += usize::from(value >= SATURATED);
            }
            let row = Vector4::new(1.0, dx / window_px, dy / window_px, -template);
            ata += row * row.transpose();
            atb += row * value;
            sum_sq += value * value;
            n += 1;
        }
    }
    if (n as f64) < MIN_WINDOW_IN_IMAGE * n_window as f64 {
        return None;
    }
    let inv = ata.try_inverse()?;
    let coef = inv * atb;
    let dof = n.checked_sub(4).filter(|&d| d > 0)? as f64;
    let rss = (sum_sq - coef.dot(&atb)).max(0.0);
    let noise = (rss / dof).sqrt().max(QUANT_NOISE);
    let var = inv[(3, 3)];
    (var > 0.0 && coef[3].is_finite()).then(|| {
        (
            coef[3],
            noise * var.sqrt(),
            n_saturated as f64 / n_background.max(1) as f64,
        )
    })
}

/// Whether a site's neighbourhood clips where its reference sites' do not
/// ([`CLIPPING_RADIUS_SPACINGS`]).
fn locally_clipped(site: f64, reference_median: f64) -> bool {
    site > reference_median + MAX_SATURATION_MISMATCH && reference_median <= MAX_SATURATION_MISMATCH
}

/// Fraction of clipped pixels in a board disc of `radius_mm` around
/// `center_mm`, sampled through the site's homography `h` on a grid of
/// [`CLIPPING_GRID`] steps per radius, so lattice-equivalent sites sample
/// the same board pattern whatever the perspective; samples off the image are
/// left out.
fn clipped_fraction(
    sampler: DistortionAwareSampler<'_>,
    h: &Matrix3<f64>,
    center_mm: [f64; 2],
    radius_mm: f64,
) -> f64 {
    let step = radius_mm / CLIPPING_GRID;
    let reach = CLIPPING_GRID as i32;
    let (mut n, mut n_clipped) = (0usize, 0usize);
    for iy in -reach..=reach {
        for ix in -reach..=reach {
            let (dx, dy) = (f64::from(ix) * step, f64::from(iy) * step);
            if dx * dx + dy * dy > radius_mm * radius_mm {
                continue;
            }
            let p = homography_project(h, center_mm[0] + dx, center_mm[1] + dy);
            if let Some(value) = sampler.sample_checked(p[0] as f32, p[1] as f32) {
                n += 1;
                n_clipped += usize::from(f64::from(value) >= SATURATED);
            }
        }
    }
    n_clipped as f64 / n.max(1) as f64
}

/// Normalize every measured site against its equivalent neighbours (lattice
/// translates within [`NULL_RADIUS_SPACINGS`]) with [`null_z`]. Sites without
/// a reference of at least [`MIN_NULL_SITES`], two-sided along both axes, keep
/// `z = None`; a side is excused only where the image ends (every equivalent
/// site one step that way is off the image), never at the edge of the labeled
/// patch. A site clipped unlike its reference ([`MAX_SATURATION_MISMATCH`]) is
/// marked [`Site::beside_glare`].
fn normalize_sites(
    sites: &mut HashMap<SiteKey, Site>,
    geo: &SiteGeometry<'_>,
    sampler: DistortionAwareSampler<'_>,
) {
    let patch = geo.patch;
    let radius_mm = NULL_RADIUS_SPACINGS * geo.spacing_mm;
    let steps = lattice_steps_covering(patch.basis, radius_mm);
    let step = SITE_KEY_SCALE as i64;
    let mut z_of: Vec<(SiteKey, f64, bool)> = Vec::new();
    let mut reference: Vec<([f64; 2], f64)> = Vec::new();
    let mut residuals: Vec<f64> = Vec::new();
    let mut reference_saturated: Vec<f64> = Vec::new();
    let mut reference_clipped: Vec<f64> = Vec::new();
    for (key, site) in sites.iter() {
        let Some(m) = site.measurement else { continue };
        reference.clear();
        reference_saturated.clear();
        reference_clipped.clear();
        let mut sides = [0usize; 4];
        for du in -steps..=steps {
            for dv in -steps..=steps {
                if du == 0 && dv == 0 {
                    continue;
                }
                let other = [key[0] + i64::from(du) * step, key[1] + i64::from(dv) * step];
                let Some(om) = sites.get(&other).and_then(|s| s.measurement) else {
                    continue;
                };
                let d = lattice_mm(patch.basis, [f64::from(du), f64::from(dv)]);
                if d[0].hypot(d[1]) > radius_mm {
                    continue;
                }
                reference.push(([d[0] / geo.spacing_mm, d[1] / geo.spacing_mm], om.amplitude));
                reference_saturated.push(om.saturated);
                reference_clipped.push(om.clipped_nearby);
                sides[0] += usize::from(d[0] < 0.0);
                sides[1] += usize::from(d[0] > 0.0);
                sides[2] += usize::from(d[1] < 0.0);
                sides[3] += usize::from(d[1] > 0.0);
            }
        }
        let side_off_image = |side: usize| {
            let mut neighbours = (-1i32..=1)
                .flat_map(|du| (-1i32..=1).map(move |dv| (du, dv)))
                .filter(|&(du, dv)| {
                    let d = lattice_mm(patch.basis, [f64::from(du), f64::from(dv)]);
                    match side {
                        0 => d[0] < 0.0,
                        1 => d[0] > 0.0,
                        2 => d[1] < 0.0,
                        _ => d[1] > 0.0,
                    }
                })
                .peekable();
            neighbours.peek().is_some()
                && neighbours.all(|(du, dv)| {
                    geo.off_image(
                        sampler,
                        [site.pos[0] + f64::from(du), site.pos[1] + f64::from(dv)],
                    )
                })
        };
        let two_sided = (0..4).all(|side| sides[side] >= MIN_NULL_PER_SIDE || side_off_image(side));
        if reference.len() < MIN_NULL_SITES || !two_sided {
            continue;
        }
        let beside_glare = m.saturated - median(&mut reference_saturated) > MAX_SATURATION_MISMATCH
            || locally_clipped(m.clipped_nearby, median(&mut reference_clipped));
        if let Some(z) = null_z(m.amplitude, m.std_error, &reference, &mut residuals) {
            z_of.push((*key, z, beside_glare));
        }
    }
    for (key, z, beside_glare) in z_of {
        if let Some(site) = sites.get_mut(&key) {
            site.z = Some(z);
            site.beside_glare = beside_glare;
        }
    }
}

/// Reweighting rounds of the plane fit in [`null_z`]; the weights settle in a
/// few.
const PLANE_FIT_ROUNDS: usize = 8;
/// Residual (robust sigmas) at which a reference site loses its weight in the
/// plane fit: another dot, a speck or a ring's leftover ink.
const PLANE_FIT_CUTOFF: f64 = 3.0;
/// Smallest determinant of the weighted normal matrix, relative to the
/// unweighted one: the references that keep their weight must still span both
/// directions, or the plane is not determined and the site is not read.
const MIN_PLANE_SUPPORT: f64 = 1e-3;

/// `z` of an amplitude against its reference amplitudes, each with its offset
/// from the site (lattice spacings). The empty-site level drifts across the
/// reference window with blur and illumination, so the level at the site is
/// read from a plane fitted robustly (bisquare weights) to the amplitudes, and
/// only the scatter about that plane is noise. `z` is the distance from the
/// plane at the site over that scatter, widened by the plane's own uncertainty
/// there (small amid the references, larger where they lie on one side), or
/// over the amplitude's standard error, whichever is larger. `None` when the
/// references do not determine a plane.
///
/// The caller's [`MIN_NULL_SITES`] references bound the small-sample factor
/// `n / (n − 3)` by 8/5 and cannot all lie on one line: a line through the
/// site holds at most six lattice translates within [`NULL_RADIUS_SPACINGS`].
/// `residuals` is scratch.
fn null_z(
    amplitude: f64,
    std_error: f64,
    reference: &[([f64; 2], f64)],
    residuals: &mut Vec<f64>,
) -> Option<f64> {
    let row = |d: [f64; 2]| Vector3::new(1.0, d[0], d[1]);
    // Weighted normal equations; the weight of a reference is a function of
    // its residual to the previous plane.
    let normal = |weight: &dyn Fn(Vector3<f64>, f64) -> f64| {
        let (mut ata, mut atb) = (Matrix3::zeros(), Vector3::zeros());
        for &(d, a) in reference {
            let x = row(d);
            let w = weight(x, a);
            ata += x * x.transpose() * w;
            atb += x * (w * a);
        }
        (ata, atb)
    };
    let (spread, atb) = normal(&|_, _| 1.0);
    let spread_inv = spread.try_inverse()?;
    let min_det = MIN_PLANE_SUPPORT * spread.determinant();
    let mut plane = spread_inv * atb;
    let mut sigma = 0.0;
    for round in 0..PLANE_FIT_ROUNDS {
        if round > 0 {
            let (ata, atb) = normal(&|x, a| {
                let u = (a - plane.dot(&x)) / (PLANE_FIT_CUTOFF * sigma);
                (1.0 - u * u).max(0.0).powi(2)
            });
            if ata.determinant() < min_det {
                return None;
            }
            plane = ata.try_inverse()? * atb;
        }
        residuals.clear();
        residuals.extend(
            reference
                .iter()
                .map(|&(d, a)| (a - plane.dot(&row(d))).abs()),
        );
        sigma = MAD_TO_SIGMA * median(residuals);
        if sigma <= 0.0 {
            break;
        }
    }
    let n = reference.len() as f64;
    let widening = n / (n - 3.0) * (1.0 + spread_inv[(0, 0)]);
    let scale = (sigma * widening.sqrt()).max(std_error);
    (scale > 0.0).then_some((amplitude - plane[0]) / scale)
}

/// Median of a non-empty slice (upper median for even lengths), reordering it.
fn median(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    let (_, m, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    *m
}

/// The origin dots as fractional lattice offsets from board cell `(0, 0)`, the
/// cell they surround (`target::fiducials::origin_dot_positions_mm`).
fn triad_offsets(target: &TargetLayout) -> Option<Vec<[f64; 2]>> {
    let origin = target.lattice_cell_xy_mm(Coord::new(0, 0))?;
    let [bu, bv] = target.lattice().basis_mm();
    let det = bu[0] * bv[1] - bv[0] * bu[1];
    let offsets = target
        .fiducial_dots_mm()
        .iter()
        .map(|d| {
            let dx = f64::from(d[0]) - f64::from(origin[0]);
            let dy = f64::from(d[1]) - f64::from(origin[1]);
            [
                (bv[1] * dx - bv[0] * dy) / det,
                (bu[0] * dy - bu[1] * dx) / det,
            ]
        })
        .collect();
    Some(offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detector::MarkerRecord;
    use crate::pipeline::anchor::resolve_origin;
    use crate::pipeline::anchor::tests::{labeled_markers, small_rect_like};
    use crate::target::LatticeGeometry;
    use image::GrayImage;
    use nalgebra::Matrix3;

    /// Lattice translates within [`NULL_RADIUS_SPACINGS`] of a site, in
    /// spacings.
    fn reference_offsets(target: &TargetLayout) -> Vec<[f64; 2]> {
        let basis = target.lattice().basis_mm();
        let s = f64::from(target.min_center_spacing_mm());
        let mut out = Vec::new();
        for u in -8..=8 {
            for v in -8..=8 {
                let d = lattice_mm(basis, [f64::from(u), f64::from(v)]);
                if (u, v) != (0, 0) && d[0].hypot(d[1]) <= NULL_RADIUS_SPACINGS * s {
                    out.push([d[0] / s, d[1] / s]);
                }
            }
        }
        out
    }

    /// Empty-site amplitudes on a level drifting by `slope` per spacing, with
    /// a fixed ±0.001 scatter.
    fn drifting(offsets: &[[f64; 2]], slope: f64) -> Vec<([f64; 2], f64)> {
        offsets
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                let scatter = [0.001, -0.0004, 0.0007, -0.001, 0.0002][i % 5];
                (d, 0.05 + slope * (d[0] + 0.5 * d[1]) + scatter)
            })
            .collect()
    }

    /// Blur and illumination drift is level, not noise: a dot ten times the
    /// empty sites' scatter is present on a steep drift as on a flat level,
    /// and an empty site is absent on both.
    #[test]
    fn a_drifting_level_does_not_hide_a_dot() {
        for target in large_boards() {
            let offsets = reference_offsets(&target);
            for slope in [0.0, 0.01, 0.05] {
                let reference = drifting(&offsets, slope);
                let z = |amplitude| {
                    null_z(amplitude, 1e-4, &reference, &mut Vec::new()).expect("reference")
                };
                assert_eq!(
                    Reading::of(z(0.06)),
                    Reading::Present,
                    "{slope}: {}",
                    z(0.06)
                );
                assert_eq!(
                    Reading::of(z(0.05)),
                    Reading::Absent,
                    "{slope}: {}",
                    z(0.05)
                );
            }
        }
    }

    /// The other two dots of the triad and a speck among the references move
    /// neither the level nor the scatter.
    #[test]
    fn dots_among_the_references_do_not_hide_a_dot() {
        for target in large_boards() {
            let mut reference = drifting(&reference_offsets(&target), 0.02);
            for (i, extra) in [(0, 0.04), (9, 0.04), (17, 0.3)] {
                reference[i].1 += extra;
            }
            let z = |amplitude| {
                null_z(amplitude, 1e-4, &reference, &mut Vec::new()).expect("reference")
            };
            assert_eq!(Reading::of(z(0.06)), Reading::Present, "{}", z(0.06));
            assert_eq!(Reading::of(z(0.05)), Reading::Absent, "{}", z(0.05));
        }
    }

    /// What [`MIN_NULL_SITES`] guarantees the plane fit: no line through the
    /// site holds that many references. References that span no plane, or only
    /// through sites the fit discards, leave the site unread.
    #[test]
    fn few_or_collinear_references_are_not_read_as_a_dot() {
        for target in large_boards() {
            let offsets = reference_offsets(&target);
            let on_line = |a: [f64; 2]| {
                let on = |b: &&[f64; 2]| (a[0] * b[1] - a[1] * b[0]).abs() < 1e-6;
                offsets.iter().filter(on).copied().collect::<Vec<_>>()
            };
            let longest = offsets
                .iter()
                .map(|&a| on_line(a))
                .max_by_key(Vec::len)
                .expect("offsets");
            assert_eq!(longest.len(), 6);
            assert!(longest.len() < MIN_NULL_SITES);

            // The smallest reference, all on one side of the site: an empty
            // site stays absent though the plane is extrapolated.
            let half: Vec<[f64; 2]> = offsets.iter().filter(|d| d[0] > 0.1).copied().collect();
            let few = drifting(&half[..MIN_NULL_SITES], 0.05);
            let z = null_z(0.05, 1e-4, &few, &mut Vec::new()).expect("a plane");
            assert_eq!(Reading::of(z), Reading::Absent, "{z}");

            let line = drifting(&longest, 0.05);
            assert_eq!(null_z(1.0, 1e-4, &line, &mut Vec::new()), None);
            // Only the discarded sites leave the line.
            let mut discarded = line;
            let off: Vec<[f64; 2]> = offsets
                .iter()
                .filter(|d| !longest.contains(d))
                .copied()
                .take(3)
                .collect();
            for (d, extra) in off.into_iter().zip([5.0, -9.0, 14.0]) {
                discarded.push((d, extra));
            }
            let z = null_z(0.05, 1e-4, &discarded, &mut Vec::new());
            assert!(z.is_none_or(|z| z < Z_PRESENT), "{z:?}");
        }
    }

    /// Render the rect target through an affine map: filled annuli plus
    /// the three origin dots, on a white background.
    fn render_plain_target(
        target: &TargetLayout,
        scale: f64,
        tx: f64,
        ty: f64,
        rot_rad: f64,
        w: u32,
        h: u32,
    ) -> (GrayImage, Matrix3<f64>) {
        let (sin, cos) = rot_rad.sin_cos();
        let h_mat = Matrix3::new(
            scale * cos,
            -scale * sin,
            tx,
            scale * sin,
            scale * cos,
            ty,
            0.0,
            0.0,
            1.0,
        );

        let mut img = GrayImage::from_pixel(w, h, image::Luma([255u8]));
        let ring = target.ring();
        let (r_out, r_in) = (
            f64::from(ring.outer_radius_mm) * scale,
            f64::from(ring.inner_radius_mm) * scale,
        );
        let mut disks: Vec<([f64; 2], f64, f64)> = target
            .cells()
            .iter()
            .map(|cell| {
                let p =
                    homography_project(&h_mat, f64::from(cell.xy_mm[0]), f64::from(cell.xy_mm[1]));
                (p, r_out, r_in)
            })
            .collect();
        if let Some(fid) = target.fiducials() {
            let r_dot = f64::from(fid.dot_radius_mm) * scale;
            for dot in target.fiducial_dots_mm() {
                let p = homography_project(&h_mat, f64::from(dot[0]), f64::from(dot[1]));
                disks.push((p, r_dot, 0.0));
            }
        }
        for (c, ro, ri) in disks {
            let (x0, x1) = (
                (c[0] - ro - 1.0).floor().max(0.0) as u32,
                ((c[0] + ro + 1.0).ceil() as u32).min(w - 1),
            );
            let (y0, y1) = (
                (c[1] - ro - 1.0).floor().max(0.0) as u32,
                ((c[1] + ro + 1.0).ceil() as u32).min(h - 1),
            );
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let d2 = (f64::from(x) - c[0]).powi(2) + (f64::from(y) - c[1]).powi(2);
                    if d2 <= ro * ro && d2 >= ri * ri {
                        img.put_pixel(x, y, image::Luma([20u8]));
                    }
                }
            }
        }
        (img, h_mat)
    }

    #[test]
    fn identity_labeling_resolves_to_identity() {
        let target = small_rect_like();
        let (img, h_mat) = render_plain_target(&target, 6.0, 60.0, 60.0, 0.0, 780, 780);
        let markers = labeled_markers(&target, &h_mat, |c| c);

        let res = resolve_origin(&img, &markers, &target, None).expect("must resolve");
        for cell in target.cells() {
            assert_eq!(
                res.coord_map.apply(cell.coord.lattice()),
                cell.coord.lattice()
            );
        }
    }

    #[test]
    fn rotated_labeling_is_recovered() {
        let target = small_rect_like();
        // Physically rotate the board 90° in the image; the labeler would then
        // produce canonical (image-axis-aligned) labels that differ from board
        // coords by the inverse rotation.
        let (img, h_mat) = render_plain_target(
            &target,
            6.0,
            720.0,
            60.0,
            std::f64::consts::FRAC_PI_2,
            780,
            780,
        );
        // Canonical relabeling for a 90° board rotation on an 8×8 grid:
        // (u, v) -> (7 - v, u) puts +u back along image +x.
        let markers = labeled_markers(&target, &h_mat, |c| Coord::new(7 - c.v, c.u));

        let res = resolve_origin(&img, &markers, &target, None).expect("must resolve");
        // The resolved map must invert the relabeling.
        for cell in target.cells() {
            let rel = Coord::new(7 - cell.coord.v, cell.coord.u);
            assert_eq!(res.coord_map.apply(rel), cell.coord.lattice());
        }
    }

    #[test]
    fn no_fiducials_returns_none() {
        use crate::target::{LatticeGeometry, MarkerCoding, RectGeometry, RingGeometry};
        let target = TargetLayout::new(
            "test_nodots",
            LatticeGeometry::Rect(RectGeometry {
                rows: 8,
                cols: 8,
                pitch_mm: 14.0,
            }),
            RingGeometry {
                outer_radius_mm: 5.6,
                inner_radius_mm: 2.8,
            },
            MarkerCoding::Plain,
            None,
        )
        .expect("valid");
        let (img, h_mat) = render_plain_target(&target, 6.0, 60.0, 60.0, 0.0, 780, 780);
        let markers = labeled_markers(&target, &h_mat, |c| c);
        assert!(resolve_origin(&img, &markers, &target, None).is_none());
    }

    #[test]
    fn missing_dots_in_image_yield_unresolved_not_wrong() {
        let target = small_rect_like();
        // Render WITHOUT dots (e.g. occluded); every candidate is then
        // unscorable or scores near zero — the resolver must decline.
        use crate::target::{LatticeGeometry, MarkerCoding, RectGeometry, RingGeometry};
        let no_dots = TargetLayout::new(
            "test_nodots_render",
            LatticeGeometry::Rect(RectGeometry {
                rows: 8,
                cols: 8,
                pitch_mm: 14.0,
            }),
            RingGeometry {
                outer_radius_mm: 5.6,
                inner_radius_mm: 2.8,
            },
            MarkerCoding::Plain,
            None,
        )
        .expect("valid");
        let (img, h_mat) = render_plain_target(&no_dots, 6.0, 60.0, 60.0, 0.0, 780, 780);
        let markers = labeled_markers(&target, &h_mat, |c| c);
        assert!(
            resolve_origin(&img, &markers, &target, None).is_none(),
            "absent dots must leave the origin unresolved"
        );
    }

    /// A 58×58 plain rect board (2 mm pitch) and a 1,640-cell plain hex
    /// board, both with auto dots: windows of them have far more placements
    /// than any fixed cap.
    fn large_boards() -> [TargetLayout; 2] {
        use crate::target::OriginDots;
        [
            TargetLayout::plain_rect(2.0, 58, 58, 0.8, 0.4, OriginDots::Auto).expect("rect"),
            TargetLayout::plain_hex(2.0, 41, 40, 1.2, 0.6, OriginDots::Auto).expect("hex"),
        ]
    }

    /// Paint a filled dark disc at a board point (a dust speck).
    fn paint_dot(img: &mut GrayImage, h_mat: &Matrix3<f64>, xy_mm: [f64; 2], r_px: f64) {
        let c = homography_project(h_mat, xy_mm[0], xy_mm[1]);
        for y in (c[1] - r_px).floor() as u32..=(c[1] + r_px).ceil() as u32 {
            for x in (c[0] - r_px).floor() as u32..=(c[0] + r_px).ceil() as u32 {
                let d2 = (f64::from(x) - c[0]).powi(2) + (f64::from(y) - c[1]).powi(2);
                if d2 <= r_px * r_px {
                    img.put_pixel(x, y, image::Luma([20u8]));
                }
            }
        }
    }

    /// View scale: a 50 px marker spacing.
    fn view_scale(target: &TargetLayout) -> f64 {
        50.0 / f64::from(target.min_center_spacing_mm())
    }

    /// A 700×550 view at [`view_scale`], rotated by `rot_rad`, with board point
    /// `look_mm` at the image centre; markers of the cells fully in view,
    /// labeled `g·coord + offset`.
    fn window_view(
        target: &TargetLayout,
        look_mm: [f64; 2],
        rot_rad: f64,
        g: GridTransform,
        offset: [i32; 2],
    ) -> (GrayImage, Matrix3<f64>, Vec<MarkerRecord>) {
        let (w, h, scale) = (700u32, 550u32, view_scale(target));
        let (sin, cos) = rot_rad.sin_cos();
        let tx = 350.0 - scale * (cos * look_mm[0] - sin * look_mm[1]);
        let ty = 275.0 - scale * (sin * look_mm[0] + cos * look_mm[1]);
        let (img, h_mat) = render_plain_target(target, scale, tx, ty, rot_rad, w, h);
        let r_px = f64::from(target.ring().outer_radius_mm) * scale;
        let relabel = CoordMap::new(g, offset);
        let markers = labeled_markers(target, &h_mat, |c| relabel.apply(c))
            .into_iter()
            .filter(|m| {
                let [x, y] = m.center;
                x >= r_px && y >= r_px && x <= f64::from(w) - r_px && y <= f64::from(h) - r_px
            })
            .collect();
        (img, h_mat, markers)
    }

    fn origin_mm(target: &TargetLayout) -> [f64; 2] {
        let xy = target
            .lattice_cell_xy_mm(Coord::new(0, 0))
            .expect("origin cell");
        [f64::from(xy[0]), f64::from(xy[1])]
    }

    /// A small window of a large board anchors, whatever the relabeling, at a
    /// cost set by the window: the window's ~150 rings admit ~10⁴ placements on
    /// the board.
    #[test]
    fn small_window_of_a_large_board_resolves() {
        for target in large_boards() {
            let o = origin_mm(&target);
            let rotations: Vec<GridTransform> = symmetry_table(target.lattice_kind())
                .iter()
                .copied()
                .filter(|g| g.determinant() > 0)
                .collect();
            for (i, &g) in rotations.iter().enumerate() {
                let look = [o[0] + 3.0 - i as f64, o[1] - 2.0 + 0.5 * i as f64];
                let rot = 0.3 * i as f64;
                let (img, _, markers) = window_view(&target, look, rot, g, [5, -3]);
                assert!(markers.len() > 100, "{} in view", markers.len());
                let res = resolve_origin(&img, &markers, &target, None)
                    .unwrap_or_else(|| panic!("{} {g:?}: unresolved", target.name()));
                for cell in target.cells() {
                    let rel = CoordMap::new(g, [5, -3]).apply(cell.coord.lattice());
                    assert_eq!(
                        res.coord_map.apply(rel),
                        cell.coord.lattice(),
                        "{}",
                        target.name()
                    );
                }
            }
        }
    }

    /// Without the triad in view, nothing resolves.
    #[test]
    fn window_without_the_triad_is_unresolved() {
        for target in large_boards() {
            let o = origin_mm(&target);
            let g = GridTransform::identity(target.lattice_kind());
            // 12 × 9 spacings away: the triad is well out of the 14 × 11 view.
            let s = f64::from(target.min_center_spacing_mm());
            let look = [o[0] + 12.0 * s, o[1] - 9.0 * s];
            let (img, _, markers) = window_view(&target, look, 0.2, g, [0, 0]);
            assert!(markers.len() > 100);
            assert!(resolve_origin(&img, &markers, &target, None).is_none());
        }
    }

    /// A speck in a far gap changes nothing; a speck that makes a second
    /// triad as dark as the true one (rect: closing the square of gaps around
    /// the triad's corner cell; hex: the next hole around the origin cell)
    /// makes the placement ambiguous: unresolved rather than a guess.
    #[test]
    fn dust_in_a_gap_never_resolves_wrong() {
        for target in large_boards() {
            let o = origin_mm(&target);
            let g = GridTransform::identity(target.lattice_kind());
            let r_dot =
                f64::from(target.fiducials().expect("dots").dot_radius_mm) * view_scale(&target);
            let pitch = f64::from(target.pitch_mm());
            let (img, h_mat, markers) = window_view(&target, [o[0] + 1.0, o[1]], 0.1, g, [0, 0]);
            let (far, square) = match target.lattice() {
                LatticeGeometry::Rect(_) => (
                    [o[0] - 3.5 * pitch, o[1] - 2.5 * pitch],
                    [o[0] - 0.5 * pitch, o[1] + 1.5 * pitch],
                ),
                LatticeGeometry::Hex(_) => {
                    // Holes around the origin cell sit at 30° + k·60°, one pitch out;
                    // the triad holds 30°, 90°, 150°.
                    let at = |deg: f64| {
                        let (s, c) = deg.to_radians().sin_cos();
                        [o[0] + pitch * c, o[1] + pitch * s]
                    };
                    let [bu, bv] = target.lattice().basis_mm();
                    let hole = at(270.0);
                    let far = [
                        hole[0] - 3.0 * bu[0] - 2.0 * bv[0],
                        hole[1] - 3.0 * bu[1] - 2.0 * bv[1],
                    ];
                    (far, at(210.0))
                }
            };
            let mut dusty = img.clone();
            paint_dot(&mut dusty, &h_mat, far, r_dot);
            let res =
                resolve_origin(&dusty, &markers, &target, None).expect("far dust is harmless");
            for m in &markers {
                let c = m.grid_coord.expect("labeled");
                let c = Coord::new(c[0], c[1]);
                assert_eq!(res.coord_map.apply(c), c, "{}", target.name());
            }
            let mut ambiguous = img.clone();
            paint_dot(&mut ambiguous, &h_mat, square, r_dot);
            assert!(
                resolve_origin(&ambiguous, &markers, &target, None).is_none(),
                "{}: a second, equally dark triad must leave the origin unresolved",
                target.name()
            );
        }
    }

    /// The dot evidence ranks placements by log-likelihood ratio, then by
    /// placement key — never by the symmetry table's order: a rotated
    /// relabeling anchors identically under every table order.
    #[test]
    fn dot_ranking_is_independent_of_symmetry_order() {
        use crate::pipeline::symmetry::{assert_order_independent, symmetry_key};
        for target in large_boards() {
            let o = origin_mm(&target);
            // A non-trivial rotation (a quarter / sixth turn); every symmetry
            // still competes in the ranking.
            let g = symmetry_table(target.lattice_kind())
                .iter()
                .copied()
                .filter(|g| g.determinant() > 0)
                .min_by_key(|&g| symmetry_key(g))
                .expect("rotations");
            assert_ne!(g, GridTransform::identity(target.lattice_kind()));
            let (img, _, markers) = window_view(&target, [o[0] + 1.0, o[1]], 0.3, g, [5, -3]);
            let (coord_map, _) = assert_order_independent(target.name(), || {
                resolve_origin(&img, &markers, &target, None).map(|r| (r.coord_map, r.h))
            })
            .unwrap_or_else(|| panic!("{} {g:?}: unresolved", target.name()));
            let relabel = CoordMap::new(g, [5, -3]);
            for cell in target.cells() {
                assert_eq!(
                    coord_map.apply(relabel.apply(cell.coord.lattice())),
                    cell.coord.lattice()
                );
            }
        }
    }
}
