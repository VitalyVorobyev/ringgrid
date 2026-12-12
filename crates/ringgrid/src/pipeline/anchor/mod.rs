//! Origin resolution: anchoring a grid labeling to the board frame.
//!
//! Grid labeling (`pipeline::assign`) produces cell coordinates in a
//! canonical *relative* frame: the true board labeling differs by an element
//! of the lattice symmetry group plus a lattice translation — a rotation
//! whenever canonicalization could measure the handedness. The target decides
//! which evidence fixes that unknown ([`OriginEvidence`]):
//!
//! - **Decoded IDs** (coded targets): every labeled marker whose code band
//!   decoded knows its board cell, so it votes for the one (symmetry,
//!   translation) per symmetry that maps its relative coordinate onto that
//!   cell — for the symmetries under which its decoded code rotation is the
//!   one the board predicts at that ring. Agreeing votes beyond chance win;
//!   see [`resolve_by_decoded_ids`].
//! - **Dots** (plain targets with origin fiducials): the triad surrounds board
//!   cell `(0, 0)`, so a placement is a symmetry plus the relative-frame cell
//!   that carries the triad. Every candidate dot site near the labeled patch
//!   is measured once — a blurred-disc fit against the local background,
//!   normalized by the same measurement at equivalent empty sites around it —
//!   and every admissible placement is scored by the evidence at its dots.
//!   The best placement is accepted only when its posterior probability
//!   against every other admissible placement, those whose dots are out of
//!   view included, leaves a stated error rate; see [`dots`].
//!
//! Without evidence, or when it is ambiguous, the origin stays unresolved and
//! outputs remain in the relative frame.
//!
//! Candidates span the full dihedral symmetry group (rotations and
//! reflections), but every candidate whose board→image homography is
//! orientation-reversing (non-positive Jacobian determinant) is discarded: an
//! opaque planar target always images through an orientation-preserving
//! homography, so reflected labelings are physically impossible. This is also
//! why fiducial validation (`crate::target`) only rejects rotationally
//! symmetric dot arrangements.

mod dots;

use std::collections::HashMap;

use image::GrayImage;
use nalgebra::Matrix3;
use projective_grid::{Coord, expert::lattice::GridTransform};

use crate::conic::Ellipse;
use crate::detector::MarkerRecord;
use crate::homography::{estimate_homography_dlt, homography_project};
use crate::pixelmap::PixelMapper;
use crate::ring::edge_sample::DistortionAwareSampler;
use crate::target::{OriginFiducials, TargetLayout};

use super::symmetry::{TransformKey, symmetry_table};

/// Chance level the winning placement's agreeing decodes must beat: the
/// expected number of placements that misreads alone would give as many votes
/// (see [`ln_chance_votes`]). Misreads are common (a blurred code band decodes
/// to a valid-looking word), so agreement is judged against chance, not as a
/// majority of all decodes.
const MAX_CHANCE_WINNER: f64 = 1e-3;
/// The runner-up must look like chance (expected count of placements with its
/// votes at least this): a second placement with more votes than misreads
/// explain means the labeling itself is inconsistent (precision harness: a
/// rect board at 60° labeled with a row skipped split its correct decodes
/// 7 / 6 between two placements; accepting the 7 gave 78 wrong IDs).
const MIN_CHANCE_RUNNER_UP: f64 = 0.1;
/// Largest difference (sectors, of 16) between a decode's code rotation and
/// the rotation a placement predicts at that ring for it to vote for the
/// placement (see [`predicted_code_rotation`]). Measured against the true
/// homography (ADR-027): correct decodes deviate at most 0.31 sector on the
/// rtv3d captures (4141 decodes) and 0.58 on the synthetic sweep, where
/// 99.96 % of 7444 stay within 0.5.
const ROTATION_TOL_SECTORS: f64 = 0.5;
/// Probability that a misread's code rotation agrees within
/// [`ROTATION_TOL_SECTORS`] with the true symmetry's prediction. Misreads are
/// mostly a few flipped bits of the true code read at the true rotation, so
/// this is far above the uniform 1/16. Measured (ADR-027): 0.39 on the
/// synthetic sweep (274 misreads), 0.54 on rtv3d (13); rounded up for margin.
const P_ROTATION_AGREES_TRUE: f64 = 0.6;
/// Probability that a misread's code rotation agrees within
/// [`ROTATION_TOL_SECTORS`] with one given other symmetry's prediction.
/// Measured (ADR-027): at most 0.055 per symmetry on the synthetic sweep,
/// 0.077 on rtv3d; rounded up for margin.
const P_ROTATION_AGREES_OTHER: f64 = 0.1;
/// Distance (in nearest-neighbor spacings) within which a placement's board
/// points count as one line (see [`placement_homography`]).
const COLLINEAR_TOL_SPACINGS: f64 = 1e-3;

/// Integer coordinate map `coord → M·coord + t` from the relative labeling
/// frame to absolute board coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CoordMap {
    matrix: [[i32; 2]; 2],
    offset: [i32; 2],
}

impl CoordMap {
    pub(crate) fn new(rotation: GridTransform, offset: [i32; 2]) -> Self {
        Self {
            matrix: rotation.matrix(),
            offset,
        }
    }

    /// Total-order key, `(matrix, offset)`: the tie-break among placements
    /// (same shape and order as [`super::symmetry::symmetry_key`]), so no
    /// ranking depends on the order the symmetries were enumerated in.
    fn key(&self) -> TransformKey {
        (self.matrix, self.offset)
    }

    /// Apply the map to a relative-frame coordinate.
    pub(crate) fn apply(&self, c: Coord) -> Coord {
        Coord::new(
            self.matrix[0][0] * c.u + self.matrix[0][1] * c.v + self.offset[0],
            self.matrix[1][0] * c.u + self.matrix[1][1] * c.v + self.offset[1],
        )
    }
}

/// Accepted origin resolution.
pub(crate) struct OriginResolution {
    /// Relative-frame → board-frame coordinate map that won.
    pub coord_map: CoordMap,
    /// Board-mm → working-px homography of the winning candidate.
    pub h: Matrix3<f64>,
}

/// Evidence that fixes a relative grid labeling to the board frame.
#[derive(Clone, Copy)]
enum OriginEvidence<'a> {
    /// Targets whose cells carry codes (every cell, or a sparse sublattice):
    /// decoded IDs vote for the placement.
    DecodedIds,
    /// Plain targets with origin fiducials: dots verified at predicted
    /// positions.
    Dots(&'a OriginFiducials),
}

impl<'a> OriginEvidence<'a> {
    /// The evidence a target carries; `None` for plain targets without dots.
    /// A target with codes takes no dots (ADR-030), so its codes are its
    /// evidence however sparse they are.
    fn of(target: &'a TargetLayout) -> Option<Self> {
        if target.is_coded() {
            Some(Self::DecodedIds)
        } else {
            target.fiducials().map(Self::Dots)
        }
    }
}

/// Resolve the board origin for grid-labeled markers.
///
/// `markers` must carry relative-frame `grid_coord`s (from
/// [`assign_plain_grid`](super::assign::assign_plain_grid)); centers are
/// working-frame. Returns `None` — leaving the caller in the relative frame —
/// when the target carries no origin evidence or its evidence is ambiguous
/// (see [`resolve_by_decoded_ids`] and [`dots::resolve_by_dots`]).
pub(crate) fn resolve_origin(
    gray: &GrayImage,
    markers: &[MarkerRecord],
    target: &TargetLayout,
    mapper: Option<&dyn PixelMapper>,
) -> Option<OriginResolution> {
    let evidence = OriginEvidence::of(target)?;

    let entries: Vec<(Coord, [f64; 2])> = markers
        .iter()
        .filter_map(|m| {
            let c = m.grid_coord?;
            Some((Coord::new(c[0], c[1]), m.center))
        })
        .collect();
    if entries.len() < 4 {
        return None;
    }

    match evidence {
        OriginEvidence::DecodedIds => resolve_by_decoded_ids(markers, &entries, target),
        OriginEvidence::Dots(fiducials) => {
            let sampler = DistortionAwareSampler::new(gray, mapper);
            dots::resolve_by_dots(&entries, target, sampler, fiducials)
        }
    }
}

/// Decoded-ID anchoring. Each labeled marker with a decoded board ID votes,
/// for every lattice symmetry `g`, for the translation `t = cell(id) − g·c`
/// that maps its relative coordinate `c` onto its decoded cell. Correct
/// decodes all vote for the true placement; for any other symmetry their
/// votes scatter (a nonzero difference of two lattice rotations is
/// invertible, so distinct coordinates give distinct translations), and
/// misreads vote for unrelated placements.
///
/// A decode also fixes the code's rotation on its ring, and a symmetry fixes
/// where the board's sectors land there (through the labeled patch's
/// homography): a decode votes only for the symmetries whose predicted code
/// rotation it matches within [`ROTATION_TOL_SECTORS`]. Correct decodes all
/// pass for the true symmetry; a misread passes for any one symmetry with a
/// small measured probability, which the chance model accounts for
/// ([`ln_chance_votes`]).
///
/// The winner must have an orientation-preserving board→image homography,
/// more votes than chance gives any placement ([`MAX_CHANCE_WINNER`]), more
/// votes than the runner-up, and a runner-up at chance level
/// ([`MIN_CHANCE_RUNNER_UP`]).
fn resolve_by_decoded_ids(
    markers: &[MarkerRecord],
    entries: &[(Coord, [f64; 2])],
    target: &TargetLayout,
) -> Option<OriginResolution> {
    // A patch on one lattice line has no homography, and neither has any of
    // its placements (see `placement_homography`): nothing can anchor it.
    let patch = PatchFrame::fit(entries, target)?;
    let transforms = symmetry_table(target.lattice_kind());
    // Each symmetry with its board-mm → relative-frame-mm linear part.
    let symmetries: Vec<(GridTransform, Option<[[f64; 2]; 2]>)> = transforms
        .iter()
        .map(|&g| (g, patch.board_to_relative_mm(g)))
        .collect();
    let mut tally: HashMap<CoordMap, usize> = HashMap::new();
    let mut n_decoded = 0usize;
    for m in markers {
        let (Some(c), Some(cell), Some(decode), Some(ellipse)) = (
            m.grid_coord,
            m.id.and_then(|id| target.lattice_coord_of_id(id)),
            m.decode.as_ref(),
            m.ellipse_outer.as_ref(),
        ) else {
            continue;
        };
        n_decoded += 1;
        let jacobian = patch.jacobian([f64::from(c[0]), f64::from(c[1])]);
        for &(g, to_rel) in &symmetries {
            let Some(to_rel) = to_rel else {
                continue;
            };
            let predicted = predicted_code_rotation(mat2_mul(jacobian, to_rel), ellipse);
            if circular_sector_diff(f64::from(decode.rotation), predicted) > ROTATION_TOL_SECTORS {
                continue;
            }
            let r = g.apply(Coord::new(c[0], c[1]));
            *tally
                .entry(CoordMap::new(g, [cell.u - r.u, cell.v - r.v]))
                .or_default() += 1;
        }
    }
    // Orientation-preserving placements (half the dihedral group) per cell.
    let n_rotations = (transforms.len() / 2).max(1);
    let ln_chance = |votes| ln_chance_votes(n_decoded, votes, n_rotations, target.n_coded_cells());
    let min_votes = (2..=n_decoded)
        .find(|&v| ln_chance(v) <= MAX_CHANCE_WINNER.ln())
        .unwrap_or(usize::MAX);
    // Deterministic ranking: votes descending, then the placement key
    // (`CoordMap::key`, independent of the symmetry table's order). Only
    // placements with a physically valid (orientation-preserving) homography
    // compete — for the winner and the runner-up alike: decodes along a
    // lattice line vote equally for the true rotation and its mirror image,
    // and that tie is no ambiguity. A single vote is chance level whatever its
    // placement, so it is not fitted.
    let mut ranked: Vec<(CoordMap, usize)> = tally.into_iter().collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.key().cmp(&b.0.key())));
    let mut valid = ranked.iter().filter_map(|&(coord_map, votes)| {
        if votes < 2 {
            return Some((None, votes));
        }
        let h = placement_homography(entries, coord_map, target)?;
        Some((Some((coord_map, h)), votes))
    });
    let (best, votes) = valid.next()?;
    let runner_up = valid.next().map_or(0, |(_, v)| v);
    let accepted = votes >= min_votes
        && votes > runner_up
        && ln_chance(runner_up) >= MIN_CHANCE_RUNNER_UP.ln();
    tracing::info!(
        n_decoded,
        votes,
        runner_up,
        min_votes,
        resolved = accepted,
        "origin anchor (decoded ids)"
    );
    let (coord_map, h) = best.filter(|_| accepted)?;
    Some(OriginResolution { coord_map, h })
}

/// ln of the expected number of placements that `votes` of `n_decoded`
/// decodes agree on by chance:
/// `C(n_decoded, votes) · (p_t^v + (R − 1) · p_o^v) · n_coded^(1 − votes)`,
/// with `R` orientation-preserving symmetries and `n_coded` the target's
/// coded cells. A decode is accepted only as an exact match of one of the
/// target's own codewords (ADR-027), so a misread names a near-uniform random
/// *coded* cell. The first of `v` misreads fixes a translation for a
/// symmetry; each other one votes for it only by naming the one cell that
/// translation puts its ring on — a coded cell, with probability
/// `1 / n_coded`, or a cell without an ID, which no decode names. So `v`
/// misreads agree with probability at most `n_coded^(1−v)`; each also has to
/// pass the rotation check for that symmetry — with probability `p_t`
/// ([`P_ROTATION_AGREES_TRUE`]) for the true one, `p_o`
/// ([`P_ROTATION_AGREES_OTHER`]) for each other one. On a fully coded target
/// `n_coded` is the cell count. Fewer than two votes are always at chance
/// level (0).
fn ln_chance_votes(n_decoded: usize, votes: usize, n_rotations: usize, n_coded: usize) -> f64 {
    if votes < 2 {
        return 0.0;
    }
    let ln_binom: f64 = (0..votes)
        .map(|i| ((n_decoded - i) as f64).ln() - ((i + 1) as f64).ln())
        .sum();
    let v = votes as i32;
    let rotation_pass = P_ROTATION_AGREES_TRUE.powi(v)
        + n_rotations.saturating_sub(1) as f64 * P_ROTATION_AGREES_OTHER.powi(v);
    ln_binom + rotation_pass.ln() + (1.0 - votes as f64) * (n_coded as f64).ln()
}

/// Code rotation (sectors, see `DecodeMetrics::rotation`) the decoder reports
/// for a ring whose board directions map to image directions by `board_to_image`
/// (the local linear part of the board→image map at the ring), measured
/// against the parametric angle of its fitted outer `ellipse`.
///
/// Printed sector `j` is centred on board angle `−π + (j + ½)·2π/16`
/// (`target_generation`); its image direction, expressed as a parametric angle
/// `t` on the ellipse, gives one estimate `t·16/2π − j − ½`. The 16 estimates
/// agree up to the affine approximation; their circular mean is returned.
fn predicted_code_rotation(board_to_image: [[f64; 2]; 2], ellipse: &Ellipse) -> f64 {
    const SECTOR: f64 = std::f64::consts::TAU / 16.0;
    let (sin_a, cos_a) = ellipse.angle.sin_cos();
    let (mut s, mut c) = (0.0, 0.0);
    for j in 0..16 {
        let phi = -std::f64::consts::PI + (f64::from(j) + 0.5) * SECTOR;
        let (dx_b, dy_b) = (phi.cos(), phi.sin());
        let dx = board_to_image[0][0] * dx_b + board_to_image[0][1] * dy_b;
        let dy = board_to_image[1][0] * dx_b + board_to_image[1][1] * dy_b;
        let u = cos_a * dx + sin_a * dy;
        let v = -sin_a * dx + cos_a * dy;
        let t = (v / ellipse.b).atan2(u / ellipse.a);
        let estimate = t / SECTOR - f64::from(j) - 0.5;
        s += (estimate * SECTOR).sin();
        c += (estimate * SECTOR).cos();
    }
    (s.atan2(c) / SECTOR).rem_euclid(16.0)
}

/// `|a − b|` on the 16-sector circle, in `[0, 8]`.
fn circular_sector_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(16.0);
    d.min(16.0 - d)
}

fn mat2_mul(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn mat2_inverse(m: [[f64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    det.is_normal().then(|| {
        [
            [m[1][1] / det, -m[0][1] / det],
            [-m[1][0] / det, m[0][0] / det],
        ]
    })
}

/// The labeled patch's homography from relative-frame lattice millimetres
/// (`basis · coord`) to working pixels, fitted once and shared by every
/// placement: a placement re-expresses board millimetres by a lattice isometry,
/// under which the normalized DLT is equivariant, so the per-placement fit
/// ([`placement_homography`]) is needed only for the winner.
struct PatchFrame {
    h: Matrix3<f64>,
    /// Lattice steps along `u` and `v`, board mm (`LatticeGeometry::basis_mm`).
    basis: [[f64; 2]; 2],
    /// Sign of the homography's Jacobian over the patch (±1).
    orientation: i32,
}

impl PatchFrame {
    /// `None` for a patch whose rings lie on one lattice line (homography
    /// undetermined, see [`placement_homography`]).
    fn fit(entries: &[(Coord, [f64; 2])], target: &TargetLayout) -> Option<Self> {
        let basis = target.lattice().basis_mm();
        let mm = |c: Coord| lattice_mm(basis, [f64::from(c.u), f64::from(c.v)]);
        let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) =
            entries.iter().map(|(c, center)| (mm(*c), *center)).unzip();
        let collinear_tol_mm = COLLINEAR_TOL_SPACINGS * f64::from(target.min_center_spacing_mm());
        if src.is_empty() || all_collinear(&src, collinear_tol_mm) {
            return None;
        }
        let h = estimate_homography_dlt(&src, &dst).ok()?;
        let n = src.len() as f64;
        let centroid = [
            src.iter().map(|p| p[0]).sum::<f64>() / n,
            src.iter().map(|p| p[1]).sum::<f64>() / n,
        ];
        let det = jacobian_det(&h, centroid);
        if !det.is_normal() {
            return None;
        }
        Some(Self {
            h,
            basis,
            orientation: if det > 0.0 { 1 } else { -1 },
        })
    }

    /// Relative-frame lattice millimetres of a (fractional) lattice coordinate.
    fn mm(&self, coord: [f64; 2]) -> [f64; 2] {
        lattice_mm(self.basis, coord)
    }

    /// Linear part (relative-frame mm → working px) of the patch homography
    /// at a (fractional) relative lattice coordinate.
    fn jacobian(&self, coord: [f64; 2]) -> [[f64; 2]; 2] {
        homography_jacobian(&self.h, self.mm(coord))
    }

    /// Linear map from board-mm directions to relative-frame-mm directions
    /// for a placement with symmetry `g`: board coords are `g·rel + t`, so in
    /// millimetres the map is `B·g⁻¹·B⁻¹` with `B` the lattice basis.
    fn board_to_relative_mm(&self, g: GridTransform) -> Option<[[f64; 2]; 2]> {
        let m = g.matrix();
        let g_mat = [
            [f64::from(m[0][0]), f64::from(m[0][1])],
            [f64::from(m[1][0]), f64::from(m[1][1])],
        ];
        // Columns of `B` are the lattice steps along `u` and `v`.
        let b = [
            [self.basis[0][0], self.basis[1][0]],
            [self.basis[0][1], self.basis[1][1]],
        ];
        let rel_to_board = mat2_mul(mat2_mul(b, g_mat), mat2_inverse(b)?);
        mat2_inverse(rel_to_board)
    }
}

/// Linear part of a homography at the source point `[x, y]` (analytic).
fn homography_jacobian(h: &Matrix3<f64>, [x, y]: [f64; 2]) -> [[f64; 2]; 2] {
    let w = h[(2, 0)] * x + h[(2, 1)] * y + h[(2, 2)];
    let px = (h[(0, 0)] * x + h[(0, 1)] * y + h[(0, 2)]) / w;
    let py = (h[(1, 0)] * x + h[(1, 1)] * y + h[(1, 2)]) / w;
    [
        [
            (h[(0, 0)] - px * h[(2, 0)]) / w,
            (h[(0, 1)] - px * h[(2, 1)]) / w,
        ],
        [
            (h[(1, 0)] - py * h[(2, 0)]) / w,
            (h[(1, 1)] - py * h[(2, 1)]) / w,
        ],
    ]
}

/// `coord[0] · step_u + coord[1] · step_v` for a basis `[step_u, step_v]`.
fn lattice_mm(basis: [[f64; 2]; 2], coord: [f64; 2]) -> [f64; 2] {
    [
        coord[0] * basis[0][0] + coord[1] * basis[1][0],
        coord[0] * basis[0][1] + coord[1] * basis[1][1],
    ]
}

/// Board-mm → working-px homography of a placement, fitted by DLT over the
/// labeled entries it maps onto the board. `None` for degenerate or
/// orientation-reversing placements — the physical filter that rejects every
/// reflected candidate.
///
/// Degenerate includes entries that all land on one board line: a homography
/// is undetermined by collinear points, and the DLT's solution — its
/// orientation included — is then set by centre noise alone. A reflection
/// that maps a single lattice line of the labeling onto a board edge line is
/// such a placement (its votes are that line's correct decodes counted a
/// second time); on rect_coded synthetic views the noise sign let it pass as
/// a runner-up and blocked the true placement's anchor.
fn placement_homography(
    entries: &[(Coord, [f64; 2])],
    coord_map: CoordMap,
    target: &TargetLayout,
) -> Option<Matrix3<f64>> {
    let (src, dst): (Vec<[f64; 2]>, Vec<[f64; 2]>) = entries
        .iter()
        .filter_map(|(coord, center)| {
            let xy = target.lattice_cell_xy_mm(coord_map.apply(*coord))?;
            Some(([f64::from(xy[0]), f64::from(xy[1])], *center))
        })
        .unzip();
    let collinear_tol_mm = COLLINEAR_TOL_SPACINGS * f64::from(target.min_center_spacing_mm());
    if src.is_empty() || all_collinear(&src, collinear_tol_mm) {
        return None;
    }
    let h = estimate_homography_dlt(&src, &dst).ok()?;
    let center_mm = [
        src.iter().map(|p| p[0]).sum::<f64>() / src.len() as f64,
        src.iter().map(|p| p[1]).sum::<f64>() / src.len() as f64,
    ];
    (jacobian_det(&h, center_mm) > 0.0).then_some(h)
}

/// Whether every point lies within `tol` of one line (the points' principal
/// axis through their centroid). Board cell positions are exact lattice
/// points: a non-collinear set is off any line by a sizable fraction of the
/// spacing, a collinear one only by `f32` rounding.
fn all_collinear(points: &[[f64; 2]], tol: f64) -> bool {
    let n = points.len() as f64;
    let c = [
        points.iter().map(|p| p[0]).sum::<f64>() / n,
        points.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    for p in points {
        let (dx, dy) = (p[0] - c[0], p[1] - c[1]);
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let normal = [-theta.sin(), theta.cos()];
    points
        .iter()
        .all(|p| (normal[0] * (p[0] - c[0]) + normal[1] * (p[1] - c[1])).abs() <= tol)
}

/// Determinant of the homography's Jacobian at a board point (numeric, 1 mm
/// steps). Positive iff the local board→image map preserves orientation.
fn jacobian_det(h: &Matrix3<f64>, p: [f64; 2]) -> f64 {
    let o = homography_project(h, p[0], p[1]);
    let px = homography_project(h, p[0] + 1.0, p[1]);
    let py = homography_project(h, p[0], p[1] + 1.0);
    let (ax, ay) = (px[0] - o[0], px[1] - o[1]);
    let (bx, by) = (py[0] - o[0], py[1] - o[1]);
    ax * by - ay * bx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::TargetLayout;

    /// Markers labeled with the *true* board coords remapped by a known
    /// relabeling, so the resolver must recover the inverse.
    pub(super) fn labeled_markers(
        target: &TargetLayout,
        h_mat: &Matrix3<f64>,
        relabel: impl Fn(Coord) -> Coord,
    ) -> Vec<MarkerRecord> {
        target
            .cells()
            .iter()
            .map(|cell| {
                let p =
                    homography_project(h_mat, f64::from(cell.xy_mm[0]), f64::from(cell.xy_mm[1]));
                let rel = relabel(cell.coord.lattice());
                MarkerRecord {
                    grid_coord: Some([rel.u, rel.v]),
                    confidence: 1.0,
                    center: p,
                    ..MarkerRecord::default()
                }
            })
            .collect()
    }

    pub(super) fn small_rect_like() -> TargetLayout {
        // A compact plain rect target with the L-shaped dot triple,
        // small enough to render quickly.
        use crate::target::{
            LatticeGeometry, MarkerCoding, OriginFiducials, RectGeometry, RingGeometry,
        };
        TargetLayout::new(
            "test_rect_small",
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
            // Derived triad for an 8x8 board: [49,49], [35,49], [49,63].
            Some(OriginFiducials { dot_radius_mm: 1.4 }),
        )
        .expect("valid test target")
    }

    /// A placement that lands only one lattice line of the labeling on the
    /// board has no determinable homography, whatever the centre noise makes
    /// of its DLT's orientation: it must never compete (as winner or
    /// runner-up) in the decoded-ID vote.
    #[test]
    fn single_line_placements_are_degenerate() {
        let target = small_rect_like();
        let h_mat = Matrix3::new(6.0, 0.4, 60.0, -0.3, 6.2, 70.0, 1e-4, -2e-4, 1.0);
        let transforms = symmetry_table(target.lattice_kind());
        let mut n_single_line = 0usize;
        for seed in 0..8u64 {
            // Deterministic sub-0.1 px centre noise, different per seed.
            let mut state = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
            let mut noise = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.1
            };
            let entries: Vec<(Coord, [f64; 2])> = target
                .cells()
                .iter()
                .map(|cell| {
                    let p = homography_project(
                        &h_mat,
                        f64::from(cell.xy_mm[0]),
                        f64::from(cell.xy_mm[1]),
                    );
                    (cell.coord.lattice(), [p[0] + noise(), p[1] + noise()])
                })
                .collect();
            for &g in transforms.iter() {
                for du in -16..=16 {
                    for dv in -16..=16 {
                        let map = CoordMap::new(g, [du, dv]);
                        let on_board: Vec<Coord> = entries
                            .iter()
                            .map(|(c, _)| map.apply(*c))
                            .filter(|c| target.lattice_cell_xy_mm(*c).is_some())
                            .collect();
                        let one_line = on_board.iter().all(|c| c.u == on_board[0].u)
                            || on_board.iter().all(|c| c.v == on_board[0].v);
                        if on_board.len() < 4 || !one_line {
                            continue;
                        }
                        n_single_line += 1;
                        assert!(
                            placement_homography(&entries, map, &target).is_none(),
                            "single-line placement {g:?} {:?} accepted (seed {seed})",
                            [du, dv]
                        );
                    }
                }
            }
        }
        assert!(
            n_single_line > 0,
            "the sweep must reach single-line placements"
        );
        // The true placement is not degenerate.
        let identity = CoordMap::new(GridTransform::identity(target.lattice_kind()), [0, 0]);
        let entries: Vec<(Coord, [f64; 2])> = target
            .cells()
            .iter()
            .map(|cell| {
                let xy = [f64::from(cell.xy_mm[0]), f64::from(cell.xy_mm[1])];
                (
                    cell.coord.lattice(),
                    homography_project(&h_mat, xy[0], xy[1]),
                )
            })
            .collect();
        assert!(placement_homography(&entries, identity, &target).is_some());
    }

    // --- Decoded-ID anchoring with rotation agreement -----------------------

    /// Board mm → image px similarity: `scale` px/mm, in-plane rotation `rot`.
    fn similarity(scale: f64, rot: f64) -> Matrix3<f64> {
        let (s, c) = rot.sin_cos();
        Matrix3::new(
            scale * c,
            -scale * s,
            400.0,
            scale * s,
            scale * c,
            300.0,
            0.0,
            0.0,
            1.0,
        )
    }

    /// Code rotation the decoder reports on a circular image of a marker
    /// under [`similarity`] with rotation `rot`: printed sector `j` is centred
    /// on board angle `−π + (j + ½)·2π/16`, which the similarity turns by
    /// `rot`, and a circle's parametric angle is its image angle — so sector
    /// `j` starts at `(j + rot/Δ − 8)·Δ`.
    fn code_rotation(rot: f64) -> f32 {
        ((rot / (std::f64::consts::TAU / 16.0) - 8.0).rem_euclid(16.0)) as f32
    }

    /// Every cell labeled in a relative frame shifted by `shift` from the
    /// board frame; the cells of `decoded` carry their decode `(id, rotation)`.
    fn coded_scene(
        target: &TargetLayout,
        h_mat: &Matrix3<f64>,
        relabel: impl Fn(Coord) -> Coord,
        decoded: &[(Coord, usize, f32)],
    ) -> Vec<MarkerRecord> {
        let radius = f64::from(target.ring().outer_radius_mm) * h_mat[(0, 0)].hypot(h_mat[(1, 0)]);
        let mut markers = labeled_markers(target, h_mat, relabel);
        for (m, cell) in markers.iter_mut().zip(target.cells()) {
            m.ellipse_outer = Some(Ellipse {
                cx: m.center[0],
                cy: m.center[1],
                a: radius,
                b: radius,
                angle: 0.0,
            });
            if let Some(&(_, id, rotation)) =
                decoded.iter().find(|(c, _, _)| *c == cell.coord.lattice())
            {
                m.id = Some(id);
                m.decode = Some(crate::marker::DecodeMetrics {
                    observed_word: 0,
                    best_id: id,
                    rotation,
                });
            }
        }
        markers
    }

    /// A coded hex board of more than 611 cells (two agreeing decodes beat
    /// chance there) and the default 203-cell board (they do not).
    fn large_coded_hex() -> TargetLayout {
        let t = TargetLayout::coded_hex(8.0, 25, 26, 4.8, 3.2, 1.152).expect("valid");
        assert!(t.n_cells() >= 611, "{}", t.n_cells());
        t
    }

    fn two_cells(target: &TargetLayout) -> [Coord; 2] {
        [
            target.cells()[40].coord.lattice(),
            target.cells()[300.min(target.n_cells() - 1)]
                .coord
                .lattice(),
        ]
    }

    #[test]
    fn predicted_code_rotation_matches_a_similarity() {
        for rot in [0.0f64, 0.3, 1.7, -2.5] {
            let predicted = predicted_code_rotation(
                [
                    [3.0 * rot.cos(), -3.0 * rot.sin()],
                    [3.0 * rot.sin(), 3.0 * rot.cos()],
                ],
                &Ellipse {
                    cx: 0.0,
                    cy: 0.0,
                    a: 15.0,
                    b: 15.0,
                    angle: 0.0,
                },
            );
            let expected = f64::from(code_rotation(rot));
            assert!(
                circular_sector_diff(predicted, expected) < 1e-5,
                "rot {rot}: {predicted} vs {expected}"
            );
        }
    }

    #[test]
    fn two_agreeing_decodes_anchor_a_large_board() {
        let target = large_coded_hex();
        let rot = 0.4;
        let h_mat = similarity(2.0, rot);
        let decoded: Vec<(Coord, usize, f32)> = two_cells(&target)
            .iter()
            .map(|&c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)))
            .collect();
        let shift = [3, -2];
        let markers = coded_scene(
            &target,
            &h_mat,
            |c| Coord::new(c.u - shift[0], c.v - shift[1]),
            &decoded,
        );
        let img = GrayImage::new(1, 1);
        let res = resolve_origin(&img, &markers, &target, None).expect("two decodes anchor");
        for cell in target.cells() {
            let rel = Coord::new(cell.coord.u - shift[0], cell.coord.v - shift[1]);
            assert_eq!(res.coord_map.apply(rel), cell.coord.lattice());
        }
    }

    /// The relative labeling differs from the board frame by any lattice
    /// rotation; the predicted code rotation must follow it.
    #[test]
    fn every_relative_rotation_anchors_with_rotation_agreement() {
        let target = TargetLayout::default_hex();
        let rot = -1.1;
        let h_mat = similarity(3.0, rot);
        let cells: Vec<Coord> = [20usize, 70, 120, 160]
            .iter()
            .map(|&i| target.cells()[i].coord.lattice())
            .collect();
        let decoded: Vec<(Coord, usize, f32)> = cells
            .iter()
            .map(|&c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)))
            .collect();
        let img = GrayImage::new(1, 1);
        let mut n_checked = 0;
        for &g in symmetry_table(target.lattice_kind()).iter() {
            if g.determinant() <= 0 {
                continue;
            }
            let g_inv = g.inverse().expect("invertible");
            let relabel = |c: Coord| {
                let r = g_inv.apply(c);
                Coord::new(r.u + 2, r.v - 1)
            };
            let markers = coded_scene(&target, &h_mat, relabel, &decoded);
            let res = resolve_origin(&img, &markers, &target, None)
                .unwrap_or_else(|| panic!("{g:?} must anchor"));
            for cell in target.cells() {
                assert_eq!(
                    res.coord_map.apply(relabel(cell.coord.lattice())),
                    cell.coord.lattice(),
                    "{g:?}"
                );
            }
            n_checked += 1;
        }
        assert_eq!(n_checked, 6);
    }

    /// The chance model counts the cells a misread can name — the coded
    /// ones. The large board coding every second cell (≈ ¼ of 650 cells)
    /// has the code density of a small board: two agreeing decodes, which
    /// anchor the fully coded board, are within chance there; three are not.
    #[test]
    fn chance_counts_coded_cells_of_a_sparse_board() {
        use crate::{CodedRingSpec, MarkerCoding};
        let dense = large_coded_hex();
        let target = TargetLayout::new(
            "sparse_large_hex",
            *dense.lattice(),
            dense.ring(),
            MarkerCoding::Coded16(
                CodedRingSpec::new(1.152)
                    .with_code_period(std::num::NonZeroU32::new(2).expect("non-zero")),
            ),
            None,
        )
        .expect("valid");
        assert_eq!(target.n_cells(), dense.n_cells());
        assert!(target.n_coded_cells() < 611, "{}", target.n_coded_cells());
        let rot = 0.4;
        let h_mat = similarity(2.0, rot);
        let coded: Vec<Coord> = target
            .cells()
            .iter()
            .filter(|c| c.id.is_some())
            .map(|c| c.coord.lattice())
            .collect();
        let decoded = |cells: &[Coord]| -> Vec<(Coord, usize, f32)> {
            cells
                .iter()
                .map(|&c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)))
                .collect()
        };
        let img = GrayImage::new(1, 1);
        let two = [coded[10], coded[80]];
        let markers = coded_scene(&target, &h_mat, |c| c, &decoded(&two));
        assert!(resolve_origin(&img, &markers, &target, None).is_none());
        let three = [coded[10], coded[80], coded[120]];
        let markers = coded_scene(&target, &h_mat, |c| c, &decoded(&three));
        let res = resolve_origin(&img, &markers, &target, None).expect("three anchor");
        assert_eq!(res.coord_map.apply(coded[5]), coded[5]);
    }

    #[test]
    fn two_agreeing_decodes_do_not_anchor_a_small_board() {
        // 203 cells: two agreeing decodes are within chance (rotation agreement
        // included), so the default board still needs three.
        let target = TargetLayout::default_hex();
        let rot = 0.4;
        let h_mat = similarity(3.0, rot);
        let cells = [
            target.cells()[20].coord.lattice(),
            target.cells()[150].coord.lattice(),
        ];
        let decoded: Vec<(Coord, usize, f32)> = cells
            .iter()
            .map(|&c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)))
            .collect();
        let markers = coded_scene(&target, &h_mat, |c| c, &decoded);
        let img = GrayImage::new(1, 1);
        assert!(resolve_origin(&img, &markers, &target, None).is_none());

        // A third agreeing decode anchors it.
        let mut three = decoded.clone();
        let c = target.cells()[100].coord.lattice();
        three.push((c, target.lattice_id_of(c).unwrap(), code_rotation(rot)));
        let markers = coded_scene(&target, &h_mat, |c| c, &three);
        let res = resolve_origin(&img, &markers, &target, None).expect("three decodes anchor");
        assert_eq!(res.coord_map.apply(c), c);
    }

    /// The decoded-ID vote ranks placements by their key, not by the symmetry
    /// table's index: every relative rotation anchors identically under every
    /// table order, and an exact two-way tie stays unresolved under all of
    /// them.
    #[test]
    fn decoded_id_vote_is_independent_of_symmetry_order() {
        use crate::pipeline::symmetry::assert_order_independent;
        let img = GrayImage::new(1, 1);
        let resolve = |markers: &[MarkerRecord], target: &TargetLayout| {
            assert_order_independent("resolve_by_decoded_ids", || {
                resolve_origin(&img, markers, target, None).map(|r| (r.coord_map, r.h))
            })
        };

        let target = TargetLayout::default_hex();
        let rot = -1.1;
        let h_mat = similarity(3.0, rot);
        let decoded: Vec<(Coord, usize, f32)> = [20usize, 70, 120, 160]
            .iter()
            .map(|&i| target.cells()[i].coord.lattice())
            .map(|c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)))
            .collect();
        let mut n_checked = 0;
        for &g in symmetry_table(target.lattice_kind()).iter() {
            if g.determinant() <= 0 {
                continue;
            }
            let g_inv = g.inverse().expect("invertible");
            let markers = coded_scene(&target, &h_mat, |c| g_inv.apply(c), &decoded);
            let (coord_map, _) = resolve(&markers, &target).expect("anchors");
            assert_eq!(coord_map, CoordMap::new(g, [0, 0]));
            n_checked += 1;
        }
        assert_eq!(n_checked, 6);

        // Two decodes for the true placement, two for one 5 cells along +u:
        // an exact tie between two valid placements.
        let target = large_coded_hex();
        let rot = 0.4;
        let h_mat = similarity(2.0, rot);
        let [a, b] = two_cells(&target);
        let misread_id = |c: Coord| target.lattice_id_of(Coord::new(c.u + 5, c.v));
        let mut misread_cells = target
            .cells()
            .iter()
            .skip(150)
            .step_by(70)
            .map(|cell| cell.coord.lattice())
            .filter(|&c| c != a && c != b && misread_id(c).is_some());
        let (c, d) = (misread_cells.next().unwrap(), misread_cells.next().unwrap());
        let truth = [a, b].map(|c| (c, target.lattice_id_of(c).unwrap(), code_rotation(rot)));
        let misreads = [c, d].map(|c| (c, misread_id(c).unwrap(), code_rotation(rot)));
        // Each pair alone anchors its placement ...
        for (pair, offset) in [(&truth, [0, 0]), (&misreads, [5, 0])] {
            let markers = coded_scene(&target, &h_mat, |c| c, pair);
            let (coord_map, _) = resolve(&markers, &target).expect("one pair anchors");
            assert_eq!(coord_map.offset, offset);
        }
        // ... and together they tie.
        let markers = coded_scene(&target, &h_mat, |c| c, &[truth, misreads].concat());
        assert!(resolve(&markers, &target).is_none(), "2 : 2 is a tie");
    }

    /// Two misreads that name cells consistent with one wrong placement but
    /// were read at a rotation the placement does not predict cast no votes.
    #[test]
    fn misreads_at_a_disagreeing_rotation_do_not_anchor() {
        let target = large_coded_hex();
        let rot = 0.4;
        let h_mat = similarity(2.0, rot);
        // Both decodes name the cell 5 steps along +u of their own: one wrong
        // translation, agreeing with each other.
        let decoded: Vec<(Coord, usize, f32)> = two_cells(&target)
            .iter()
            .map(|&c| {
                let wrong = Coord::new(c.u + 5, c.v);
                let id = target.lattice_id_of(wrong).expect("on board");
                (c, id, code_rotation(rot) + 3.0)
            })
            .collect();
        let markers = coded_scene(&target, &h_mat, |c| c, &decoded);
        let img = GrayImage::new(1, 1);
        assert!(resolve_origin(&img, &markers, &target, None).is_none());

        // The same two decodes at the predicted rotation would anchor the
        // wrong placement: the rotation check is what rejects them.
        let agreeing: Vec<(Coord, usize, f32)> = decoded
            .iter()
            .map(|&(c, id, _)| (c, id, code_rotation(rot)))
            .collect();
        let markers = coded_scene(&target, &h_mat, |c| c, &agreeing);
        assert!(resolve_origin(&img, &markers, &target, None).is_some());
    }
}
