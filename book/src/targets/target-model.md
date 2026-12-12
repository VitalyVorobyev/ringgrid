# The Compositional Target Model

A ringgrid target is described at runtime by a `TargetLayout`. Before 0.8 the
only target was a hex lattice of 16-sector coded rings, modeled by the flat
`BoardLayout` type (removed in 0.9). `TargetLayout` generalizes that into four
**orthogonal** aspects that compose freely:

```text
TargetLayout  =  lattice  ×  ring geometry  ×  coding  ×  optional fiducials
```

- **Lattice** (`LatticeGeometry`) — how marker cells are arranged: `Hex` or
  `Rect`.
- **Ring geometry** (`RingGeometry`) — the outer/inner radii shared by every
  marker.
- **Coding** (`MarkerCoding`) — whether markers carry a decodable identity
  (`Coded16`, on every cell or on a periodic sublattice of cells) or are plain
  annuli (`Plain`).
- **Fiducials** (`OriginFiducials`, optional) — filled dots that anchor origin
  and orientation for targets whose markers do not encode identity.

Each aspect is a small value type; `TargetLayout::new` composes and validates
them. Geometry cannot be mutated in place — the derived cell cache (positions,
ID↔coordinate lookups) would silently desync — so construction always goes
through `new`, a preset, or a JSON loader.

## Lattice geometry

| Variant | Fields | Nearest-neighbor spacing |
|---|---|---|
| `Hex(HexGeometry)` | `rows`, `long_row_cols`, `pitch_mm` | `pitch_mm × √3` |
| `Rect(RectGeometry)` | `rows`, `cols`, `pitch_mm` | `pitch_mm` |

The hex lattice uses axial rows that alternate between long and short rows;
`long_row_cols` sets the long-row width. The first generated cell is normalized
to board position `[0, 0]` mm, and generation order (top row first, left to
right) is load-bearing — sequential IDs derive from it. Cell coordinates are
axial `(q, r)` for hex and `(col, row)` for rect, both carried as
`projective_grid::Coord { u, v }`.

## Ring geometry

`RingGeometry { outer_radius_mm, inner_radius_mm }` is shared by every marker.
For `Coded16` markers these are the *centerline* radii of the stroked outer and
inner rings; for `Plain` markers they bound the filled annulus directly. The
outermost *drawn* radius differs accordingly: a stroked ring overshoots its
centerline by half the stroke width, while a plain annulus does not.

## Coding

| Variant | Shape | Identity |
|---|---|---|
| `Coded16(CodedRingSpec)` | two stroked rings with a 16-sector code band between them | codebook ID (decoded per marker) |
| `Plain` | a single filled annulus | none — cells are keyed by lattice coordinate |

`CodedRingSpec` carries the `ring_width_mm` stroke, the `codebook_profile`
(`base`, 893 codewords, or `extended`, 2180), the `code_period` (below) and an
optional `id_assignment` (see [ID Assignment Optimization](../id-optimization.md)).
A coded target needs one distinct codeword per **coded cell**; a lattice with
more coded cells than its profile has codewords is rejected for `Coded16` but
valid as `Plain`.

### Sparse coding: `code_period`

`code_period` (`k`, a non-zero integer, default 1) puts codes on a periodic
sublattice and makes every other cell a plain ring:

- **Which cells are coded.** A cell is coded when both of its lattice
  coordinates differ from the first generated cell's by multiples of `k` —
  `(col, row)` on rect, axial `(q, r)` on hex. Counted from the top-left cell,
  that is every `k`-th row and every `k`-th column on rect. On hex the coded
  cells form the same hex lattice scaled by `k` (index `k²`). Because the rule
  is a congruence on lattice coordinates, every lattice symmetry about a coded
  cell maps coded cells to coded cells — which is what anchoring from decoded
  IDs relies on. `k = 1` codes every cell, exactly as before the field existed.
- **What a plain cell looks like.** The coded marker with the gap between its
  rings inked in: a solid annulus from the coded hole edge `r − h` to the coded
  outer edge `R + h` (`R`, `r` the centerline radii, `h` half the ring width).
  Every marker on the board has the same hole edge and outer edge, so the drawn
  extent and the spacing validation are shared by both kinds, and the board
  has one marker scale. A thin plain annulus was measured as well and not
  chosen, because it would give one board two marker geometries
  ([ADR-030](https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/decisions/030-sparse-coded-targets.md)).
- **IDs.** Coded cells get IDs, plain cells none (`TargetCell::id` is `None`).
  Sequential IDs and `id_assignment[i]` both index the coded cells in generation
  order. `TargetLayout::n_coded_cells()` is the count the codebook capacity and
  the `id_assignment` length are checked against.

The capacity therefore grows with `k²`. On a rect board the coded count is
exactly `⌈rows/k⌉ · ⌈cols/k⌉`, so a board of `a·k × b·k` cells codes `a · b`
of them, and the largest rect board a profile of `N` codewords can code has
`N · k²` cells (a hex board comes close to that):

| `k` | coded share | max rect cells, `base` (893) | largest square rect, `base` | max rect cells, `extended` (2180) | largest square rect, `extended` |
|---|---|---|---|---|---|
| 1 | all | 893 | 29 × 29 | 2 180 | 46 × 46 |
| 2 | 1/4 | 3 572 | 58 × 58 | 8 720 | 92 × 92 |
| 3 | 1/9 | 8 037 | 87 × 87 | 19 620 | 138 × 138 |
| 4 | 1/16 | 14 288 | 116 × 116 | 34 880 | 184 × 184 |

The largest square board has `k · ⌊√N⌋` cells per side. For example, a
60 × 60 rect board (3 600 cells) is rejected at `k = 2` with the base profile
(900 coded cells > 893) and accepted at `k = 3` (400 coded cells); the
`rect_coded_k3_large` example recipe is a 100 × 100 board (10 000 markers,
1 156 coded, `extended`).

Which `k` to print for a given board size, field of view and speed budget is
measured in the
[sparse coded targets study](https://github.com/VitalyVorobyev/ringgrid/blob/main/docs/studies/anchoring.md#sparse-coded-targets).

**Detecting a sparse target.** The coded cells' decodes anchor the board; then
every labeled ring, coded or plain, is identified by its cell and reported with
`grid_coord` and `board_xy_mm` in the absolute frame, and with the cell's `id`
(`None` on plain cells). A view needs enough decodes to anchor — the anchor
counts how many coded cells a misread could name, so a board with few coded
cells asks for more agreeing decodes (3–5 for 23 coded cells, where a fully
coded 203-cell board needs 3). A view with too few codes, such as a small crop
showing one coded cell, is reported without labels rather than with a guessed
placement. The [photometric](../detection-pipeline/photometric-center.md)
stage refines every labeled cell with its own print — coded cells with their
code band, plain cells with the filled footprint — to the accuracy of a fully
coded and a plain board of the same geometry respectively.

## Fiducials

`OriginFiducials { dot_radius_mm }` are dark filled dots printed in the lattice
gaps. They resolve the board origin and orientation for **plain** targets, whose
markers carry no identity. Coded targets do not need them — decoded IDs already
anchor every marker to a physical cell, and coded-with-fiducials is rejected.

Only the dot **size** is stored: positions are an L of three lattice gaps around
cell `(0, 0)`, derived from the lattice and read back via
`TargetLayout::fiducial_dots_mm()`. See [Origin Fiducials](origin-fiducials.md)
for the placement rule, validation, and anchoring.

## Composition matrix — how each combination detects

Every built-in lattice × coding combination detects end-to-end, but the
identity-bearing stages differ. The coded path decodes IDs and labels markers by
codebook lookup; the plain path labels markers by their lattice position.

| Lattice | Coding | Labeling path | ID correction | Output frame |
|---|---|---|---|---|
| Hex | Coded16 | `detect_grid` labeling → decoded-ID anchor → completion | fallback only (no grid) | Absolute |
| Rect | Coded16 | `detect_grid` labeling → decoded-ID anchor → completion | — | Absolute |
| Hex | Plain | `detect_grid` labeling → completion | — | Absolute if fiducials resolve, else RelativeCanonical |
| Rect | Plain | `detect_grid` labeling → completion | — | Absolute if fiducials resolve, else RelativeCanonical |

Key points:

- **Coded targets** label every fitted ring with the lattice and anchor the
  labeling by a vote of the decoded IDs (see the
  [Detection Pipeline](../detection-pipeline/overview.md)); every labeled ring
  takes its cell's ID, so outputs are in the absolute board frame.
- **[ID correction](../detection-pipeline/id-correction.md)** is a
  hex-neighbor BFS consensus — its algorithmic domain — so it runs only for hex
  coded targets, and only in the decode-anchored fallback for views where no grid
  can be labeled and anchored. Rect coded fallbacks rely on the global RANSAC
  homography filter plus geometric verification.
- **Plain targets** skip decoding entirely. Fitted ring centers are labeled with
  lattice coordinates by `projective_grid::detect_grid` (labeling only; the
  frame homography is refit in `f64` by ringgrid's RANSAC), then completion grows
  the labeled patch. See [the plain-target path](../detection-pipeline/overview.md#plain-target-path).
- Plain outputs are in a canonical **relative** frame unless the target carries
  origin fiducials that resolve the origin; see
  [Origin Fiducials](origin-fiducials.md).

## Presets

Three presets cover the common cases:

| Preset | Lattice | Coding | Cells | Notes |
|---|---|---|---|---|
| `TargetLayout::default_hex()` | 15-row hex, 8 mm pitch | Coded16 | 203 | the classic 200 mm ringgrid board |
| `TargetLayout::coded_hex(...)` | hex (caller geometry) | Coded16 | — | coded hex from direct geometry arguments |
| `TargetLayout::rect_24x24()` | 24×24 rect, 14 mm pitch | Plain | 576 | 24×24 plain target with three Ø2.8 mm origin dots |

`default_hex()` is geometry-identical to the classic pre-0.9 hex board, so
existing hex-coded workflows are unchanged.

## Construction

```rust
use ringgrid::{
    TargetLayout, LatticeGeometry, RectGeometry, RingGeometry,
    MarkerCoding, OriginFiducials,
};

// A preset
let hex = TargetLayout::default_hex();
let rect = TargetLayout::rect_24x24();

// A custom plain rect target with origin dots — one call, dots derived
let target = TargetLayout::plain_rect(14.0, 12, 12, 5.6, 2.8, OriginDots::Auto)
    .expect("valid target");

// The compositional form, for a dot size you pick yourself
let target = TargetLayout::new(
    "my_rect",
    LatticeGeometry::Rect(RectGeometry { rows: 12, cols: 12, pitch_mm: 14.0 }),
    RingGeometry { outer_radius_mm: 5.6, inner_radius_mm: 2.8 },
    MarkerCoding::Plain,
    Some(OriginFiducials { dot_radius_mm: 1.4 }),
).expect("valid target");
```

The `Detector` / `DetectConfig` constructors take `impl Into<TargetLayout>`, so
a `TargetLayout` (or anything convertible into one) can be passed directly.

## Validation

`TargetLayout::new` rejects illegal targets up front:

- non-finite or non-positive pitch, radii, or ring width;
- `inner_radius_mm >= outer_radius_mm`, or a non-positive code-band gap for
  coded markers;
- a drawn marker diameter that reaches or exceeds the minimum center spacing
  (markers would touch);
- more coded cells than the codebook profile can encode, or an `id_assignment`
  whose length differs from the coded-cell count or that has an out-of-range /
  duplicate entry (coded targets);
- coded markers combined with origin fiducials (the excluded matrix cell);
- a fiducial dot radius large enough to overlap a marker's drawn extent, or a
  board too small to hold the dot triad inside its marker field
  (see [Origin Fiducials](origin-fiducials.md)).

Target JSON is the `ringgrid.target.v6` schema; `board_spec.json` files in the
older v4 / v5 schemas no longer load (see
[Target JSON](target-json-v6.md#older-schemas) for converting one).

**Source:** `crates/ringgrid/src/target/` (`layout.rs`, `lattice.rs`, `ring.rs`,
`fiducials.rs`)
