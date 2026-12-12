# Targets

A target is a `TargetLayout`: a **lattice** of cells, one **ring geometry**
shared by every marker, a **coding**, and optional **origin dots**. The four
parts compose freely, apart from one rule: coded targets take no origin dots.

```text
TargetLayout = lattice × ring geometry × coding × origin dots (plain only)
```

## Lattice

| Lattice | Parameters | Nearest-neighbour spacing | Cell coordinates |
|---|---|---|---|
| hex | `rows`, `long_row_cols`, `pitch_mm` | `pitch_mm · √3` | axial `(q, r)` |
| rect | `rows`, `cols`, `pitch_mm` | `pitch_mm` | `(col, row)` |

Hex rows alternate between `long_row_cols` and `long_row_cols − 1` markers,
which gives every interior marker six equidistant neighbours; the default
board (15 rows, 14 long-row columns) has 8 · 14 + 7 · 13 = 203 markers. A hex
cell `(q, r)` sits at

```text
x = pitch · (√3 · q + (√3 / 2) · r),    y = pitch · (3 / 2) · r
```

![A hex lattice of ring markers addressed by axial coordinates (q, r), with the two lattice basis directions](assets/hex-lattice.svg)

Cell coordinates on both lattices are centred on cell `(0, 0)`: rect columns
of a 24-wide board run `-11 ..= 12`. Board millimetres are counted from the
first generated cell (the leftmost of the top row), which sits at `[0, 0]` mm; cell
`(0, 0)` of the 24 × 24 rect board is therefore at `[154, 154]` mm. Cells are
generated top row first, left to right.

## Ring geometry

`RingGeometry { outer_radius_mm, inner_radius_mm }`. On a coded marker these
are the centre lines of two stroked rings of width `ring_width_mm`, with the
code band between them; on a plain marker they bound one filled annulus.
Markers may not touch: the drawn diameter must stay below the
nearest-neighbour spacing. [Marker Design](marker-design.md) shows the
anatomy.

## Coding

| Coding | Marker | Identity |
|---|---|---|
| `coded16` | two rings with a 16-sector code band between them | each cell's codeword ID, plus its lattice position |
| `coded16` with `code_period` k > 1 (sparse) | coded rings on a sublattice, filled footprints elsewhere | the coded cells' IDs; every cell's lattice position |
| `plain` | one filled annulus | lattice position only |

A coded target needs one distinct codeword per coded cell, from its codebook
profile: `base` (893 codewords, the default) or `extended` (2180). Sequential
IDs `0, 1, 2, …` are assigned in generation order unless the target carries
an explicit `id_assignment`.

### Sparse coding

With `code_period` k, a cell is coded when both of its lattice coordinates —
`(col, row)` on rect, `(q, r)` on hex — differ from the first cell's by
multiples of k: every k-th row and column on rect, a hex lattice scaled by k on
hex. Every other cell is the coded marker with the gap between its rings inked
in, so all markers share one outer and one hole edge and the board has one
marker scale. Plain cells have no ID.

The codebook bounds only the coded cells, so capacity grows with k². A rect
board of `rows × cols` has `⌈rows/k⌉ · ⌈cols/k⌉` coded cells:

| k | coded share | largest square rect, `base` | largest square rect, `extended` |
|---|---|---|---|
| 1 | all | 29 × 29 | 46 × 46 |
| 2 | 1/4 | 58 × 58 | 92 × 92 |
| 3 | 1/9 | 87 × 87 | 138 × 138 |
| 4 | 1/16 | 116 × 116 | 184 × 184 |

The price is the field of view: a view must show about 3k × 3k cells to be
placed on the board ([Plain & Sparse Target
Detection](anchoring.md#sparse-coded-targets)). Pick the smallest k that holds
the board.

## Origin dots

A plain ring carries no identity, so a plain board's labels are known only up
to the lattice's rotations and a translation. Three dark dots printed in the
gaps around cell `(0, 0)`, in an L that no lattice rotation maps onto itself,
fix both. Only their size is stored (`dot_radius_mm`); their positions follow
from the lattice and are read back with `TargetLayout::fiducial_dots_mm()`:

- **rect**: the gap at `(+pitch/2, +pitch/2)` from cell `(0, 0)`, and that
  gap's neighbours one pitch in `−x` and one pitch in `+y`;
- **hex**: the three triangle holes around cell `(0, 0)` at 30°, 90° and
  150°.

Only rotations matter: a printed target is always imaged through an
orientation-preserving homography, so a mirrored labelling is physically
impossible. `OriginDots::Auto` (recipe `fiducials = "auto"`) also chooses a
legible size, about 0.1 × pitch, shrunk to fit tight gaps.

## Which target

| Target | Placed on the board by | Board frame | What a view must show |
|---|---|---|---|
| coded (hex or rect) | decoded IDs | `absolute` | a few decodable markers (3 agreeing on the 203-cell default board) |
| sparse coded | decoded IDs of the coded cells | `absolute` | about 3k × 3k cells |
| plain + origin dots | the dots | `absolute` once the dots are read | the dots and the rings around them |
| plain, no dots | nothing | `relative_canonical` | any part; labels are relative, without millimetres |

Use coded targets when views are partial; sparse coded ones when the board
must be larger than the codebook; plain targets with dots when the markers
image too small or too blurred for their codes to decode, since a plain ring
needs only its edges. A plain target without dots is
labelled only relative to itself: gate on `board_frame.complete` to know that
the whole board was seen.

## Building a target in code

One call per combination; each returns
`Result<TargetLayout, TargetValidationError>` and derives a deterministic
geometry-based name:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:constructors}}
```

A sparse target, built in one step or re-coded from a built one:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:sparse}}
```

The general constructor, for example to choose the dot size:

```rust,noplayground
{{#include ../../crates/ringgrid/examples/book_targets.rs:compose}}
```

`TargetLayout::default_hex()` (the 203-marker coded board) and
`TargetLayout::rect_24x24()` (24 × 24 plain rect with origin dots) are
presets. A target is immutable after construction; `with_name` and
`with_code_period` return a new, re-validated one.

Construction rejects: non-positive or non-finite sizes; an inner radius not
below the outer one; a code band of zero width; markers that touch; more
coded cells than the codebook profile has words; an `id_assignment` of the
wrong length, out of range or with duplicates; origin dots on a coded target;
dots that overlap a marker, or a board too small to hold them (rect boards
need at least 3 columns and 4 rows).

## Target JSON

The detector reads targets as `ringgrid.target.v6` JSON, the only schema
the loaders accept. `ringgrid gen` writes it as `target_spec.json`; the full
schema is
[`schemas/target_spec.json`](https://github.com/VitalyVorobyev/ringgrid/blob/main/schemas/target_spec.json).
A sparse coded rect board (`ringgrid example --name rect_coded_k3`, rendered
with `ringgrid gen --formats json`):

```json
{
  "schema": "ringgrid.target.v6",
  "name": "rect_coded_k3",
  "lattice": { "kind": "rect", "rows": 20, "cols": 20, "pitch_mm": 14.0 },
  "marker": { "outer_radius_mm": 4.8, "inner_radius_mm": 3.2 },
  "coding": { "kind": "coded16", "ring_width_mm": 1.152, "code_period": 3 }
}
```

and the plain rect board with origin dots (`rect_plain_dots`):

```json
{
  "schema": "ringgrid.target.v6",
  "name": "rect_plain_dots",
  "lattice": { "kind": "rect", "rows": 24, "cols": 24, "pitch_mm": 14.0 },
  "marker": { "outer_radius_mm": 5.6, "inner_radius_mm": 2.8 },
  "coding": { "kind": "plain" },
  "fiducials": { "dot_radius_mm": 1.4 }
}
```

| Key | Values |
|---|---|
| `lattice` | `{"kind": "hex", "rows", "long_row_cols", "pitch_mm"}` or `{"kind": "rect", "rows", "cols", "pitch_mm"}` |
| `marker` | `outer_radius_mm`, `inner_radius_mm` |
| `coding` | `{"kind": "plain"}`, or `{"kind": "coded16", "ring_width_mm"}` with optional `codebook_profile` (`"base"`, `"extended"`), `code_period` (≥ 1) and `id_assignment` (one codebook ID per coded cell, in generation order) |
| `fiducials` | `{"dot_radius_mm"}`; omitted when the target has no dots |

Unknown keys are rejected. Writers omit `codebook_profile` when it is
`"base"`, `code_period` when it is 1, and a sequential `id_assignment`.
