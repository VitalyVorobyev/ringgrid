# Which sparsity should I print? Capacity, anchoring and runtime of sparse coded targets

User-facing companion to [ADR-030](../decisions/030-sparse-coded-targets.md) and the
[sparse-coding ablation](sparse-coding-ablation.md). The ablation measured centre
precision per marker kind and the anchoring failures at low resolution and high
blur; this study does not repeat either. It measures what the ablation did not:
how many cells a sparse board can hold, how much of the board a view must show
to be placed on it, and what sparsity costs in runtime. Synthetic images only.

`code_period` k codes one cell in k² (both lattice indices multiples of k);
every other cell is a plain footprint ring without an ID. k = 1 is the classic
fully coded board.

Everything below is the output of one script, `tools/run_sparse_sparsity_study.py`.
Capacity and anchoring come from

```bash
cargo build --release -p ringgrid --features cli --bin ringgrid -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_sparse_sparsity_study.py --out_dir tools/out/sparse_sparsity
```

(about 9 minutes on a loaded 12-core machine; `--quick` is a smoke run under
two minutes whose n per cell is too small to conclude from). The runtime table
is from a second run of the runtime section only, repeated because the machine
was heavily loaded during the first (`... --skip capacity anchoring --out_dir
tools/out/sparse_sparsity`, which re-renders the saved capacity and anchoring
records). Seeds are fixed (`--seed 2000`), the images are deterministic, so the
capacity and anchoring tables reproduce exactly; the runtime table does not.

## 1. Capacity

Largest near-square board each (lattice, k, codebook profile) admits, found by
bisection against the library's own validation (`ringgrid gen` on a recipe, so
the check is the one a user's recipe meets), and cross-checked with the Python
mirror of the placement rule: the coded count is at most the codebook size
(893 `base`, 2180 `extended`) for the accepted board and above it for the next
size up. Hex boards are `rows x long_row_cols` with `long_row_cols ≈ 0.87 ·
rows` so the board is about as wide as tall; because hex steps are discrete the
coded count does not always reach the limit (hex k = 1 stops at 2125 of 2180).
Physical size is the cell-centre extent plus one marker diameter at 10 mm
nearest-neighbour spacing (scale linearly for another spacing).

| lattice | k | profile | board (rows x cols) | cells | coded | size at 10 mm spacing (mm) |
|---|---|---|---|---|---|---|
| rect | 1 | base | 29 x 29 | 841 | 841 | 288 x 288 |
| rect | 1 | extended | 46 x 46 | 2116 | 2116 | 458 x 458 |
| rect | 2 | base | 58 x 58 | 3364 | 841 | 578 x 578 |
| rect | 2 | extended | 92 x 92 | 8464 | 2116 | 918 x 918 |
| rect | 3 | base | 87 x 87 | 7569 | 841 | 868 x 868 |
| rect | 3 | extended | 138 x 138 | 19044 | 2116 | 1378 x 1378 |
| rect | 4 | base | 116 x 116 | 13456 | 841 | 1158 x 1158 |
| rect | 4 | extended | 184 x 184 | 33856 | 2116 | 1838 x 1838 |
| hex | 1 | base | 32 x 28 | 880 | 880 | 278 x 276 |
| hex | 1 | extended | 50 x 43 | 2125 | 2125 | 428 x 432 |
| hex | 2 | base | 64 x 55 | 3488 | 880 | 548 x 553 |
| hex | 2 | extended | 100 x 87 | 8650 | 2175 | 868 x 865 |
| hex | 3 | base | 96 x 83 | 7920 | 880 | 828 x 830 |
| hex | 3 | extended | 150 x 130 | 19425 | 2175 | 1298 x 1298 |
| hex | 4 | base | 127 x 110 | 13907 | 880 | 1098 x 1099 |
| hex | 4 | extended | 200 x 173 | 34500 | 2175 | 1728 x 1731 |

Reading it: the side of the largest board grows as k; the number of cells as
k². At 10 mm spacing a fully coded board with the extended codebook is
about 46 cells (460 mm) across, k = 2 allows 92 (0.9 m), k = 3 138 (1.4 m),
k = 4 184 (1.8 m). With the base codebook, k = 1 tops out at 29 x 29 (rect) or
32 x 28 (hex), a 0.3 m board. k = 4 is accepted by validation and the generator
everywhere; only the shipped example recipes stop at k = 3 (`*_coded_k2`,
`*_coded_k3`) — there is no `*_k4` example, which would be a
copy of the k = 3 recipe with one number changed.

## 2. Anchoring against the visible part of the board

**Question.** A sparse board is placed on the physical board only by decoded
IDs. How big a window of the board must a view show before it anchors
(`board_frame: absolute`)?

**Method.** One 40 x 40 rect board (1600 cells) and one hex board (40 rows x 35,
1380 cells) per k, Extended codebook so k = 1 can code every cell. Coded cells
(rect / hex): k = 1 1600 / 1380, k = 2 400 / 350, k = 3 196 / 161, k = 4 100 /
90. The number of coded cells on the board enters the anchor's chance model
(ADR-030), so sparser boards ask for more agreeing votes. Marker diameter 30 px, blur 1 px,
noise 0.01, illumination gradient 0.15; geometry the default coded marker
(R = 4.8, ring width 1.152 mm; rect pitch 14 mm, hex pitch 8 mm). A "window of N
x N cells" is an image whose side is N cell-sides (`sqrt(cell area)`: 14 mm on
rect, 0.93 of the neighbour distance on hex), so it shows about N² cells. N =
round(f·k) for f in 1, 1.5, 2, 3, 4, 6 (at least 2). For every N: 11 positions
(four board corners, four edge midpoints, the centre, two interior points) x 5
non-mirrored view conditions — rotation 0, 90, 180 degrees with no tilt, and
two views at random in-plane rotation with 25 degree tilt about a random axis —
plus a mirrored view, the 6th condition, which is reported separately: 66 views
per (lattice, k, N), 55 of them non-mirrored, so every cell of the tables below
has n = 55 views (a cell is marked with `\*` if n < 20). 2904 views in total.
Detection is `ringgrid-dev detect --marker-diameter 30` with the default
(projective-center) refinement, single-pass.

Counted per view, over the cells *fully* visible (marker disk inside the frame):

- *anchored*: `board_frame == absolute`. Sparse views the codes cannot anchor are
  reported without IDs and labels by design, so no half-anchored state exists.
- *coded*: fully visible coded cells (ground truth); *ident*: of those, how many
  came back with the correct ID. An unanchored view reports no IDs, so the
  raw number of successful decodes in such a view is not observable here.
- *recall*: fully visible cells (coded or plain) that came back with the right
  grid label, pooled over all views, and over anchored views only.
- *wrong*: matched markers with a wrong ID or wrong cell, plus detections that
  match no cell yet carry an ID or label. Scoring is by position
  (`score_detect_target.match_by_center`, gate 8 px), as in the ablation.

### Precision

2904 views, 1582 anchored, 196696 correctly labelled visible cells; wrong IDs / wrong cells / spurious labelled detections: **0**.

Mirrored views (484; 332 with >= 3 coded cells visible): 2 anchored, 2 of the 332 rich ones. Wrong labels among them are counted in the line above.

No wrong ID, no wrong cell and no labelled spurious detection in any view,
including all 484 mirrored ones; failures were all of the "no board frame"
kind. A mirrored view is not a projection of the printed face (the lattice
symmetries are orientation-preserving), and the detector refuses it (2 of 484
views anchored, both correct), so mirrored views are excluded from the anchoring
tables below.

### How large a window anchors

Smallest N from which the anchored fraction is at least 95 % for every larger
sampled N (n = 55 views per N, so the 95 % Wilson interval of an observed 100 %
is [93, 100]):

| lattice | k | smallest N anchoring >= 95 % of views | median coded cells visible there | anchored (95 % CI) | n |
|---|---|---|---|---|---|
| rect | 1 | 4 | 14 | 100 % [93, 100] | 55 |
| rect | 2 | 6 | 8 | 100 % [93, 100] | 55 |
| rect | 3 | 9 | 8 | 100 % [93, 100] | 55 |
| rect | 4 | 12 | 9 | 100 % [93, 100] | 55 |
| hex | 1 | 4 | 11 | 100 % [93, 100] | 55 |
| hex | 2 | 6 | 7 | 100 % [93, 100] | 55 |
| hex | 3 | 9 | 8 | 96 % [88, 99] | 55 |
| hex | 4 | 12 | 9 | 100 % [93, 100] | 55 |

Full tables (non-mirrored views):

**rect** — per window side N (cells) over every position and view case; `n` = views, anchored with a 95 % Wilson interval; coded / ident = median fully visible coded cells and how many of them came back with their ID; recall = correct labels / fully visible cells (all views, anchored views).

| k | N | n | anchored | coded | ident | cells | recall (all) | recall (anchored) | wrong |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 55 | 0 % [0, 7] | 4 | 0 | 4 | 0 % | 0 % | 0 |
| 1 | 3 | 55 | 73 % [60, 83] | 6 | 6 | 6 | 77 % | 96 % | 0 |
| 1 | 4 | 55 | 100 % [93, 100] | 14 | 12 | 14 | 94 % | 94 % | 0 |
| 1 | 6 | 55 | 100 % [93, 100] | 32 | 31 | 32 | 96 % | 96 % | 0 |
| 2 | 2 | 55 | 0 % [0, 7] | 1 | 0 | 4 | 0 % | 0 % | 0 |
| 2 | 3 | 55 | 7 % [3, 17] | 2 | 0 | 6 | 10 % | 100 % | 0 |
| 2 | 4 | 55 | 78 % [66, 87] | 4 | 4 | 14 | 78 % | 95 % | 0 |
| 2 | 6 | 55 | 100 % [93, 100] | 8 | 8 | 33 | 96 % | 96 % | 0 |
| 2 | 8 | 55 | 100 % [93, 100] | 16 | 16 | 61 | 97 % | 97 % | 0 |
| 2 | 12 | 55 | 100 % [93, 100] | 36 | 36 | 144 | 98 % | 98 % | 0 |
| 3 | 3 | 55 | 0 % [0, 7] | 0 | 0 | 6 | 0 % | 0 % | 0 |
| 3 | 5 | 55 | 51 % [38, 64] | 4 | 3 | 20 | 54 % | 100 % | 0 |
| 3 | 6 | 55 | 69 % [56, 80] | 4 | 4 | 33 | 71 % | 99 % | 0 |
| 3 | 9 | 55 | 100 % [93, 100] | 8 | 8 | 72 | 98 % | 98 % | 0 |
| 3 | 12 | 55 | 100 % [93, 100] | 16 | 16 | 144 | 99 % | 99 % | 0 |
| 3 | 18 | 55 | 100 % [93, 100] | 36 | 36 | 324 | 99 % | 99 % | 0 |
| 4 | 4 | 55 | 0 % [0, 7] | 1 | 0 | 13 | 0 % | 0 % | 0 |
| 4 | 6 | 55 | 5 % [2, 15] | 2 | 0 | 33 | 6 % | 100 % | 0 |
| 4 | 8 | 55 | 71 % [58, 81] | 4 | 4 | 61 | 72 % | 99 % | 0 |
| 4 | 12 | 55 | 100 % [93, 100] | 9 | 9 | 144 | 98 % | 98 % | 0 |
| 4 | 16 | 55 | 100 % [93, 100] | 16 | 16 | 256 | 99 % | 99 % | 0 |
| 4 | 24 | 55 | 100 % [93, 100] | 36 | 36 | 576 | 99 % | 99 % | 0 |

**hex** — per window side N (cells) over every position and view case; `n` = views, anchored with a 95 % Wilson interval; coded / ident = median fully visible coded cells and how many of them came back with their ID; recall = correct labels / fully visible cells (all views, anchored views).

| k | N | n | anchored | coded | ident | cells | recall (all) | recall (anchored) | wrong |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | 55 | 0 % [0, 7] | 2 | 0 | 2 | 0 % | 0 % | 0 |
| 1 | 3 | 55 | 49 % [36, 62] | 5 | 0 | 5 | 53 % | 95 % | 0 |
| 1 | 4 | 55 | 100 % [93, 100] | 11 | 10 | 11 | 91 % | 91 % | 0 |
| 1 | 6 | 55 | 100 % [93, 100] | 30 | 27 | 30 | 96 % | 96 % | 0 |
| 2 | 2 | 55 | 0 % [0, 7] | 0 | 0 | 2 | 0 % | 0 % | 0 |
| 2 | 3 | 55 | 15 % [8, 26] | 1 | 0 | 5 | 15 % | 100 % | 0 |
| 2 | 4 | 55 | 65 % [52, 77] | 3 | 3 | 12 | 65 % | 96 % | 0 |
| 2 | 6 | 55 | 100 % [93, 100] | 7 | 7 | 30 | 95 % | 95 % | 0 |
| 2 | 8 | 55 | 100 % [93, 100] | 14 | 14 | 56 | 97 % | 97 % | 0 |
| 2 | 12 | 55 | 100 % [93, 100] | 33 | 33 | 126 | 98 % | 98 % | 0 |
| 3 | 3 | 55 | 0 % [0, 7] | 0 | 0 | 5 | 0 % | 0 % | 0 |
| 3 | 5 | 55 | 38 % [27, 51] | 2 | 0 | 18 | 36 % | 100 % | 0 |
| 3 | 6 | 55 | 67 % [54, 78] | 3 | 3 | 30 | 66 % | 99 % | 0 |
| 3 | 9 | 55 | 96 % [88, 99] | 8 | 7 | 68 | 94 % | 98 % | 0 |
| 3 | 12 | 55 | 100 % [93, 100] | 14 | 14 | 126 | 98 % | 98 % | 0 |
| 3 | 18 | 55 | 100 % [93, 100] | 35 | 35 | 300 | 98 % | 98 % | 0 |
| 4 | 4 | 55 | 0 % [0, 7] | 1 | 0 | 12 | 0 % | 0 % | 0 |
| 4 | 6 | 55 | 16 % [9, 28] | 2 | 0 | 30 | 17 % | 100 % | 0 |
| 4 | 8 | 55 | 71 % [58, 81] | 4 | 4 | 56 | 69 % | 99 % | 0 |
| 4 | 12 | 55 | 100 % [93, 100] | 9 | 9 | 126 | 98 % | 98 % | 0 |
| 4 | 16 | 55 | 100 % [93, 100] | 16 | 16 | 246 | 98 % | 98 % | 0 |
| 4 | 24 | 55 | 100 % [93, 100] | 33 | 33 | 538 | 99 % | 99 % | 0 |

The anchored fraction against the number of coded cells actually in the view
shows that the codes, not the window size, decide it:

| coded cells visible | n | anchored (95 % CI) | mean decoded of visible |
|---|---|---|---|
| 0 | 129 | 0 % [0, 3] | 0 % |
| 1 | 377 | 1 % [0, 3] | 1 % |
| 2 | 182 | 17 % [12, 23] | 17 % |
| 3 | 182 | 54 % [47, 61] | 53 % |
| 4 | 255 | 68 % [62, 73] | 67 % |
| 5 | 40 | 58 % [42, 71] | 53 % |
| 6-7 | 126 | 96 % [91, 98] | 92 % |
| 8-11 | 290 | 100 % [99, 100] | 95 % |
| 12+ | 839 | 100 % [100, 100] | 98 % |

Anchoring by view condition, windows with at least 3 coded cells only (so the
lack of codes is not what is being measured):

| view | n | anchored (95 % CI) |
|---|---|---|
| case `rot0` | 354 | 95 % [92, 97] |
| case `rot180` | 354 | 95 % [92, 97] |
| case `rot90` | 354 | 95 % [92, 97] |
| case `tilt25_a` | 333 | 82 % [77, 86] |
| case `tilt25_b` | 337 | 78 % [74, 82] |
| position `centre` | 160 | 84 % [78, 89] |
| position `corner` | 646 | 91 % [88, 93] |
| position `edge` | 634 | 89 % [86, 91] |
| position `inner` | 292 | 89 % [85, 92] |

(Rotations 0, 90 and 180 reuse the same windows and so are not independent of
each other; the identical 95 % is a coincidence of the counts, not a bug in the
tables. The position classes differ by a few points but are confounded with
window size, so no position effect is claimed. Tilted views anchor less often
(78-82 % against 95 %) even with at least 3 coded cells visible: perspective
shrinks some markers below what decodes and cuts the window; the tilt is
about 25 degrees, the stated mid-range pose.)

### The practical rule

Measured, at marker diameter 30 px and blur 1 px, untilted to 25 degrees tilt:

- **A view anchors reliably (>= 95 % of positions and rotations) when it fully
  shows about 8-9 coded cells for k >= 2 (11-14 at k = 1), that is a window of
  about 3k x 3k cells** (N = 4, 6, 9, 12 for k = 1, 2, 3, 4, on both lattices). Below that the
  chance falls off quickly: about 2 coded cells anchor 17 % of views, 3 anchor
  54 %, 4 anchor 68 %, 6-7 anchor 96 %, 8 or more 100 % (n = 126 and 290 views
  for the last two bins; the 4 and 5 bins are pooled across windows and are the
  less reliable ones, n = 255 and 40 views).
- The floor is not a count of 3: even with 3-4 visible coded cells a third of
  views fail. The ADR-030 vote table is the *minimum agreeing votes for n
  decoded rings*: for the 100 coded cells of the k = 4 board, n = 2 never
  anchors, n >= 3 needs 3 agreeing votes, so three decoded codes can anchor.
  Measured, three visible codes anchored 54 % of the time because not all
  visible codes decode at 30 px / blur 1 (the cut-off ones, the strongly
  foreshortened ones), so the practical requirement is about twice the
  theoretical minimum. This is an inference from the two tables; the raw decode
  count of an unanchored view is not exposed, so it is not measured directly.
- With an anchor, the board is read densely: recall over the anchored views is
  91-100 % of all fully visible cells, 98-99 % for N >= 9 (coded and plain
  cells together), and a window that anchors identifies its plain cells too.
- If the view can be smaller than 3k x 3k cells, use a smaller k. Equivalently
  the camera must see about 3 periods of the code in each direction.

## 3. Runtime

`ringgrid-dev bench`, one image per (lattice, k): the same 20 x 20-cell window
of the study board (about 420 cells in frame, side 875 px rect / 806 px hex,
15 degrees tilt, 17 degrees rotation, marker diameter 30 px), so image size and
cell count are identical for every k and only the number of coded cells differs.
1 warm-up and 3 timed runs per invocation; the arms (lattice, entry point,
refinement, k) are interleaved over 7 rounds and the table is the median of the 7
per-round medians (n = 7 per cell). Default thread counts (12 available).

| lattice | mode | refine | k=1 ms | k=2 ms | k=3 ms | k=4 ms | ratio k2/k1 | k3/k1 | k4/k1 | labelled (k=1..4) |
|---|---|---|---|---|---|---|---|---|---|---|
| hex | adaptive | photometric | 538 | 495 | 420 | 554 | 0.92 | 0.78 | 1.03 | 395/396/396/395 |
| hex | adaptive | projective | 296 | 281 | 216 | 256 | 0.95 | 0.73 | 0.86 | 389/389/389/389 |
| hex | single | photometric | 377 | 324 | 343 | 308 | 0.86 | 0.91 | 0.82 | 386/388/387/387 |
| hex | single | projective | 123 | 115 | 126 | 147 | 0.94 | 1.03 | 1.20 | 384/385/384/384 |
| rect | adaptive | photometric | 517 | 573 | 488 | 560 | 1.11 | 0.94 | 1.08 | 397/397/397/397 |
| rect | adaptive | projective | 299 | 268 | 222 | 286 | 0.90 | 0.74 | 0.96 | 392/392/392/392 |
| rect | single | photometric | 417 | 322 | 313 | 316 | 0.77 | 0.75 | 0.76 | 390/391/390/392 |
| rect | single | projective | 140 | 174 | 154 | 148 | 1.24 | 1.10 | 1.06 | 386/386/385/387 |

Within one arm the slowest round took 1.58x (median over arms; max 1.86x) the fastest: the machine was shared, so ratios inside that spread are not differences.

Medians of 7 interleaved rounds. Images (lattice, side px, cells inside the frame): [('hex', 806, 420), ('rect', 875, 421)].

What can and cannot be said. Run to run the same cell moved by more than the
ratios: the first run of this table, taken at load average ~29 on this
machine, had the same arms at 0.6-1.3 of k = 1. Within each arm the slowest of
the 7 rounds is on average 1.6x the fastest. So:

- With `projective-center`, no dependence on k is distinguishable from noise
  (ratios 0.73-1.28 in both directions, both runs, both entry points).
- With `photometric` in the single-pass entry point, k >= 2 was faster than
  k = 1 in both runs and on both lattices (second run ratios 0.75-0.91, first
  run 0.75-0.95; every one of the 12 ratios below 1), by 10-25 %. A plausible
  reason (not tested) is that a coded marker's photometric model is the more
  expensive one, so fewer coded markers cost less; the effect is at the edge
  of the noise and the adaptive entry point does not show it consistently.
- Counts are stable: the number of labelled markers is the same for every k
  within about 1 % (the right-hand column), so k does not change what is
  found at this resolution.

Conclusion: choose k for capacity and field of view, not for speed; the speed
difference, if any, favours sparse boards slightly under photometric refinement.

## 4. Recommendation

| use | k | why |
|---|---|---|
| Small board (up to about 29 x 29 rect / 32 x 28 hex cells, base codebook; 46 x 46 with extended), camera sees most of it, or low-resolution / high-blur imaging | 1 | Every marker decodes; a 4 x 4 window already anchors; no loss from anchoring failures |
| Large board (more cells than the codebook has words) | smallest k that fits the board: k = ⌈√(cells / words)⌉ | Capacity is the point: k = 2 holds 4x the cells of k = 1 (0.9 m at 10 mm spacing, extended), k = 3 9x |
| Narrow field of view (a close-up that shows only a small part of the board) | k = 1 or 2 | A view must show about 3k x 3k cells; at k = 4 it is 12 x 12 cells, at k = 2 only 6 x 6 |
| Wide view of a large board, many markers per view | 3 or 4, as large as the board needs | The anchoring window is small compared with the view, and every cell, coded or not, comes back with its grid label |

Known costs, none specific to this study's measurements:

- **Anchoring loss at low resolution and high blur.** Fewer codes anchor in
  fewer images: no board frame in 18 % of images for C, 24 % for S2 and 32 % for
  S3 in the ablation's sweep, concentrated at low marker resolution and high
  blur ([sparse-coding-ablation](sparse-coding-ablation.md), arm S;
  `ALGO-031` in [backlog](../backlog.md), origin dots as a second anchor). This
  study's views are at the good end of that sweep (30 px, blur 1 px); at 16 px
  or blur 3 the windows above are too small.
- **Plain cells carry no ID.** They come back with a grid label and board
  position in the absolute frame, but `id` is `None`; anything keyed on IDs
  sees only the 1/k² coded cells.
- **Footprint cells have a larger systematic centre-error envelope** than the
  coded cells' calibration assumed (`ALGO-033`; the blur-gradient coefficient
  of the filled footprint exceeds the envelope's by up to 12 % in 9 of 17
  cells; the total error covariance still covers the error).

What sparsity does not cost: with `photometric` refinement the centre precision
of coded and plain cells is close (the ablation, `photometric`: coded/plain
RMS ratios 1.05-1.06 overall, of mixed sign across conditions; under
`projective-center` the sparse board's plain cells are 3-4 % worse than the
equivalent plain board). The main benefit of sparse coding is therefore
capacity, not precision; the main cost is that a view must show about 3k x 3k
cells to be placed.

## Limitations

- Synthetic images, one marker size (30 px) and one blur (1 px); no lens
  distortion, no occlusion, no clutter. Marker diameter and blur are the
  parameters the ablation found to move anchoring most; do not extrapolate the
  window rule to 16 px or blur >= 2.
- One board size per (lattice, k) (40 rows). The anchor's chance model depends on
  the number of coded cells on the board, so a much larger board would ask a
  little more of a view than reported here.
- "Fully visible" cells exclude markers cut by the frame; a partly visible
  marker can still help, so the rule is slightly conservative about window size.
- Runtime is wall clock on a shared, loaded machine; see section 3 for what it
  supports.
- Hex windows are squares in the image, not rhombi; N counts cells by area.
