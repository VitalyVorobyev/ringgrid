# Anchoring

How does a view get placed on the physical board (board frame `absolute`), and how often is the
placement wrong? Plain targets anchor by their origin dots
([ADR-025](../decisions/025-plain-anchor-by-anchor-cell.md)), coded and sparse coded targets by
decoded IDs ([ADR-030](../decisions/030-sparse-coded-targets.md)). Both fail closed: a view that
cannot be placed is reported without board positions.

## Findings

- **Plain targets:** a normalized dot statistic with a posterior over placements anchors 96 of 115
  real focus-gradient views, against 23 for a rule on the weakest dot's contrast. No wrong anchor on
  the capture or in the synthetic sweeps (up to 9600 views).
- **Sparse targets:** a view anchors reliably (at least 95 % of positions and rotations) when it
  fully shows about 8–9 coded cells, a window of about 3k × 3k cells. No wrong ID or cell in 2904
  views.
- **Choose k for capacity and field of view.** Runtime does not decide it.
- **With a lens model,** the second pass must be seeded with every ring of the first. A cap of 512
  seeds costs plain hex 65,916 against 77,938 placed rings.

## Plain targets: origin dots

Code: `pipeline/anchor/dots.rs`; its module docs describe the measurement.

**Data.** A private capture of a plain rect board (59 × 40 rings, 3.39 mm pitch) on a display: 120
views, 115 with the dot triad in view, blur σ 0.7–3 px across each view, rings of about 8–12 px.
Truth comes from a coded board captured in the same poses. The synthetic sweeps cover rect,
displayed rect and hex boards, rings 12–40 px, σ 0.6–4 px, tilt up to 35°, and a glare in every
other view.

### The decision rule

Each candidate dot site gives a darkness amplitude: a sharp disc template over a plane background,
located by a local homography. The amplitude of an empty site is not zero, because ring tails reach
into the gap, but it is the same at every lattice-equivalent site up to a drift with blur and
illumination. So the statistic compares a site with its equivalents:

`z = (amplitude − level) / max(spread, standard error)`

The level is a robust plane through the equivalent sites within 3.5 spacings (at least eight, on
both sides along both axes); the spread is their scatter about it. A site reads present at z ≥ 5 and
absent at z ≤ 2, each with a stated error rate of 1e-4. The best placement must be wrong with
posterior probability at most 1e-3 over all admissible placements, with at least two dots present
and every dot measured.

Measured with the references' median as the level: 38,259 empty sites have P(z > 5) = 2.6e-5 and
maximum 5.2; 274 dots have median 11 and minimum 2.9. The thresholds were set on this data.

One present dot never anchors. A second triad completed by a speck is a tie, and a triad cut by the
image border has an unmeasured dot; both stay unresolved.

| | current rule | weakest-dot rule |
|---|---:|---:|
| capture, triad in view: anchored | 96 / 115 | 23 / 115 |
| synthetic, triad in view (528 labelled) | 419 / 576 | 238 / 576 |
| synthetic, triad near the border (258 labelled) | 163 / 288 | 124 / 288 |
| wrong anchors in any of them | 0 | 0 |

The capture row and the weakest-dot column were measured with the rims' conic centres and the median
level.

### Rejected statistics

- **Weakest dot against fixed contrast thresholds** (absolute 0.10 plus a 0.05 margin): on a dark
  image the best placements score about 0.01, so the thresholds decide, not the evidence. No
  absolute or relative contrast threshold holds across exposure, contrast and blur.
- **The references' median as the level:** drift across the window counts as scatter or as evidence.
  2 wrong anchors in 9600 views against 0 for the plane, with 3812 against 3819 anchored. The wrong
  ones are hex boards with the triad next to the image border, cut by it or out of view.
- **One homography for the whole patch:** lens distortion misplaces the dots at the patch edge by a
  sizeable fraction of their radius.
- **A blur-matched template:** separates worse. The clutter is the smooth ring tails, and a wide
  template correlates with them.
- **A quadratic background, or a veto based on one:** absorbs part of a blurred dot. The veto
  removes a halo's false readings but loses 12 correct capture views.
- **A one-sided reference** (any eight neighbours): with the median level, empty sites at the patch
  edge reach z ≈ 5.
- **Matching the site's background plane to its references' (robust z ≤ 5):** leaves a false glare
  anchor and fails clean synthetic renders (cause not traced).
- **An isolation test** (no elevated reading next to the triad): a real dot's blur tail lifts its
  neighbours' z to a median of 11, so it cannot tell a dot from a halo.

### Glare

A clipped glare lifts a band of empty sites to z ≈ 4–6 together, and three of them can form a full
false triad. The posterior treats readings as independent, so it does not protect against this. Two
rules do:

- **A site is compared only with sites clipped alike.** Its clipped fraction may exceed its
  references' median by at most 0.05. The test must be one-sided, because a blurred dot on clipped
  white paper lowers the fraction. The window must be sampled on the pixel grid, because bilinear
  sampling makes the fraction vary from 0.44 to 0.61 between equivalent sites.
- **Every dot of the accepted placement must be measured.** A real dot beside a glare fails the
  first rule, so it counts as measured when the two other dots are present, its own z is at least 5
  and it is at least half as dark as the weaker of them. Dots beside a glare keep 0.72–1.0 of the
  others' amplitude; no empty site exceeds 0.05 of it.

| | without the confirming rule | with it |
|---|---:|---:|
| 84 rendered views of a 7 × 7 board with a specular spot: anchored | 66 | 84 |
| glare sweep, triad in view (360 views) | 157 | 181 |
| glare sweep, triad near the border (360) | 122 | 136 |
| glare sweep, triad cut or out of view (720) | 0 | 0 |
| default sweep (1440) | 573 | 582 |
| wrong anchors in any of them | 0 | 0 |

On small printed boards (5 × 5 to 12 × 12, 540 views) the one-sided test on the pixel grid anchors
526 views. With bilinear sampling it is 504, and with a two-sided test 318. No view is anchored
wrongly in any variant.

### Completion

Completion must not extrapolate, on any target. The rules in force:

- **Grow from the patch's edge, in rounds.** A cell is tried only with three labelled rings within
  twice the patch's typical ring gap. A single sweep in board order seeds each far cell from the
  refits just made and walks onto the neighbouring ring: in one view 327 refits came out one column
  off, and the final homography, pulled by them, let verification keep 323. The patch's bounding box
  is no substitute: in a slanted or broken patch, 590 of 1173 completed cells sat on a ring that
  already had a label.
- **Sweep the whole board only when decoded IDs anchor it,** after growing, and only at cells with
  local support from the detection's own rings.
- **A completed ring never takes a labelled ring.** Above the threshold from the detection's own
  labels it must lie within half a pitch of its cell. Wrong rings had raised a threshold over all
  rings to 223 px. Using the own labels' threshold alone drops correct rings under lens distortion:
  Extended hex recall is 0.55 instead of 0.84.
- **A placement from decodes without a grid keeps at least six own decodes after verification.** Six
  misread codes can agree within RANSAC's 5 px by chance.

Over 480 random views for each of eight boards, at a fixed scale and adaptive, these rules together
with the plane level leave no view with a wrong board position; without them there were up to 2 per
board and mode. That sweep is not in the tree; `tests/completion_labels.rs` pins failing views.

### Open

- **Dot sites at the patch edge.** With large rings (displayed rect at 40 px: 35 anchored against 37
  for the weakest-dot rule; rect near the border at 28 px: 14 against 16) and in some capture views,
  a site lacks a surrounded frame or a two-sided reference. Untested idea: a frame extrapolated from
  one side, with its error carried into the template (`ALGO-028`).
- **Hex at 12 px rings** anchors 3 of 45 labelled views: the gap is small against the dot.
- **Sheared labels.** In two views of the default sweep (rect, 40 px rings, σ 4 px, seeds 1436 and
  1927) the relative labels follow a sheared or doubled lattice step. Neither view anchors, and the
  sweep's check of board positions does not see it (`ALGO-044`).
- The outcome is in the tracing log (`origin anchor: dot evidence`), not in `DetectionDiagnostics`.

## Sparse coded targets

`code_period` k codes one cell in k²; the others are plain rings without an ID. Only decoded IDs
place the board. The study is synthetic. The centre precision of plain cells is in [centre
precision](center-precision.md); their RMS ratio to a uniform board rounds to 1.00.

### Capacity

The side of the largest board grows as k, the cell count as k². The largest near-square boards that
validation accepts, with sizes at 10 mm spacing:

| lattice | profile | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---|---|---|---|
| rect | base | 29 x 29 | 58 x 58 | 87 x 87 | 116 x 116 |
| rect | extended | 46 x 46 (0.46 m) | 92 x 92 (0.9 m) | 138 x 138 (1.4 m) | 184 x 184 (1.8 m) |
| hex | base | 32 x 28 | 64 x 55 | 96 x 83 | 127 x 110 |
| hex | extended | 50 x 43 | 100 x 87 | 150 x 130 | 200 x 173 |

The generator accepts k = 4, but the shipped example recipes stop at k = 3.

### How much of the board a view must show

Boards of 40 rows with 90 to 1600 coded cells, marker diameter 30 px, blur 1 px, 0 or 25° tilt. The
number of coded cells in view decides, not the window size:

| coded cells fully visible | views | anchored (95 % CI) |
|---|---:|---|
| 0–1 | 129 + 377 | 0–1 % |
| 2 | 182 | 17 % [12, 23] |
| 3 | 182 | 54 % [47, 61] |
| 4 | 255 | 68 % [62, 73] |
| 5 | 40 | 58 % [42, 71] |
| 6–7 | 126 | 96 % [91, 98] |
| 8–11 | 290 | 100 % [99, 100] |
| 12+ | 839 | 100 % [100, 100] |

**Practical rule.** Plan for about 8–9 fully visible coded cells for k ≥ 2 (11–14 at k = 1). That is
a window of N × N cells with N = 4, 6, 9, 12 for k = 1, 2, 3, 4 on both lattices, or about three
code periods in each direction. If the view can be smaller, use a smaller k.

- Three agreeing votes can be enough in the chance model, but not every visible code decodes, so the
  practical need is about twice the theoretical minimum. This is inferred: the decode count of an
  unanchored view is not reported.
- Tilt costs anchors even with at least 3 coded cells visible: 78–82 % at 25° against 95 % untilted.
- An anchored view is read densely: 91–100 % of all fully visible cells, coded and plain, get the
  right label.

### Choosing k

| use | k |
|---|---|
| The board fits the codebook at k = 1 and the camera sees most of it, or images are low-resolution or blurred | 1 |
| More cells than the codebook has words | the smallest that fits: k = ⌈√(cells / words)⌉ |
| Narrow field of view | 1 or 2: k = 4 needs 12 x 12 cells in view, k = 2 only 6 x 6 |
| Wide view of a large board | 3 or 4, as the board needs |

Costs of a larger k:

- **Lost anchors at low resolution and high blur.** In the ablation's sweep, no board frame in 18 %
  of images for k = 1, 24 % for k = 2 and 32 % for k = 3. Origin dots as a second anchor are
  `ALGO-031`.
- **Plain cells have no ID.** Anything keyed on IDs sees 1/k² of the board.
- **`center_systematic_px` understates the blur-gradient bias of plain cells** by up to 12 % in 9 of
  17 cells. The total covariance still covers the error (`ALGO-033`).

Runtime does not depend on k beyond the noise of a shared machine (ratios 0.73–1.28 with
`projective-center`). Single-pass `photometric` runs 10–25 % faster at k ≥ 2, at the edge of that
noise.

## The second pass with a lens model

A run with a pixel mapper, or an applied self-undistort, detects twice: the rings of the first pass
seed the second. The seeds must be all the rings. Keeping only the most confident ones leaves holes
all over the lattice, and the labeller then finds no grid or only part of it. Distorted views,
detected with the true lens, 240 per board:

| board | anchored, 512 seeds | anchored, all seeds | placed rings, 512 | placed rings, all | wrong rings |
|---|---:|---:|---:|---:|---:|
| hex, coded | 194 | 194 | 57,963 | 57,963 | 0 |
| hex, plain | 152 | 154 | 65,916 | 77,938 | 0 |
| rect, coded | 191 | 196 | 66,987 | 70,446 | 0 |
| rect, plain | 142 | 149 | 70,043 | 89,329 | 0 |

17 views gain an anchor and 3 lose it. The second pass anchors from its own readings only, so a view
at the limit can lose what the first pass had: in one view 6 of 42 decodes agree in the first pass
and 2 of 55 in the second, where 4 are needed. Open: hand over the first placement (`ALGO-046`).

Rings that fail the first pass's geometric verification are seeds too: without the lens, good rings
fail it. Left out, they cost recall, most of it near the image border. 720 rendered views with the true
lens (306,567 complete rings; no wrong ID and no centre beyond 0.5 px either way):

| lens | recall, verified seeds | recall, all seeds | 20–35 px from the border |
|---|---:|---:|---:|
| mild | 0.942 | 0.969 | 0.71 → 0.94 |
| strong | 0.862 | 0.941 | 0.47 → 0.86 |

On the 960 views above this places 13,312 more rings and anchors 4 more plain views, still with no wrong
ring. Only positions are handed over, so a wrong label of the first pass cannot reach the second.

## Reproduce

```sh
# Plain targets: blur sweep and glare sweep
cargo test --release -p ringgrid --test plain_anchor_blur -- --ignored --nocapture
# More views per cell (40 gives the 9600-view blur sweep), or other seeds for the glare sweep
ANCHOR_VIEWS=40 cargo test --release -p ringgrid --test plain_anchor_blur \
  plain_anchor_blur_sweep -- --ignored --nocapture
ANCHOR_VIEWS=100 ANCHOR_SEED=500000 cargo test --release -p ringgrid --test plain_anchor_blur \
  plain_anchor_glare_sweep -- --ignored --nocapture
# Small-board matrix
cargo test --release -p ringgrid --test plain_small_boards -- --ignored --nocapture

# Second pass with a lens model; MAPPED_MAX_SEEDS=512 gives the capped columns
cargo test --release -p ringgrid --test mapped_views -- --ignored --nocapture

# Sparse targets: capacity, windows and runtime (about 9 min on 12 cores; seeds are fixed)
cargo build --release -p ringgrid --features cli --bin ringgrid -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_sparse_sparsity_study.py --out_dir tools/out/sparse_sparsity
```

`--quick` is a smoke run, too small to conclude from; `--skip capacity anchoring` re-measures the
runtime only. The rejected statistics and the weakest-dot rule are not in the tree.

## Limits

- **Plain targets:** one private capture of a displayed board, and synthetic sweeps. No printed
  board under real glare. The error rates rest on that capture's empty-site tail; heavier clutter is
  not covered.
- **Sparse targets:** synthetic, one marker size and blur, no lens distortion, occlusion or clutter,
  and no capture of a printed k = 2 or 3 board (`ALGO-034`). Do not extrapolate the window rule to
  16 px markers or blur ≥ 2 px.
- **Board size:** a board with more coded cells than the 40-row study boards, or near codebook
  capacity, is not measured (`ALGO-036`).
