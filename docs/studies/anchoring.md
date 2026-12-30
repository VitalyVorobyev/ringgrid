# Anchoring

How does a view get placed on the physical board — its board frame becomes
`absolute` — and how often is that placement wrong? Plain targets anchor by
their origin dots ([ADR-025](../decisions/025-plain-anchor-by-anchor-cell.md)),
coded and sparse coded targets by decoded IDs
([ADR-030](../decisions/030-sparse-coded-targets.md)). Both fail closed: a view
that cannot be placed comes back without IDs and labels.

## Reproduce

```sh
# Plain targets: blur sweep (ignored test) and the small-board matrix
cargo test --release -p ringgrid --test plain_anchor_blur -- --ignored --nocapture
cargo test --release -p ringgrid --test plain_small_boards               # default cases
cargo test --release -p ringgrid --test plain_small_boards -- --ignored --nocapture

# Sparse coded targets: capacity, anchoring windows and runtime (≈ 9 min on 12 cores)
cargo build --release -p ringgrid --features cli --bin ringgrid -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_sparse_sparsity_study.py --out_dir tools/out/sparse_sparsity
# runtime section only, re-rendering the saved records
.venv/bin/python tools/run_sparse_sparsity_study.py --skip capacity anchoring --out_dir tools/out/sparse_sparsity
```

`--quick` is a smoke run under two minutes whose n per cell is too small to
conclude from. Seeds are fixed (`--seed 2000`), so the capacity and anchoring
tables reproduce exactly; the runtime table does not. The focus-gradient
capture of the plain section is private (aggregates only).

## Plain targets: origin dots

Code: `pipeline/anchor/dots.rs`, `detector/completion.rs`
(`CompletionScope::PlainAnchored`); book: *Plain Target Path → Origin
resolution*.

### Data and truth

A focus-gradient capture of a plain rect board (59 × 40 rings, 3.39 mm pitch,
origin dots 0.34 mm radius) shown on a display: six cameras, 20 poses, 120
views, 115 of them with the dot triad in view; blur σ 0.7–3 px across each
view, ring diameter ≈ 8–12 px. The same poses were captured with a coded board,
which gives each plain view an independent truth: a display-mm → image map
(homography plus a degree-4 polynomial) fitted on the coded detections,
inverted at every plain marker and rounded to the plain lattice. One pose moved
by (+0.4, −2.3) mm, close to one pitch, between the coded and the plain run
(every camera of that pose shows the same offset, and the dots visible in three
of its cameras sit where the anchored labelling puts them); its truth is
shifted accordingly.

### Why the weakest-dot rule anchors so few views

The simple rule projects the triad through one homography of the whole
labelled patch, samples a disc at 0.55 r against an annulus at 1.6–2.2 r,
scores a placement by its weakest dot's normalized contrast and requires an
absolute 0.10 plus a 0.05 margin. On this capture:

- the image is dark: a sharp dot is a few tens of grey levels deep, a blurred
  one a few, and the best placements score ≈ 0.01 — the absolute thresholds,
  not the evidence, decide;
- the annulus reaches into the dot's own blur and the tails of the four rings
  around the gap, which pull the background towards the dot;
- one patch homography under lens distortion misplaces the dots by a sizeable
  fraction of their radius at the patch edge;
- the weakest-dot score discards the two dots that are clear.

### The statistic

Each candidate dot site is measured once: a local homography from the labelled
rings around it predicts the dot's centre and projected shape — the rings within
two spacings, or three or four where the labelling is sparse (at least six, in
all four quadrants, RMS ≤ 0.1 spacing; a quadrant is excused only where its
nearest cell's ring would leave the image). A least-squares fit of a background
plane plus a disc of the dot's projected radius, edge σ 1 px, in the ink-free
gap gives the darkness amplitude; the image border may cut the window (at most
half of it) but not the dot. The amplitude of an empty site is not zero (ring
tails) but is the same at every lattice-equivalent site up to a drift with blur
and illumination. So `z = (amplitude − level) / max(spread, standard error)`
over the equivalent sites within 3.5 spacings, at least eight, at least three on
each side along both axes (a side is excused where the image ends). The level is
a plane over the reference offsets, read at the site: a least-squares fit
reweighted eight times with bisquare weights that reach zero at 3 robust sigmas,
so other dots and specks among the references do not move it. The spread is
`1.4826·median|residual| · sqrt(n/(n − 3) · (1 + leverage))`: the scatter about
the plane, widened by the plane's own uncertainty at the site. With at least
eight references `n/(n − 3)` is at most 8/5, and they cannot lie on one line,
which holds at most six equivalent sites within the radius. A site whose
weighted references do not span a plane is not read.

Measured on the capture with the references' median as the level and their MAD as
the spread (all sites, truth labels; two-spacing frames, without the border and
glare rules, which add sites near the image border only); the two thresholds
were set on it:

| | sites | z quantiles |
|---|---:|---|
| empty | 38,259 | P(z > 4) = 7.8e-5, P(z > 5) = 2.6e-5 (1 site), max 5.2 |
| dot | 274 | median 11, min 2.9; none ≤ 2 |

Alternatives measured and rejected:

- **The references' median as the level.** The drift across the window then
  counts as scatter and lowers a dot's `z` towards the threshold, where small
  shifts of the ring centres decide whether a view anchors; and an off-centre
  reference reads the drift itself as evidence. Compared below.
- **A blur-matched template** (edge σ = the neighbours' fitted blur) separates
  dots from empty sites worse than the sharp template: the clutter is the
  smooth ring tails, not pixel noise, and a wide template correlates with them.
- **A quadratic background** absorbs part of the blurred dot: lower dot z for
  the same empty tail.
- **A one-sided null reference** (any eight neighbours): rows of empty sites at
  the patch edge and image border reach z ≈ 5 with the median level, which
  extrapolates across the blur and illumination gradient. The two-sided rule
  removes them.
- **An absolute or relative contrast margin** on any statistic: no threshold is
  valid across exposure, contrast and blur, which the normalization removes.
- **A curved-background veto** (a present site must also stand out over a
  quadratic background): removes a glare halo's false presents, but a quadratic
  absorbs a blurred dot, and 12 correct capture views are lost.
- **A background-plane match** (a site's fitted level and gradient, robust z ≤ 5
  against its reference sites'): leaves one of the false glare anchors below,
  and fails clean synthetic renders in four unit tests and an end-to-end test
  (cause not traced).
- **An isolation test** (no elevated reading next to an accepted triad): on the
  capture a real dot's blur tail lifts its neighbours' `z` — the largest
  neighbour `z` has median 11 over the views that anchor — so the test cannot
  tell a dot from a halo.

### Glare

The synthetic sweep adds a clipped glare blob with a halo to half of its views.
The halo's flank raises the background over a band about one spacing wide, and
the empty sites in it read `z ≈ 4–6` together: on one hex view three of them
form a full false triad (posterior error 2e-4 without the rules below), on two
rect views two adjacent false presents next to an unmeasurable dot site anchor a
view whose triad is cut by the border or out of view. Two rules remove them:

- a site is compared only with sites clipped alike: where its reference sites
  see no clipping within one spacing, neither may it (more than 0.05 of the
  disc, sampled in board coordinates so that equivalent sites see the same
  pattern), and its window background's clipped fraction may be at most 0.05
  *above* its reference sites' median. The test is one-sided: glare raises the
  clipped fraction, a dot only lowers it (on clipped white paper a dot blurred
  by σ ≥ 2 px reads 0.79 against 0.87 for the empty sites on a 6 × 7 rect board
  at 47 px rings). The window is sampled on the pixel grid around the dot;
  bilinear sampling at `centre + (i, j)` averages the noise with weights that
  depend on the sub-pixel phase, so the clipped fraction of noisy white paper
  ranges 0.44–0.61 between equivalent sites;
- every dot of the accepted placement must be measured: the posterior treats
  readings as independent, and the false presents that occur are correlated,
  so an unmeasured dot is not left to the prior.

A real dot next to a glare fails the first rule too, although it is clearly
visible: on a sharp view of a 7 × 7 board with a specular spot, 5.2 % of the disc
around one dot is clipped, the limit is 5 %, and the dot reads `z` 39 with the
amplitude of the other two (0.170 against 0.169 and 0.171). Such a site carries
no likelihood of its own. It counts as measured when two other dots of the
placement read present, its own `z` is at least 5 and it is at least half as dark
as the weaker of the two (`MIN_CONFIRMING_AMPLITUDE`). A halo's flank does not
imitate a dot's darkness: over 84 rendered views of that board (seven yaws
to ±45°, four seeds, three cameras) the dots beside the spot keep 0.72–1.0 of the
others' amplitude and no empty site exceeds 0.05 of it.

`plain_anchor_glare_sweep` tests the rule where it could fail: every view has a
glare of random size and strength within eight spacings of a dot (half of them
within two), or anywhere in an image without dots.

| | without the rule | with it |
|---|---:|---:|
| 84 rendered views of the 7 × 7 board: anchored | 66 | 84 |
| glare sweep, triad in view (360 views, 357 labelled) | 157 | 181 |
| glare sweep, triad near the border (360, 354 labelled) | 122 | 136 |
| glare sweep, triad cut by the border or out of view (720) | 0 | 0 |
| default sweep (1440) | 573 | 582 |
| wrong anchors in any of them | 0 | 0 |

No view loses its anchor. With other seeds (`ANCHOR_VIEWS=100
ANCHOR_SEED=500000`, 3600 views) none is anchored wrongly either.

The three glare views are pinned in the default test. `tests/plain_small_boards.rs`
covers small printed boards: rect 6 × 7 and 10 × 12, hex 5 × 5 and 9 × 9 at
σ 0.5–3 px by default, and an `#[ignore]`d matrix of rect and hex boards 5 × 5,
8 × 8 and 12 × 12, rings 12–60 px, σ 0.5–3 px, clean (clipped), noisy (σ 2,
clipped) and dim (unclipped) renders:

| small-board matrix, 540 views | anchored | wrong |
|---|---:|---:|
| two-sided clipped-fraction test (within 0.05 either way) | 318 | 0 |
| one-sided test, bilinear window | 504 | 0 |
| one-sided test, pixel-grid window (current) | 526 | 0 |

Of the 14 views not anchored, 13 label fewer than four rings or none at all, and
one labels only 6 rings (a 5 × 5 rect board at 12 px rings, σ 1 px, with noise).

### The decision rule

A site reads present (z ≥ 5), absent (z ≤ 2) or undecided; present and absent
carry log-likelihood ratios ±ln(1e4) (stated rates: an empty site reads present,
or a dot absent, with probability 1e-4 — four times the measured empty tail;
synthetic scenes have a lighter one). A placement scores the sum over its dots.
Under a uniform prior over all admissible placements — the labelled patch on
the board, those with no measured dot at likelihood ratio 1 — the best placement
must be wrong with posterior probability at most 1e-3, with at least two dots
present and every dot measured or confirming the others from beside a glare
([glare](#glare)).

Consequences: one present dot never anchors (thousands of placements remain);
two present dots anchor when the third is measured and an absent reading
refutes every placement that shares them; a speck completing a second triad
ties the scores (unresolved); a triad cut by the image border leaves its third
dot unmeasured (unresolved).

### Completion

Completion grows from the patch's edge in rounds, in every scope: a cell is
tried only with three labelled rings within twice the patch's typical ring gap.
A single sweep over every board cell in board order, each
far cell seeded by a local-affine fit to the nearest labelled markers (the
refits made moments before), walks onto the neighbouring ring under strong
perspective: in one synthetic view (rect, 12 px rings, σ 2 px, strong tilt) 327
refits come out one column off, and the final homography fitted over them is
pulled far enough that geometric verification keeps 323.

Growing by the patch's bounding box is not enough either. In a slanted or broken
patch the box reaches many cells beyond the labelled rings, and the same chain
starts there: in one view (rect, 12 px rings, σ 1.5 px) 590 of 1173 completed
cells sit on a ring that already has a label. The final checks missed it, since
the wrong rings raised the threshold that judges them (to 223 px). A completed
ring therefore never takes a labelled ring, and above the threshold from the
detection's own labels it has to lie within half a pitch of its cell. Judging
completed rings by the own labels' threshold alone would drop correct rings
under lens distortion, which is largest at the patch's edge (Extended hex
recall 0.55 instead of 0.84).

A chance pose is the second source of wrong positions, on coded boards without
a labelled grid: RANSAC accepts six misread codes that agree within 5 px,
verification removes some of them, and the rest stayed on the board. The
placement now has to keep six own decodes after verification.

Views with a wrong board position (a quarter spacing or more off) in 0.20.3 and
now, 480 random views per board (ring diameter 14–32 px, blur σ 0.8–2.2 px,
tilt up to 40°, roll, noise, a glare blob in every other view); correct rings
summed over the views:

| | fixed scale: wrong views | correct rings | adaptive: wrong views | correct rings |
|---|---:|---:|---:|---:|
| rect, fully coded | 2 → 0 | 111,436 → 111,390 | 1 → 0 | 124,526 → 124,503 |
| hex, fully coded | 0 → 0 | 107,944 → 108,085 | 1 → 0 | 121,995 → 122,004 |
| rect, code period 2 | 0 → 0 | 121,707 → 122,322 | 0 → 0 | 144,271 → 144,363 |
| hex, code period 2 | 2 → 0 | 115,322 → 118,259 | 1 → 0 | 136,803 → 137,010 |
| rect, code period 3 | 1 → 0 | 116,066 → 116,657 | 1 → 0 | 134,645 → 134,761 |
| hex, code period 3 | 2 → 0 | 102,557 → 104,547 | 0 → 0 | 122,370 → 122,491 |
| rect, plain | 0 → 0 | 213,498 → 214,011 | 1 → 0 | 247,950 → 248,446 |
| hex, plain | 2 → 0 | 141,485 → 146,865 | 0 → 0 | 165,007 → 165,871 |

In the two hex plain views at a fixed scale the whole board is off: wrong
anchors, removed by the plane level.

### Results

The current rule against the weakest-dot rule on the same images. A wrong view
is one with any reported board position a quarter spacing or more from the
truth.

| | dot-evidence posterior (current) | weakest-dot rule |
|---|---:|---:|
| capture, triad in view: anchored | 96 / 115 | 23 / 115 |
| capture: wrong anchors / mislabelled markers | 0 / 0 of 38,050 | 0 / 0 of 11,312 |
| synthetic, triad in view (528 labelled) | 419 / 576, 0 wrong anchors | 238 / 576, 0 wrong |
| synthetic, triad near the border (258 labelled) | 163 / 288, 0 wrong | 124 / 288, 0 wrong |

The weakest-dot column and the capture rows were measured with the rims' conic
centres and the median level; on real images, borderline boards are found again
with the plane level.

The sweep (`tests/plain_anchor_blur.rs`, `#[ignore]`) covers rect, displayed
rect and hex boards, ring diameter 12, 20, 28, 40 px, Gaussian blur σ 0.6–4 px
and focus gradients 0.6 → 2.5 / 4 px, tilt up to 35°, noise σ 2, a ±30 %
illumination gradient and, on every other view, a clipped glare blob; besides
the views above, 288 with the triad cut by the border and 288 with it out of
view, none of which anchors under either rule.

Labelled views anchored with the triad in view, by ring diameter 12 / 20 / 28 /
40 px (current; weakest-dot rule): rect 32/38/44/40 (6/20/32/35); displayed
rect 31/40/45/35 (3/17/30/37); hex 3/31/42/38 (1/9/20/28).

The plane level against the references' median on the same images, everything
else equal (`ANCHOR_VIEWS` sets the views per cell; the runs draw different
views):

| views in the sweep | anchored, median | anchored, plane | correct anchors lost | wrong anchors, median | wrong anchors, plane |
|---:|---:|---:|---:|---:|---:|
| 1440 (default) | 568 | 567 | 0 | 1 | 0 |
| 2880 (`ANCHOR_VIEWS=12`) | 1154 | 1156 | 0 | 1 | 0 |
| 9600 (`ANCHOR_VIEWS=40`) | 3812 | 3819 | 0 | 2 | 0 |

All four wrong anchors are hex boards at 20–28 px rings and σ 2–4 px with the
triad next to the image border, cut by it or out of view. In the one pinned in the default test, four empty
sites within 25 px of the border read `z` 5.7–15.8 against the median and at
most 1.5 against the plane.

On the capture, detection takes 2.55 s per view (median, one worker,
photometric refinement included); the dot measurement is about 5 ms of it.

### Open

- Some large-ring views the weakest-dot rule anchors stay unanchored
  (displayed rect at 40 px: 35 against 37; rect near the border at 28 px: 14
  against 16). At that scale the image holds few rings, so dot sites at the
  labelled patch's edge lack a surrounded frame or a two-sided reference, and
  the third dot of a near-border triad goes unmeasured. Untested idea: a frame
  extrapolated from one side, with its error carried into the template.
- Some capture views with the triad in view stay unanchored, most of them with a
  dot site that is unmeasured or has no two-sided reference.
- In two views of the default sweep (rect, 40 px rings, σ 4 px, seeds 1436 and
  1927, 14 and 8 labelled rings) the relative labels follow a sheared or doubled
  lattice step. The views stay unanchored, so the rings carry no board position;
  the sweep's check of board positions does not see it (`ALGO-044`).
- Hex boards at 12 px rings anchor 3 of 45 labelled views: the hex gap is small
  against the dot and the window rule leaves few measurable sites.
- The outcome is in the tracing log (`origin anchor: dot evidence`), not in
  `DetectionDiagnostics`.

## Sparse coded targets

`code_period` k codes one cell in k² (both lattice indices multiples of k);
every other cell is a plain footprint ring without an ID; k = 1 is the fully
coded board. A sparse board is placed only by decoded IDs. This section
measures how many cells a sparse board can hold, how much of the board a view
must show to be placed, and what sparsity costs in runtime; the centre
precision of its cells is in
[centre precision](center-precision.md#sparse-boards). Synthetic images only,
all from `tools/run_sparse_sparsity_study.py`.

### Capacity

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
everywhere; the shipped example recipes cover k = 2 and 3 (`*_coded_k2`,
`*_coded_k3`).

### Anchoring against the visible part of the board

**Question.** A sparse board is placed on the physical board only by decoded
IDs. How big a window of the board must a view show before it anchors
(`board_frame: absolute`)?

**Method.** One 40 x 40 rect board (1600 cells) and one hex board (40 rows x 35,
1380 cells) per k, Extended codebook so k = 1 can code every cell. Coded cells
(rect / hex): k = 1 1600 / 1380, k = 2 400 / 350, k = 3 196 / 161, k = 4 100 /
90. The number of coded cells on the board enters the anchor's chance model
([ADR-030](../decisions/030-sparse-coded-targets.md)), so sparser boards ask for more agreeing votes. Marker diameter 30 px, blur 1 px,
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
has n = 55 views. 2904 views in total.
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

#### Precision

2904 views, 1582 anchored, 196696 correctly labelled visible cells; wrong IDs / wrong cells / spurious labelled detections: **0**.

Mirrored views (484; 332 with >= 3 coded cells visible): 2 anchored, 2 of the 332 rich ones. Wrong labels among them are counted in the line above.

No wrong ID, no wrong cell and no labelled spurious detection in any view,
including all 484 mirrored ones; every failure is of the "no board frame"
kind. A mirrored view is not a projection of the printed face (the lattice
symmetries are orientation-preserving), and the detector refuses it (2 of 484
views anchored, both correct), so mirrored views are excluded from the anchoring
tables below.

#### How large a window anchors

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

#### The practical rule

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

### Runtime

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

Within one arm the slowest round took 1.58x (median over arms; max 1.86x) the
fastest: the machine was shared, so ratios inside that spread are not
differences. A repeat run at load average ~29 had the same arms at 0.6-1.3 of
k = 1, i.e. run to run the same cell moves by more than the ratios. So:

- With `projective-center`, no dependence on k is distinguishable from noise
  (ratios 0.73-1.28 in both directions, both runs, both entry points).
- With `photometric` in the single-pass entry point, k >= 2 is faster than
  k = 1 in both runs and on both lattices (ratios 0.75-0.91 in the table,
  0.75-0.95 in the repeat; every one of the 12 ratios below 1), by 10-25 %. A plausible
  reason (not tested) is that a coded marker's photometric model is the more
  expensive one, so fewer coded markers cost less; the effect is at the edge
  of the noise and the adaptive entry point does not show it consistently.
- Counts are stable: the number of labelled markers is the same for every k
  within about 1 % (the right-hand column), so k does not change what is
  found at this resolution.

Conclusion: choose k for capacity and field of view, not for speed; the speed
difference, if any, favours sparse boards slightly under photometric refinement.

### Recommendation

| use | k | why |
|---|---|---|
| Small board (up to about 29 x 29 rect / 32 x 28 hex cells, base codebook; 46 x 46 with extended), camera sees most of it, or low-resolution / high-blur imaging | 1 | Every marker decodes; a 4 x 4 window already anchors; no loss from anchoring failures |
| Large board (more cells than the codebook has words) | smallest k that fits the board: k = ⌈√(cells / words)⌉ | Capacity is the point: k = 2 holds 4x the cells of k = 1 (0.9 m at 10 mm spacing, extended), k = 3 9x |
| Narrow field of view (a close-up that shows only a small part of the board) | k = 1 or 2 | A view must show about 3k x 3k cells; at k = 4 it is 12 x 12 cells, at k = 2 only 6 x 6 |
| Wide view of a large board, many markers per view | 3 or 4, as large as the board needs | The anchoring window is small compared with the view, and every cell, coded or not, comes back with its grid label |

Known costs:

- **Anchoring loss at low resolution and high blur.** Fewer codes anchor in
  fewer images: no board frame in 18 % of images for the fully coded board,
  24 % for k = 2 and 32 % for k = 3 in the ablation's sweep, concentrated at
  low marker resolution and high blur
  ([centre precision](center-precision.md#sparse-boards); origin dots as a
  second anchor are backlog ALGO-031). This study's views are at the good end
  of that sweep (30 px, blur 1 px); at 16 px or blur 3 the windows above are
  too small.
- **Plain cells carry no ID.** They come back with a grid label and board
  position in the absolute frame, but `id` is `None`; anything keyed on IDs
  sees only the 1/k² coded cells.
- **Footprint cells have a larger systematic centre-error envelope** than the
  coded cells' calibration assumes (backlog ALGO-033; the blur-gradient
  coefficient of the filled footprint exceeds the envelope's by up to 12 % in
  9 of 17 cells; the total error covariance still covers the error).

In the [centre sweep](center-precision.md#sparse-boards), the overall
sparse-to-uniform RMS ratios for plain cells round to 1.00 under both
methods. For coded cells the overall ratios range from 0.97 to 1.00.
The benefit of sparse
coding is capacity; the cost is that a view must show about 3k x 3k cells to be
placed.

## The second pass with a lens model

A run with a pixel mapper (or an applied self-undistort) detects twice: the rings
of the first pass seed the second, which samples, fits and labels through the
lens. The seeds are all the rings, not the most confident ones: a cap leaves
holes all over the lattice, and the labeller then finds no grid or only a part of
it. Distorted views (720 × 540, ring diameter 14–32 px, blur σ 0.8–2.2 px, tilt up
to 40°, division model λ −0.05 to −0.25 of the half-diagonal, a glare in every
other view), detected with the true lens, 240 per board:

| board | anchored, 512 seeds | anchored, all seeds | placed rings, 512 | placed rings, all | wrong rings |
|---|---:|---:|---:|---:|---:|
| hex, coded | 194 | 194 | 57,963 | 57,963 | 0 |
| hex, plain | 152 | 154 | 65,916 | 77,938 | 0 |
| rect, coded | 191 | 196 | 66,987 | 70,446 | 0 |
| rect, plain | 142 | 149 | 70,043 | 89,329 | 0 |

```sh
cargo test --release -p ringgrid --test mapped_views -- --ignored --nocapture
# with MAPPED_MAX_SEEDS=512 for the capped column
```

17 views gain an anchor and 3 (hex, plain) lose it. The second pass anchors the
board from its own readings only, so a view at the limit can lose what the first
pass had: on a coded view with 14 px rings and σ 1.5 px, 6 of 42 decodes agree in
the first pass and 2 of 55 in the second, where 4 are needed (backlog
`ALGO-046`).

## Limits

- **Plain targets.** One private capture (a displayed board, dark exposure,
  8–12 px rings) and synthetic sweeps; no printed board under real glare. The
  stated error rates (1e-4 per reading, 1e-3 per placement) rest on the
  capture's empty-site tail (P(z > 5) = 2.6e-5 over 38,259 sites); a scene
  with heavier clutter tails is not covered.
- **Sparse targets.** Synthetic images, one marker size (30 px) and one blur
  (1 px); no lens distortion, no occlusion, no clutter, no real capture of a
  printed k = 2/3 board (backlog). Marker diameter and blur are the parameters
  the ablation found to move anchoring most; do not extrapolate the window rule
  to 16 px or blur >= 2.
- One sparse board size per (lattice, k) (40 rows). The anchor's chance model
  depends on the number of coded cells on the board, so a much larger board,
  or one near codebook capacity, asks a little more of a view than reported
  here.
- "Fully visible" cells exclude markers cut by the frame; a partly visible
  marker can still help, so the window rule is slightly conservative.
- Runtime is wall clock on a shared, loaded machine; see the runtime section
  for what it supports.
- Hex windows are squares in the image, not rhombi; N counts cells by area.
