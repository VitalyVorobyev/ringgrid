# Plain-board anchoring under blur: dot evidence and a stated error rate

Why do so few views of a plain board anchor on a blurred capture, and is
any view anchored wrongly? Code: `pipeline/anchor/dots.rs`,
`detector/completion.rs` (`CompletionScope::PlainAnchored`); book: *Plain
Target Path → Origin resolution*.

## Data and truth

A focus-gradient capture of a plain rect board (59 × 40 rings, 3.39 mm
pitch, origin dots 0.34 mm radius) shown on a display: six cameras, 20
poses, 120 views, 115 of them with the dot triad in view; blur σ 0.7–3 px
across each view, ring diameter ≈ 8–12 px; aggregates only. The same poses
were captured with a coded board, which gives each plain view an independent
truth: a display-mm → image map (homography plus a degree-4 polynomial) fitted
on the coded detections, inverted at every plain marker and rounded to the
plain lattice.

## The reported mislabel was a pose that did not repeat

One anchored view disagreed with that truth by one lattice row. Every camera
of that pose shows the same coded-vs-plain offset, (+0.4, +1.1) mm, i.e. the
pose moved by (+0.4, −2.3) mm between the two runs, close to one pitch; the
dots visible in three of its cameras sit where the anchored labeling puts
them, and the dot statistic below reads all three triad sites present on
every camera of that pose at the shifted truth. With the pose's truth
shifted, the baseline anchored 23 views, all correct, 0 wrong.

## Why the baseline anchored so few

The baseline projected the triad through one homography of the whole labeled
patch, sampled a disc at 0.55 r against an annulus at 1.6–2.2 r, scored a
placement by its weakest dot's normalized contrast and required an absolute
0.10 plus a 0.05 margin. On this capture:

- the image is dark: a sharp dot is a few tens of grey levels deep, a blurred
  one a few, and the best placements scored ≈ 0.01 — the absolute thresholds,
  not the evidence, decided;
- the annulus reaches into the dot's own blur and the tails of the four rings
  around the gap, which pull the background towards the dot;
- one patch homography under lens distortion misplaces the dots by a
  sizeable fraction of their radius at the patch edge;
- the weakest-dot score discards the two dots that are clear.

## The statistic

Each candidate dot site is measured once: a local homography from the labeled
rings around it predicts the dot's centre and projected shape — the rings
within two spacings, or three or four where the labeling is sparse (at least
six, in all four quadrants, RMS ≤ 0.1 spacing; a quadrant is excused only
where its nearest cell's ring would leave the image). A least-squares fit of a
background plane plus a disc of the dot's projected radius, edge σ 1 px, in
the ink-free gap gives the darkness amplitude; the image border may cut the
window (at most half of it) but not the dot. The amplitude of an empty site is
not zero (ring tails) but is the same at every lattice-equivalent site, so
`z = (amplitude − median) / max(1.4826·MAD, standard error)` over the
equivalent sites within 3.5 spacings, at least eight, at least three on each
side along both axes (a side is excused where the image ends).

Measured on the capture (all sites, truth labels; two-spacing frames, before
the border and glare rules, which add sites near the image border only):

| | sites | z quantiles |
|---|---:|---|
| empty | 38,259 | P(z > 4) = 7.8e-5, P(z > 5) = 2.6e-5 (1 site), max 5.2 |
| dot | 274 | median 11, min 2.9; none ≤ 2 |

Alternatives measured and rejected:

- **a blur-matched template** (edge σ = the neighbours' fitted blur):
  separated dots from empty sites worse than the sharp template. The clutter
  is the smooth ring tails, not pixel noise, and a wide template correlates
  with them;
- **a quadratic background**: absorbed part of the blurred dot, lower dot z
  for the same empty tail;
- **a one-sided null reference** (any eight neighbours): rows of empty sites
  at the patch edge and image border reached z ≈ 5 — the reference
  extrapolated the empty-site level across the blur and illumination
  gradient. The two-sided rule removed them;
- **an absolute or relative contrast margin** on any statistic: no threshold
  is valid across exposure, contrast and blur, which the normalization
  removes;
- **a curved-background veto** (a present site must also stand out over a
  quadratic background): it removed a glare halo's false presents, but a
  quadratic absorbs a blurred dot, and 12 correct capture views were lost;
- **a background-plane match** (a site's fitted level and gradient, robust z
  ≤ 5 against its reference sites'): it left one of the false anchors below,
  and failed clean synthetic renders in four unit tests and an end-to-end
  test (cause not traced);
- **an isolation test** (no elevated reading next to an accepted triad): on
  the capture a real dot's blur tail lifts its neighbours' `z` — the largest
  neighbour `z` has median 11 over the views that anchor — so the test cannot
  tell a dot from a halo.

## Glare

The synthetic sweep adds a clipped glare blob with a halo to half of its
views. The halo's flank raises the background over a band about one spacing
wide, and the empty sites in it read `z ≈ 4–6` together: on one hex view three
of them formed a full false triad (accepted at posterior error 2e-4), on two
rect views two adjacent false presents next to an unmeasurable dot site
anchored a view whose triad was cut by the border or out of view. Two rules
remove them:

- a site is compared only with sites clipped alike — its window background's
  clipped fraction at most 0.05 above its reference sites' median, and, where its
  references see no clipping within one spacing, neither may it (more than
  0.05 of the disc, sampled in board coordinates so that equivalent sites see
  the same pattern). A clean render clips the paper everywhere and passes;
- every dot of the accepted placement must be measured: the posterior treats
  readings as independent, and the false presents that occur are correlated,
  so an unmeasured dot is not left to the prior.

The three views are pinned in the default test.

### Clipping on small printed boards (fixed after 0.19.0)

The window-background test was first two-sided (within 0.05 either way).
A site's own dot lowers its clipped fraction, so on clipped white paper —
the crate's own noise-free renders, a well-exposed print — a dot blurred by
σ ≥ 2 px fell more than 0.05 below the empty sites (0.79 against 0.87 on a
6 × 7 rect board at 47 px rings) and none of the three dots was read:
small printed boards, rect 6 × 7 and 10 × 12, hex 5 × 5 and 9 × 9, anchored
up to σ 1.5 px and none at σ 2–3 px. The test is now one-sided: glare
raises the clipped fraction, a dot only lowers it. The blur sweep missed
this because none of its scenes clips the paper: noise σ 2 on paper below
white and an illumination gradient.

Noise on white paper exposed a second artefact. The window was sampled at
`centre + (i, j)`, a bilinear interpolation of four pixels whose weights
depend on the site's sub-pixel phase; interpolation averages the noise, so
the clipped fraction of noisy white paper ranged 0.44–0.61 between
equivalent sites and the one-sided test still dropped most of them (an 8 × 8
hex board at 45 px rings anchored 1 of 6 views). The window is now sampled on
the pixel grid around the dot.

`tests/plain_small_boards.rs` covers the class: the four boards at σ 0.5–3
px by default, and an `#[ignore]`d matrix of rect and hex boards 5 × 5, 8 × 8
and 12 × 12, rings 12–60 px, σ 0.5–3 px, clean (clipped), noisy (σ 2,
clipped) and dim (unclipped) renders.

| small-board matrix, 540 views | anchored | wrong |
|---|---:|---:|
| 0.19.0 | 318 | 0 |
| one-sided test | 504 | 0 |
| + pixel-grid sampling | 514 | 0 |

Of the 26 views still unanchored, 23 label fewer than four rings or none at
all, and 3 have labeled rings but no anchor: a 5 × 5 rect board at 45 px rings
and σ 2.5–3 px, which labels only 9 and 6 rings, and a 12 × 12 rect board at
12 px rings and σ 0.5 with noise, where one of the three dots is read.

## The decision

A site reads present (z ≥ 5), absent (z ≤ 2) or undecided; present and absent
carry log-likelihood ratios ±ln(1e4) (stated rates: an empty site reads
present, or a dot absent, with probability 1e-4 — four times the measured
empty tail; synthetic scenes have a lighter one). A placement scores the sum
over its dots. Under a uniform prior over all admissible placements — the
labeled patch on the board, those with no measured dot at likelihood ratio 1
— the best placement must be wrong with posterior probability at most 1e-3,
with at least two dots present and every dot measured.

Consequences: one present dot never anchors (thousands of placements remain);
two present dots anchor when the third is measured and an absent reading
refutes every placement that shares them; a speck completing a second triad
ties the scores (unresolved); a triad cut by the image border leaves its third
dot unmeasured (unresolved).

## Completion after anchoring

Anchoring more blurred, small-ring views exposed a completion defect: the
anchored scope swept every board cell once, in board order, seeding a cell
far from the labeled patch by a local-affine fit to the nearest labeled
markers — the refits made moments before. Under strong perspective that chain
walked onto the neighbouring ring: in one synthetic view (rect, 12 px rings,
σ 2 px, strong tilt) 327 refits were one column off, and the final homography
fitted over them was pulled far enough that geometric verification kept 323.
Anchored completion now grows one lattice ring per round, like the unanchored
and coded-patch scopes.

## Results

| | anchored | wrong anchors | mislabeled markers |
|---|---:|---:|---:|
| capture, baseline | 23 / 115 | 0 | 0 of 11,312 |
| capture, 0.19.0 | 92 / 115 | 0 | 0 of 36,681 |
| capture, now (clipping fix) | 96 / 115 | 0 | 0 of 38,050 |
| synthetic, triad in view, baseline | 238 / 576 (479 labeled) | 0 | — |
| synthetic, triad in view, 0.19.0 | 367 / 576 (479 labeled) | 0 | — |
| synthetic, triad in view, now | 366 / 576 (479 labeled) | 0 | — |
| synthetic, triad near the border, baseline | 124 / 288 (249 labeled) | 0 | — |
| synthetic, triad near the border, 0.19.0 | 148 / 288 (249 labeled) | 0 | — |
| synthetic, triad near the border, now | 147 / 288 (249 labeled) | 0 | — |

The capture's 115 are the views with the triad in view; the baseline is the
detector at the branch base on the same workspace lock. The sweep
(`tests/plain_anchor_blur.rs`, `#[ignore]`) covers rect, displayed rect and
hex boards, ring diameter 12, 20, 28, 40 px, Gaussian blur σ 0.6–4 px and
focus gradients 0.6 → 2.5 / 4 px, tilt up to 35°, noise σ 2, a ±30 %
illumination gradient and, on every other view, a clipped glare blob; besides
the views above, 288 with the triad cut by the border and 288 with it out of
view, none of which anchors before or after. A wrong view is one with any
reported board position a quarter spacing or more from the truth.

Labeled views anchored, triad in view, baseline → now (12, 20, 28, 40 px):
rect 6/20/32/35 → 23/34/40/36; displayed rect 3/17/30/37 → 21/40/42/30;
hex 1/9/20/28 → 3/27/41/30.

The capture's detection time per view (one worker, nothing else running) rose
from 2.35 to 2.55 s (median). A profile before the clipping check put the dot measurement at
about 5 ms a view; the rest is the completion and photometric refinement of
the views that now anchor.

## Open

- Some large-ring views the baseline anchored stay unanchored: displayed rect
  at 40 px in view 37 → 30, rect near the border at 28 px 16 → 10. At that
  scale the image holds few rings, so dot sites at the labeled patch's edge
  lack a surrounded frame or a two-sided reference, and the third dot of a
  near-border triad goes unmeasured. Guess: a frame extrapolated from one side
  with its error carried into the template would recover most.
- 19 capture views with the triad in view stay unanchored. Guess: most have
  the triad at the labeled patch's edge or under the strongest blur.
- Hex boards at 12 px rings anchor 3 of 39 labeled views: the hex gap is
  small against the dot and the window rule leaves few measurable sites.
- The outcome is in the tracing log (`origin anchor: dot evidence`), not in
  `DetectionDiagnostics`.
