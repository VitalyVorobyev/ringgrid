# Detection Pipeline

Detection runs in two halves. The per-marker half finds candidate centres and
fits, decodes and de-duplicates each ring on its own. The board-level half
labels every fitted ring with a lattice cell, places the labelling on the
board, fills in missed cells, and verifies the result against the lattice.
Every target — coded, sparse, plain — runs the same stages; only the evidence
that places the board differs.

![The detection pipeline: proposal, outer estimate, outer fit, decode, inner fit, dedup and projective centre per marker; grid labeling, anchor and identify, completion, final homography and verify on the board; last the centre refinement, a joint fit of both rims by default or the opt-in photometric fit](assets/pipeline-flow.svg)

## Per-marker stages

**1. Proposal.** A radial-symmetry vote finds candidate centres: every pixel
with a strong gradient (Scharr operator) votes along its gradient direction at
each radius of the expected range, and non-maximum suppression keeps the peaks
at least `min_distance` apart. The radius range and spacing are derived from
the [scale setting](configuration.md#scale). Large markers can be proposed on
a downscaled image (`advanced.proposal_downscale`).

**2. Outer estimate.** From each candidate centre, the radial intensity
profile is sampled along many rays and aggregated (median by default). Peaks
of its derivative with the expected polarity (dark ring to light background)
near the expected radius give one or two radius hypotheses.

**3. Outer fit.** For each hypothesis, edge points are sampled along 48 rays
and an ellipse is fitted with RANSAC around the
[direct least-squares fit](math.md#direct-ellipse-fit). A fit is kept only
when its inliers cover enough of the rim: no angular gap wider than
`max_angular_gap_rad` (90°).

**4. Decode.** On coded targets the code band is sampled on the fitted
ellipse and matched exactly against the target's codewords
([Decoding](marker-design.md#decoding)). On plain cells nothing is decoded.

**5. Inner fit.** The inner edge is searched near the radius ratio the target
predicts, with the opposite polarity, and fitted the same way. A marker
whose inner fit fails is kept with a lower confidence. When the outer fit
locked onto the inner ring by mistake (outer radius much smaller than its
neighbours'), the ring is re-fitted at the expected outer radius.

**6. Dedup.** Candidates within `dedup_radius` (6 px) of each other, and
duplicate decodes of one ID, are reduced to the highest-confidence one.

**7. Projective centre.** The centre of the fitted outer ellipse is not the
projected centre of the ring. From the inner and outer ellipses together the
detector estimates the projected centre
([derivation](math.md#projective-centre-recovery)) and stores it as the
marker's `center`, with `center_source.kind = "projective_center"`. A marker
without an inner ellipse keeps the outer ellipse's centre (`outer_ellipse`).
The board-level stages work with this estimate; stage 12 refines it once the
board's pose is known.

## Board-level stages

**8. Grid labeling.** The fitted centres, decoded or not, are labeled with
lattice coordinates by topology alone, in a relative frame chosen so that the
labelling relates to the board by a rotation and translation, never a
reflection. A homography fitted to the labels keeps only consistent rings.

**9. Anchor and identify.** The relative labelling is placed on the board:
by a vote of the decoded IDs on targets with codes, by the origin dots on
plain targets ([Plain & Sparse Target Detection](anchoring.md)). On an
anchored board every labeled ring takes its cell's ID — `None` on a cell
without one — and a ring whose own decode names a different cell is removed
from the labelling.

**10. Join and completion.** On a board anchored by IDs, decoded rings the
labeler dropped can join through a RANSAC homography. Completion then grows
outward from the labeled patch: at each missing cell it first adopts an
already-fitted ring that lies where the homography predicts, then tries a
conservative fit at the predicted position. Only cells next to the patch are
tried, and a ring that already has a cell never gets a second one. A completed
ring must decode to its cell's ID on a cell that has one, and must not decode
on a cell that has none. On coded targets a last sweep tries the complete rings
near the image border, where the edge search leaves the image. Such a ring is
kept only if at least eight decoded markers around it predict its centre to
0.7 px. Completion gates: `min_arc_coverage` 0.35, `min_fit_confidence` 0.45,
`reproj_gate_px` 3.0, `image_margin_px` 10.

**11. Final homography and verify.** The board-to-image homography is refit
from every identified marker. A precision-first check then removes markers
that are geometrically impossible:

- a global test against the final homography (centre reprojection, and the
  outer ellipse's axis ratio against the one predicted at its cell);
- a local test: each marker's deviation from the homography compared with the
  midpoint of its lattice neighbours' deviations. Perspective cancels in this
  second difference and smooth lens distortion barely registers, while a
  ring in the wrong cell is off by about a pitch.

Both thresholds adapt to the observed residuals (`max(floor, median + k·MAD)`),
so the check is safe on clean and distorted views alike. Completed rings are
also held to the rings the detection labeled itself: one that lies nearer to
another cell than to its own is removed unless those scatter as widely.

**12. Centre refinement.** The last stage runs once per detection call, on the
finished result, and `circle_refinement` selects what it does. The homography
is refit from the refined centres.

- `ProjectiveCenter` (default): a **joint fit of both rims**. The homography
  gives the board's vanishing line, and with it the offset between each rim's
  ellipse centre and the marker's true centre. The detector moves one common
  centre until the image brightness on opposite sides of both rims agrees
  ([joint fit](math.md#projective-centre-recovery)). It adds about
  half a millisecond for 100 markers. A marker whose fit lacks support keeps its estimate
  from stage 7, and so does every marker of a result without a homography.
- `Photometric` (opt-in): fits a model of each identified marker's blurred
  print ([Photometric Centre Refinement](photometric.md)). The verification
  then runs on the refined centres.
- `None`: no correction in stage 7 or here; centres are ellipse centres.

## When there is no labelled board

- **Coded target, no grid or no anchor.** The detector falls back to the
  decodes: on a fully coded hex target, a neighbour-consensus pass first
  corrects or removes IDs that disagree with their neighbours; then a RANSAC
  homography is fitted over the decoded markers and accepted only when at
  least `ransac_homography.min_inliers` (6) of its inliers carry their own
  ring's decode. Completion and verification follow, after which as many own
  decodes must be left. Without such a homography the markers are returned without IDs, cells or homography, and
  `board_frame` is `None`.
- **Plain target, no grid.** The markers are returned unlabelled.

## Confidence and `min_confidence`

Every marker carries a `confidence` in [0, 1] that predicts how far its centre
can be trusted. For an edge-fitted centre it multiplies the decode or fit
evidence, rim coverage, RANSAC inlier ratio, inner-edge agreement, outer-edge
sharpness and distance to the image border; for a photometric centre the
edge-fit factors are replaced by the centre's predicted error.
`DetectConfig::min_confidence` (default 0.03) drops markers below it from the
finished result — the one knob that trades recall for centre quality.

## Multi-scale and two-pass runs

- **Tiers and adaptive scale** run the per-marker stages once per scale tier,
  merge the tiers with a size-aware dedup (a marker whose size matches its
  neighbours' wins), and run the board-level stages once on the merged set.
  Adaptive detection runs several tier sets and keeps the best result, joining
  in other candidates' markers at cells it lacks.
- **Lens mappers** run a first pass without the mapper, then a second pass
  seeded with the first pass's centres, with edge sampling, fits and decoding
  in the undistorted working frame. Rings that only the lens explains fail the
  first pass's geometric check; they are seeds as well, and the second pass
  decides on them ([Detection Modes](detection-modes.md)).

One board per image is supported. With a second board in view, its rings can
be labelled into the first.
