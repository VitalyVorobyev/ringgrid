# Plain & Sparse Target Detection

Grid labelling gives every fitted ring a cell in a *relative* frame: the true
board cell differs by one of the lattice's rotations plus a translation. Some
evidence in the image has to pick that rotation and translation, i.e. *anchor*
the labelling to the board. Coded targets — fully or sparsely coded — are
anchored by their decoded IDs; plain targets by their origin dots. When the
evidence is not clear, the detector leaves the view unanchored: a wrong board
position ruins a calibration, a missing one only costs a view.

## Anchoring by decoded IDs

Every labelled ring whose code decoded knows its board cell. For each lattice
rotation it votes for the one translation that maps its relative cell onto
that cell. Correct decodes all vote for the true placement; misreads scatter
over unrelated ones.

A decode also measures the code's rotation on its ring, and a candidate
placement predicts that rotation through the labelled patch's homography. A
decode votes only for placements whose predicted code rotation it matches
within half a sector, which removes most of the misreads' votes.

The winning placement must:

- map the board into the image by an orientation-preserving homography (a
  print cannot be seen mirrored);
- have more agreeing votes than chance: a model of how many placements
  misreads alone would give as many votes, computed from the number of coded
  cells, must expect fewer than 0.001 such placements;
- beat the runner-up, and the runner-up must be at chance level. Two
  placements both well supported mean the labelling itself is inconsistent,
  for example a row skipped on a steep view.

The number of agreeing votes needed follows from the chance model: it grows
with the number of decoded rings in view and shrinks as the target has more
coded cells. With 3–10 decoded rings, the fully coded 203-cell hex board needs
3; the same board sparse at k = 3 (23 coded cells) needs 3–5. Once anchored, every labelled ring takes its cell's ID; a ring
whose own decode names another cell leaves the labelling.

## Anchoring by origin dots

A plain target's three dots sit in the gaps around cell `(0, 0)`
([Origin dots](targets.md#origin-dots)). A placement is then a lattice rotation
plus the relative cell that carries the triad, and every placement predicts
where its three dots are.

1. **Measure each candidate dot site once.** The labelled rings around a site
   give a local homography, so lens distortion and perspective do not move the
   prediction. A least-squares fit of a disc of the dot's projected size over a
   plane background, in the ink-free gap, gives the site's darkness. The
   darkness is compared with the level of the equivalent gaps around it, a plane
   fitted robustly to their amplitudes because that level drifts with blur and
   illumination: `z = (amplitude − level) / robust spread`. Blur, exposure,
   contrast and the ring tails cancel in that ratio, so a blurred dot a few grey
   levels deep is still found. A site clipped by glare unlike the gaps around it
   is not read on its own.
2. **Read.** A site reads *present* at `z ≥ 5`, *absent* at `z ≤ 2`, otherwise
   undecided. Present and absent readings carry log-likelihood ratios from
   error rates of 10⁻⁴ each.
3. **Decide.** Under a uniform prior over every admissible placement —
   including those whose dots are out of view — the best placement must have
   a posterior error probability of at most 10⁻³, with at least two of its dots
   read present and all three measured. A dot beside a glare completes the
   three when it stands out as well (`z ≥ 5`) and is at least half as dark as the
   other two.

Anchoring needs at least four labelled rings. Dots are measured only between
labelled rings, so an unresolved view is tried once more after completion has
grown the labelled patch.

Consequences:

- one dot never anchors a view; two do only when an absent reading rules out
  the placements that share them;
- a speck that forms a second triad with two real dots ties the scores, and
  the view stays unanchored;
- a triad cut by the image border leaves the view unanchored.

## Board frames

`DetectionResult::board_frame` states what the labels mean:

| `board_frame` | `grid_coord` | `board_xy_mm` | `id` |
|---|---|---|---|
| `{"kind": "absolute", ...}` | board cells | set on every identified marker | the cell's ID, `None` on cells without one |
| `{"kind": "relative_canonical", ...}` | a canonical relative frame | `None` on every marker | `None` |
| `None` | `None` | `None` | `None` (coded fallback that failed closed) or decoded IDs (plain or unfiltered pass-through) |

`relative_canonical` happens only on plain targets: those without dots, and
those whose dots could not be read. Its labels are consistent within one image
but not across images. `complete` is `true` when every cell of the board is
identified, which is how to use a plain target without dots: accept only
complete views, where the relative frame covers the whole board and a
calibration can fix the remaining rotation itself.

On the repository's demo samples (one synthetic view per target kind, in
`book/demo/samples/`; each sample's target is embedded in
`book/demo/samples.json`):

```console
$ ringgrid detect --image book/demo/samples/hex-plain-dots.png --target hex-plain-dots.json --out out.json
detected 203 markers (0 decoded), board complete -> out.json
```

The plain hex board with dots reports `board_frame {"kind": "absolute",
"complete": true}` and its first marker at `grid_coord [-3, 3]`,
`board_xy_mm [69.28, 120.0]`; the same board without dots
(`hex-plain-nodots`) reports `{"kind": "relative_canonical", "complete":
true}` and no millimetres.

## Fallback for coded targets

When grid labelling finds no grid, or the ID vote picks no placement, a coded
view falls back to its decodes: on a fully coded hex target a
neighbour-consensus pass corrects IDs that disagree with their neighbours;
then a RANSAC homography over the decoded markers must have at least 6
inliers that carry their own ring's decode (IDs inferred from neighbours do
not count). Completion and verification follow. Without such a homography the
markers are reported without IDs, cells or homography.

## Sparse coded targets

On a sparse target (`code_period` k > 1) the plain cells cannot vote, so the
view must contain enough coded cells — the ID vote is the only anchor. Fully
visible coded cells in view against the share of views anchored (synthetic
views, 30 px markers, blur σ 1 px):

| Coded cells fully in view | about 2 | 3 | 4 | 6–7 | 8 or more |
|---|---|---|---|---|---|
| Views anchored | 17 % | 54 % | 68 % | 96 % | 100 % |

A view anchors reliably (≥ 95 %) when it fully shows about 8–9 coded cells
(11–14 at k = 1). Since one cell in k² is coded, that is a window of about
**3k × 3k cells** for k ≥ 2:

| k | Window that anchors reliably |
|---|---|
| 1 | 4 × 4 |
| 2 | 6 × 6 |
| 3 | 9 × 9 |
| 4 | 12 × 12 |

Equivalently, the camera must see about three periods of the code in each
direction. These windows are for well-resolved markers, untilted to 25° tilt;
tilted views anchor less often (78–82 % with at least 3 coded cells in view).
With smaller markers (16 px) or stronger blur (σ 3 px) fewer codes decode and
a view needs a larger window: over a sweep of resolutions and blurs, no board
frame was found in 18 % of images of a fully coded board, 24 % at k = 2 and
32 % at k = 3. Once a view is anchored, 91–100 % of its fully visible cells
are identified, plain cells included, whatever k is.

Choose k for capacity and field of view, not for speed:

| Situation | k |
|---|---|
| board fits the codebook (≤ 893 cells `base`, ≤ 2180 `extended`) | 1 |
| larger board | `⌈√(cells / codewords)⌉`, the smallest that fits |
| narrow field of view, few cells per image | 1–2 |
| wide views of a large board | 3–4 |

Sparse coded cells are located as precisely as on a fully coded board, and
under photometric refinement the plain cells of a sparse board as precisely
as on a plain board. ID correction by neighbour consensus never runs on sparse
targets; they anchor by the vote above or fall back to the decoded RANSAC
homography.

## One board per image

The pipeline assumes a single board. With a second board in view, of any
layout, rings of the other board can be labelled into this one; the detector
does not guard against it.
