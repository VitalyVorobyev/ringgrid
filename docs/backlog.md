# Backlog

Open work only: ID, priority, what and why, link to the evidence. `P1` next, `P2` planned, `P3` someday; `P0` blocks a
release. IDs are never reused. Delete an item when it is done; a measured failure goes to
[negative results](studies/negative-results.md).

## Sparse coded targets

- `ALGO-034` · P1 — **Capture printed k = 2 and k = 3 boards.** Every sparse-coding number is synthetic. Vary distance, tilt
  and blur; measure the anchored fraction against the visible window, wrong IDs and cells, and centre agreement with a
  fully coded board. [anchoring](studies/anchoring.md), [centre precision](studies/center-precision.md)
- `ALGO-031` · P2 — **Origin dots as a second anchor on sparse boards.** They anchor by decoded IDs only: no board frame in
  32 % of images at k = 3 and 24 % at k = 2, against 18 % fully coded and 0 for dotted plain boards, mostly at low
  resolution and high blur. Needs ADR-021 and ADR-030 changed. [centre precision](studies/center-precision.md)
- `ALGO-035` · P2 — **Sparse boards in the target matrix with distortion, 45–60° tilt and 16 px markers.** The rule for the
  anchoring window is measured only at 30 px, blur 1 and up to 25° tilt. [anchoring](studies/anchoring.md)
- `ALGO-033` · P2 — **Blur-gradient envelope on filled-footprint cells.** Their κ exceeds the envelope by up to 12 % in 9 of
  17 cases, so `center_systematic_px` alone understates the bias; the total covariance still covers it. A fix changes
  the confidence of existing targets and the photometric snapshots. [centre precision](studies/center-precision.md)
- `ALGO-036` · P3 — **Anchoring near codebook capacity.** The chance model depends on the number of coded cells; measured on a
  40-row board only. [anchoring](studies/anchoring.md)
- `DOCS-004` · P3 — **A k = 4 example recipe.** Supported everywhere; the shipped examples stop at k = 3.

## Detection and recall

- `ALGO-042` · P2 — **Wide scale priors miss small rings.** A proposal pass blurs in proportion to its largest radius, so a
  prior finds rings only from about half its upper bound to that bound: the default `[14, 66]` px finds 32–56 px rings, and
  `four_tier_wide` has holes at 26 and 64 px. Three proposal-stage fixes failed. Candidate: split any wide prior into tiers
  of at most 2:1 and merge. [negative results](studies/negative-results.md)
- `ALGO-040` · P2 — **Outer fit at the lower end of a wide prior.** Even with a proposal on every ring, the default prior
  detects 3 markers at 22 px (101 of 107 rejected `no_valid_hypothesis`) where `[12, 30]` px finds 100. Find the gate that
  rejects them. Matters once `ALGO-042` proposes them. [negative results](studies/negative-results.md)
- `ALGO-037` · P1 — **Recall at the image border under a strong lens.** Even with the lens model, 28 % of the complete rings
  within 20 px of the border are missed. Two causes: refits need rings of the detection itself nearby
  ([ADR-026](decisions/026-large-plain-ring-recall.md)), and the first pass, which has no lens, leaves few there (without that
  rule the test views at λ −0.2 go from 97 to 186 of 193 rings); and geometric verification drops good rings (in 24 views,
  77 % found within 60 px of the border, 97 % without it, but 5 wrong centres). Both guard against
  wrong labels, so the way in is a better first pass. [ADR-028](decisions/028-plain-recall-tail.md)
- `ALGO-030` · P2 — **Adoption pool and board sweep for plain targets anchored by dots.** Changes 6 of 18 checked views: 53 more
  cells, 20 fewer in one, no wrong position, but shared cells move by up to 0.6 px and the mean error rises in 2 of 6. Does
  an adopted ring's own fit beat a refit? [ADR-030](decisions/030-sparse-coded-targets.md)
- `ALGO-046` · P2 — **Keep the first pass's anchor in the second pass.** With a lens model the board is anchored again from
  scratch, so a view at the limit can lose positions the first pass had. [anchoring](studies/anchoring.md)
- `ALGO-028` · P3 — **Origin dots at the edge of the labelled patch.** A dot is measured only where rings surround it, which
  leaves some large-ring, border and 5-row views unanchored. Candidate: a reference frame extrapolated from one side, with
  its error carried along. [anchoring](studies/anchoring.md)
- `ALGO-038` · P3 — **Projective centres on small tilted rings.** At 20 px and 55° only 143 of 390 identified rings get a
  corrected centre; the rest are dropped. Photometric refinement recovers them.
  [ADR-024](decisions/024-fail-closed-finalize.md)
- `ALGO-039` · P3 — **Second board of the same layout in view.** The remaining wrong IDs of the precision sweep. Test ring shape
  and size; also check spacing against ring size for plain relative labels. [ADR-024](decisions/024-fail-closed-finalize.md)
- `ALGO-044` · P3 — **Labels on a sheared lattice.** Under strong blur the labeller can take a diagonal for a lattice step (2 of
  1440 views, neither anchored, so no wrong position). Test spacing or symmetry before reporting relative labels.
  [anchoring](studies/anchoring.md)
- `ALGO-041` · P3 — **Weak centres depend on their seed.** At confidence 0.03–0.11 a centre moves 1–3 px with its proposal. Find
  the outer-fit step that ties it to the seed. [negative results](studies/negative-results.md)

## Photometric centres

- `ALGO-045` · P1 — **Joint rim fit for markers the photometric fit rejects.** They keep the conic seed: 4–20 of about 4,500
  markers with 0.15–0.71 px RMS, where the joint fit has 0.09–0.12 px. They dominate the method's RMS.
  [joint rims](studies/joint-rims.md)
- `ALGO-047` · P2 — **Re-measure the photometric studies with today's estimators.** The target matrix, κ, misfit and
  confidence numbers predate the sector-corner blur term, and the saturation gate (centre σ above 0.08 px) was set
  against conic centres without rim balancing or the joint fit, so it is probably too lenient.
  [centre precision](studies/center-precision.md)
- `ALGO-043` · P3 — **The adaptive join checks reportability before the photometric stage.** A candidate that joined cells 7–9 px
  off the final homography cost 6 IDs. Not reachable with today's candidates; it limits which can be added.
- `ALGO-026` · P3 — **Blur-gradient bias near the validity limit.** On a real capture the error at σ/R 0.2–0.25 is 1.3–5× the
  reported bound. Needs a capture with a known focus field; until then consumers can cut σ/R > 0.2.
  [centre precision](studies/center-precision.md)
- `ALGO-029` · P3 — **Centre shift with blur on tilted sensors**, −10 to −300 mpx per px of σ. A skew term does not cancel it.
  Reopen with an independent PSF measurement. [negative results](studies/negative-results.md)
- `ALGO-025` · P3 — **Coded centres shift when the paper clips**, by 0.003–0.007 px at gain 2–2.5.
  [centre precision](studies/center-precision.md)
- `ALGO-022` · P3 — **A real exposure series.** The synthetic one shows no shift below clipping.
  [centre precision](studies/center-precision.md)
- `ALGO-024` · P3 — **σ is 3 % low on small plain rect annuli** (8 px, blur 1.5), even with true radii. Reopen when someone
  compares σ across images. [centre precision](studies/center-precision.md)

## Performance

- `PERF-010` · P3 — **Memory of adaptive detection on large images**, 2.0 GB at 4096×3000. Voting large radii on a downscaled
  image would cut memory and time, but changes the numerics. [performance](performance.md)
- `PERF-011` · P3 — **Finalize runs mostly on one thread**: two thirds of a 720×540 single pass, 79 % of it completion, which is
  sequential because each fitted ring moves the next predictions. [performance](performance.md)

## Infrastructure

- `INFRA-016` · P3 — **An automatic centre-quality reference for rtv3d.** The leave-one-out proxy catches a third of the centres a
  person flags. Candidates: confirmed review flags, a cross-camera or pose check. [real data](studies/real-data.md)
- `INFRA-017` · P3 — **Gate the two skipped rtv3d strips** (`target_0`, `target_7`); adaptive decodes IDs on them.
- `INFRA-018` · P3 — **Drop the print path of `tools/gen_synth.py`** (`--print_png`, `--print_svg`, `--print_all`). `ringgrid gen`
  renders printable targets; the copy's scale bar can overlap the board.
