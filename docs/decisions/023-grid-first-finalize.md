# ADR-023: Grid-First Finalize for Every Target

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-024](024-fail-closed-finalize.md) (acceptance rules of
  every step below), [ADR-026](026-large-plain-ring-recall.md) (labels checked
  against ring shapes), [ADR-027](027-phase-aligned-exact-decode.md)
  (rotation-checked anchor votes), [ADR-030](030-sparse-coded-targets.md)
  (cells without an ID)

## Context

Every fitted ring is an observation of a lattice cell whether or not its own
code band decodes. A back half that builds the board from decoded markers only
discards well-fitted rings whose band did not decode and refits those cells
from scratch, and it has no ID consistency check on rect targets. Raw decodes
alone are also not trustworthy: an accepted decode can name a valid codeword
that is not the ring's cell, so any consumer of raw decodes needs a geometric
check.

## Decision

One back half for every target (`pipeline/finalize/grid.rs`):

1. **Label** every fitted ring, decoded or not (`pipeline/assign.rs`), in a
   canonical, orientation-preserving relative frame
   (`projective_grid::detect_grid`). The label residual gate is ringgrid's
   frame-RANSAC inlier threshold, not projective-grid's 2 px default.
2. **Anchor** the relative frame to the board (`pipeline/anchor/`): targets
   with codes by a vote of decoded IDs — each labelled, decoded ring votes, per
   lattice symmetry, for the translation mapping its cell onto its decoded
   cell; acceptance is a chance model (ADR-024, ADR-027) over
   orientation-preserving placements only. Plain targets verify origin dots
   (ADR-025).
3. **Identify**: every labelled ring takes its cell's ID (`None` on a cell
   without one); a ring whose own decode contradicts the cell returns to the
   pool (ADR-024).
4. **Join and complete**: dropped rings with a decode onto a free cell join
   through a RANSAC homography over identified and decoded rings; completion
   grows from the edge of the identified patch in rounds (ADR-024), adopting an
   already-fitted dropped ring within max(`reproj_gate_px`, half its outer
   radius) of the cell seed before refitting, then sweeps the whole board once
   (boards anchored by decoded IDs; plain boards only grow).
5. Marker fixup (inner-as-outer recovery, axis-ratio filter), final H refit,
   geometric verify — shared with the fallback.

**Fallback** (`finalize/fallback.rs`), when no grid is labelled (targets with
codes: or none anchored): hex ID correction (`detector/id_correction/`, only
where coded cells have coded neighbours) → decode-anchored global RANSAC
filter → completion → final H → verify. With fewer than
`ransac_homography.min_inliers` (6) consistent decodes nothing is labelled.
Plain views without a grid return unlabelled markers.

The grid labeller is projective-grid ≥ 0.14.5: a Hartley-normalized f64 DLT
(an f32 unnormalized DLT leaves a 3.3 px median residual on exact centres of a
1239-cell perspective board) and hex component labelling that tolerates holes
(without it a two-point hole discards the whole component).

### Alternatives rejected

- **Decode-only back half** (ID correction, then a RANSAC homography over
  decoded markers, completion refitting the rest) — on the synthetic
  benchmarks only 73 % (rect coded) to 80 % (Extended hex) of the final markers
  came from their own fit; on a 32-case stress suite (partial views,
  occlusion, tilt 45–60°, distortion without a camera model, 1–6 visible
  markers, blur 3 px) grid-first reports 17,452 correct IDs against 16,814
  (rect tilt 45° ID recall 0.987 vs 0.856, hex distortion 0.3 0.884 vs 0.730);
  finalize on the 1239-cell Extended board costs 86.6 ms against 222.8 ms.
- **Decode against the target's IDs only, with distance/margin gates** —
  off-board decodes vanish, but noisy words that would have landed on an
  off-board ID (a free error signal) become plausible on-board wrong IDs
  (stress wrong IDs rect tilt 60° 12 → 89). Exact matching without gates
  (ADR-027) is the form that works.
- **Multi-component labelling with per-component anchoring**
  (`detect_grid_all`) — identical outputs on every benchmark, stress case and
  real strategy: real components of 4–9 rings fail the frame RANSAC or carry
  fewer than two agreeing decodes.

## Consequences

- Labelled rings keep their own fits; completion refits only cells nothing
  fitted. Rect coded targets get the same consistency checks as hex.
- ID correction runs only in the fallback, on hex targets whose coded cells
  have coded neighbours.
- The path leans on the join/adopt steps where the labeller returns small
  components; the growth-then-sweep double completion adds about 2 % of the
  markers on real views.

## Affected Modules

`pipeline/{assign,lattice_basis}.rs`, `pipeline/anchor/`,
`pipeline/finalize/{grid,fallback,common,join}.rs`,
`detector/{completion,id_correction}`.
