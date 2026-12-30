# ADR-023: Grid-first finalize for every target

**Context.** Every fitted ring is an observation of a lattice cell, whether or not its code decodes. A
back half built from decoded markers discards well-fitted undecoded rings, refits their cells from
scratch and has no consistency check on rect targets. Raw decodes are not trustworthy either: a valid
codeword can name the wrong cell.

**Decision.** One back half for every target (`pipeline/finalize/grid.rs`), under the acceptance rules
of [ADR-024](024-fail-closed-finalize.md):

1. **Label** every fitted ring, decoded or not, in a relative frame. The residual gate is ringgrid's
   frame-RANSAC threshold, not projective-grid's 2 px default. Labels are checked against ring shapes
   ([ADR-026](026-large-plain-ring-recall.md)).
2. **Anchor** by decoded-ID votes ([ADR-027](027-phase-aligned-exact-decode.md)) or origin dots
   ([ADR-025](025-plain-anchor-by-anchor-cell.md)). Only orientation-preserving placements compete.
3. **Identify**: each ring takes its cell's ID, `None` on a cell without one. A ring whose decode names
   another cell leaves the labelling, because nothing tells whether the decode or the label is wrong.
4. **Join and complete**: dropped rings with a decode join through a RANSAC homography. Completion
   grows from the patch, adopting an already-fitted ring near the cell before refitting, then sweeps
   the board once. Plain boards only grow (ALGO-030).
5. Marker fixup, final homography, geometric verify.

**Fallback** (`finalize/fallback.rs`), when a target with codes has no labelled or anchored grid: ID
correction (only where coded cells have coded neighbours), decode-anchored RANSAC, completion, final
homography, verify. Below 6 consistent decodes nothing is labelled. Plain views without a grid return
unlabelled markers.

**Rejected.**

- Decode-only back half: only 73 % (rect) to 80 % (Extended hex) of its final markers came from their
  own fit. On a 32-case stress suite it reports 16,814 correct IDs (grid-first 17,452), and finalize on a
  1239-cell board takes 222.8 ms (86.6 ms).
- Decoding against the target's IDs with distance and margin gates: noise that would have named an
  off-board ID becomes a plausible wrong ID (rect tilt 60°: 12 → 89 wrong). Exact matching (ADR-027) is
  the form that works.
- Labelling several components and anchoring each (projective-grid's `detect_grid_all`, not used in the
  tree): identical outputs everywhere. Real components of 4–9 rings fail the frame RANSAC or have fewer
  than two agreeing decodes.

**Consequences.**

- The labeller must be projective-grid ≥ 0.14.5. An unnormalized f32 DLT leaves a 3.3 px median residual
  on exact centres of a 1239-cell board, and hex labelling that does not tolerate holes discards a whole
  component over a two-point hole.
- The growth-then-sweep double completion looks redundant but adds about 2 % of the markers on real
  views.
