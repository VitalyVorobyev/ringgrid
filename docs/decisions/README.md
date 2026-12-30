# Architecture decision records

Each ADR states one decision in force; when the decision changes, rewrite its ADR in place, and
delete it when the decision is withdrawn (numbers are never reused). Keep an ADR under about 500
words in the shape of [`000-template.md`](000-template.md), and put larger evidence in
[`docs/studies/`](../studies/).

- [021](021-derived-origin-fiducials.md): origin-dot positions are derived from the lattice around
  the central cell `(0, 0)`; only the dot radius is stored.
- [022](022-photometric-center-refinement.md): opt-in `Photometric` centres fit a model of the
  blurred printed pattern to each marker on the board.
- [023](023-grid-first-finalize.md): one back half for every target labels all fitted rings first,
  then anchors, identifies by cell, completes and verifies.
- [024](024-fail-closed-finalize.md): the acceptance rules, output contract and `min_confidence`: a
  wrong output is worse than a missing one.
- [025](025-plain-anchor-by-anchor-cell.md): plain boards anchor by testing which cell near the
  labelled patch carries the origin dots.
- [026](026-large-plain-ring-recall.md): labels are checked against ring shapes, and fits, completion
  and adaptive scoring handle large, oblique and blurred rings.
- [027](027-phase-aligned-exact-decode.md): codes are sampled at their sub-sector phase, matched
  exactly against the target's own codewords, and vote only with a consistent rotation.
- [028](028-plain-recall-tail.md): verification tests deviations from the homography, on refined
  centres when they exist; adaptive candidates are joined.
- [029](029-photometric-confidence-error-model.md): a photometric centre reports its covariance and
  its blur-gradient error, and its confidence is its predicted precision.
- [030](030-sparse-coded-targets.md): `code_period` codes every `k`-th cell, the rest are plain rings
  without IDs, and detection identifies cells.
- [031](031-detect-entry-model.md): detection modes are configuration, and unsupported combinations
  are typed errors.
