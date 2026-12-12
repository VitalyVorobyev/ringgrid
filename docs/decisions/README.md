# Architecture decision records

An ADR states one decision in force: its context, the decision as it stands,
the alternatives rejected with their reason, and its consequences. Evidence
too large for the ADR lives in [`docs/studies/`](../studies/). When a decision
changes, its ADR is rewritten to the new decision; when a decision is
withdrawn, its ADR is deleted. Numbers are not reused, so the index has gaps.
Start a new ADR from [`000-template.md`](000-template.md).

| ADR | Title | Decision |
|---|---|---|
| [021](021-derived-origin-fiducials.md) | Derived origin fiducials | Rect lattice coordinates are centred; origin-dot positions are derived from the lattice (an L of three gaps at cell `(0, 0)`); only the dot radius is stored. |
| [022](022-photometric-center-refinement.md) | Photometric centre refinement | Opt-in `Photometric` refinement fits a model of the blurred printed pattern, per cell, to every marker with a board position, with print radii estimated per image and a covariance that holds under correlated noise. |
| [023](023-grid-first-finalize.md) | Grid-first finalize | One back half for every target: label every fitted ring, anchor, identify by cell, join and complete, final H, verify; ID correction only in the fallback. |
| [024](024-fail-closed-finalize.md) | Fail-closed finalize | A wrong output is worse than a missing one: no homography means no IDs, an anchor must beat chance, only perspective-corrected centres are reported, `min_confidence` 0.03, contrast-relative edge depth, one board per image. |
| [025](025-plain-anchor-by-anchor-cell.md) | Plain anchor by anchor cell | Origin placements are enumerated by the relative cell that carries the triad (no cap), scored with one homography and dot evidence, and re-anchored after completion. |
| [026](026-large-plain-ring-recall.md) | Recall of large, oblique and blurred rings | Labels checked against the ring shapes (fail closed), ellipse-exact outer fit, adaptive scoring by board position, no code-band probe on plain targets, completion of contract-dropped cells, local support for coded refits, blur-aware inner-edge window. |
| [027](027-phase-aligned-exact-decode.md) | Phase-aligned exact decode | Phase-aligned sampling, dark-on-light only, exact match against the target's own codewords, anchor votes checked against the predicted code rotation. |
| [028](028-plain-recall-tail.md) | Verification on refined centres | Local verification on the deviation field, unverifiable markers removed, photometric configurations verified on refined centres, unconfirmed undecoded rings dropped, adaptive candidates joined. |
| [029](029-photometric-confidence-error-model.md) | Error model and confidence of a photometric centre | `center_cov` with a floor, the blur-gradient systematic `κ(σ/R) σ ∇σ` reported separately, fail closed beyond σ = 0.25 R; confidence from the precision `1/(1 + σ_eff / 0.03 px)` of the total. |
| [030](030-sparse-coded-targets.md) | Sparse coded targets | `CodedRingSpec::code_period` `k` codes the cells whose lattice coordinates are multiples of `k` from the first cell; the other cells are plain rings filling the coded footprint; IDs index the coded cells; detection identifies cells. |
| [031](031-detect-entry-model.md) | One detection entry model | The scale strategy is configuration (`DetectConfig::scale: ScaleMode` = fixed prior, adaptive, explicit tiers); `Detector` has `detect`, `detect_with_mapper`, `detect_with_diagnostics`; unsupported scale × lens-model combinations fail with a typed error, never silently. |
