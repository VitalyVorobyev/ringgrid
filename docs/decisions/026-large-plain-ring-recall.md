# ADR-026: Recall of large, oblique and blurred rings

**Context.** On a 58 × 58 plain plate seen obliquely by two cameras (56 views, rings 105–123 px, axis
ratio 0.57–0.81, focus gradient σ ≈ 0.8–6 px), sharp rings were lost in the outer fit, views stayed
unanchored on sheared labels, and adaptive detection chose candidates that reported nothing. Setup:
[real data](../studies/real-data.md).

**Decision.**

1. **Check labels against ring shapes** (`pipeline/lattice_basis.rs`). On a foreshortened view the
   labeller can walk a sheared basis; a homography fits it as tightly as the true one (RMS 0.01 px), so
   nothing downstream notices. The fitted ellipses measure the local map independently: labels that do
   not predict them are re-indexed, or refused. Median shape error of correct labellings: 0.03 (p99 0.18,
   max 0.56), up to 0.26 on real views; sheared ones 1.2–1.7. Gate 0.75.
2. **Fit the outer edge along the ellipse.** The second-harmonic radius model is off by up to 3.3 px at
   axis ratio 0.56, more than the ±1 px search. The seed window widens to the model's error bound, then
   rays are re-sampled around the fitted ellipse.
3. **Score adaptive candidates by board positions, after the output contract.** Decoded IDs are always 0
   on a plain target.
4. **No code-band scale probe on plain targets**: plain rings have no code band to measure.
5. **Completion also refits labelled rings the output contract would drop**, and puts the ring back when
   the refit fails. Not on unresolved plain labellings: reshuffling the patch can cost the anchor.
6. **Refits need local support**: at least 3 rings that are not refits within 3 spacings, for cells with
   an ID and for every refit of the board sweep. Extrapolated seeds land on the neighbouring ring under
   distortion. Plain growth is exempt; the gate would cost a third of its distorted-view recall.
7. **Widen the inner-edge window only after a peak at its inner bound**, by a reach that grows with blur:
   blur pulls the inner edge's peak towards the centre.

**Rejected.**

- Edge sharpness relative to ring size: AUC for errors beyond 1 px 0.90 → 0.84. Blur moves an edge-fitted
  centre in absolute pixels.
- Only half of decision 2: re-sampling alone recovers 40 of ~80 lost rings per view, the wider window
  alone 67, both 69–73.
- Drop the per-ray expected-radius gate when re-sampling: no ring gained, 8 double-size fits.
- Oriented evidence for the labeller: needs neighbour estimates first; the check afterwards is exact.
- Completion bounds from the predicted ellipse: only 36 rejected seeds in all views would qualify.
- The wider inner window for every ring: the hole's blurred profile wins the peak (17 rings lost in one
  tile).
- Loosen the outer estimate's ray agreement to 0.2 R at the border: recovers 7 of 37 cells, creates 3 bad
  refits.
- Change the target model for this plate: its triad is one column off the auto layout, so labels differ from
  its reference file by one column. No view reaches the edge.

**Consequences.**

- With [ADR-028](028-plain-recall-tail.md) and [ADR-029](029-photometric-confidence-error-model.md),
  adaptive photometric detection reports 10,063 of 10,161 plate rings with 0 wrong labels
  (`tools/run_ipgs_eval.py`, private data; `tools/score_coverage.py`).
- `tests/plain_large_ring_recall.rs` guards it: `sharp_oblique` 108 of 110, `focus_gradient` 79 of 79.
- With a second copy of the same board in view, the labelling can settle on the other copy (ALGO-039).
