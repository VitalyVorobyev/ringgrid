# ADR-028: Verification on refined centres and joined adaptive candidates

**Context.** Geometric verification decides which labelled markers are reported. Once centres are precise,
its own approximations matter: comparing a centre with the midpoint of its neighbours assumes an affine
view and is 2.48–2.96 px off for correct 56 px rings at 30° tilt; some corner markers are reached by no
local test; and a homography fitted to every centre leans towards a bad one.

**Decision.**

1. **The local test runs on deviations from the homography**, after the global test, so the homography's own
   curvature cancels and a blunder does not drag its neighbours over the threshold. A marker without an
   opposite neighbour pair is tested one-sided, halved, against the same threshold.
2. **Unverifiable markers are removed.** If no local test reaches a marker and distortion has loosened the
   global threshold to half a pitch, nothing tells its cell from the next one.
3. **Photometric configurations verify on refined centres**, against a homography fitted to the photometric
   centres alone. Fitted to every centre, it lets a projective centre 2.4 px off pass at 1.9 px.
4. **Adaptive candidates are joined** (`pipeline/finalize/join.rs`). The best candidate takes markers at
   cells it lacks, or cannot report, from candidates in the same absolute placement (median distance
   ≤ 2 px). The homography is refit and verified once on the union.
5. **An undecoded ring needs confirmation from decoded ones**: it is dropped when it lies more than 2 px from
   its cell under a homography of the decoded rings within three lattice steps, if there are at least eight.
   At 1.5 px the test removes 236 rings on real tiles, 83 of them within 1 px of their photometric centre.
6. **Completion tries every completely visible ring.** The bounds are the ring itself in image pixels: its
   centre at least `image_margin_px` from the border, the expected outline and the fitted one inside the
   image. The search window may leave it. A cut ring gets no refit: the lattice says where to look, not
   where the hidden part is.

**Rejected.**

- Verify before and after the photometric stage and keep a marker that passes either: two verdicts per
  marker; one check on the best centres is stricter and simpler.
- Inner-edge agreement in the photometric confidence: it measures the edge sampler. The centre covariance
  ranks errors beyond 1 px at AUC 0.999 against 0.90. Labels are verification's job.
- Pool all candidates' tiers into one merge: wide priors bring double-size and inner-as-outer fits into one
  labelling. Joining finished results keeps each candidate's gates.
- Truncate the outer estimate's scan at the border instead of dropping the ray: of 3,551 complete rings
  within 20 px of the border in rendered views, the refit at the true centre fails for 4.
- Drop the local support of refits ([ADR-026](026-large-plain-ring-recall.md)) at the border: with a lens
  model it finds 186 instead of 97 of 193 test rings, but the rule keeps refits off the neighbouring ring.

**Consequences.**

- A returned adaptive result can mix markers from several candidates.
- The join judges reportability before the photometric stage, which constrains the candidates adaptive may
  add (ALGO-043).
- **Remaining losses.** Before decision 6, 98 of the plate's 10,161 expected rings were missed: 60 are
  reported at `min_confidence = 0`, 38 were not detected, 19 of them at the border.
- **Border rings are as good as their surroundings, not better.** In sharp views none is beyond
  1 px. In the hardest synthetic scenes (blur, noise) 3.0 % of the gained ones are beyond 1 px, against 2.1 % of
  those reported there before. What is still missed with a strong lens is ALGO-037.
