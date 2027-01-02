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
6. **Coded boards complete the image border last.** Completion proper needs its whole edge sampler inside the
   image. A last sweep tries the remaining cells whose ring is completely visible, in image pixels. Here a fit
   can be 2–3 px off without showing it, so a refit must pass the test of decision 5 at 0.7 px, and is
   dropped with fewer than eight neighbours to ask. On half of the rtv3d tiles 1 px let 2 of 77 refits
   through that were more than 1 px from their photometric centres, 0.7 px none of 66 (other half: none of 58).

**Rejected.**

- Verify before and after the photometric stage and keep a marker that passes either: two verdicts per
  marker; one check on the best centres is stricter and simpler.
- Inner-edge agreement in the photometric confidence: it measures the edge sampler. The centre covariance
  ranks errors beyond 1 px at AUC 0.999 against 0.90. Labels are verification's job.
- Pool all candidates' tiers into one merge: wide priors bring double-size and inner-as-outer fits into one
  labelling. Joining finished results keeps each candidate's gates.
- Truncate the outer estimate's scan at the border instead of dropping the ray: of 3,551 complete rings
  within 20 px of the border in rendered views, the refit at the true centre fails for 4.
- Try border cells together with the others, unconfirmed: on rtv3d 17 of 280 gained rings were more than 1 px
  from their photometric centres. Each refit shifts the seeds of the next ones, so this also exchanged
  hundreds of interior refits on blurred scenes.

**Consequences.**

- A returned adaptive result can mix markers from several candidates.
- The join judges reportability before the photometric stage, which constrains the candidates adaptive may
  add (ALGO-043).
- **Remaining losses.** 98 of the plate's 10,161 expected rings are missed; 60 of them are reported at
  `min_confidence = 0` and 38 are not detected (19 at the border). The two rings missing from
  `sharp_oblique` in `tests/plain_large_ring_recall.rs`, cells [0, 8] and [-2, 9], are at the border too:
  nothing can confirm a border refit on a plain board (ALGO-037).
- **Border rings with a lens model** (720 rendered views): recall within 20 px of the border rises from
  0.61 to 0.95 (mild lens) and from 0.41 to 0.93 (strong), no centre beyond 1 px.
- **Without a lens model** border refits can tilt the homography of a strongly distorted view, and correct
  rings on the other side then fail verification (test image: up to 5 of 117). Over 175 such views the
  rings still increase slightly.
