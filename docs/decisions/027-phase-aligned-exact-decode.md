# ADR-027: Phase-aligned sampling, exact matching, rotation-checked votes

**Context.** With a fixed sampling grid, both polarities and distance, margin and confidence gates, 26.9
% of accepted decodes on 86 real tiles and 42.6 % on a synthetic sweep contradict their cell. The
largest share comes from sub-sector phase: at an offset of 0.4–0.5 sector every sample straddles two
printed sectors, and 89 % of the decodes accepted there are wrong. The gates cannot help: 99.9 % of all
16-bit words lie within one bit of a base codeword.

**Decision.**

1. **Estimate the phase first.** Sample the band densely and keep the sub-sector phase whose 16 sector
   means vary the most. The decode reports a continuous rotation (whole sectors plus phase).
2. **Dark on light only.** Every decode that took the complement word was wrong (508 on real tiles).
3. **Exact match against the target's own codewords.** No distance, margin or confidence gates.
4. **Votes are checked against rotation** (`pipeline/anchor/`). A decode votes for a placement only when
   its rotation is within 0.5 sector of the one the homography and the fitted ellipse predict there. The
   expected number of placements that `v` of `n` decodes agree on by chance must be ≤ 1e-3:

   `C(n, v) · (p_t^v + (R − 1) · p_o^v) · n_coded^(1 − v)`

   `R` is the number of orientation-preserving symmetries, `n_coded` the number of cells a misread can name.
   One vote is always chance.

The constants round up what was measured. Correct decodes deviate at most 0.31 sector on real tiles (4141
decodes) and 0.58 on the sweep (99.96 % of 7444 within 0.5). Misreads agree with the true symmetry's
prediction 39 % of the time on the sweep (274 misreads) and 7 / 13 on real tiles, so `p_t` = 0.6; with any
one other symmetry at most 5.5 % and 1 / 13, so `p_o` = 0.1.

Fully coded boards need 3 agreeing votes for up to 9 decodes; from 611 cells, 2 of 2 are enough. Sparse
boards: [ADR-030](030-sparse-coded-targets.md).

Result: contradicting decodes 0.31 % on real tiles and 3.55 % on the sweep, correct decodes per ring 0.59 →
0.89 and 0.39 → 0.54, and no wrong ID in the final output of either set.

**Rejected.**

- Sample other radii: only the band centre 27.5 % wrong, three rings inside the band 27.4 %.
- Soft-decision matched filter: 3974 correct / 6 wrong on real tiles, but its threshold is tuned on that data
  and depends on noise (synthetic 2.0 % wrong, 5.1 % at noise 6). Exact matching needs no threshold.
- Distance-0 gate for votes only, on the fixed grid: 11.7 % of those decodes are still wrong.
- A sparser codebook: minimum distance 3 leaves about 108 words, distance 4 about 47; too few for a 203-cell
  board.

**Consequences.**

- Views at the limit (outer radius 8 px, noise 6) can lose their anchor: few words read exactly.
- A new capture mode with inverted rings needs an explicit polarity setting, never a fallback.
