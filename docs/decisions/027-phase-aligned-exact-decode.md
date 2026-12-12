# ADR-027: Phase-Aligned Sampling, Exact Matching and Rotation-Checked Anchor Votes

- **Status:** accepted
- **Author role:** algorithm-engineer
- **Related:** [ADR-023](023-grid-first-finalize.md),
  [ADR-024](024-fail-closed-finalize.md) (anchor vote),
  [ADR-030](030-sparse-coded-targets.md#detection) (vote table for sparse
  boards)

## Context

Raw decodes that contradict the lattice cell they sit on are the decoder's
doing, not only blur. Measured with a decoder that samples sectors on a fixed
parametric grid from θ = 0, accepts either polarity and gates on distance,
margin and confidence: 26.9 % (981 / 3653) of accepted decodes on the 86
trusted rtv3d tiles and 42.6 % (3754 / 8810) on a synthetic sweep of the real
board (`tests/support/blur_scene.rs`: blur σ 0.5–3 px, outer radius 8–20 px,
tilt 0/35/55°, noise 2/6 grey levels, random roll; 180 images) contradict
their cell. Ranked by share of the wrong decodes:

1. **Sub-sector phase.** Cyclic matching absorbs only whole sectors. At an
   offset of 0.4–0.5 sector between the sampling grid and the printed sectors
   every sampled sector straddles two printed ones: 89 % of the accepted
   decodes there are wrong (rtv3d), 94 % on the synthetic sweep, against
   6.3 % / 24 % at offsets below 0.1.
2. **Polarity fallback.** Every decode that took the complement word was wrong
   (508 on rtv3d, 1818 of 1820 synthetic). 4240 of the 14 288 rotated base
   codewords have a complement that is itself a rotated codeword.
3. **Gates that cannot reject.** With minimum cyclic distance 2, 99.9 % of all
   16-bit words lie within one bit of a base codeword; accepted decodes are
   only ever distance 0 / margin 2 (21.9 % wrong) or distance 1 / margin 1
   (89.9 % wrong), so distance, margin and confidence gates never reject.
4. Blur and noise flip isolated sectors (19.9 % per-bit error on isolated
   white sectors against 5.1 % on runs of four or more).
5. Outer fits on the wrong edge (3 % of the wrong decodes).

## Decision

1. **Phase-aligned sampling** (`marker/decode.rs`). Sample `16 ×
   samples_per_sector` points (default 8 per sector), each averaged over the
   radial rings; for each of the `samples_per_sector` sub-sector phases average
   the central half of every sector and keep the phase whose 16 means vary the
   most, smoothed over neighbouring phases (the middle of the plateau). The
   decode reports a continuous rotation, `DecodeMetrics::rotation` (whole
   sectors + phase).
2. **Normal polarity only.** Targets are printed dark on light; no capture mode
   in the library produces inverted rings.
3. **Exact match against the target's own codewords.** The word is matched
   against the codewords of the target's cells (`TargetCodes`) and accepted
   only at distance 0. The fraction of 16-bit words that match exactly is
   21.8 % for the whole base profile and 5.0 % for the 203-cell default board.
   There are no distance, margin or confidence gates; `DecodeMetrics` reports
   `observed_word`, `best_id` and `rotation`.
4. **Rotation-checked anchor votes** (`pipeline/anchor/`). For each decoded,
   labelled ring and each lattice symmetry `g`, the code rotation the board
   predicts at that ring follows from the labelled patch's homography (its
   local linear map at the ring, composed with `g` in millimetres) and the
   ring's fitted ellipse. A decode votes for `g`'s translation only when its
   rotation agrees within `ROTATION_TOL_SECTORS = 0.5`. The chance model is
   `C(n, v) · (p_t^v + (R − 1) · p_o^v) · n_coded^(1 − v)` with
   `p_t = P_ROTATION_AGREES_TRUE = 0.6`, `p_o = P_ROTATION_AGREES_OTHER = 0.1`
   and `MAX_CHANCE_WINNER = 1e-3`; `n_coded` counts the cells a misread can
   name (every cell on a fully coded board).

Measured against the true homography: correct decodes deviate from the
predicted rotation by at most 0.31 sector on rtv3d (4141 decodes; 99 % within
0.15) and 0.58 on the synthetic sweep (99.96 % of 7444 within 0.5). Misreads
agree with the true symmetry's prediction 39 % of the time (synthetic, 274
misreads; rtv3d 7 / 13) — they are mostly a few flipped bits read at the true
rotation — and with any one other symmetry at most 5.5 % (rtv3d 1 / 13). The
constants round both up.

Minimum agreeing votes for `n` decoded labelled rings, fully coded hex boards
(rect boards cut at the same sizes):

| cells | n = 2 | n = 3 | n = 4–9 |
|---|---|---|---|
| 152, 203, 363 | none | 3 | 3 |
| 611, 893 | 2 | 3 | 3 |
| 1239 | 2 | 2 | 3 |

## Evidence

Raw decodes against the same truth (rtv3d: anchored final homography on 86
trusted tiles; synthetic: ground truth), fixed-grid decoder with gates →
this decoder:

| | rtv3d | synthetic |
|---|---|---|
| contradicting / accepted | 26.9 % → **0.31 %** (13 / 4154) | 42.6 % → **3.55 %** (274 / 7718) |
| correct decodes / rings at a cell | 0.59 → **0.89** | 0.39 → **0.54** |

Synthetic wrong decodes of this decoder by blur σ 0.5 / 1 / 1.5 / 2 px:
0.9 / 4.0 / 8.3 / 5.8 %; by outer radius 8 / 12 / 20 px: 12.0 / 4.5 / 0.4 %.
Final output scored against the same truth: 0 wrong IDs on the 86 rtv3d tiles
and the 180 synthetic images. On the target matrix, rect coded reaches
`decoded_fraction` 1.000 and hex Extended 0.994 (`ext_decoded_rate` 0.979).

Unit tests pin each part: a marker decodes at every sub-sector offset 0…0.5
with the right continuous rotation, an inverted band never decodes as its own
ID, a profile codeword no cell carries is rejected, the predicted rotation of a
similarity is exact, every relative lattice rotation anchors, two correct
decodes anchor a 650-cell board but not the 203-cell one, and two misreads
agreeing on one wrong placement do not anchor when their rotation disagrees.

### Alternatives rejected

- **Sampling the band off its radius** (only the band centre: 27.5 % wrong;
  three rings inside the band: 27.4 %).
- **Soft-decision matched filter** (correlate the 16 sector means with each
  codeword's blurred ±1 pattern, accept on a correlation margin): on rtv3d,
  phase-aligned, margin ≥ 0.08 gives 3974 correct / 6 wrong, but the threshold
  is tuned on the same data and noise-dependent (synthetic 2.0 % wrong, 5.1 %
  at noise 6); exact matching needs no threshold.
- **A distance-0 gate for anchor votes only**: 11.7 % of the normal-polarity
  distance-0 decodes are still wrong on rtv3d with the fixed grid.
- **A sparser codebook**: 16 rotation-invariant sectors leave 4080 usable
  necklaces; a greedy cyclic code with minimum distance 3 holds about 108
  words (55 complement-safe), distance 4 about 47 — too few for a 203-cell
  board.

## Consequences

- A ring read correctly (or left undecoded) keeps its original fit; when that
  fit has no inner ellipse it has no corrected centre, and completion's refit
  of contract-dropped cells (ADR-026) is what recovers it.
- Views at the limit (outer radius 8 px, noise 6) can lose their anchor: the
  exact decoder reads few words there.
- ID correction (fallback only): every decode is exact, so decoded markers are
  always strong seeds; `seed_min_confidence` gates markers carrying an ID
  without their own decode by their marker confidence.

## Affected Modules

`marker/{decode,codec}.rs`, `pipeline/anchor/`, `detector/id_correction/`.
