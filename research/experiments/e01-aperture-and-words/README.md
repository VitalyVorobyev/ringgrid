# E01: window shape and choice of words

    Claim: background
    Status: diagnostic
    Commit: 732a2fe8

## Question

A frame that shows only part of a coded board is useful only if enough IDs can be read to place the markers. Does it help
to replace the arc windows of the code by round windows of equal area, to choose words that stay readable under blur, or
both? What does it cost in centre accuracy?

## Method

A paired 2 x 2 trial on synthetic images: arcs or windows, and the first 42 words or 42 words selected by predicted optical
contrast. Eight conditions, 32 repetitions, five fields of view (crops of 3.8 to 6.1 marker diameters, and the full board).
The four arms share the cell order, noise and crop offsets. A frame counts as a success when the detector finds the
absolute placement, with at least one correct point, no wrong ID and no extra point. RMS is taken over the points that all
four arms have in common. Protocol, controls and the full tables: [details.md](details.md).

## Result

At 5.2 diameters, 135 of 256 frames are placed with the original design, 186 with windows, 201 with selected words and 225
with both (+35 percentage points, bootstrap interval 29 to 41).

![Successful frames by condition and field of view](results/factor.png)

The cost is accuracy. RMS centre error on the full board:

| Condition | Original, px | Words only | Windows only | Both |
|---|---:|---:|---:|---:|
| Display, sharp | 0.0081 | −0.1 % | +3.7 % | +4.2 % |
| Display, gray | 0.0160 | +9.6 % | +4.8 % | +15.2 % |
| Display, RGB | 0.0349 | +1.8 % | +0.2 % | +2.9 % |
| Display, binary | 0.0387 | +0.9 % | −3.5 % | −2.3 % |
| Display, defocused | 0.0236 | +25.4 % | +6.0 % | +35.4 % |
| Print, 0° | 0.0159 | +6.1 % | +0.2 % | +12.3 % |
| Print, 35° | 0.0201 | +25.5 % | +1.0 % | +33.6 % |
| Print, 35°, D = 32 | 0.0262 | +21.4 % | +4.4 % | +30.6 % |
| Pooled | 0.0243 | +10.0 % | +0.8 % | +13.6 % |

The pooled +14 % hides +31 to +35 % at 35° and under defocus. Most of it comes from the word selection, not from the
windows. Selecting words under two extra constraints (small
first harmonic, larger distance between words) lowers the RMS by a third against plain selection, and gives up much of the
gain in placement.

## Limits

- Not an independent confirmation: the window shape and the selection rule came from earlier trials under similar
  conditions.
- The eight conditions have equal weight; this is not how often they occur in use. The intervals hold for these words and
  scenes only and are not corrected for multiple comparisons.
- No wrong final ID in 9200 detector calls, but the calls share scenes and crops: this does not bound the rate of rare
  errors. Selected words also gave more wrong local readings (36 against 7 at 5.2 diameters).
- Simulation only. The effect on a calibration was not measured.

## Reproduce

```sh
bash research/experiments/e01-aperture-and-words/factorial.sh --smoke   # about a minute, writes to tools/out/
bash research/experiments/e01-aperture-and-words/factorial.sh           # everything, about five minutes, rewrites results/
```

Rerun in full on 2027-01-01 after the move: every table in `results/` came out identical to the original one.
