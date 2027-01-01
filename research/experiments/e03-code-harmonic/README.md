# E03: does the code word move the centre?

    Claim: background
    Status: diagnostic
    Commit: 732a2fe8

## Question

The code makes a ring asymmetric. Does its first angular harmonic H₁ shift the measured centre? Could words with H₁ = 0, or
a correction by H₁, remove the shift?

## Method

1. **Theorem** (settled): which binary words of 16 sectors have H₁ = 0. Proof in [theorem.md](theorem.md), and an
   enumeration of all 65 536 words in the [test](test_code_harmonic.py).
2. **Simplified fit:** one linear least-squares step on an isolated marker without noise, for all 893 words.
3. **Shipped detector** (diagnostic): two boards of 42 words, paired so that the number of light sectors and of transitions
   agrees in every cell, while the mean |H₁| is 0.041 and 0.212. Six views per condition, the same noise in each pair, errors
   on the cells found in both.

## Result

**Theorem.** H₁ = 0 if and only if opposite sectors are equal. There are 256 such words, and none can tell a marker from
the same marker turned by 180°. An exactly balanced single-track code therefore loses its local orientation.

**Centres.** Share of the error energy explained by one gain times H₁, at 0°, D = 20 px, σ = 1.6 px:

| | Explained | RMS, small H₁ | RMS, large H₁ |
|---|---:|---:|---:|
| Simplified fit ([data](results/linear_response.csv)) | 99.9 % | | |
| Detector, `projective_center`, 5 x 5 samples | 2.8 % | 0.0150 px | 0.0187 px |
| The same, 9 x 9 samples, two views | 0.9 % | 0.0133 px | 0.0169 px |
| Detector, `photometric`, 5 x 5 samples | 0.2 % | 0.0122 px | 0.0122 px |
| The same, 9 x 9 samples, two views | 1.6 % | 0.0114 px | 0.0116 px |

The linear law does not carry over to the detector, whose fit samples on the paper side of the edges, removes an
illumination gradient and rejects pairs. Which of these matters most was not separated. The largest shares over all
[conditions](results/paired.csv) are 12.8 % (D = 32, 35°, σ = 2.4) and 13.7 % (D = 20, 35°, σ = 1.6, 9 x 9 samples, 34 points).
A correction of the centre by this one number is not justified.

## Limits

- The explained share is fitted and evaluated on the same data, so it is optimistic.
- The two word sets differ in other harmonics too. A difference of RMS between them is not an effect of H₁ alone.
- Only cells found in both boards count, which favours easy cells. At D = 20, 35°, σ = 1.6 the board with large H₁ was placed
  in none of six views with 5 x 5 samples and in one of two with 9 x 9. The first case has no row in the table.
- The 9 x 9 runs repeat the first two views. They check sensitivity, not convergence.
- Synthetic images, one board; the photometric template knows the code.

## Reproduce

```sh
cd research/experiments/e03-code-harmonic
../../../.venv/bin/python -m pytest -q .        # theorem and controls, seconds
../../../.venv/bin/python linear_response.py    # seconds
../../../.venv/bin/python paired.py             # under a minute; --smoke for one view
```

Rerun on 2027-01-01 after the move: both tables came out identical to the original ones.
