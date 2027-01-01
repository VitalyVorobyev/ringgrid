# E02: which stage loses the placement

    Claim: C3, C4
    Status: diagnostic
    Commit: 732a2fe8, radsym 9d42db8

## Question

When a tilted, blurred or cropped board is not placed, which stage of the detector lost it: the search for centres, the
first outline, the reading of the code, or the placement itself?

## Method

An instrumented copy of the detector replaces the output of one stage, or of a combination, by the truth, and the rest
runs unchanged. 28 arms run on the same images: six conditions, six random draws, each as a full board and as a crop of 5.2
marker diameters. Everything runs twice, with 7 x 7 and 11 x 11 samples per pixel. Definitions: [protocol.md](protocol.md).

## Result

Correct absolute placements out of six draws, 7 x 7 samples:

| Full board | 0°, D 32 | 0°, D 20 | 35°, D 20 | blur, D 20 | 55°, D 32 | 65°, D 32 |
|---|--:|--:|--:|--:|--:|--:|
| Baseline | 6 | 6 | 5 | 2 | 0 | 0 |
| Known tilt in the voting | 6 | 6 | 5 | 2 | 6 | 0 |
| True contour in the outline search | 6 | 6 | 4 | 1 | 6 | 0 |
| Both | 6 | 6 | 4 | 1 | 6 | 6 |
| Exact starts | 6 | 6 | 5 | 2 | 6 | 3 |
| Exact starts, true contour | 6 | 6 | 4 | 1 | 6 | 6 |
| Exact starts, one global ellipse | 6 | 6 | 6 | 1 | 6 | 6 |

| Crop | 0°, D 32 | 0°, D 20 | 35°, D 20 | blur, D 20 | 55°, D 32 | 65°, D 32 |
|---|--:|--:|--:|--:|--:|--:|
| Baseline | 6 | 5 | 0 | 0 | 0 | 0 |
| Correct word and orientation | 6 | 6 | 6 | 6 | 0 | 0 |

- **Strong tilt (C3).** At 65° on the full board neither the known tilt nor the true contour gives a placement; together
  they give 6 of 6. Exact starts with the contour, or with one global ellipse, also give 6 of 6: position and shape of the
  first outline interact. No combination tried places more than 3 of 6 crops at 65°.
- **Small field (C4).** Correct reading raises the crops from 11 to 24: 35° from 0 to 6, blur from 0 to 6, D 20 from 5 to 6.
  It does nothing at 55° and 65°.

All arms: [7 x 7](summary7.csv), [11 x 11](summary11.csv). Discussion: [details.md](details.md).

![Placements by arm and condition](placements.png)

## Limits

- The 36 views are six random draws (word order, noise, offset) reused over six conditions, not 36 independent trials. Read
  the results per condition.
- The true contour is an intervention, not an upper bound: it bypasses filters and loses placements that the baseline has.
- Changing the integration from 7 x 7 to 11 x 11 alone moves some arms by 2 to 3 views of 36.
- The arms use the truth. They show where information is lost, not what an algorithm can recover.
- Synthetic images, one board, known scale. The rate of rare errors was not estimated.

## Reproduce

Needs a radsym checkout next to ringgrid that contains commit 9d42db8 (branch `ellipses`).

```sh
cd research/experiments/e02-stage-substitution
../../../.venv/bin/python build.py      # exports both commits to tools/out/ and builds three detectors
../../../.venv/bin/python run.py 7      # or 11; --smoke for one view
../../../.venv/bin/python report.py     # needs both runs; rewrites summary7.csv and summary11.csv
../../../.venv/bin/python plot.py
../../../.venv/bin/python -m pytest -q .
```

Rebuilt and rerun in full on 2027-01-01 after the move, both integrations: the per-frame records came out identical to the
original ones. Run times: under a minute each.
