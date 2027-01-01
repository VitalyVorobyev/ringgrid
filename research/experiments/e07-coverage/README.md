# e07: Which observations does a calibration need, and which does ringgrid miss?

Claim: C5
Status: diagnostic
Commit: 408f6677

## Question

C3 (steep tilt) and C4 (small or blurred views) would add observations. Are they worth anything to the calibrated rays? And which visible markers does ringgrid miss today?

## Method

- `coverage.py`: exact points plus white noise of 0.01 px RMS, no images, no bias. Camera and strong lens of [e05](../e05-hidden-bias/README.md), a 12 mm grid larger than the image,
  12 views, tilt up to 45°, markers up to 20 px from the image edge. Each arm changes one thing. 60 repetitions; the poses of a repetition are shared by all arms, and in the tilt arms
  only the tilt is scaled. A *fragment* shows a window of a quarter of the image width and height.
- `missed.py`: the stored detections of [e06](../e06-image-calibration/README.md), sharp images, 192 views per lens, against all markers that are completely in the image. Joint fit with the calibrated lens.

## Result: what the calibration needs

Ratio: geometric mean of the ray error against the base in the same repetition, with a 95 % bootstrap interval. Ray errors are medians in px.

| Arm | Points | Ray error RMS | p95 | Ratio to base |
|---|---:|---:|---:|---:|
| base | 7642 | 0.0007 | 0.0012 | 1.00 [1.00, 1.00] |
| tilt up to 15 | 7034 | 0.0048 | 0.0068 | 4.87 [3.95, 6.05] |
| tilt up to 30 | 7302 | 0.0012 | 0.0019 | 1.59 [1.36, 1.85] |
| tilt up to 55 | 7894 | 0.0007 | 0.0011 | 0.88 [0.79, 0.99] |
| tilt up to 65 | 8090 | 0.0006 | 0.0010 | 0.74 [0.65, 0.84] |
| 6 views | 3777 | 0.0013 | 0.0021 | 1.70 [1.38, 2.13] |
| 9 views | 5677 | 0.0010 | 0.0015 | 1.20 [1.03, 1.40] |
| 18 views | 11496 | 0.0006 | 0.0010 | 0.75 [0.65, 0.87] |
| 24 views | 15171 | 0.0006 | 0.0009 | 0.71 [0.60, 0.85] |
| no markers within 50 px of the edge | 6806 | 0.0008 | 0.0015 | 1.21 [1.08, 1.36] |
| no markers within 100 px of the edge | 5480 | 0.0013 | 0.0021 | 1.65 [1.38, 1.99] |
| no markers within 200 px of the edge | 3162 | 0.0047 | 0.0087 | 5.88 [4.67, 7.38] |
| 4 of 12 views are fragments | 5240 | 0.0011 | 0.0017 | 1.49 [1.27, 1.75] |
| 8 of 12 views are fragments | 2886 | 0.0018 | 0.0029 | 2.30 [1.85, 2.85] |
| the same 4 views lost | 5053 | 0.0011 | 0.0018 | 1.48 [1.27, 1.74] |
| the same 8 views lost | 2558 | 0.0018 | 0.0029 | 2.29 [1.81, 2.89] |

- **Fragments add nothing.** Calibrating with 4 or 8 fragment views is as good as throwing the same views away (1.49 and 1.48; 2.30 and 2.29).
- **The image edge counts.** Without the outer 100 px the error is 1.65 times, without the outer 200 px 5.9 times as large.
- **Tilt helps with diminishing returns.** 45° instead of 15° is a factor of 4.9; 65° instead of 45° takes off another quarter.
- All of this is random error of about 0.001 px. The hidden errors of e06 are 0.002 to 0.11 px, so they matter more than any of these choices.

## Result: what ringgrid misses

Share of visible markers found, by the distance of the ring from the image edge and its short diameter:

| Distance, px | mild: 22–28 px | 28–36 px | over 36 px | strong: 22–28 px | 28–36 px | over 36 px |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 0 % | 9 % | 53 % | 0 % | 9 % | 43 % |
| 5–10 | 1 % | 12 % | 53 % | 0 % | 8 % | 52 % |
| 10–20 | 13 % | 40 % | 64 % | 5 % | 31 % | 56 % |
| 20–50 | 72 % | 85 % | 84 % | 23 % | 58 % | 64 % |
| 50–100 | 93 % | 99 % | 97 % | 58 % | 84 % | 84 % |
| 100–200 | 96 % | 100 % | 99 % | 90 % | 99 % | 98 % |
| over 200 | 99 % | 100 % | 100 % | 99 % | 100 % | 100 % |

- **More than 100 px from the edge nearly everything is found; near the edge most rings are missed**, although they are complete and sharp.
- Rings with a short diameter below 22 px are mostly missed as well, because e06 told the detector to look for 22 to 64 px. That is the smaller part: with the true lens, on 8 views per lens, a range of
  14 to 64 px finds 86 instead of 82 % (mild) and 75 instead of 71 % (strong), and 10 to 80 px only 78 and 66 %. No wrong position in any of them (`size_range.py`).

## Limits

- One camera and lens for the calibration part. White noise only, all markers of equal weight, and the lens model of the calibration is the true one.
- A fragment here still has at least 8 markers and its exact identity. Fragments may matter when there are no full views at all.
- The cause of the misses at the edge is not shown here. A known one is that the outer-edge search drops every ray whose window leaves the image.

## Reproduce

Each takes under a minute. `missed.py` needs the detections of e06; `size_range.py` renders its views.

```sh
.venv/bin/python research/experiments/e07-coverage/coverage.py
.venv/bin/python research/experiments/e07-coverage/missed.py
.venv/bin/python research/experiments/e07-coverage/size_range.py
```
