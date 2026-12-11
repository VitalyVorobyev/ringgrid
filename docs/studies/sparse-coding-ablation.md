# Sparse-coding ablation: does a plain ring locate its centre better than a coded one?

For the user-facing question this study feeds, which `k` to print (capacity,
how much of the board must be in view to anchor, runtime), see
[sparse-coded-targets.md](sparse-coded-targets.md).

Step B0 of the sparse-coded-target investigation. The motivating claim is that
plain rings give better sub-pixel centre precision than coded rings. Earlier
comparisons varied ring size, blur, lattice and marker count together, so the
claim was never tested with only the marker kind varied. This study varies
only the marker kind. It is synthetic only (see *Limitations*).

## Method

Three arms on the same rect lattice (12 x 12 cells, pitch 14 mm), the same
image size, the same pose, blur and noise realisation. Reference geometry is
the default coded board's, scaled to the pitch: R = 4.8, r = 3.2, ring width
w = 1.152 mm, h = w/2 (draw diameter 10.75 mm < pitch 14 mm).

| arm | coding | marker radii (outer / inner) | ink edges |
|---|---|---|---|
| C  | `coded16`, w = 1.152 | R / r = 4.8 / 3.2 | r-h, r+h, R-h, R+h with the 16-sector code band between |
| P1 | `plain` | R+h / r-h = 5.376 / 2.624 | same hole edge and outer edge as C, gap inked in |
| P2 | `plain` | R / r = 4.8 / 3.2 | thin annulus |

Everything else is shared and fixed:

- Scene: `tools/gen_synth_target.py` (`Board`, `generate_one_sample`, imported,
  not copied). Per image the same RNG seed is used for all three arms, so
  homography, in-plane rotation, anisotropic-blur orientation, illumination
  gradient and the noise field are identical across arms. The one generator
  change is a new option `--board_span_mm` (default off, behaviour unchanged):
  without it the framing is derived from the marker draw radius and P2 (draw
  radius R) would be framed differently from C/P1 (R+h). The script pins it to
  the C/P1 value for all arms.
- Plain arms carry the origin-dot triad (dot radius 1.4 mm, as the existing
  `rect_plain_dots` case) and anchor absolutely; arm C is anchored by IDs and
  has no dots. In all 64 plain (condition x method) runs the detector
  reported `board_frame = absolute`.
- Scoring: centre error = detected centre - true image of the cell centre,
  with detections matched to ground-truth cells by position
  (`score_detect_target.match_by_center`, greedy nearest, gate 8 px) in all
  arms, so the scorer is identical for coded and plain. A matched marker is
  scored only if it is labelled (coded: has an ID; plain: has a lattice
  label) and labelled correctly (absolute frame: `grid_coord` equals the true
  (u, v); relative frame: under the best lattice rotation + translation; coded:
  ID equals the true ID). Wrongly labelled and unlabelled markers are counted
  and reported, not silently dropped.
- Sweep: nominal outer diameter 2R = 16, 24, 32, 48 px (sets px/mm; image side
  392 / 589 / 785 / 1177 px); the inked outer diameter of C and P1 is
  2(R+h) = 1.12 x nominal (17.9, 26.9, 35.8, 53.8), of P2 equals nominal. The
  `--marker-diameter` given to the detector is 2 x the spec's outer radius
  per arm (the existing convention). Blur sigma 0.5, 1, 2, 3 px (the
  generator's anisotropic Gaussian, axis ratio random in [0.5, 2] x). Noise
  sigma 0.01 of full scale (about 2.5 grey levels), illumination gradient 0.15
  (generator default). Pose `--tilt_strength` 0.3 ("frontal": median local
  scale anisotropy 1.01, max 1.04) and 3.0 ("tilted": median 1.17, max
  about 1.5 over the visible markers). 10 images per condition and arm,
  giving about 1440 markers per arm and condition (the counts are in the
  tables). Strength 4 was tried first and rejected: recall fell to about 50 %
  as far markers became tiny.
- Centre methods: `--refine projective-center` (default) and
  `--refine photometric`, run on the same image.
- Uncertainty: cluster bootstrap over images (1000 resamples). Per-arm RMS
  standard errors are bootstrap SEs. The paired comparison uses only cells
  scored in all three arms (same image, same cell), resamples images jointly
  for the three arms, and reports the RMS ratio with a 95 % percentile
  interval. Conditions with fewer than 300 commonly-scored markers get no
  ratio. The slice rows (`all`, `D=`, ...) are geometric means of per-condition
  ratios; their intervals treat conditions as independent and measure
  precision of that mean only, not generalisation beyond this grid.
- Not run: the saturated condition (gain ~2). The generator has no exposure
  gain/saturation knob and I did not add one. Trimmed: nothing else; the full
  grid (4 diameters x 4 blurs x 2 poses x 3 arms x 10 images x 2 methods)
  ran in about 3 minutes on a 12-core machine.

A fourth arm, S, added after ADR-030 landed sparse targets, is described and
reported in *Arm S: sparse boards* below; the three-arm sections are unchanged.

## Reproduce

```bash
cargo build --release -p ringgrid-cli --bin ringgrid-dev
.venv/bin/python tools/run_coding_ablation.py --out_dir tools/out/coding_ablation --n_images 10
# writes tools/out/coding_ablation/{results.json,tables.md} (tools/out/ is gitignored)
```

Per-image detections and images are deleted after scoring; the per-marker
errors are in each `records.json`. Measured on commit `52c68ae3` plus this
change; all numbers below are from that single run (seeds fixed, so it is
reproducible).

## Results

### Headline: geometric-mean RMS (px) over conditions

Geometric mean over the 26 conditions where all three arms have at least 300
commonly-scored markers, RMS on the common cells. Not a physical quantity (it
averages across diameters and blurs); use it only to rank arms.

| slice | method | C | P1 | P2 |
|---|---|---|---|---|
| all (26) | projective-center | 0.152 | 0.144 | 0.130 |
| all (26) | photometric | 0.059 | 0.056 | 0.056 |
| frontal (13) | projective-center | 0.107 | 0.103 | 0.099 |
| frontal (13) | photometric | 0.052 | 0.050 | 0.051 |
| tilted (13) | projective-center | 0.214 | 0.202 | 0.172 |
| tilted (13) | photometric | 0.067 | 0.064 | 0.062 |
| D >= 24, blur <= 1 (12) | projective-center | 0.099 | 0.098 | 0.092 |
| D >= 24, blur <= 1 (12) | photometric | 0.060 | 0.063 | 0.061 |
| blur >= 2 (10) | projective-center | 0.289 | 0.265 | 0.228 |
| blur >= 2 (10) | photometric | 0.053 | 0.045 | 0.045 |

Photometric / projective RMS (geometric mean over conditions, same images):
C 0.40, P1 0.43, P2 0.49.

Across the whole grid: 0 wrongly labelled markers and 0 false-positive
detections in any arm, method or condition. Coded identification failed
closed instead (see *Recall and failures*).

### Paired RMS ratios, aggregated

#### Geometric-mean RMS ratio over conditions, `projective-center`

| slice | C/P1 | C/P2 | P1/P2 | conditions (sig<1 / sig>1 for C/P1, C/P2) |
|---|---|---|---|---|
| all | 1.05 [1.04, 1.06]* | 1.16 [1.15, 1.17]* | 1.11 [1.10, 1.11]* | 26 (0/13, 3/21) |
| D=16 | 1.08 [1.06, 1.10]* | 1.16 [1.13, 1.18]* | 1.07 [1.05, 1.10]* | 4 (0/3, 0/3) |
| D=24 | 1.08 [1.06, 1.09]* | 1.21 [1.18, 1.24]* | 1.12 [1.11, 1.14]* | 6 (0/5, 0/6) |
| D=32 | 1.04 [1.03, 1.05]* | 1.17 [1.16, 1.19]* | 1.13 [1.12, 1.15]* | 8 (0/3, 1/6) |
| D=48 | 1.04 [1.02, 1.05]* | 1.12 [1.10, 1.14]* | 1.08 [1.07, 1.10]* | 8 (0/2, 2/6) |
| blur=0.5 | 1.02 [1.01, 1.03]* | 1.08 [1.07, 1.10]* | 1.06 [1.05, 1.08]* | 8 (0/3, 1/5) |
| blur=1.0 | 1.04 [1.03, 1.05]* | 1.12 [1.11, 1.14]* | 1.08 [1.07, 1.09]* | 8 (0/3, 2/6) |
| blur=2.0 | 1.07 [1.06, 1.09]* | 1.24 [1.22, 1.27]* | 1.16 [1.14, 1.17]* | 6 (0/4, 0/6) |
| blur=3.0 | 1.11 [1.08, 1.14]* | 1.30 [1.26, 1.35]* | 1.17 [1.15, 1.20]* | 4 (0/3, 0/4) |
| pose=frontal | 1.04 [1.03, 1.05]* | 1.08 [1.07, 1.10]* | 1.04 [1.03, 1.05]* | 13 (0/6, 3/8) |
| pose=tilted | 1.06 [1.05, 1.07]* | 1.25 [1.23, 1.27]* | 1.17 [1.16, 1.19]* | 13 (0/7, 0/13) |


#### Geometric-mean RMS ratio over conditions, `photometric`

| slice | C/P1 | C/P2 | P1/P2 | conditions (sig<1 / sig>1 for C/P1, C/P2) |
|---|---|---|---|---|
| all | 1.05 [1.04, 1.06]* | 1.06 [1.05, 1.07]* | 1.01 [1.00, 1.02]* | 26 (7/12, 8/14) |
| D=16 | 1.10 [1.06, 1.14]* | 1.00 [0.95, 1.04]  | 0.91 [0.89, 0.93]* | 4 (0/3, 2/2) |
| D=24 | 1.05 [1.04, 1.06]* | 1.06 [1.04, 1.08]* | 1.01 [0.99, 1.03]  | 6 (2/3, 1/4) |
| D=32 | 1.06 [1.05, 1.07]* | 1.17 [1.15, 1.18]* | 1.10 [1.08, 1.11]* | 8 (3/4, 1/5) |
| D=48 | 1.00 [0.99, 1.01]  | 0.98 [0.97, 1.00]* | 0.98 [0.96, 0.99]* | 8 (2/2, 4/3) |
| blur=0.5 | 1.01 [0.99, 1.04]  | 1.06 [1.03, 1.09]* | 1.04 [1.03, 1.06]* | 8 (2/2, 2/5) |
| blur=1.0 | 0.95 [0.95, 0.96]* | 0.92 [0.91, 0.94]* | 0.97 [0.96, 0.98]* | 8 (5/2, 5/1) |
| blur=2.0 | 1.11 [1.09, 1.12]* | 1.12 [1.10, 1.14]* | 1.01 [1.00, 1.03]  | 6 (0/4, 1/4) |
| blur=3.0 | 1.24 [1.22, 1.27]* | 1.26 [1.23, 1.30]* | 1.01 [0.99, 1.04]  | 4 (0/4, 0/4) |
| pose=frontal | 1.04 [1.04, 1.05]* | 1.02 [1.01, 1.03]* | 0.98 [0.97, 0.99]* | 13 (3/7, 5/5) |
| pose=tilted | 1.05 [1.04, 1.06]* | 1.09 [1.07, 1.11]* | 1.04 [1.03, 1.05]* | 13 (4/5, 3/9) |


### Per-condition tables

`n` is the scored-marker count per arm (C/P1/P2); `wrong` counts label errors (excluded from the RMS); ratios are RMS ratios on the cells all three arms scored, with a 95% cluster-bootstrap interval; `*` marks an interval excluding 1.

#### `projective-center`

| D (P1 inked) | blur | pose | n C/P1/P2 | detect recall C/P1/P2 | wrong C/P1/P2 | unlab C/P1/P2 | RMS C | RMS P1 | RMS P2 | C/P1 | C/P2 | P1/P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 (17.9) | 0.5 | frontal | 1418/1413/1432 | 0.98/0.98/0.99 | 0/0/0 | 0/0/0 | 0.069±0.001 | 0.067±0.001 | 0.072±0.001 | 1.04 [1.01, 1.07]* | 0.97 [0.93, 1.01]  | 0.93 [0.88, 0.98]* |
| 16 (17.9) | 1.0 | frontal | 1301/1342/1286 | 0.90/0.93/0.89 | 0/0/0 | 0/0/0 | 0.093±0.002 | 0.080±0.002 | 0.075±0.002 | 1.17 [1.12, 1.22]* | 1.26 [1.22, 1.30]* | 1.08 [1.04, 1.12]* |
| 16 | 2.0 | frontal | 131/1286/1266 | 0.75/0.89/0.88 | 0/0/0 | 948/0/0 | 0.179±0.086 | 0.154±0.003 | 0.163±0.003 | - | - | - |
| 16 | 3.0 | frontal | 0/1294/1138 | 0.67/0.90/0.79 | 0/0/0 | 960/0/0 | - | 0.277±0.005 | 0.292±0.006 | - | - | - |
| 24 (26.9) | 0.5 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.065±0.001 | 0.060±0.001 | 0.058±0.001 | 1.08 [1.05, 1.12]* | 1.13 [1.08, 1.19]* | 1.05 [1.02, 1.08]* |
| 24 (26.9) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.074±0.001 | 0.073±0.001 | 0.070±0.001 | 1.01 [0.99, 1.04]  | 1.05 [1.01, 1.10]* | 1.04 [0.99, 1.08]  |
| 24 (26.9) | 2.0 | frontal | 1235/1373/1422 | 0.95/0.95/0.99 | 0/0/0 | 130/0/0 | 0.194±0.002 | 0.167±0.003 | 0.149±0.002 | 1.16 [1.11, 1.21]* | 1.31 [1.26, 1.37]* | 1.13 [1.09, 1.17]* |
| 24 | 3.0 | frontal | 285/1404/1401 | 0.90/0.97/0.97 | 0/0/0 | 1007/0/0 | 0.281±0.092 | 0.259±0.005 | 0.254±0.004 | - | - | - |
| 32 (35.8) | 0.5 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.062±0.001 | 0.062±0.001 | 0.062±0.001 | 0.99 [0.98, 1.01]  | 1.00 [0.96, 1.04]  | 1.01 [0.96, 1.05]  |
| 32 (35.8) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.065±0.001 | 0.066±0.001 | 0.068±0.001 | 0.99 [0.97, 1.02]  | 0.95 [0.93, 0.98]* | 0.96 [0.92, 1.00]  |
| 32 (35.8) | 2.0 | frontal | 1437/1436/1436 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.178±0.003 | 0.171±0.003 | 0.150±0.003 | 1.04 [1.01, 1.07]* | 1.19 [1.14, 1.23]* | 1.14 [1.10, 1.18]* |
| 32 (35.8) | 3.0 | frontal | 1291/1404/1439 | 0.99/0.97/1.00 | 0/0/0 | 137/0/0 | 0.297±0.003 | 0.281±0.003 | 0.240±0.004 | 1.06 [1.04, 1.08]* | 1.23 [1.17, 1.28]* | 1.16 [1.10, 1.21]* |
| 48 (53.8) | 0.5 | frontal | 1439/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.057±0.001 | 0.058±0.001 | 0.063±0.000 | 1.00 [0.97, 1.02]  | 0.91 [0.88, 0.94]* | 0.91 [0.89, 0.95]* |
| 48 (53.8) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.065±0.001 | 0.065±0.001 | 0.068±0.001 | 1.01 [0.99, 1.03]  | 0.95 [0.93, 0.98]* | 0.94 [0.93, 0.96]* |
| 48 (53.8) | 2.0 | frontal | 1439/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.164±0.005 | 0.163±0.005 | 0.155±0.003 | 1.01 [0.97, 1.04]  | 1.05 [1.02, 1.09]* | 1.05 [1.01, 1.08]* |
| 48 (53.8) | 3.0 | frontal | 1437/1438/1437 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.313±0.007 | 0.310±0.004 | 0.263±0.005 | 1.01 [0.98, 1.04]  | 1.19 [1.13, 1.27]* | 1.18 [1.13, 1.24]* |
| 16 (17.9) | 0.5 | tilted | 1264/1307/1280 | 0.89/0.92/0.90 | 0/0/0 | 0/0/0 | 0.134±0.006 | 0.134±0.006 | 0.119±0.005 | 1.02 [1.00, 1.04]  | 1.16 [1.10, 1.20]* | 1.13 [1.09, 1.18]* |
| 16 (17.9) | 1.0 | tilted | 1126/1174/1188 | 0.79/0.83/0.84 | 0/0/0 | 0/0/0 | 0.151±0.010 | 0.140±0.009 | 0.121±0.007 | 1.08 [1.03, 1.13]* | 1.26 [1.20, 1.31]* | 1.17 [1.13, 1.21]* |
| 16 | 2.0 | tilted | 129/1070/1069 | 0.48/0.75/0.75 | 0/0/0 | 550/0/0 | 0.170±0.081 | 0.222±0.012 | 0.212±0.009 | - | - | - |
| 16 | 3.0 | tilted | 0/1055/847 | 0.42/0.75/0.60 | 0/0/0 | 596/0/0 | - | 0.377±0.013 | 0.403±0.015 | - | - | - |
| 24 (26.9) | 0.5 | tilted | 1297/1340/1326 | 0.91/0.94/0.93 | 0/0/0 | 0/0/0 | 0.145±0.015 | 0.149±0.016 | 0.129±0.012 | 1.02 [1.01, 1.04]* | 1.20 [1.14, 1.25]* | 1.17 [1.12, 1.21]* |
| 24 (26.9) | 1.0 | tilted | 1347/1359/1351 | 0.95/0.95/0.95 | 0/0/0 | 0/0/0 | 0.141±0.012 | 0.140±0.012 | 0.125±0.012 | 1.02 [1.00, 1.04]* | 1.16 [1.11, 1.21]* | 1.13 [1.10, 1.17]* |
| 24 (26.9) | 2.0 | tilted | 1186/1119/1150 | 0.84/0.79/0.81 | 0/0/0 | 0/0/0 | 0.303±0.017 | 0.263±0.012 | 0.212±0.010 | 1.16 [1.09, 1.22]* | 1.44 [1.31, 1.56]* | 1.24 [1.19, 1.30]* |
| 24 | 3.0 | tilted | 105/1129/1073 | 0.60/0.80/0.76 | 0/0/0 | 738/0/0 | 0.421±0.198 | 0.353±0.015 | 0.335±0.017 | - | - | - |
| 32 (35.8) | 0.5 | tilted | 1162/1161/1172 | 0.82/0.82/0.83 | 0/0/0 | 0/0/0 | 0.168±0.015 | 0.185±0.019 | 0.158±0.016 | 1.01 [0.99, 1.02]  | 1.20 [1.16, 1.23]* | 1.19 [1.15, 1.22]* |
| 32 (35.8) | 1.0 | tilted | 1218/1188/1213 | 0.86/0.84/0.86 | 0/0/0 | 0/0/0 | 0.165±0.018 | 0.173±0.021 | 0.147±0.016 | 1.02 [1.00, 1.04]  | 1.21 [1.16, 1.25]* | 1.19 [1.14, 1.22]* |
| 32 (35.8) | 2.0 | tilted | 1169/1203/1187 | 0.83/0.85/0.84 | 0/0/0 | 0/0/0 | 0.300±0.017 | 0.295±0.014 | 0.240±0.011 | 1.04 [0.98, 1.10]  | 1.28 [1.22, 1.35]* | 1.23 [1.18, 1.28]* |
| 32 (35.8) | 3.0 | tilted | 993/1006/1015 | 0.76/0.71/0.72 | 0/0/0 | 82/0/0 | 0.460±0.020 | 0.397±0.013 | 0.337±0.011 | 1.16 [1.10, 1.22]* | 1.41 [1.32, 1.51]* | 1.21 [1.16, 1.27]* |
| 48 (53.8) | 0.5 | tilted | 1090/1157/1204 | 0.76/0.81/0.84 | 0/0/0 | 0/0/0 | 0.145±0.014 | 0.155±0.018 | 0.135±0.013 | 1.01 [0.98, 1.03]  | 1.16 [1.09, 1.21]* | 1.15 [1.08, 1.22]* |
| 48 (53.8) | 1.0 | tilted | 970/994/1048 | 0.69/0.70/0.74 | 0/0/0 | 0/0/0 | 0.178±0.020 | 0.189±0.024 | 0.170±0.019 | 1.01 [0.99, 1.03]  | 1.17 [1.10, 1.21]* | 1.15 [1.09, 1.20]* |
| 48 (53.8) | 2.0 | tilted | 851/788/844 | 0.61/0.56/0.60 | 0/0/0 | 0/0/0 | 0.399±0.013 | 0.404±0.016 | 0.356±0.012 | 1.05 [1.01, 1.10]* | 1.23 [1.18, 1.28]* | 1.17 [1.14, 1.19]* |
| 48 (53.8) | 3.0 | tilted | 1051/1036/1085 | 0.74/0.73/0.76 | 0/0/0 | 0/0/0 | 0.524±0.027 | 0.446±0.015 | 0.377±0.017 | 1.22 [1.12, 1.33]* | 1.41 [1.30, 1.51]* | 1.15 [1.11, 1.20]* |


#### `photometric`

| D (P1 inked) | blur | pose | n C/P1/P2 | detect recall C/P1/P2 | wrong C/P1/P2 | unlab C/P1/P2 | RMS C | RMS P1 | RMS P2 | C/P1 | C/P2 | P1/P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 (17.9) | 0.5 | frontal | 1427/1422/1433 | 0.99/0.99/1.00 | 0/0/0 | 0/0/0 | 0.066±0.002 | 0.064±0.002 | 0.072±0.001 | 1.04 [1.01, 1.07]* | 0.92 [0.88, 0.96]* | 0.89 [0.83, 0.94]* |
| 16 (17.9) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.050±0.001 | 0.045±0.001 | 0.063±0.001 | 1.12 [1.09, 1.14]* | 0.80 [0.76, 0.84]* | 0.72 [0.68, 0.75]* |
| 16 | 2.0 | frontal | 143/1408/1321 | 0.76/0.98/0.92 | 0/0/0 | 948/0/0 | 0.069±0.033 | 0.077±0.012 | 0.138±0.011 | - | - | - |
| 16 | 3.0 | frontal | 0/1294/1138 | 0.67/0.90/0.79 | 0/0/0 | 960/0/0 | - | 0.277±0.005 | 0.292±0.006 | - | - | - |
| 24 (26.9) | 0.5 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.062±0.001 | 0.061±0.001 | 0.058±0.001 | 1.03 [1.01, 1.05]* | 1.08 [1.04, 1.13]* | 1.05 [1.01, 1.09]* |
| 24 (26.9) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.058±0.001 | 0.058±0.001 | 0.060±0.001 | 1.00 [0.98, 1.02]  | 0.97 [0.92, 1.00]  | 0.97 [0.93, 1.01]  |
| 24 (26.9) | 2.0 | frontal | 1296/1440/1440 | 0.99/1.00/1.00 | 0/0/0 | 130/0/0 | 0.070±0.002 | 0.061±0.001 | 0.064±0.001 | 1.15 [1.11, 1.18]* | 1.10 [1.05, 1.15]* | 0.96 [0.92, 1.00]  |
| 24 | 3.0 | frontal | 288/1422/1406 | 0.90/0.99/0.98 | 0/0/0 | 1007/0/0 | 0.078±0.026 | 0.173±0.031 | 0.233±0.012 | - | - | - |
| 32 (35.8) | 0.5 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.060±0.001 | 0.061±0.001 | 0.060±0.001 | 0.97 [0.96, 0.99]* | 0.99 [0.95, 1.04]  | 1.02 [0.98, 1.06]  |
| 32 (35.8) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.039±0.001 | 0.046±0.001 | 0.039±0.001 | 0.83 [0.82, 0.84]* | 1.00 [0.97, 1.02]  | 1.20 [1.17, 1.23]* |
| 32 (35.8) | 2.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.053±0.001 | 0.047±0.001 | 0.040±0.001 | 1.14 [1.12, 1.16]* | 1.35 [1.31, 1.39]* | 1.18 [1.14, 1.22]* |
| 32 (35.8) | 3.0 | frontal | 1295/1440/1440 | 0.99/1.00/1.00 | 0/0/0 | 137/0/0 | 0.069±0.002 | 0.051±0.001 | 0.044±0.001 | 1.36 [1.28, 1.44]* | 1.60 [1.49, 1.71]* | 1.18 [1.11, 1.24]* |
| 48 (53.8) | 0.5 | frontal | 1439/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.056±0.001 | 0.056±0.001 | 0.062±0.001 | 1.00 [0.97, 1.02]  | 0.91 [0.87, 0.94]* | 0.91 [0.88, 0.95]* |
| 48 (53.8) | 1.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.032±0.001 | 0.035±0.001 | 0.038±0.001 | 0.90 [0.88, 0.94]* | 0.83 [0.79, 0.86]* | 0.91 [0.87, 0.96]* |
| 48 (53.8) | 2.0 | frontal | 1439/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.035±0.001 | 0.035±0.000 | 0.038±0.001 | 0.98 [0.97, 1.00]  | 0.92 [0.89, 0.95]* | 0.93 [0.91, 0.96]* |
| 48 (53.8) | 3.0 | frontal | 1440/1440/1440 | 1.00/1.00/1.00 | 0/0/0 | 0/0/0 | 0.044±0.001 | 0.038±0.000 | 0.041±0.000 | 1.16 [1.12, 1.21]* | 1.07 [1.03, 1.10]* | 0.92 [0.89, 0.95]* |
| 16 (17.9) | 0.5 | tilted | 1287/1342/1310 | 0.90/0.94/0.92 | 0/0/0 | 0/0/0 | 0.128±0.011 | 0.119±0.005 | 0.111±0.004 | 1.10 [0.97, 1.29]  | 1.17 [1.02, 1.39]* | 1.07 [1.04, 1.11]* |
| 16 (17.9) | 1.0 | tilted | 1345/1350/1350 | 0.95/0.95/0.95 | 0/0/0 | 0/0/0 | 0.075±0.002 | 0.064±0.001 | 0.065±0.001 | 1.14 [1.13, 1.15]* | 1.15 [1.11, 1.17]* | 1.01 [0.98, 1.03]  |
| 16 | 2.0 | tilted | 141/1189/1120 | 0.48/0.83/0.79 | 0/0/0 | 550/0/0 | 0.090±0.043 | 0.143±0.011 | 0.163±0.010 | - | - | - |
| 16 | 3.0 | tilted | 0/1077/847 | 0.42/0.77/0.60 | 0/0/0 | 596/0/0 | - | 0.369±0.011 | 0.403±0.015 | - | - | - |
| 24 (26.9) | 0.5 | tilted | 1300/1340/1326 | 0.92/0.94/0.93 | 0/0/0 | 0/0/0 | 0.126±0.012 | 0.138±0.014 | 0.123±0.011 | 0.96 [0.94, 0.98]* | 1.09 [1.04, 1.14]* | 1.14 [1.09, 1.17]* |
| 24 (26.9) | 1.0 | tilted | 1361/1368/1369 | 0.96/0.96/0.96 | 0/0/0 | 0/0/0 | 0.049±0.001 | 0.051±0.001 | 0.052±0.001 | 0.95 [0.94, 0.96]* | 0.94 [0.92, 0.96]* | 0.99 [0.96, 1.02]  |
| 24 (26.9) | 2.0 | tilted | 1295/1255/1259 | 0.92/0.89/0.89 | 0/0/0 | 0/0/0 | 0.077±0.005 | 0.060±0.004 | 0.061±0.003 | 1.27 [1.23, 1.30]* | 1.23 [1.16, 1.30]* | 0.97 [0.92, 1.01]  |
| 24 | 3.0 | tilted | 114/1207/1119 | 0.60/0.86/0.79 | 0/0/0 | 738/0/0 | 0.223±0.105 | 0.219±0.012 | 0.262±0.019 | - | - | - |
| 32 (35.8) | 0.5 | tilted | 1170/1161/1172 | 0.83/0.82/0.83 | 0/0/0 | 0/0/0 | 0.153±0.013 | 0.171±0.017 | 0.148±0.015 | 1.01 [0.99, 1.03]  | 1.18 [1.13, 1.23]* | 1.18 [1.14, 1.21]* |
| 32 (35.8) | 1.0 | tilted | 1242/1189/1220 | 0.88/0.84/0.86 | 0/0/0 | 0/0/0 | 0.041±0.001 | 0.044±0.001 | 0.042±0.001 | 0.89 [0.87, 0.90]* | 0.94 [0.90, 0.97]* | 1.06 [1.01, 1.11]* |
| 32 (35.8) | 2.0 | tilted | 1211/1252/1221 | 0.86/0.89/0.87 | 0/0/0 | 0/0/0 | 0.054±0.001 | 0.046±0.001 | 0.046±0.001 | 1.15 [1.13, 1.17]* | 1.15 [1.10, 1.20]* | 1.00 [0.95, 1.05]  |
| 32 (35.8) | 3.0 | tilted | 1068/1104/1078 | 0.82/0.78/0.76 | 0/0/0 | 82/0/0 | 0.101±0.026 | 0.071±0.014 | 0.092±0.017 | 1.27 [1.23, 1.35]* | 1.25 [1.19, 1.32]* | 0.99 [0.94, 1.01]  |
| 48 (53.8) | 0.5 | tilted | 1099/1157/1204 | 0.77/0.81/0.84 | 0/0/0 | 0/0/0 | 0.140±0.014 | 0.146±0.017 | 0.129±0.013 | 1.02 [0.99, 1.05]  | 1.16 [1.09, 1.23]* | 1.14 [1.07, 1.22]* |
| 48 (53.8) | 1.0 | tilted | 1029/997/1050 | 0.73/0.70/0.74 | 0/0/0 | 0/0/0 | 0.030±0.001 | 0.034±0.000 | 0.035±0.000 | 0.84 [0.82, 0.86]* | 0.83 [0.79, 0.87]* | 0.99 [0.95, 1.03]  |
| 48 (53.8) | 2.0 | tilted | 881/817/878 | 0.63/0.58/0.63 | 0/0/0 | 0/0/0 | 0.039±0.001 | 0.035±0.001 | 0.033±0.001 | 0.98 [0.95, 1.01]  | 1.03 [0.99, 1.07]  | 1.06 [1.01, 1.09]* |
| 48 (53.8) | 3.0 | tilted | 1130/1107/1133 | 0.79/0.78/0.80 | 0/0/0 | 0/0/0 | 0.047±0.001 | 0.037±0.001 | 0.038±0.001 | 1.20 [1.16, 1.24]* | 1.19 [1.13, 1.26]* | 0.99 [0.95, 1.04]  |


### Distribution and mean bias for four representative conditions

Median, p95 and max of the centre error (px) and the mean error vector (image
x, y), per arm. The full set (all 32 conditions x 3 arms x 2 methods) is in
`tables.md` from the reproduction command.

`projective-center`:

| D | blur | pose | arm | median | p95 | max | bias (dx, dy) | false pos | frames unresolved |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 1.0 | frontal | C | 0.077 | 0.160 | 0.302 | (+0.003, -0.001) | 0 | 0 |
| 16 | 1.0 | frontal | P1 | 0.066 | 0.139 | 0.263 | (+0.001, +0.001) | 0 | 0 |
| 16 | 1.0 | frontal | P2 | 0.061 | 0.132 | 0.215 | (+0.002, +0.002) | 0 | 0 |
| 32 | 3.0 | frontal | C | 0.249 | 0.508 | 0.880 | (+0.022, -0.029) | 0 | 1 |
| 32 | 3.0 | frontal | P1 | 0.239 | 0.480 | 0.739 | (+0.002, -0.020) | 0 | 0 |
| 32 | 3.0 | frontal | P2 | 0.202 | 0.413 | 0.665 | (+0.001, -0.009) | 0 | 0 |
| 32 | 1.0 | tilted | C | 0.127 | 0.298 | 0.496 | (+0.022, +0.025) | 0 | 0 |
| 32 | 1.0 | tilted | P1 | 0.126 | 0.324 | 0.719 | (+0.026, +0.032) | 0 | 0 |
| 32 | 1.0 | tilted | P2 | 0.113 | 0.273 | 0.437 | (+0.021, +0.026) | 0 | 0 |
| 48 | 3.0 | tilted | C | 0.406 | 0.946 | 2.062 | (-0.006, +0.065) | 0 | 0 |
| 48 | 3.0 | tilted | P1 | 0.357 | 0.761 | 1.689 | (-0.007, +0.042) | 0 | 0 |
| 48 | 3.0 | tilted | P2 | 0.309 | 0.651 | 1.315 | (-0.011, +0.031) | 0 | 0 |

`photometric`:

| D | blur | pose | arm | median | p95 | max | bias (dx, dy) | false pos | frames unresolved |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 1.0 | frontal | C | 0.042 | 0.087 | 0.149 | (-0.001, -0.001) | 0 | 0 |
| 16 | 1.0 | frontal | P1 | 0.037 | 0.079 | 0.144 | (-0.002, -0.001) | 0 | 0 |
| 16 | 1.0 | frontal | P2 | 0.052 | 0.110 | 0.180 | (-0.002, +0.001) | 0 | 0 |
| 32 | 3.0 | frontal | C | 0.057 | 0.122 | 0.200 | (-0.009, -0.003) | 0 | 1 |
| 32 | 3.0 | frontal | P1 | 0.040 | 0.090 | 0.158 | (+0.002, -0.001) | 0 | 0 |
| 32 | 3.0 | frontal | P2 | 0.035 | 0.078 | 0.143 | (+0.001, -0.000) | 0 | 0 |
| 32 | 1.0 | tilted | C | 0.033 | 0.073 | 0.120 | (-0.000, +0.000) | 0 | 0 |
| 32 | 1.0 | tilted | P1 | 0.037 | 0.076 | 0.125 | (-0.000, +0.001) | 0 | 0 |
| 32 | 1.0 | tilted | P2 | 0.034 | 0.076 | 0.115 | (-0.001, +0.000) | 0 | 0 |
| 48 | 3.0 | tilted | C | 0.037 | 0.085 | 0.149 | (-0.000, -0.005) | 0 | 0 |
| 48 | 3.0 | tilted | P1 | 0.031 | 0.063 | 0.271 | (-0.000, -0.001) | 0 | 0 |
| 48 | 3.0 | tilted | P2 | 0.031 | 0.066 | 0.191 | (+0.000, -0.002) | 0 | 0 |

### Recall and failures

- Detect recall (matched / visible) is within a few percent across arms
  wherever the coded arm resolves. Coded arm failures are all in the
  low-resolution / high-blur corner: at D = 16 the coded arm is unlabelled in
  about 80-88 % (blur 2) to 100 % (blur 3) of the matched markers, at D = 24
  blur 3 in about 78 % (frontal), D = 32 blur 3 frontal in 1 of 10 images; the pipeline
  reports no board frame in those images (`frames unresolved` in `tables.md`)
  and the markers carry no ID. Plain arms were anchored by their dots in every
  image, including D = 16, blur 3 (RMS there is large, 0.28-0.40 px, but
  scored). Those conditions have no C ratio. These are a decode-resolution
  limit, not a centring result.
- Tilted conditions show recall of 0.6-0.95 for all arms, because far-field
  markers shrink; this is the same for the three arms to within a few percent.

## Findings

**Headline for sparse boards: anchoring.** Images in which the pipeline
reported no board frame (of 320 per arm): C 58 (18 %), S2 77 (24 %), S3 101
(32 %), against 0 for the plain boards with origin dots. They are concentrated
at low resolution and high blur (see *Arm S*), and there a sparse board's plain
cells lose their labels too. Centre precision of sparse cells is not the
limiting factor (S/C 1.00-1.01 on coded cells).

**Open question.** Origin dots as a second anchoring source on sparse coded
targets are the obvious mitigation and are not implemented: coded targets may
not carry fiducials today (ADR-021, ADR-030). Separately, the plain cells of a
sparse board are 3-4 % worse than P1's under projective centres (S2/P1 1.03,
S3/P1 1.04) with identical ink, and that gap is unexplained. Both are tracked
in `docs/backlog.md` (ALGO-031, ALGO-032).

Measured facts (every number is from the tables above):

1. No wrong labels and no false positives occurred in any arm, method or
   condition; a coded marker either received the correct ID or none.
2. With `projective-center`, the thin plain arm P2 has lower centre RMS than
   the coded arm: geometric-mean C/P2 = 1.16 [1.15, 1.17] over 26 conditions;
   C was significantly worse in 21 conditions and significantly better in 3
   (frontal, D = 32-48, blur <= 1). The gap grows with blur (1.08 at blur 0.5,
   1.30 at blur 3) and with tilt (1.25 tilted vs 1.08 frontal).
3. With `projective-center`, the filled plain arm P1 is close to C
   (C/P1 = 1.05 [1.04, 1.06]; C significantly worse in 13 conditions, never
   significantly better) and worse than P2 (P1/P2 = 1.11 [1.10, 1.11]).
4. With `photometric`, the differences are small and of mixed sign:
   C/P1 = 1.05, C/P2 = 1.06 over all conditions, but C is significantly better
   than P2 in 8 conditions and worse in 14 (C/P1: 7 vs 12). C is at its best
   at blur 1.0 (C/P2 0.92, C/P1 0.95), and at its worst at blur >= 2 (C/P2
   about 1.12-1.26). At D = 48 the three arms are within 2 % of each other
   (C/P2 0.98).
5. P1 vs P2 under `photometric`: 1.01 [1.00, 1.02] overall; P1 is worse at
   D = 32 (1.10), better at D = 16 (0.91, driven by the blur-1 case, 0.72).
6. Photometric refinement reduces RMS by a factor of 2.0-2.5 in all arms
   (phot/proj 0.40 C, 0.43 P1, 0.49 P2): the method choice matters far more
   than the marker kind. The gain is largest for the coded arm, whose
   projective-centre error is largest.
7. `photometric` RMS is non-monotone in blur (about 0.04 px at blur 1, 0.06
   px at blur 0.5, up to 0.07-0.10 at blur 2-3 for D >= 24). At blur 0.5 the
   photometric RMS is about equal to the projective-centre RMS in most
   conditions.
8. Mean bias is small compared with the RMS in the frontal conditions (a few
   0.001-0.03 px). In tilted conditions the mean errors reach 0.02-0.07 px,
   similar across arms.

Interpretation (not separately tested here):

- The claim "plain rings give better centre precision" holds, for this
  renderer and detector, for the default `projective-center` path and a thin
  plain ring (P2), by roughly 10-25 % in RMS, increasing with blur and tilt.
  It does not hold as a general statement about plain rings: the same inked
  footprint as the coded marker with the gap filled (P1) gains only about 5 %,
  and the gain over C under `photometric` is within about 5 % with no
  consistent sign.
- Comparing C with P1 isolates the code band (same outer and hole edges); the
  5 % (projective) difference is consistent with the code band perturbing
  edge-based centres under blur, as photometric-center.md describes, and the
  photometric model largely removing it. I did not run an experiment that
  separates that mechanism from alternatives.
- P2 vs P1 (11 % under projective-center) differs in outer-edge position and
  ring width, so it conflates ring size with the filling; I cannot attribute
  it to either. The physical consequence is that "plain" is not one geometry:
  the choice of plain ring width changes the answer by more than the
  code-vs-plain difference does under the photometric method.
- Implication for a sparse-coded target (extrapolation, not measured here:
  no mixed target was rendered): under the photometric method the coded
  penalty is a few percent on average and of mixed sign, so little centre
  precision is expected to be at stake; under projective-center a thin plain
  ring would be expected to help.

## Arm S: sparse boards

Added with the sparse target model (ADR-030). The question: is a sparse board's
plain cell as good as the filled-footprint plain arm P1 (same ink), and are its
coded cells as good as arm C?

- Arms S2 and S3: the arm-C board (same 12 x 12 lattice, radii, ring width,
  scene, seeds, no origin dots) with `code_period` 2 (36 of 144 cells coded)
  and 3 (16 coded). Coded cells carry the C marker; every other cell is the
  filled footprint, i.e. P1's marker. Anchoring is by decoded IDs only.
- `--refine projective-center` only. The sparse plain cells have no
  photometric model yet (a later PR); `--refine photometric` on a sparse
  board would leave its plain cells at their projective centres, so that
  arm-by-method cell is not reported.
- Scoring is the existing one, per cell kind: a coded cell needs the right ID,
  a plain cell needs the right lattice label and **no ID** (an ID on a plain
  cell counts as wrong). Coded cells of S are paired with the same cells of
  C, plain cells with the same cells of P1 (same image, same cell, both scored;
  the minimum common count is 100 instead of 300, since a k = 3 board has 16
  coded cells, about 160 per 10 images). Grid, seeds and the 26 conditions are
  the same as above, 10 images each. Numbers are one run (seeds fixed).
- Full per-condition table: `tables.md` from the reproduction command.

### RMS ratio to the matched arm (geometric mean over conditions)

| arm | slice | coded cells, S/C | plain cells, S/P1 | conditions (coded, plain) |
|---|---|---|---|---|
| S2 | all | 1.01 [0.99, 1.02] | 1.03 [1.03, 1.04]* | 26, 26 |
| S2 | frontal | 1.00 [0.98, 1.01] | 1.02 [1.01, 1.03]* | 13, 13 |
| S2 | tilted | 1.02 [1.00, 1.05] | 1.05 [1.04, 1.06]* | 13, 13 |
| S3 | all | 1.00 [0.99, 1.01] | 1.04 [1.03, 1.05]* | 17, 26 |
| S3 | frontal | 1.01 [0.99, 1.02] | 1.02 [1.01, 1.03]* | 11, 13 |
| S3 | tilted | 0.99 [0.96, 1.01] | 1.06 [1.05, 1.07]* | 6, 13 |

(`*`: interval excludes 1. Only conditions in which the sparse board is
resolved and at least 100 cells are common enter; S3 coded cells therefore
cover 17 of 26 conditions.) Representative absolute RMS (px), frontal, blur 1:
D = 32: C 0.065, P1 0.066, S2 coded 0.066 / plain 0.064, S3 coded 0.061 /
plain 0.065; D = 48: C 0.065, P1 0.065, S2 0.063 / 0.066, S3 0.069 / 0.065.

### Recall and anchoring

All conditions, `projective-center`, 320 images per arm (32 conditions x 10):

| arm | images with no board frame | recall (matched / visible) | matched, unlabelled | wrong | false pos |
|---|---|---|---|---|---|
| C | 58 | 0.847 | 5148 | 0 | 0 |
| P1 | 0 | 0.888 | 0 | 0 | 0 |
| P2 | 0 | 0.884 | 0 | 0 | 0 |
| S2 | 77 | 0.845 | 7168 | 0 | 0 |
| S3 | 101 | 0.827 | 9338 | 0 | 0 |

### Reading

Measured:

1. The coded cells of a sparse board locate their centre as well as a fully
   coded board's: S/C = 1.01 [0.99, 1.02] (k = 2) and 1.00 [0.99, 1.01]
   (k = 3); no interval excludes 1 overall.
2. Its plain cells are slightly *worse* than P1's, by 3-4 % in RMS (S2/P1 =
   1.03 [1.03, 1.04], S3/P1 = 1.04 [1.03, 1.05]), more under tilt (1.05-1.06)
   and in the blurred / tilted corner (up to 1.10-1.16 in single conditions).
   The difference is small but significant; the plain cells are not
   indistinguishable from P1. I did not test why, so I do not attribute it:
   S and P1 differ in more than the cell's own ink (neighbouring cells of S
   carry code bands and S has no origin dots).
3. No wrong ID, no wrong cell, no ID on a plain cell and no false positive in
   any condition. Failures are fail-closed: an unanchored image reports no
   board frame and no labels.
4. Anchoring is the cost of sparsity. With fewer codes the board anchors in
   fewer images: no frame in 18 % of images for C, 24 % for S2 and 32 % for
   S3, all in the low-resolution / high-blur corner (D = 16 at blur >= 2 for
   every coded arm; S3 also at D = 24-32 with blur 2-3 and tilted D = 16,
   blur 0.5-1, where C and S2 still resolve). In an unanchored sparse image the
   plain cells lose their labels too, while the plain arms (which carry origin
   dots) anchored in every image; that is a property of the target kind, not
   of the cell marker. Overall recall is about equal (0.845 S2 vs 0.847 C)
   or lower (0.827 S3).

Not tested: a sparse board with origin dots (not allowed on coded targets,
ADR-030), larger boards, photometric refinement of plain cells.

## Limitations

- Synthetic only. The renderer (`gen_synth_target.py`) and the photometric
  model both assume a Gaussian PSF and ideal ink; the photometric model was
  designed against this kind of scene, so its small error here is optimistic
  for real images.
- The renderer is point-sampled (a pixel is ink or paper from its centre),
  with no sub-pixel coverage, then blurred. Aliasing noise at blur 0.5 is
  likely part of why RMS there does not improve; it is the same for all arms
  but may interact with ring width differently.
- Only 10 images per condition: the bootstrap over images is coarse, and the
  per-condition tilted RMS SE is large (up to 0.02 px at 0.4-0.5 px RMS).
  Conditions differing in diameter use different seeds; arms within a
  condition share them.
- One noise level, one lattice, one pitch/size ratio, a single code
  (sequential IDs from the base profile), no saturation condition, no lens
  distortion, no neighbouring-marker occlusion variation. Plain arms carry
  origin dots and C does not; the dots affect 3 cells' neighbourhoods only.
- The coded arm's "unlabelled" markers at low resolution are excluded from
  its RMS, so C's RMS there is computed on a selected subset (the easiest
  images). Paired ratios exclude those images for all arms, but a decode
  limit is a real cost of C that RMS does not show.
- The `tilted` pose is a perspective-strength setting of the generator
  (median local anisotropy 1.17); it is milder than a real 45-60 degree
  view, and recall drops quickly beyond it.
- Interpretation of the photometric blur 0.5 behaviour as a fallback to the
  projective centre is an inference from equal RMS, not verified.
