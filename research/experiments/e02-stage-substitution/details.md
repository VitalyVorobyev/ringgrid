# E02 in detail: where ringgrid loses observations

[Summary](README.md) · [Protocol](protocol.md) · [Results 7 x 7](summary7.csv) · [Control 11 x 11](summary11.csv)

**Main result.** At strong tilt, the errors of the centre search and of the first model of the outer contour are linked. At a
small field of view and under blur, much more information is lost between the local reading and the absolute placement. The
refinement by edge profiles is already effective; replacing it by the photometric one improves accuracy and the number of
points inside an accepted frame. None of this requires a change of the shipped arcs first.

The [figure](placements.png) shows 13 of the 28 arms. Numbers are frames out of six; each column names tilt, diameter and blur
in pixels. Crops and full frames are paired. The diagnostic arms have access to the truth. Of the arms shown, the baseline,
the seven voting shapes and photometric work without extra hints. All of them know the range of scale.

The 36 views are six random draws reused over six conditions, so totals of 36 are sums over conditions, not independent
trials. Per-condition counts, in the order clean / small / oblique / blur / tilted / steep, are given where a total is used.

## 1. Strong tilt

### What the search uses

[ringgrid](../../../crates/ringgrid/src/proposal/mod.rs) gives the gradient field, a set of radii and a threshold relative to
the largest gradient to the fused radial voting of radsym. Votes of both polarities are added over the radii, the map is
smoothed, then come a relative threshold, non-maximum suppression and a second distance constraint. The complete standalone
pipeline of radsym, with its own support and refinement stages, is not part of this chain. Relative thresholds couple
distant parts of the frame through its maximum. This may make it sensitive to highlights; that was not tested here.

In the circular model the gradient points towards the centre or away from it. The normal of an ellipse usually misses the
centre. For a border $x^T M^{-1}x=1$ and a unit normal $n$ the corresponding point relative to the centre is

$$x(n)=Mn/\sqrt{n^T M n},\qquad M=Q\,\mathrm{diag}(a^2,b^2)Q^T,$$

because $M^{-1}x$ and $n$ are parallel. This way of voting has a predecessor in
[Ni, Singh, Bahlmann, CVPR 2012](https://lmb.informatik.uni-freiburg.de/people/bahlmann/data/ellipse_frs_cvpr_cameraready_jn.pdf).
In the radsym commit used here the scale is normalized by the mean semi-axis, and for several tilts the maximum per pixel is
taken. The axis ratio and direction of the winner are lost at the output of that function, and the proposal in ringgrid
stores x, y and a score. The next stage therefore has to find the shape again. This is a concrete place to test a new
algorithm.

### Separating the causes

Full board, D = 32, σ = 1, 7 x 7 samples, 252 possible cells per row. "Starts" are cells with a starting point after the
intervention, "fits" successful first fits, "frames" absolute placements of six, "points" correct final points.

| Arm | 55° starts / fits | 55° frames / points | 65° starts / fits | 65° frames / points |
|---|---:|---:|---:|---:|
| Baseline | 128 / 15 | 0 / 0 | 34 / 0 | 0 / 0 |
| Bank of directions, no hint | 121 / 35 | 3 / 30 | 56 / 2 | 0 / 0 |
| Known tilt in radsym | 168 / 112 | 6 / 122 | 98 / 16 | 0 / 0 |
| True distances to the contour, same starts | 128 / 101 | 6 / 149 | 34 / 0 | 0 / 0 |
| Known tilt, one global ellipse | 168 / 73 | 6 / 127 | 98 / 13 | 0 / 0 |
| Known tilt and true distances | 168 / 135 | 6 / 186 | 98 / 50 | 6 / 53 |
| Exact starts | 252 / 152 | 6 / 168 | 252 / 40 | 3 / 26 |
| Exact starts, one global ellipse | 252 / 147 | 6 / 149 | 252 / 50 | 6 / 45 |
| Exact starts and true distances | 252 / 189 | 6 / 222 | 252 / 107 | 6 / 94 |

So passing on one common angle does not by itself reproduce the gain: with the known tilt, one global ellipse around each
peak gives 13 first fits and no placement at 65°. With exact starts the same global ellipse gives 50 fits and 6 placements.
The error of the starting position interacts with the model of the shape. The true distances account for the offset, the
scale and the local tilt at once; their separate contributions have not been isolated.

With 11 x 11 samples at 65° the baseline, known tilt, true contour and their combination again give 0, 0, 0 and 6
placements. At 55° the practical bank gives 2 of 6 instead of 3. Over all full frames the bank adds 3 successful frames
without losses at 7 x 7, and 2 without losses at 11 x 11; on crops it adds none. The exported radsym in normal mode matches
the locked one in success and in the squared errors of the points on all frames. This checks the version, not all inputs.

The true-contour arm is not an upper bound. On the full board it loses one oblique and one blurred frame that the baseline
places (7 x 7), and two of each with 11 x 11, because it bypasses filters that the baseline has.

**Suppression of peaks.** With the known tilt at 65°, 148 cells are available after the first non-maximum suppression and 98
after the second selection. Loosening the distance constraint restores 148 and raises the fits from 16 to 20, still with no
placement. There is no reason to lower the threshold globally.

### Where the first hypothesis breaks

The [search for the outer radius](../../../crates/ringgrid/src/ring/outer_estimate.rs) aggregates radial derivatives, finds
peaks and checks their agreement over the angles. For each polarity it can use the model
$r_0+c_1\cos2\theta+c_2\sin2\theta$. The [local search](../../../crates/ringgrid/src/detector/outer_fit/mod.rs) allows for its
error by widening the window, limited by the thickness of the ring. With exact starts at 65°, 211 of 252 attempts end with
`outer_estimate_no_polarity_candidates` and one with `no_valid_hypothesis`; in the 11 x 11 control 214 and one. The first code
means that the selection left no hypothesis for any polarity tried. It does not establish the physical cause.

For a centred ellipse $r(\theta)=a/\sqrt{\cos^2\theta+\sin^2\theta/q^2}$. With a = 16 and q the cosine of the tilt, the largest
error of a uniform least-squares approximation by these three terms on 2048 angles is 0.117, 0.860 and 1.937 px at 35°, 55°
and 65°. This is an idealized calculation, not the residual of the robust fit in the detector; the error grows even without
noise. For an ideal centred ellipse the **inverse square** of the radius contains exactly the constant and the second
harmonic. A direct fit of $1/r^2$ scales the variance of the noise by $4\sigma_r^2/r^6$ and is sensitive to a wrong centre. A
more robust hypothesis should be judged in the original pixels, by the distance to the intersection of the ray with the
conic.

**A testable next algorithm.** Keep the index of the winning tilt and the runner-up at the maximum. For a small set of
neighbouring centres and scales, evaluate the support of both edges along the predicted directions, remembering that radsym
normalizes by the mean semi-axis. Test separately the transfer of the shape, the local search for the centre, anisotropic
suppression, and their combination. Compare with the circular branch and the bank at equal time, with independent negative
scenes. The bypass of filters in the `ray` arm also changes the result, so its gain does not estimate a finished change.

## 2. Weak code with good geometry

The [decoder](../../../crates/ringgrid/src/marker/decode.rs) chooses the phase by the smoothed variance of the sector means,
separates them with an iterative threshold and accepts an exact match among the cyclic shifts of the words on the board. The
code also influences the [score of the outer hypothesis](../../../crates/ringgrid/src/detector/outer_fit/mod.rs). After the
[removal of duplicates](../../../crates/ringgrid/src/pipeline/fit_decode.rs) the
[placement](../../../crates/ringgrid/src/pipeline/anchor/mod.rs) uses the symmetries of the lattice, the agreement of the angle
with the Jacobian of the homography, the gap between candidates and a model of chance votes. A geometric check thus exists
already. The question is which information it does not receive after a hard local decision.

On crops at 35°, D = 20, σ = 1.6, the 76 inner cells had 76 starts and 75 records after filtering, but only 12 correct local
IDs and one wrong. On the full field 23 correct readings were enough to return 189 correct points. The crops give 0 of 6
placements, 1 with the true projection and phase, 3 with a hint of the position of the relative lattice, and 6 with the
exact word and orientation. With 11 x 11 samples these are 1, 2, 3 and 6. The number of codes read correctly must not be
equated with the number of useful calibration points.

Placed frames, per condition in the order clean / small / oblique / blur / tilted / steep, and in total:

| Intervention | Full board, 7 x 7 | Crop, 7 x 7 | Crop, 11 x 11 |
|---|---|---|---|
| Baseline | 6/6/5/2/0/0 = 19 | 6/5/0/0/0/0 = 11 | 6/4/1/0/0/0 = 11 |
| True outer conic for reading | 6/6/5/3/0/0 = 20 | 6/6/0/0/0/0 = 12 | 6/5/0/0/0/0 = 11 |
| Known phase | 6/6/6/6/0/0 = 24 | 6/6/0/1/0/0 = 13 | 6/6/0/2/0/0 = 14 |
| Projection of the band and phase | 6/6/6/5/0/0 = 23 | 6/6/1/0/0/0 = 13 | 6/6/2/1/0/0 = 15 |
| Known placement of a consistent relative lattice | 6/6/6/6/0/0 = 24 | 6/5/3/3/0/0 = 17 | 6/4/3/3/0/0 = 16 |
| Correct word and orientation | 6/6/6/6/0/0 = 24 | 6/6/6/6/0/0 = 24 | 6/6/6/6/0/0 = 24 |
| Exact starts | 6/6/5/2/6/3 = 28 | 6/5/1/0/6/0 = 18 | 6/4/0/0/6/0 = 16 |
| Exact starts and correct reading | 6/6/6/6/6/4 = 34 | 6/6/6/6/6/0 = 30 | 6/6/6/6/6/0 = 30 |

Correct reading adds 13 crops in both series without losing one that was placed before. The gain is entirely in three
conditions: oblique 0 to 6, blur 0 to 6, small 5 to 6. It also changes the confidence and the moment at which an ID
appears. These numbers do not show that a probabilistic decoder would recover all 13: some words may be physically
indistinguishable after the blur.

**Next algorithm.** Keep the exact standard branch as a control. For weak readings, evaluate the cost of several words and
phases from the profile, fitting background and amplitude. Given a hypothesis for the placement of the lattice, word and
orientation are almost determined, so the total likelihood of the image can be compared between positions and against an
explicit hypothesis that the board is absent. First check how often the truth is among the best k, then the rate of false
placements. The usual threshold for votes of single IDs does not apply here. Errors of neighbours can be correlated through
the common phase of a display or through blur, and the probability of confusing two words depends on their optical distance.
Permutations, foreign word lists and repetitive textures have to be tested before any change of the rejection policy.

## 3. Measuring the centre

[ProjectiveCenter](../../../crates/ringgrid/src/ring/joint.rs) uses the vanishing line from the homography and 48 pairs per
edge. A common illumination gradient is removed by a Schur complement, damped when the gradient is weak. The number of pairs
per contour, the conditioning and the step are checked. The
[different moments at which the methods run](../../../crates/ringgrid/src/pipeline/photometric.rs) matter for the
interpretation.

| Arm (7 x 7) | Full board, RMS on 745 common points, px | Crop, RMS on 99 common points, px |
|---|---:|---:|
| Estimate before the joint profiles | 0.055822 | 0.050609 |
| Standard profiles | 0.018725 | 0.011496 |
| Profiles with the exact homography in the final view only | 0.018726 | 0.011541 |
| Photometric | 0.012282 | 0.009637 |

Photometric returns 798 correct points instead of 745, and 108 instead of 99, with no new absolute placement. On sharp frontal
full frames the gain is 0.00609 to 0.00456 px; at σ = 2.1, on 78 common points, 0.03805 to 0.01812 px. On the full frames of
the 11 x 11 control the RMS of profiles and photometric on 781 common points is 0.01948 and 0.01223 px. The baseline places no
frame at 55° or 65°, so the conclusion about the exact homography is limited to views that succeed already. By this test,
improving only the homography for the final profiles is not a priority.

## 4. Limits of the evidence

- In the main grid (7 x 7) the baseline has eight wrong local readings on full frames and one on crops. No wrong ID is
  reported. There is one extra result on a full and one on a cropped frame, both without a placement. In both series no arm
  has an extra point on a frame with an absolute placement. The rate of rare errors was not estimated.
- These are 36 synthetic full views with paired crops, 28 arms and two integrations. The repetitions use the same words and
  are linked across the conditions: six draws in total, six per condition. Percentages must not be extrapolated to real data.
- The integration alone changes some arms: for example exact starts on the full board 28 and 26, the true band projection 20
  and 23, known tilt with the true contour on crops 15 and 13. Differences of 2 to 3 views between arms mean nothing.
- Not tested: real lenses, highlights, displays, print, arbitrary word lists, adaptive search for the scale and negative
  frames. The error of the rays after a calibration was not measured. Which additional points are really useful at a limited
  budget and equal risk remains open.
- Systems from the literature need their own detectors and a separate comparison. This bench does not rank them.
