# From partial views of coded rings to camera calibration observations

*Methods manuscript, draft 0.2. Results through centre estimation are preliminary. The calibration experiment in Section 5 is a proposed test.*

## Abstract

A calibration target has two jobs. It must tell the camera which part of the target is visible and locate physical points accurately enough to constrain the camera model. We study how these objectives interact in a grid of coded rings. The detector combines radial symmetry proposals, local code reading, lattice assignment and a final measurement of the projected centre. On synthetic square crops spanning 5.2 marker diameters, changing the aperture shape and selecting codewords together raised correct board placement from 135 to 225 of 256 views. On full boards the same changes increased centre RMS from 0.02430 to 0.02762 pixels on common detections. In a separate experiment, fitting opposing rim profiles after board placement reduced centre RMS from 0.1321 to 0.0274 pixels with a supplied lens model. These results motivate evaluating which observations survive the pipeline and how their spatial errors affect calibrated rays. The present experiments do not establish an improvement in camera calibration.

## 1. Introduction

Consider a camera focused so close that only a small fraction of a calibration plate is visible. A subpixel centre without a board coordinate cannot connect that view to the plate. A single confident but incorrect identification can instead place an entire regular grid at the wrong origin. Even when every correspondence is correct, a smooth field of centre errors can be absorbed into the estimated lens distortion. Training reprojection error may then reward the wrong target.

We ask when an additional readable code is worth more than a more precise centre, and when expensive image fitting improves a calibration enough to justify its cost. We treat board placement, local measurement and camera estimation as distinct experiments linked by the same image observations. The first two expose mechanisms that can be tested independently. The third determines the practical value of the system.

### Prior work and scope

[Chen et al.](https://doi.org/10.1109/ICOSP.2008.4697395) and [Yu et al.](https://doi.org/10.1364/OE.470990) address coded concentric rings in camera calibration. [CN117095057A, Figs. 1–4](https://patents.google.com/patent/CN117095057A/zh) already places arcs between continuous contours and uses an enclosing quadrilateral to rectify the pattern. [Hurník et al.](https://doi.org/10.1007/s00138-020-01159-1) provide a comparison for circular code design. We make no priority claim for the motif, cyclic coding or recovery from two circles. Our candidate contribution is an experimentally testable account of how local code evidence, geometric consensus and centre refinement interact under partial visibility. A comparative evaluation against independent implementations remains necessary.

## 2. Measurement model

For board point $X_i$, pose $T_v$ and camera parameters $\theta$, the reference is $p_{iv}=\pi_\theta(T_v X_i)$, in input pixels with integer pixel centres. The target image passes through optional panel sampling, projection, optical blur, pixel integration and noise. We separate the probability of a wrong placement from that of abstention. For correctly identified points we measure the vector error $\hat p_{iv}-p_{iv}$, including its direction relative to the optical axis.

The default marker has radii 2.624, 3.776, 4.224 and 5.376 mm. Sixteen sectors encode a cyclic word in the middle band. The two continuous boundaries are available even if the word cannot be read. Optical blur still couples them to the code. For equal angular sectors the first harmonic is proportional to $\sum_j b_j e^{2\pi i j/16}$. For binary coefficients, vanishing at a primitive sixteenth root implies divisibility by $x^8+1$, hence $b_j=b_{j+8}$. Exact cancellation by word choice alone imposes a half-turn symmetry. This is a restriction on orientation, not a proof of centre error for every estimator. See the [derivation and assumptions](../math-review/math.md).

The relevant alternatives change where identity is stored. [Li et al.](https://cjournal.hep.com.cn/1671-0444/CN/10.19886/j.cnki.dhdz.2022.0386) place the code inside the opening, whereas [CCCT](https://doi.org/10.3390/s21030855) places it outside the measuring ring. [CCTag](https://github.com/alicevision/CCTag) uses radial structure. [PuzzleBoard](https://arxiv.org/abs/2409.20127) distributes position information across a checkerboard. These alternatives trade off measurement radius, angular resolution and the spatial extent needed to establish identity. The two aperture shapes in Section 4.1 test a narrower question within a single marker family. [Comparison protocol](../oracle/alternatives.md).

## 3. How a point acquires a board coordinate

Radial symmetry voting proposes centres and scales. The detector fits contours, samples a scaled ellipse and searches cyclic code hypotheses. A regular lattice supplies relative positions. Consistent identities constrain the absolute placement, including positions whose own code was unreadable. We distinguish a locally decoded ID from a coordinate inferred by geometry. An unresolved origin is a valid outcome.

For an ideal planar projection, unit-normalized board conics $C_r=\mathrm{diag}(1,1,-r^2)$ map to $H^{-T} C_r H^{-1}$ up to scale. The simple generalized eigenvector of the inner and outer pair gives the projected centre. Sampled edges break the exact double eigenvalue. The algebraic solution serves as a diagnostic alongside the detector's balanced seed.

The default **ProjectiveCenter** path uses board geometry to compare intensities at opposing locations on both rims. It estimates a local centre with an illumination gradient as a nuisance parameter. The board supplies perspective information without forcing the centre onto the predicted grid point. **Photometric** fits an image model to the patch. The two paths act at different points relative to final filtering. A photometric fit can recover observations that would otherwise be lost. A fair comparison therefore needs both fixed-input refinement and the complete deployment paths. See [final stage dispatch](../../crates/ringgrid/src/pipeline/photometric.rs) and [joint fit](../../crates/ringgrid/src/ring/joint.rs).

## 4. Results

### 4.1 Placement and precision move in different directions

We paired four designs across eight synthetic conditions and 32 repetitions per condition. A rectangular board contains 42 IDs. The selected subset uses an optical margin over a pool of 893 words. The detector uses ProjectiveCenter and a diameter range of 0.65–1.25 times nominal diameter $D$. Success requires a resolved origin, a correct interior observation and no wrong or extraneous output. This is a placement criterion. A single point is insufficient for pose estimation.

| Design | Placed at 5.2 D | Correct interior points / 2643 | Full views placed | Full-view RMS, px |
|---|---:|---:|---:|---:|
| Sector, base | 135/256 | 1102 | 249/256 | 0.02430 |
| Sector, selected | 201/256 | 1575 | 256/256 | 0.02673 |
| Circle, base | 186/256 | 1550 | 256/256 | 0.02450 |
| Circle, selected | 225/256 | 1801 | 256/256 | 0.02762 |

The combined placement gain at 5.2 D was 35.2 percentage points (paired 95% interval 29.3–41.4). Full-view RMS uses 7,853 shared observations. At 5.2 D the baseline produced seven wrong local reads and selected sectors produced 36, yet neither yielded a wrong final output in this comparison. The downstream filter changes the apparent cost of a code error. Nested crops and repeated scenes limit inference about rare failures. [Protocol and tables](../math-review/factorial.md).

### 4.2 Which part of centre estimation matters?

On distorted synthetic images with a supplied lens model, the balanced seed and joint profiles gave RMS 0.1321 and 0.0274 px on the same 4,466 correctly labelled points. The signed tilt bias at 45° was nearly removed in the [joint-rim study](../../docs/studies/joint-rims.md). This comparison isolates an intervention after labelling.

A separate [paired comparison](../math-review/results/comparison.csv) uses the intersection across estimators and both shapes. The table shows sector markers. The eigenvector column uses returned ellipses and is distinct from the production seed.

| Original | D | Tilt | Blur σ | Shared | Eigenvector | Joint profiles | Photometric |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuous | 32 | 35° | 0.8 | 164 | 0.16470 | 0.00703 | 0.00475 |
| Continuous | 32 | 35° | 2.4 | 107 | 0.31221 | 0.02467 | 0.01433 |

The photometric advantage grows in absolute pixels in these two rows. The accepted population also changes. On a simulated RGB panel at 30 panel pixels per diameter, $D=32$, frontal, σ=0.8, the two final estimates have RMS 0.04890 and 0.04944 px. A shared shift from the emitter layout dominates the residual. On a separate [glare benchmark](../../docs/studies/center-precision.md) even σ=0.8 gives 0.020 versus 0.008 px. A blur-only decision rule would miss this case.

### 4.3 Computational cost

[Existing release timings](../../docs/performance.md) on one 720×540 fixture using 12 threads on an Apple M4 Pro give 12.8 versus 181 ms for single-pass detection and 30 versus 208 ms for adaptive detection. These are whole calls, measured separately from the accuracy experiments. They do not establish an accuracy–time curve for any particular optical condition.

### 4.4 Where does the detector lose observations?

We reran a fixed-scale Rust detector on 36 synthetic pinhole views and their paired crops. We replaced selected intermediate measurements with ground truth and repeated the downstream computations. Unmodified and instrumented control runs produced equal parsed output on every image. We also evaluated the neighbouring Radsym implementation of affine voting, related to [Ni et al.](https://lmb.informatik.uni-freiburg.de/people/bahlmann/data/ellipse_frs_cvpr_cameraready_jn.pdf). The [protocol](../oracle/protocol.md) specifies how we handle missed proposals, partial visibility and matching.

![Stage interventions and correct absolute placements](../oracle/placements.png)

**Figure 1.** Each entry counts successful views out of six. The baseline, seven-shape voting bank and photometric mode use no additional ground truth. Other rows are diagnostic interventions. The two panels share pixels and poses.

At 65° tilt neither voting with the known global inclination nor guiding the initial edge search with the true contour alone yielded a single correct placement. Together they yielded six, with 53 correct interior observations across the six views. Repeating pixel integration at 11 × 11 instead of 7 × 7 yielded six placements and 52 observations. A bank of seven voting shapes without ground truth yielded zero placements at 65°. The diagnostic result therefore identifies a coupling between stages. An implementable improvement remains to be demonstrated.

On crops, supplying the correct word and rotation after outer hypothesis selection increased correct placements from 11 to 24 of 36. Supplying the exact projection for sampling and fixing phase gave 13. Photometric refinement increased correctly placed interior points from 99 to 108 without changing the set of anchored views. These results motivate retaining local shape hypotheses and evaluating ambiguous code evidence jointly across a grid. The experiments do not estimate the false-placement risk on unrelated targets.

## 5. Decisive experiment (planned)

Fit the same camera model with the same optimizer, initialization policy and pose budget for each arm. First use simulated cameras with known ray fields. For a fixed sensor grid $U$ measure the distribution of

$$
e(u)=\arccos\!\left(\mathrm{clip}\left(\hat d(u)^\top d_{\rm ref}(u),-1,1\right)\right),\quad u\in U,
$$

where both unit rays share the same camera coordinate convention. Report median, 95th percentile and peripheral error per calibration, failed fits and incorrect placements. Repeat with matched observations, then with every accepted observation at fixed acquisition time. The first comparison isolates localization. The second includes coverage and computational cost. Use held-out poses and an independently characterized physical reference with uncertainty bounds. Without such a reference, report repeatability and cross-target prediction as proxies.

Compare against a conventional corner target with partial IDs, a plain ring grid and an independent circular-code system where its output supports the task. Match field coverage, physical area and capture effort. Report both natural point density and matched counts. Split by camera, plate and session before tuning. Resample whole calibration sequences. Reject any performance claim driven by a higher false-placement rate or missing difficult sessions.

## 6. Discussion

The available evidence supports treating the marker and estimator as a coupled design problem. It leaves open whether the observed differences matter for recovered rays. A useful negative result would be that a cheap profile fit and a conventional board are equivalent within a predeclared angular tolerance. In that case the contribution would concern acquisition under restricted visibility and the cost of reliable observations. The proposed adaptive estimator and alternative shapes require fresh evaluation before they can be described as methods with demonstrated benefits.

