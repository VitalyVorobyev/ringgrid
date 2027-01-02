# Literature

How far each source was checked: **T** relevant sections or figures read, **A** abstract or excerpt, **I** index entry or second hand.
Entries are in [references.bib](references.bib), search logs in [literature/](literature/README.md).

## What we must not claim

| Claim | Earlier source |
|---|---|
| First calibration with coded concentric rings | [Chen 2008](https://doi.org/10.1109/ICOSP.2008.4697395) A, [Yu 2022](https://doi.org/10.1364/OE.470990) T |
| Data between two solid rings | [Naimark and Foxlin 2002](https://doi.org/10.1109/ISMAR.2002.1115065) §3.3, fig. 5, T |
| One cyclic track of arcs inside the measuring ring | [CN117095057A](https://patents.google.com/patent/CN117095057A/zh) figs. 1, 4, T |
| One centre from both edges of a coded ring | CN117095057A p. 10, eq. 7, T |
| Board of coded rings with both edges intact | [CN117745835A](https://patents.google.com/patent/CN117745835A/zh) figs. 1–3, T |
| 16 code sectors | [CN120563633A](https://patents.google.com/patent/CN120563633A/zh) claim 8, code outside the ring, T |
| Same measuring ring with and without a code | [Li 2024](https://doi.org/10.19886/j.cnki.dhdz.2022.0386) p. 79, fig. 2, T |
| Coded and plain targets together, partial views | [Maas 1997](https://tu-dresden.de/bu/umwelt/geo/ipf/photogrammetrie/ressourcen/dateien/forschung/publikationen/pubdocs/1999-und-aelter/1997_Maas_videometrics97.pdf) fig. 1, A; [HALCON caltab](https://www.mvtec.com/doc/halcon/13/en/create_caltab.html) A |
| Board homography used to correct ring centres | [Peng 2025](https://doi.org/10.1364/OE.555803) A |
| Coded rings on an LCD | Yu 2022 T |
| Centre pull grows with radius squared, for perspective and distortion | [Lenz and Fritsch 1988](https://www.isprs.org/proceedings/XXVII/congress/part5/335_XXVII-part5.pdf) p. 339–340, eqs. 17–18, T |
| Centre from two concentric circles without knowing the pose | [He 2013](https://doi.org/10.1088/0957-0233/24/7/075402) A; formula in [Liebold and Maas 2024](https://doi.org/10.5194/isprs-archives-XLVIII-2-W7-2024-65-2024) eq. 13, T |
| Residuals hide the perspective offset of circles | [Dold 1996](https://goobi.tib.eu/viewer/fulltext/1667448226/132) p. 121–122, T |
| Concentric circles: calibrate, correct the lens effect on the centres, calibrate again | [Wei 2024](https://doi.org/10.3390/app14051813) T |
| Calibration absorbs the perspective offset of circles | [Otepka and Fraser 2004](https://www.isprs.org/proceedings/XXXV/congress/comm5/papers/672.pdf) §4, T |
| A calibration absorbs the bias of its detector, seen in simulation and with real cameras | [Harder 2026](https://arxiv.org/abs/2611.25265) §5.1, 5.2, T |

No single source combines 16 sectors in one narrow frameless gap, both edges intact, a regular board and sparse coding. Every feature has a precedent.

## Closest designs

- **CN117095057A** (Bohai University, 2023, T): arcs in the ring body, but a square frame rectifies the marker. We have no frame and use the board.
- **CN117745835A** (MCC Baosteel, 2024, T): board of rings with code dots. Its centre method is left open; our light sectors merge into arcs.
- **[CN118111403B](https://patents.google.com/patent/CN118111403B/zh)** (Shanghai University, 2024, T; related [article](https://doi.org/10.1007/s40436-025-00584-7), A): dots between two edges, perspective offset from two ellipses. We fit both edges jointly to intensities.
- **Li 2024** (Donghua University, T): code in the opening, not in the ring.
- **Naimark and Foxlin 2002** (T): two data tracks; centre from a filled centroid.
- **CN120563633A** (2025, T): 16 sectors outside the ring, fixed start word; ours has none.

## Sources by topic

**Photogrammetric targets**
- [Ahn and Rauh 1998](https://doi.org/10.1007/978-3-642-72282-0_26) T: code lengths of 12 to 54 bits; length is not a novelty.
- [Hurník 2021](https://doi.org/10.1007/s00138-020-01159-1) T: capacity against error correction; a control for our codebook.
- [CCCT, Liu 2021](https://doi.org/10.3390/s21030855) T: code outside the measuring ring; a design to compare with.
- Schneider 1991 I: origin of ring codes, original not seen.

**Markers and boards**
- [WhyCode study 2023](https://doi.org/10.1145/3594264.3594266) T: code teeth shift the centre, so keep the edges free of code.
- [CCTag](https://doi.org/10.1109/CVPR.2016.67) I: radial code under blur; the alternative to an angular one.
- [PuzzleBoard](https://arxiv.org/abs/2409.20127) T: position spread over the board; the main rival in small views.
- [Deltille](https://doi.org/10.1109/ICCV.2017.571), [Meta-Calib](https://doi.org/10.1016/j.isprsjprs.2024.05.005) I: other boards to compare with.

**Centre bias**
- [Ahn 1999](https://doi.org/10.1111/0031-868X.00138) A, [Heikkilä 2000](https://doi.org/10.1109/34.879788) I: perspective offset and its correction.
- [Yang and Fang 2014](https://doi.org/10.1088/0957-0233/25/2/025007), [Shen 2018](https://doi.org/10.1088/1361-6501/aaa5e7) A: offset including distortion, corrected by iteration.
- [Steger 2017](https://doi.org/10.1007/s11263-016-0964-8) T: best review of both biases; removes them for tilted lenses.
- [Bu 2021](https://doi.org/10.1016/j.optlaseng.2020.106527) A: concentric grids "considering lens distortion". **Must be read before claiming C2**; its follow-up is [Wei 2024](https://doi.org/10.3390/app14051813) T.

**Calibration quality**
- [Schöps 2020](https://arxiv.org/abs/1912.02908) I: generic models; a check on model error.
- [Choi 2021](https://doi.org/10.1016/j.patrec.2020.12.014) I, [Ha 2015](https://doi.org/10.1109/ICCV.2015.101) I: patterns that tolerate defocus.

**Displays**
- [Schmalz 2011](https://doi.org/10.1117/1.3643726) I: active against passive targets.
- [Display model 2014](https://doi.org/10.2971/jeos.2014.14044) I: cover glass shifts points, which matters for screen captures.

## Is the claim new?

**a. Errors hidden by calibration: known in principle, and known for perspective.**
[Dold 1996](https://goobi.tib.eu/viewer/fulltext/1667448226/132) simulates offsets of up to 5 µm: the residuals are "10 times smaller [...] than the simulated offset", and the offset "is not clearly visible from the residuals".
He treats the perspective offset only, in a network of 51 spatial points, and gives no numbers for the camera parameters.
Otepka and Fraser, citing Dold 1996 and Ahn: the offset "is almost fully compensated for by changes in the exterior orientation parameters (and the principal distance)". They call it "dangerous": estimated accuracy was ten times too good.
Liebold and Maas found the same for equal-sized circles on a plane. [Luhmann 2014](https://doi.org/10.5194/isprsarchives-XL-5-363-2014) assumes, for spheres also used as calibration points, that the offset "is mostly compensated by the parameters of radial distortion".
[Abbasbhay 2026](https://hal.science/hal-05852034v1) (preprint, T): "A low RPE can hide wrong parameters, but the causes are rarely measured"; it treats chessboards and trade-offs between parameters.
[Ricolfe-Viala 2024](https://arxiv.org/abs/2402.04686) T shows the same for focus changes, [Hagemann 2021](https://doi.org/10.1007/s11263-021-01528-x) T estimates the systematic part of residuals.
The shift formula is standard adjustment theory.
**[Harder 2026](https://arxiv.org/abs/2611.25265)** (preprint of 18 November 2026, T without most of its supplement) is the closest: "Geometric calibration absorbs the bias of its feature detections." In simulation AprilGrid and Siemens-star detectors have "a bias that grows toward the image border",
"absorbed by both the camera and the poses". With a real camera, leaving the detections for a fit to the grey values raises the error on those detections and lowers it on a second, held-out target. They name no cause, derive nothing, compare no two detectors on
the same images, and need a full model of the camera's light to avoid the bias.
[Ruppel 2026](https://arxiv.org/abs/2608.05066) T: the reprojection error is "a potentially misleading indicator of 3D accuracy" between a flat and a solid target; detector bias is not discussed.
[Albarelli 2010](https://www.isi.imi.i.u-tokyo.ac.jp/~rodola/bmvc10.pdf) A also warns of a low reprojection error with a poor camera, and names biased target features as one reason.
*Open:* **why** the bias is absorbed; one comparison of perspective, distortion and defocus by hidden energy and ray error, against equal random noise; that the reprojection error prefers the worse of two detectors on the same images, or of two targets;
a detector that avoids the bias at the cost of a second detection. None of the sources read has these. That calibration absorbs detector bias is **not** ours to claim.

**A check without the truth.** Two ways are published: a second, held-out target (Harder 2026), and the structure of the residuals (Hagemann 2021; Schöps 2020), which a hidden bias does not leave.
[Hannemose 2019](https://arxiv.org/abs/2003.09177) T compares rendered with captured grey values and states that on real data it is hard to tell "which of two estimated camera intrinsics is better".
We found nobody who renders the target with the calibrated camera and runs **the same detector** on it, to measure or remove that detector's bias (one search, 2027-01-02).

**b. Distortion pull: known. Its absorption: visible in published tables, not explained.**
Lenz and Fritsch eq. 18 gives the pull as 3 r k3 a², and says "Both errors increase with the square of point image size". Their 1990 journal version is unread.
[Mallon and Whelan 2007](https://doi.org/10.1016/j.patrec.2006.12.008) T: distortion bias is "heavily dependent on the size of the feature"; they stop at control points and run no calibration.
[Song 2024](https://arxiv.org/abs/2403.04583) T gives an exact centroid model. In its table 1 the biased conic method moves the focal length by 0.6 and 1.2 % and k1 by only 0.01.
Steger's table 1 starts from a bias of about 0.5 px (SD) and ends at 0.074 px RMS. Neither comments on absorption.
[Wei 2024](https://doi.org/10.3390/app14051813) T corrects the pull for concentric circles in a loop of calibrations, without a formula and without discussing absorption. It judges real images by the
reprojection error, the measure that this error can mislead.
Counter-evidence: Song's fig. 5 shows high reprojection errors for biased methods when the distance varies.
*Open:* the explanation, and when the bias becomes visible.

**c. Centre bias from varying defocus: no source found.**
Steger treats tilted sensors but not blur. [Kumar and Ahuja 2014](https://doi.org/10.1109/ICPR.2014.44) T use blur across a tilted sensor as a calibration cue.
[Shi 2026](https://arxiv.org/abs/2603.05159) T fits a bilinear bias field per image for blur-kernel errors.
*Open:* the bias itself. This is our strongest candidate, but absence from a search is weak evidence.

**d. Joint decoding of weak codes: the idea is known.**
PuzzleBoard thresholds each bit, then decodes by "cross-correlation of the observed pattern (after combining the bit repetitions to a single bit by majority voting)". The paper has no soft decoding; that is in our own public calib-targets-rs.
Anoto patents multiply element probabilities ([US6732927B2](https://patents.google.com/patent/US6732927B2/en), description T) and match read bits against all positions of a known pattern ([US7672513B2](https://patents.google.com/patent/US7672513B2/en), description T).
*Open:* the rule for abstaining, and measured wrong-placement rates for coded rings.

**e. Ellipse from gradient directions: known.**
[Ouellet and Hébert 2009](https://doi.org/10.1007/s00138-008-0141-3) (A, method read in [Chojnacki and Szpak 2018](https://arxiv.org/abs/1807.06814) T): "lines perpendicular to the gradient of an ideal ellipse image are tangent to the ellipse".
Förstner and Gülch 1987 (I) locate circle centres from gradients. Cite them; claim only the measured gain at steep tilt.

### Three specific results

1. **Closed form of the distortion pull ([C1](questions/c1-hidden-bias.md)).** The k1 case is known: Lenz and Fritsch eq. 18 has our factor 3. We found neither the general operator, nor the formula for higher terms, nor the remark that each term looks like the next lower one. Song's papers give moments, not this expansion. Claim the consequence, not the k1 formula.
2. **Two circles extrapolated to radius zero ([C2](questions/c2-two-rims.md)).** The formula is known for perspective. We found no statement that it also cancels distortion, but it follows in one line from Lenz and Fritsch, where both errors scale with a². Call it an observation. He 2013 and Bu 2021 remain unread.
   Nor is the procedure of C2 new: Wei 2024 also calibrates, corrects and calibrates again. Ours fits both rims jointly through the lens; what we can claim is the measured effect on the rays.
3. **Affine blur of a plane.** Known: [Langer's lecture notes](https://cim.mcgill.ca/~langer/558/2009/lecture4.pdf) p. 4 T say that for a plane "the blur width would vary linearly across the image". A resulting affine centre bias, absorbed by pose and intrinsics, was not found.
