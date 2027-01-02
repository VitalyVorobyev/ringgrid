# Ring-target research

Start here. One screen: what we claim, how sure we are, what comes next.

**Thesis.** *Some errors of a calibration target's measured points are invisible after calibration: they move the camera model, not the
reprojection error. A lower reprojection error can therefore come from the worse detector, whatever the target. Modelling perspective and lens where the point is
measured avoids nearly all of it.*

**State, 2027-01-02.** Holds on exact points and, in rendered images, for rings, discs, ChArUco and PuzzleBoard. The ring part survived a second implementation that also varied camera and ring size;
the comparison of targets has not been repeated independently. That a calibration absorbs the bias of its detector was published in November 2026 ([Harder](literature.md#is-the-claim-new)). Ours are the cause, the comparison of
detectors and targets, and a cheap remedy.
**A check without the truth works:** render the target with the calibrated camera, detect it again, and compare. It picks the better detector in 60 of 60 comparisons in sharp images, where the reprojection error manages 24. It does not see a wrong lens model or a bad print ([e10](experiments/e10-self-check/README.md)).
No real-image evidence beyond repeatability, and no new captures soon.

## Terms

- **Ray error:** how far the calibrated camera's viewing rays are from the true ones, over the whole image, in px. It is what a user of the calibration suffers; it needs the
  truth, so only simulations show it. The **reprojection error** is what a real calibration reports.
- **Hidden:** the part of a centre error that the calibration absorbs, so that it is missing from the reprojection error but present in the rays.
- **Joint fit:** ringgrid's default centre (`ProjectiveCenter`), fitted to the inner and outer edge (*rim*) of a ring together. **Photometric:** ringgrid's other centre, fitted to the grey values.
- **With lens:** the image is detected a second time, using the lens of a first calibration.
- **Placing** (anchoring) a board: finding which part of it is seen. A code is **weak** when blur or size leaves its bits uncertain.

## Claims

| | Claim | State | Evidence |
|---|---|---|---|
| [C1](questions/c1-hidden-bias.md) | Perspective, lens distortion and defocus bias measured points in ways a calibration absorbs, so the reprojection error can prefer the worse detector | holds on exact points and in rendered images, for four kinds of target; for rings confirmed independently. Tilted sensors and richer lens models do not expose the bias | [e05](experiments/e05-hidden-bias/README.md), [e06](experiments/e06-image-calibration/README.md), [e08](experiments/e08-replication/README.md), [e09](experiments/e09-baselines/README.md), [e10](experiments/e10-self-check/README.md), [e11](experiments/e11-camera-models/README.md) |
| [C2](questions/c2-two-rims.md) | Modelling perspective and lens where the point is measured avoids them | holds in rendered images for rings and discs. **Rings are not needed for it.** Repaired photometric ring centres have the lowest error, by 0.001 to 0.005 px | [e06](experiments/e06-image-calibration/README.md), [e08](experiments/e08-replication/README.md), [e09](experiments/e09-baselines/README.md) |
| [C3](questions/c3-steep-tilt.md) | Ellipses fitted to gradient directions extend the usable tilt beyond 55° | open, worth a little | [e02](experiments/e02-stage-substitution/README.md) |
| [C4](questions/c4-weak-codes.md) | Judging weak codes jointly over board placements anchors more small or blurred views | parked: small views do not help | [e02](experiments/e02-stage-substitution/README.md) |
| [C5](questions/c5-coverage.md) | Markers near the image edge and some tilt improve the calibrated rays; small views do not | holds on exact points | [e07](experiments/e07-coverage/README.md) |

C1 and C2 are the paper, C5 a side result. C3 and C4 stay out of it.

## Next

1. ringgrid reports 59 to 82 % of the visible markers, corner boards 93 to 98 % ([e09](experiments/e09-baselines/README.md)). Repeat that count, and measure what the recovered image edge gains in the rays ([C5](questions/c5-coverage.md)).
   Done since e09: photometric centres follow the lens (`e57df4b8`), centres 2 to 3 px off (`4460c282`), good rings dropped before the lens is known (`b5e9ee01`), and complete rings near the image edge of coded boards (`8e857ea8`).
2. An independent repetition of the comparison of targets and of the truth-free check.
3. Frozen evaluation on new seeds, then the [manuscript](paper/README.md).

## Experiments

| | Question | Status |
|---|---|---|
| [e01](experiments/e01-aperture-and-words/README.md) | Do other code apertures or words anchor small views better? | diagnostic, side road |
| [e02](experiments/e02-stage-substitution/README.md) | Which pipeline stage loses markers? | diagnostic |
| [e03](experiments/e03-code-harmonic/README.md) | Does the code word shift the centre? | theorem settled; effect in the detector is small |
| [e04](experiments/e04-runtime-parity/README.md) | Do CLI, Python and WebAssembly agree? | diagnostic, for the software paper |
| [e05](experiments/e05-hidden-bias/README.md) | Which centre biases does a calibration hide? | diagnostic |
| [e06](experiments/e06-image-calibration/README.md) | Do ringgrid's centres carry them into a calibration? | diagnostic |
| [e07](experiments/e07-coverage/README.md) | Which observations does a calibration need, and which are missed? | diagnostic |
| [e08](experiments/e08-replication/README.md) | Does e06 survive a second implementation? | settled |
| [e09](experiments/e09-baselines/README.md) | Are rays from rings better than from discs, ChArUco and PuzzleBoard? | diagnostic |
| [e10](experiments/e10-self-check/README.md) | Can a calibration find the bias of its own detector, without the truth? | diagnostic |
| [e11](experiments/e11-camera-models/README.md) | Does the hiding of a bias depend on the camera model? | diagnostic |
| [e12](experiments/e12-release-gain/README.md) | What do the detection fixes of ringgrid 0.21.1 gain for a calibration? | planned |

## Dropped, and why

The files are at the git tag `research-astra-2027-01`.

- **Other ring radii and rim weights:** tested with an estimator that is not ringgrid's, and the ranking flips with the weights.
- **Other aperture shapes as a new marker format:** they anchor more small synthetic views but cost centre precision, and would
  change the format. Small views do not help a calibration ([e07](experiments/e07-coverage/README.md)).
- **Extrapolating the centres of the two fitted ellipses to radius zero:** exact on paper, but the fitted ellipses of blurred rims are off by 0.1 px
  ([e06](experiments/e06-image-calibration/README.md)).
- **A centre correction from the code's first harmonic:** it explains at most 14 % of the shift in the detector, and
  1–3 % for the default centre without tilt ([e03](experiments/e03-code-harmonic/README.md)).

## How to continue

- Camera, lenses and poses of all simulations are defined in [e05](experiments/e05-hidden-bias/README.md), the renderer in [e06](experiments/e06-image-calibration/README.md).
  Python is `.venv/bin/python` of the repository; how to set it up is in [docs/development.md](../docs/development.md).
- Read this page, the page of the claim you work on, and the README of its experiments. That is enough to start.
- What others have done and what we must not claim: [literature](literature.md).
- Results on shipped behaviour are in [docs/studies](../docs/studies/negative-results.md); look there before trying an idea.
- New experiment: folder `experiments/eNN-name/` with a README that starts with `Claim:`, `Status:` and `Commit:`. One command
  reproduces its table. Raw output goes to `tools/out/`, small CSVs stay in the folder.
- A number in any page links to its experiment. Count independent scenes, not markers. Have a result checked by someone who did
  not produce it before calling it settled.
- Rewrite pages in place; history is in git. Update this page whenever a claim changes state.
- `python3 research/check.py` checks links, headers and the lists above.
- Private captures: aggregates only, described generically.
