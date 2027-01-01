# Ring-target research

Start here. One screen: what we claim, how sure we are, what comes next.

**Thesis.** *Some errors of a ring target's centres are invisible after calibration: they move the camera model, not the
reprojection error. A detector can avoid most of them, because a ring has two edges.*

**State, 2027-01-01.** Parts are known: [what is new](literature.md#is-the-claim-new). Shown on exact correspondences; the test on rendered images is running (e06). No real-image evidence beyond
repeatability, and no new captures soon.

## Claims

| | Claim | State | Evidence |
|---|---|---|---|
| [C1](questions/c1-hidden-bias.md) | Perspective, lens distortion and defocus bias centres in ways a calibration absorbs | holds on exact points; images open | [e05](experiments/e05-hidden-bias/README.md) |
| [C2](questions/c2-two-rims.md) | Using both rims removes the perspective and distortion parts without a lens model | holds on exact contours; images open | [e05](experiments/e05-hidden-bias/README.md) |
| [C3](questions/c3-steep-tilt.md) | Ellipses fitted to gradient directions extend the usable tilt beyond 55° | open | [e02](experiments/e02-stage-substitution/README.md) |
| [C4](questions/c4-weak-codes.md) | Judging weak codes jointly over board placements anchors more small or blurred views | open, a hint only | [e02](experiments/e02-stage-substitution/README.md) |
| [C5](questions/c5-coverage.md) | More anchored views and steeper tilts improve the calibrated rays | open | none yet |

C1 and C2 are the paper. C3 to C5 enter it only if they pass their test.

## Next

1. **e06:** do the real estimators carry these biases into a calibration? Rendered images, same claims C1 and C2.
2. Baselines: ChArUco, PuzzleBoard and the published unbiased disc method (`discocal`, run as an external program: its
   licence is non-commercial).
3. C3 in ringgrid with the ellipse fit of radsym; C4 offline from sector intensities.
4. Frozen evaluation on new seeds, then the [manuscript](paper/README.md).

## Experiments

| | Question | Status |
|---|---|---|
| [e01](experiments/e01-aperture-and-words/README.md) | Do other code apertures or words anchor small views better? | diagnostic, side road |
| [e02](experiments/e02-stage-substitution/README.md) | Which pipeline stage loses markers? | diagnostic |
| [e03](experiments/e03-code-harmonic/README.md) | Does the code word shift the centre? | theorem settled; effect in the detector is small |
| [e04](experiments/e04-runtime-parity/README.md) | Do CLI, Python and WebAssembly agree? | diagnostic, for the software paper |
| [e05](experiments/e05-hidden-bias/README.md) | Which centre biases does a calibration hide? | diagnostic |

## Dropped, and why

The files are at the git tag `research-astra-2027-01`.

- **Other ring radii and rim weights:** tested with an estimator that is not ringgrid's, and the ranking flips with the weights.
- **Other aperture shapes as a new marker format:** they anchor more small synthetic views but cost centre precision, and would
  change the format. Reopen only if C5 shows that small views decide the calibration.
- **A centre correction from the code's first harmonic:** it explains at most 14 % of the shift in the detector, and
  1–3 % for the default centre without tilt ([e03](experiments/e03-code-harmonic/README.md)).

## How to continue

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
