# Ring-target research

Start here. One screen: what we claim, how sure we are, what comes next.

**Thesis.** *Some errors of a ring target's centres are invisible after calibration: they move the camera model, not the
reprojection error. The reprojection error can therefore prefer the worse detector. Fitting both edges of each ring, with the lens from a first
calibration, avoids nearly all of it.*

**State, 2027-01-01.** Holds on exact points and in rendered images, and survived a second implementation that also varied camera and ring size. Parts are known:
[what is new](literature.md#is-the-claim-new). No real-image evidence beyond repeatability, and no new captures soon.

## Claims

| | Claim | State | Evidence |
|---|---|---|---|
| [C1](questions/c1-hidden-bias.md) | Perspective, lens distortion and defocus bias centres in ways a calibration absorbs | holds on exact points and in rendered images; the distortion part confirmed independently | [e05](experiments/e05-hidden-bias/README.md), [e06](experiments/e06-image-calibration/README.md), [e08](experiments/e08-replication/README.md) |
| [C2](questions/c2-two-rims.md) | The joint fit of both rims, with a calibrated lens, avoids them | holds in rendered images; without a lens model only in part; baselines open | [e06](experiments/e06-image-calibration/README.md), [e08](experiments/e08-replication/README.md) |
| [C3](questions/c3-steep-tilt.md) | Ellipses fitted to gradient directions extend the usable tilt beyond 55° | open, worth a little | [e02](experiments/e02-stage-substitution/README.md) |
| [C4](questions/c4-weak-codes.md) | Judging weak codes jointly over board placements anchors more small or blurred views | parked: small views do not help | [e02](experiments/e02-stage-substitution/README.md) |
| [C5](questions/c5-coverage.md) | Markers near the image edge and some tilt improve the calibrated rays; small views do not | holds on exact points | [e07](experiments/e07-coverage/README.md) |

C1 and C2 are the paper, C5 a side result. C3 and C4 stay out of it.

## Next

1. **Baselines:** ChArUco, PuzzleBoard and the published unbiased disc method (`discocal`, run as an external program: its
   licence is non-commercial).
2. ringgrid itself: a few centres 2 to 3 px off without a lens model; photometric centres should use the lens itself around a marker instead of a homography ([C2](questions/c2-two-rims.md)).
3. Markers near the image edge: ringgrid misses most of them, and the calibration needs them ([C5](questions/c5-coverage.md)).
4. Tilted sensors, and a calibration whose lens model is not the true one.
5. Frozen evaluation on new seeds, then the [manuscript](paper/README.md).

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
