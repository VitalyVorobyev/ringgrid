# Introduction

**ringgrid** detects ring calibration targets in grayscale images. It fits
every ring with a sub-pixel ellipse, identifies each ring's cell on the
board, estimates the board-to-image homography, and returns the
board-millimetre ↔ image-pixel correspondences a camera calibration needs.
Everything is pure Rust, with no OpenCV; Python, C/C++ and WebAssembly
bindings and a command-line tool wrap the same engine.

![A sparse coded hex board in perspective with its detection: fitted outer ellipses, decoded IDs on the coded cells and dots on the plain cells](assets/hero.png)

A target is a lattice of identical ring markers. You choose:

- the **lattice**: hexagonal or rectangular;
- the **coding**: every ring carries a 16-sector code that names its cell
  (coded), no ring does (plain), or only a periodic subset does (sparse
  coded, for boards larger than the codebook);
- for plain targets, three **origin dots** that fix the board's origin and
  orientation.

![Four printed targets at one scale: coded hex, sparse coded rect, plain hex with origin dots, plain rect with origin dots](assets/targets.png)

## Why rings

**Many edge points per marker.** A ring's boundary is a strong edge all the
way round. The detector samples dozens to hundreds of edge points per ring
and fits an ellipse to all of them at once, so the centre is averaged over
the whole circumference instead of being read from one corner.

**Correcting for perspective.** The centre of a projected circle
is not the centre of the fitted ellipse. A marker has two concentric rings,
and a pair of ideal conics determines the true projected centre exactly, without
camera intrinsics ([projective centre](math.md#projective-centre-recovery)).
With a board homography the detector uses the plane's vanishing line to
constrain a shared centre fitted to the brightness profiles of both rims.
On synthetic views with glare, at blur σ 0.8–1.5 px, it locates centres to
0.02–0.04 px RMS. An opt-in [photometric fit](photometric.md) of the whole
blurred marker goes further where glare or heavy blur disturb the rims
(0.008–0.039 px on the same views up to σ 3 px, where the default reaches
0.17 px), and it reports each centre's error covariance.

**Identity without corners.** Coded rings carry one of 893 codewords (2180
with the extended profile), readable at any in-plane rotation. Every ring,
decoded or not, is then identified by its position in the lattice: the codes
only vote for where the board is, and a ring whose misread code names another
cell is dropped rather than moved there.

![Checkerboard corners carry no identity, square markers give four corners each, ringgrid rings give hundreds of edge points and a rotation-free ID](assets/why-rings.svg)

| | ringgrid | Checkerboard | ArUco / AprilTag |
|---|---|---|---|
| Centre from | joint fit of both rims all the way round, or a photometric fit | one saddle point | four contour corners |
| Identity | 16-sector code + lattice position | none (full board must be visible) | binary grid per marker |
| Partial views | yes (coded and sparse targets, plain with dots) | no | yes |
| Packing | dense hex or rect lattice | dense | white border per marker |

## Precision first

A calibration is ruined by one wrong correspondence, so ringgrid fails closed.
A ring is reported at a board cell only when the lattice and the codes (or
origin dots) agree on the placement; a view that cannot be placed reliably is
reported without board positions rather than with a guess. The trade-off
between recall and centre quality is one knob,
[`min_confidence`](configuration.md#recall-against-centre-quality).

## What the detector returns

`Detector::detect` returns a [`DetectionResult`](output.md): the list of
detected markers — each with its image centre, cell (`grid_coord`), board
position in millimetres, codeword ID where the cell has one, fitted ellipses
and a confidence — plus the board-to-image homography and the frame the
labels are in. Per-marker fit internals are available on request.

## Reading this book

- [Quick Start](quick-start.md) generates a target, detects it and reads the
  result from the CLI, Rust and Python.
- **Targets** covers the target model, printing, screen targets and the
  marker's code.
- **Detection** explains the pipeline, how boards are anchored, the
  photometric refinement, configuration, lens handling and the output format.
- [Interfaces](interfaces.md) is the reference for the CLI and the bindings;
  the [Math Appendix](math.md) derives the geometry.

Upgrading from an earlier release? The per-release migration notes are in
[`docs/migrations/`](https://github.com/VitalyVorobyev/ringgrid/tree/main/docs/migrations).
