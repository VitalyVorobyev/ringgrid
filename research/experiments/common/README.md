# Shared code and conventions

- [`boards.py`](boards.py): the 7 x 6 board in a pinhole camera (`image`), the word list, `output` and `save` for results.
- [`optics.py`](optics.py): one isolated marker integrated analytically, one basis image per code bit.

The image model of `boards.image`: a continuous drawing mapped through a pinhole camera (f = 600 px), Gaussian optical
blur, integration over the square pixel by sub-samples, gray levels 80 (ink) and 180 (paper), additive noise of 1.5
levels, rounding to 8 bits. There is no lens distortion, uneven light, occlusion or clutter.

| Quantity | Frame and unit | Convention |
|---|---|---|
| lattice | column and row, pitch 14 mm | centred on the board, x right, y down |
| ring | mm | outer radius 5.376, inner 2.624, code band 3.776 to 4.224 |
| true centre | ideal pinhole image, camera px | pixel centres at integers; projection of the centre, not the centre of the ellipse |
| D | camera px | outer diameter of a marker at the board centre before tilt |
| σ | camera px | standard deviation of the blur, before pixel integration |
| code bits | angle on the board | bit 0 starts at −π, clockwise in the image, 1 means paper |
| roll | rotation about the optical axis | degrees in the board renderer, radians in the isolated marker |
| crop | px | subtract its top-left corner from the true centres; IDs do not change |
| H₁ | complex | first harmonic of a word: Σ bⱼ exp(iθⱼ) / 16 |

Python packages: those of the [development guide](../../../docs/development.md), plus SciPy:
`uv pip install --python .venv/bin/python scipy`. The scripts use the `ringgrid` module installed in `.venv`.
Recorded results came from ringgrid 0.21.0, NumPy 2.4.2, SciPy 1.18.1 and Matplotlib 3.10.8 on macOS (Apple silicon).
