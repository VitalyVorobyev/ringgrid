# Marker Design & Codebook

## Ring structure

A coded marker is two concentric dark rings on a light background with a
16-sector code band between them; a plain marker is one filled dark annulus.

![A coded marker: outer ring, 16-sector code band, inner ring and centre, with the outer and inner radius callouts](assets/ring-structure.svg)

`outer_radius_mm` and `inner_radius_mm` are the centre lines of the two rings,
each stroked `ring_width_mm` wide. The default marker (`outer 4.8`, `inner
3.2`, `ring_width 1.152` mm) draws:

| Edge | Radius (mm) |
|---|---|
| outer edge of the outer ring | 4.8 + 0.576 = 5.376 (drawn diameter 10.752 mm) |
| code band, outer edge | 4.8 − 0.576 = 4.224 |
| code band, inner edge | 3.2 + 0.576 = 3.776 (band width 0.448 mm) |
| inner edge of the inner ring | 3.2 − 0.576 = 2.624 |

A plain marker fills `[inner_radius_mm, outer_radius_mm]`. On a sparse coded
target the plain cells are the coded marker with the code band inked in,
`[inner − w/2, outer + w/2]` for stroke `w`, so every marker on the board has
the same outer edge and the same hole.

The detector uses the geometry in three ways:

- **Ellipse fits.** It samples edge points along rays from the candidate
  centre, fits the outer edge and then the inner one. The pair of conics gives
  the [projective centre](math.md#projective-centre-recovery).
- **Expected inner radius.** The ratio of the inner to the outer edge is
  derived from the target and bounds the inner-ring search.
- **Code band position.** The band is sampled at its mid-radius, also derived
  from the target.

These derived values are written by the detector from the target and the scale
setting; a config document cannot change them ([Configuration](configuration.md#derived-parameters)).

## The 16-sector code

The code band is split into 16 sectors of 22.5°, each dark or light: a 16-bit
codeword, light = 1, sectors numbered counter-clockwise.

![A marker's 16-sector code band with a sample codeword and sector indices 0, 4, 8, 12 labelled](assets/coding-scheme.svg)

The marker can appear at any in-plane rotation, so sector 0 has no fixed
direction in the image. The codebook guarantees that no codeword equals one of
its own rotations and that no two codewords share a rotation: each observed
pattern names one codeword and one rotation.

### Profiles

| Profile | Codewords | Minimum cyclic Hamming distance |
|---|---|---|
| `base` (default) | 893 | 2 |
| `extended` | 2180 | 1 |

`extended` keeps the 893 `base` words as its first IDs and adds the remaining
rotation-unique 16-bit words whose complements are not already used. Choose
it when a board has more coded cells than 893; otherwise keep `base`. The
profile is part of the target (`codebook_profile`), so a printed target is
always decoded against the table it was drawn from.

`ringgrid::codebook::codebook_info(profile)` summarises a profile, and
`ringgrid::codebook::decode_word(word, profile)` returns the best match of a
16-bit word over all rotations.

### Decoding

1. **Sample.** The band is sampled densely at uniform parametric angle on the
   fitted outer ellipse, scaled to the band's mid-radius, with several radial
   rings averaged per angle. Under perspective an equal-angle sector on the
   board maps to an equal parametric-angle sector on the ellipse, so the
   samples follow the band even on tilted views.
2. **Align the phase.** Where the printed sector boundaries fall is a
   continuous unknown. The detector tries sub-sector phase offsets and keeps
   the one whose per-sector means, each over the central half of its sector,
   vary the most: that grid sits on the printed boundaries rather than
   straddling them.
3. **Threshold.** Each sector mean is compared with a threshold found by
   two-means clustering of the sector means; a band whose sector means span
   less than `decode.min_decode_contrast` (0–1 intensity units) is not
   decoded.
4. **Match.** The word is compared, at all 16 rotations, with the codewords
   of the target's own coded cells and accepted only on an exact match. The
   complement is not tried: targets are dark on light.

There is no distance tolerance. Almost every 16-bit word (99.9 %) is within
one bit of some `base` codeword, so a one-bit-off match is no evidence. A
decode reports the codeword's ID and a continuous rotation (whole sectors plus
the sub-sector phase).

A decode is only evidence. The board's placement is decided by many decodes
agreeing with the lattice, and each ring's final ID is the ID of the cell it
was labelled on ([Detection Pipeline](detection-pipeline.md)). A misread that
names another cell drops out of the labelling instead of moving a ring.

## ID assignment

By default the coded cells take IDs `0, 1, 2, …` in generation order. A
target can instead carry an explicit `id_assignment`: one codebook ID per
coded cell, distinct, within the profile.

With sequential IDs, neighbouring markers can carry codewords two bits apart.
Assigning IDs so that neighbours' codewords are far apart (in cyclic Hamming
distance) makes a misread neighbour less likely. On the default 203-cell hex
board an optimised assignment raises the smallest neighbour distance from 2 to
5 (mean 4.67 → 6.54). Detection speed is unaffected; IDs are read from the
target at load time.

The repository ships that board as
[`tools/board/board_spec_optimized.json`](https://github.com/VitalyVorobyev/ringgrid/blob/main/tools/board/board_spec_optimized.json),
and a repository checkout can optimise any hex coded target, sparse ones
included (neighbours are then the neighbouring coded cells):

```bash
python tools/optimize_id_assignment.py --board my_target.json --out my_target_opt.json \
    [--profile extended] [--iters 500000] [--seed 42]
```

The IDs travel in the spec: render the optimised spec with the library
writers (`TargetLayout::from_json_file`, then `write_target_svg` and the
others, or `TargetLayout.from_json(...).write_svg(...)` in Python), and the
printed codes follow them.
