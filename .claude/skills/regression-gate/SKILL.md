---
name: regression-gate
description: Run ringgrid's accuracy benchmarks (4 synthetic, plus the private rtv3d captures when present) and check them against the baselines. Use after a change that can move detection results, and before a release.
---

# Regression gate

```sh
tools/ci/check.sh gate
```

It builds the CLI and the Python module, runs the benchmarks and compares them with
`tools/ci/regression_baseline.json`. Details of a run: `tools/out/check/gate-*.txt`; every check with its value:
`.venv/bin/python tools/ci/check_regression_baseline.py --verbose`.

| benchmark | what it covers | output under `tools/out/` |
|---|---|---|
| reference, distortion, blur2 | coded hex board: clean, through a lens, blurred | `reference_benchmark_post_pipeline/`, `r4_benchmark_distorted_threeway_v4_post_pipeline/`, `eval_blur2_post_pipeline/` |
| target matrix | every other lattice × coding × dots combination, Extended codebook, sparse boards | `target_matrix_benchmark/` |
| rtv3d | 102 real tiles, no ground truth: counts decoded IDs. Private data. | `rtv3d_eval/` |

## Reading a failure

- A wrong-ID or wrong-label metric (`total_id_wrong`, `total_plain_id_violations`, `coord_accuracy`, `id_accuracy`,
  `origin_correct_rate`) is a bug. Do not trade it for recall.
- `origin_resolution_rate` above 0 on a target without dots means a fabricated anchor.
- On targets without dots, `coord_accuracy` dropping alone means a mirrored frame; together with
  `coord_accuracy_up_to_mirror` it means wrong labels.
- Fewer rtv3d IDs is a recall change: say which tiles and why.

Report regressions with metric, bound and value. Do not loosen a bound to make the gate pass.

## Beyond the gate

The gate is small. A change to acceptance rules, anchoring, completion or centre estimation also needs the precision
sweep, which counts wrong IDs, positions and centres over about 740 scenes (a few minutes). Compare its rows with a run
on `main`; no wrong count may rise.

```sh
cargo test --release -p ringgrid --all-features --test precision_audit -- --ignored --nocapture --exact precision_full_sweep
cargo test --release -p ringgrid --all-features --test precision_audit -- --ignored --nocapture --exact nonsquare_rect_matrix
```

## Moving a baseline

Only for an intended, explained improvement or an accepted trade-off the owner agreed to. Precision and label
accuracies are exact; add 0.03 px to centre and homography errors, subtract 0.01 from recalls and decode fractions.
