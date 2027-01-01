#!/bin/bash
set -eu
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../../.venv/bin/python
"$py" -m pytest -q test_radial.py
for script in radial radial_check radial_shift radial_report radial_final radial_joint radial_plot radial_designs; do
    "$py" "$script.py"
done
