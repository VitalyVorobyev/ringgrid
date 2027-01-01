#!/bin/bash
set -eu
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../../.venv/bin/python
for script in factorial factor_hex guarded factor_report; do
    "$py" "$script.py"
done
"$py" -m pytest -q test_math.py test_extended.py test_factor.py
