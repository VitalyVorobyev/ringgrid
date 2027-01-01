#!/bin/bash
set -eu
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../../.venv/bin/python
"$py" -m pytest -q test_math.py
"$py" isolated.py
"$py" boards.py
"$py" -c 'import boards; boards.run(9,2)'
"$py" validate.py
"$py" hexcheck.py
"$py" summarize.py
"$py" plot.py
