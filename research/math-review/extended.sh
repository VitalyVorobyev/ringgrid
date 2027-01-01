#!/bin/bash
set -eu
cd "$(dirname "$0")"
export RAYON_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=../../.venv/bin/python
"$py" -m pytest -q test_math.py test_extended.py
for script in compare bias tables matched resolution fragments holdout figure; do
    "$py" "$script.py"
done
if [[ "${1:-}" == "--parity" ]]; then
    (cd ../.. && cargo build --locked --release --features cli -p ringgrid --bin ringgrid)
    "$py" parity.py > results/parity.txt
fi
