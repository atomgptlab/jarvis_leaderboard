#!/bin/bash
# Reproduce AI-AtomGen-stem_a-c2db-test-mae.csv.zip
# Trains on the public train split only; test split is read inputs-only
# (id/image/question) for inference. No test labels are used.
set -e
cd "$(dirname "$0")"
python3 -m pip install -q "numpy" "pandas" "scipy" "pillow" "pyarrow" "scikit-learn" "lightgbm"
python3 run.py --outdir . --cache-dir .
