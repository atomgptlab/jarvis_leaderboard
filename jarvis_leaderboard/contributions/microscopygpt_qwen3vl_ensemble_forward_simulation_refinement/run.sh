#!/bin/bash
# Generative ensemble candidates from Qwen3 VL models trained on train split only.
# Each complete generated structure is rendered by an own forward STEM simulator
# and compared with the input image. Lattice a is a simulation weighted pool of
# generated candidates with an ensemble prior. No test labels are used.
# See sim.py, refine.py and package.py in this folder.
set -e
python refine.py --mode test --L 12.92 --sigma 5 --alpha 1.7 --out refined_test.jsonl
python package.py --input refined_test.jsonl --strategy weighted_prior --out .
