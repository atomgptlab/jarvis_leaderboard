#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
git clone https://github.com/OHANAN1/mic-hackathon_brezelstem
cd mic-hackathon_brezelstem
uv sync --frozen
uv run python prepare_data.py     # add the arguments you used to build data_final
bash overnight.sh
uv run python make_submission.py --pred preds/ext_s0.jsonl \
  --bench "$HERE/../../benchmarks/AI/AtomGen" --out "$HERE"
