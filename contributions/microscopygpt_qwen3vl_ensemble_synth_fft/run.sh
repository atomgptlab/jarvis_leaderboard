#!/bin/bash
# Generative ensemble: Qwen3 VL 8B v1 plus stage2, Qwen3 VL 32B v3, Qwen3 VL 8B v2.
# Train each model on full train split only, generate greedy plus 8 single sequence
# samples per test record, then ensemble_package.py median pooling.
# See prepare, train, generate_single and ensemble_package scripts in this folder.
set -e
python ensemble_package.py --out . --inputs test_stage2_full_greedy.jsonl test_stage2_full_s8.jsonl test_32b_full_greedy.jsonl test_32b_full_s8.jsonl test_v2_full_greedy.jsonl test_v2_full_s8.jsonl
