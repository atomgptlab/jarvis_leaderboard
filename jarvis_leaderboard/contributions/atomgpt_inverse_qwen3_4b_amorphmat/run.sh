#!/bin/bash
# AtomGPT-Inverse (Qwen3-4B LoRA, formula + density prompt, AmorphMat)
# Code: https://github.com/atomgptlab/amorphousmat (4_alignn_inverse/llm_baselines)
# Generate the 704 test glasses (6 shards, one GPU each), then merge the shards into runs/eval_e1_full.json:
python eval_amorph.py --adapter runs/qwen3_4b_aff80_e1/final \
  --data data/aff80/test.json --out runs/eval_e1_full_s$SHARD.json --limit 0 --batch 16 --shard $SHARD/6
# Convert to leaderboard files (POSCAR strings for ccRMSD, densities for MAE):
python build_structure_bench.py DATA_DIR LEADERBOARD_DIR
