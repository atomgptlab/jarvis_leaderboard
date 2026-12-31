#!/bin/bash
# AtomGPT-Inverse-X (Qwen3-4B LoRA, crystal + supercell prompt, AmorphMat)
# Code: https://github.com/atomgptlab/amorphousmat (4_alignn_inverse/llm_baselines)
# Generate the 704 test glasses (6 shards, one GPU each), then merge the shards into runs/eval_xtal_full.json:
python eval_amorph.py --adapter runs/qwen3_4b_xtal2glass_e1/final \
  --data data/xtal2glass80/test.json --out runs/eval_xtal_full_s$SHARD.json --limit 0 --batch 16 --shard $SHARD/6
# Convert to leaderboard files (POSCAR strings for ccRMSD, densities for MAE):
python build_structure_bench.py DATA_DIR LEADERBOARD_DIR
