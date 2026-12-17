#!/bin/bash
# CharacterizationBench AtomGen contribution: ramangpt_qwen3vl_8b
# SpectraGPT inverse model: formula + Raman spectrum image -> crystal structure.
# Base model: unsloth/Qwen3-VL-8B-Instruct, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Adapter and data: https://huggingface.co/atomgptlab
set -e
NAME=ramangpt_qwen3vl_8b
PROBE=raman
# 1) generate structures for the held-out test split
python eval_vlm.py --adapter $NAME/final --data data/$PROBE \
    --split test --num-samples 1 --output runs/$NAME
# 2) score (files are then renamed raman -> raman2)
# and write AI-AtomGen-raman2*-dft_3d-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset dft_3d \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/Qwen3-VL-8B-Instruct
