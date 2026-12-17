#!/bin/bash
# CharacterizationBench AtomGen contribution: uvvisgpt_qwen3vl_8b
# SpectraGPT inverse model: formula + UV-Vis spectrum image -> crystal structure.
# Base model: unsloth/Qwen3-VL-8B-Instruct, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Adapter and data: https://huggingface.co/atomgptlab
set -e
NAME=uvvisgpt_qwen3vl_8b
PROBE=uvvis
# 1) generate structures for the held-out test split
python eval_vlm.py --adapter $NAME/final --data data/$PROBE \
    --split test --num-samples 1 --output runs/$NAME
# 2) score and write AI-AtomGen-uvvis*-dft_3d-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset dft_3d \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/Qwen3-VL-8B-Instruct
