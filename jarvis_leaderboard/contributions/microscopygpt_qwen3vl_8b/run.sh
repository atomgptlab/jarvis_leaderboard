#!/bin/bash
# CharacterizationBench AtomGen contribution: microscopygpt_qwen3vl_8b
# MicroscopyGPT inverse model: formula + STEM image -> crystal structure.
# Base model: unsloth/Qwen3-VL-8B-Instruct, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Adapter and data: https://huggingface.co/atomgptlab
set -e
NAME=microscopygpt_qwen3vl_8b
PROBE=stem
# 1) generate structures for the held-out test split
python eval_vlm.py --adapter $NAME/final --data data/$PROBE \
    --split test --num-samples 1 --output runs/$NAME
# 2) score and write AI-AtomGen-stem*-c2db-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset c2db \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/Qwen3-VL-8B-Instruct
