#!/bin/bash
# CharacterizationBench AtomGen contribution: diffractgpt_qwen3vl_8b
# DiffractGPT inverse model: formula + powder XRD pattern image -> crystal structure.
# Base model: unsloth/Qwen3-VL-8B-Instruct, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Dataset: https://huggingface.co/datasets/knc6/characterizationbench (dft_3d_diffract-image)
set -e
NAME=diffractgpt_qwen3vl_8b
PROBE=diffract
# 1) generate structures for the held-out test split
python eval_vlm.py --adapter $NAME/final --data data/$PROBE \
    --split test --num-samples 1 --output runs/$NAME
# 2) score and write AI-AtomGen-diffract*-dft_3d-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset dft_3d \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/Qwen3-VL-8B-Instruct
