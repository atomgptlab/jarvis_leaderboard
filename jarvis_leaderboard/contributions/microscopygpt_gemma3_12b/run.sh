#!/bin/bash
# CharacterizationBench AtomGen contribution: microscopygpt_gemma3_12b
# MicroscopyGPT inverse model: formula + STEM image -> crystal structure.
# Base model: unsloth/gemma-3-12b-it-unsloth-bnb-4bit, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Adapter and data: https://huggingface.co/atomgptlab
set -e
NAME=microscopygpt_gemma3_12b
PROBE=stem
# 1) generate structures for the held-out test split
python eval_vlm.py --adapter $NAME/final --data data/$PROBE \
    --split test --num-samples 1 --output runs/$NAME
# 2) score and write AI-AtomGen-stem*-c2db-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset c2db \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/gemma-3-12b-it-unsloth-bnb-4bit
