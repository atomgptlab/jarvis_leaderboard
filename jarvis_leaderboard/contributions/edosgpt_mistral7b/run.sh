#!/bin/bash
# CharacterizationBench AtomGen contribution: edosgpt_mistral7b
# SpectraGPT inverse model: formula + electronic DOS (text) -> crystal structure.
# Base model: unsloth/mistral-7b, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Dataset: https://huggingface.co/datasets/knc6/characterizationbench (dft_3d_edos)
set -e
NAME=edosgpt_mistral7b
PROBE=edos
# 1) generate structures for the held-out test split
python eval_spectra.py --adapter $NAME/final --base unsloth/mistral-7b \
    --data data/$PROBE --output runs/$NAME
# 2) score and write AI-AtomGen-edos*-dft_3d-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset dft_3d \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/mistral-7b
