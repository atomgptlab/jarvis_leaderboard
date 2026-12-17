#!/bin/bash
# CharacterizationBench AtomGen contribution: uvvisgpt_glm4_9b
# SpectraGPT inverse model: formula + UV-Vis spectrum (text) -> crystal structure.
# Base model: unsloth/GLM-4-9B-0414, QLoRA fine-tuned; greedy decoding on the test split.
# Code: https://github.com/atomgptlab/atomgpt
# Adapter and data: https://huggingface.co/atomgptlab
set -e
NAME=uvvisgpt_glm4_9b
PROBE=uvvis
# 1) generate structures for the held-out test split
python eval_spectra.py --adapter $NAME/final --base unsloth/GLM-4-9B-0414 \
    --data data/$PROBE --output runs/$NAME
# 2) score and write AI-AtomGen-uvvis*-dft_3d-test-*.csv.zip
python make_atomgen.py --probe $PROBE --dataset dft_3d \
    --repo jarvis_leaderboard --test data/$PROBE/test.json \
    --method $NAME --gen runs/$NAME/gen_greedy.json \
    --base-model unsloth/GLM-4-9B-0414
