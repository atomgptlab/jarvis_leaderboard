#!/bin/bash
# JARVIS-Leaderboard AtomGen contribution: diffractgpt_mistral7b (dft_3d_diffract)
# DiffractGPT inverse model: formula + powder XRD pattern (2-theta peaks as text) -> crystal structure.
# Base model: unsloth/mistral-7b + LoRA adapter model_mistral7b from
#   https://huggingface.co/knc6/diffractgpt_dft_models
# Dataset: https://huggingface.co/datasets/knc6/diffractgpt_dft
#   (8,152 test structures = leaderboard dft_3d_diffract test set)
# Code: https://github.com/atomgptlab/atomgpt
# Needs one GPU; pip install torch transformers peft datasets huggingface_hub jarvis-tools
set -e
cd "$(dirname "$0")"
# 0) training (done once; result published as model_mistral7b in
#    knc6/diffractgpt_dft_models). LoRA r16, 2 epochs on the 73,374 structures
#    of knc6/diffractgpt_dft train.json; about 13 h on one NVIDIA GB10. To retrain:
#    python train_diffractgpt.py --base unsloth/mistral-7b --output trained \
#        --backend unsloth --epochs 2 --batch 8 --grad-accum 1 --grad-ckpt 1
# 1) greedy generation for the 8,152 test structures (resumes if interrupted)
python eval_diffractgpt.py --model model_mistral7b --output gen_greedy.json
# 2) write the seven AI-AtomGen-diffract*-dft_3d-test-*.csv.zip files
python make_csvs.py --gen gen_greedy.json --out .
