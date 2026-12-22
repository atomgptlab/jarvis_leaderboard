#!/bin/bash
# JARVIS-Leaderboard AtomGen contribution: diffractgpt_qwen3_4b (dft_3d_diffract)
# DiffractGPT inverse model: formula + powder XRD pattern (2-theta peaks as text) -> crystal structure.
# Base model: unsloth/Qwen3-4B-Base + LoRA adapter model_qwen3_4b from
#   https://huggingface.co/knc6/diffractgpt_dft_models
# Dataset: https://huggingface.co/datasets/knc6/diffractgpt_dft
#   (8,152 test structures = leaderboard dft_3d_diffract test set)
# Code: https://github.com/atomgptlab/atomgpt
# Needs one GPU; pip install torch transformers peft datasets huggingface_hub jarvis-tools
set -e
cd "$(dirname "$0")"
# 1) greedy generation for the 8,152 test structures (resumes if interrupted)
python eval_diffractgpt.py --model model_qwen3_4b --output gen_greedy.json
# 2) write the seven AI-AtomGen-diffract*-dft_3d-test-*.csv.zip files
python make_csvs.py --gen gen_greedy.json --out .
