#!/bin/bash
set -euo pipefail
# Generative VLM entry for MicroscopyGPT C2DB STEM.
# Base model: unsloth/Qwen3-VL-8B-Instruct, LoRA rank 64.
# Training data: public train split repeated twice plus synthetic STEM
# renders generated from train structures only, with STEM and log FFT
# magnitude panel image input. Test inference reads id, image and question
# only. No test labels are used.
#
# Expected local files beside this script:
# train.parquet and test.parquet from knc6/microscopygpt-c2db-stem,
# common.py, prepare_vlm_data.py, train_vlm.py,
# generate_vlm_batched.py, score_generations.py, make_poscar_rmse.py
#
# Full training and generation used for this submission:
python3 prepare_vlm_data.py --out data_full --fold -1 --synth 30000 --fft-panel
python3 train_vlm.py --data data_full --out ckpt_full --epochs 1 --lr 1e-4 --lora-r 64 --batch 16 --grad-accum 2
python3 prepare_vlm_data.py --out data_test --split test --fft-panel
python3 generate_vlm_batched.py --ckpt ckpt_full --data data_test/test.jsonl --samples 8 --batch 8 --temperature 0.6 --top-p 0.92 --out test_generations.jsonl
python3 score_generations.py --gen test_generations.jsonl --write-csv-dir .
python3 make_poscar_rmse.py --generations test_generations.jsonl --out-dir .
