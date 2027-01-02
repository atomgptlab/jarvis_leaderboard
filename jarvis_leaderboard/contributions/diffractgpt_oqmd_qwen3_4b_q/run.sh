#!/bin/bash
# DiffractGPT on OQMD v1.8 (XRD peaks as momentum transfer Q): greedy generation with the fine-tuned adapter on all 18,479 test
# records, then packaging into the leaderboard csv.zip files.
# Generations, merge/score/build scripts and provenance (README.md) are kept on atomgptcluster in
# /data/kchoudh2/DifferentialXRD/runs/oqmd_full/ (gen_full_q_greedy.json, build_oqmd_lb.py).
# Dataset: https://huggingface.co/datasets/knc6/characterizationbench
python build_oqmd_lb.py
