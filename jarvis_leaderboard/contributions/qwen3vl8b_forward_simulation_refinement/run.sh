#!/bin/bash
# Reproduce the seven benchmark files of this contribution: Qwen3-VL-8B with one LoRA adapter writes a structure from
# the STEM picture and the chemical formula, a forward STEM simulation compares that structure with the picture, the
# model writes further proposals by sampling for the records whose proposal the simulation does not reproduce (the
# proposal that agrees best with the picture is kept), and the same model writes the corrected structure from the
# picture, the formula, its current structure and the report of the simulation. Needs one GPU, about 45 minutes on one
# NVIDIA GB10. Set LEADERBOARD to the path of your jarvis_leaderboard checkout.
set -e
: "${LEADERBOARD:?set to the path of your jarvis_leaderboard checkout}"
LEADERBOARD=$(realpath "$LEADERBOARD")
git clone -b v1.1 https://github.com/crhysc/microscopygpt-stem-refinement.git
cd microscopygpt-stem-refinement
bash reproduce.sh "$LEADERBOARD" "$LEADERBOARD/jarvis_leaderboard/contributions/qwen3vl8b_forward_simulation_refinement"
