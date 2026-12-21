#!/bin/bash
# Reproduce the seven benchmark files of this contribution: Qwen3-VL-8B with one LoRA adapter writes a structure from
# the STEM picture and the chemical formula; a forward STEM simulation compares that structure with the picture and
# writes a report, which also gives the lattice that the simulation code measures from the picture alone; the model
# writes further structures by sampling for the records whose structure the simulation does not reproduce (the
# structure that agrees best with the picture is kept); and the same model writes the corrected structure from the
# picture, the formula, its current structure and the report. Needs one GPU, about 40 minutes on one NVIDIA GB10.
# Set LEADERBOARD to the path of your jarvis_leaderboard checkout. The adapter is downloaded; train_v2.sh in the
# cloned repository trains it from the training split with deterministic GPU algorithms.
set -e
: "${LEADERBOARD:?set to the path of your jarvis_leaderboard checkout}"
LEADERBOARD=$(realpath "$LEADERBOARD")
git clone -b v2.0 https://github.com/crhysc/microscopygpt-stem-refinement.git
cd microscopygpt-stem-refinement
bash reproduce_v2.sh "$LEADERBOARD" "$LEADERBOARD/jarvis_leaderboard/contributions/qwen3vl8b_forward_simulation_refinement_v2"
