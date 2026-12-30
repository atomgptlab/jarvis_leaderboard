#!/bin/bash
# Recipe for this entry: CHIPS-FF run_main.py with the alignn_ff_omat_ee50
# weights on one GPU, then writes the 10 dft_3d_chipsff leaderboard files.
#   CHIPS_FF  atomgptlab/chipsff checkout on develop (these results: commit 22d6eb3)
#   ALIGNN    atomgptlab/alignn checkout on develop (these results: commit 1e4b0c6)
#   MODEL     alignn_ff_omat_ee50 folder (best_model.pt + config.json); keep the
#             folder name, run_main.py names its output chipsff_frechet_<folder name>
#   BENCH     jarvis_leaderboard/benchmarks/AI/SinglePropertyPrediction
set -e
: "${CHIPS_FF:?}" "${ALIGNN:?}" "${MODEL:?}" "${BENCH:?}"
export OMP_NUM_THREADS=4 MPLBACKEND=Agg PYTHONPATH=$CHIPS_FF:$ALIGNN
python -m chipsff.run_main --alignn_ff --model_path "$MODEL" --device cuda --tasks optimize,elastic,surface,vacancy
python package_leaderboard.py chipsff_frechet_alignn_ff_omat_ee50 "$BENCH" .
