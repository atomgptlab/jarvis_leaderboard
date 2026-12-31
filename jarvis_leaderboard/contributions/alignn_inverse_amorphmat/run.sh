#!/bin/bash
# ALIGNN-Inverse (ALIGNN-CSP diffusion) on the AmorphMat aff80 test split:
# generate one glass per test entry at the requested density, then score.
# Scripts: https://github.com/atomgptlab/amorphousmat (4_alignn_inverse)
#   CKPT  trained ALIGNN-CSP checkpoint (best_model.pt, see train.sh)
#   SPLIT aff80 split directory from build_split.py / build_csp_data.py
set -e
: "${CKPT:?}" "${SPLIT:?}"
git clone https://github.com/atomgptlab/amorphousmat.git
cd amorphousmat/4_alignn_inverse
python eval_csp.py --checkpoint "$CKPT" --data "$SPLIT/test.json" \
    --out csp_eval_test.json
