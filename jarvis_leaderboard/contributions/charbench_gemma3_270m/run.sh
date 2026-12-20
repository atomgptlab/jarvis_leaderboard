#!/bin/bash
# CharacterizationBench AtomGen contribution: charbench_gemma3_270m
# Inverse model: chemical formula + space group + characterization peaks (text) -> crystal structure.
# Base model: unsloth/gemma-3-270m-it-unsloth-bnb-4bit, QLoRA (r=16, alpha=16) fine-tuned with AtomGPT,
# up to 50 epochs with early stopping on a validation set carved from the train split.
# Benchmarks: edos ins ir nqr raman uvvis diffract (dataset ramandb for raman, dft_3d for the rest)
# Code: https://github.com/atomgptlab/atomgpt
# Test materials for which no structure was generated are submitted as a
# placeholder (one H atom in the train-mean cell): unmatched for RMSE, train-mean
# lattice values for the MAE benchmarks.
set -e
for PROBE in edos ins ir nqr raman uvvis diffract; do
    if [ "$PROBE" = "raman" ]; then DATASET=ramandb; else DATASET=dft_3d; fi
    # 1) train on the benchmark train split and generate structures for the test split
    atomgpt_train --config_name configs/charbench_gemma3_270m/$PROBE/config.json
    # 2) write AI-AtomGen-$PROBE*-$DATASET-test-*.csv.zip from the generated POSCARs
    python make_atomgen.py --probe $PROBE --dataset $DATASET --method charbench_gemma3_270m \
        --gen runs/charbench_gemma3_270m/$PROBE/predictions.csv
done
