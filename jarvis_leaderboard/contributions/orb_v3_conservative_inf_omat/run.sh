#!/bin/bash
# Melt-quench density benchmark on the 110 SciGlass glasses
# (sciglass_amorph). Same protocol as the DFT and ALIGNN-FF runs: 6000 K to
# 300 K Berendsen NVT, then variable-cell FIRE to 0.05 eV/A.
# Scripts: https://github.com/atomgptlab/amorphousmat (3_alignnff_meltquench)
set -e
git clone https://github.com/atomgptlab/amorphousmat.git
cd amorphousmat/3_alignnff_meltquench
python make_tasks.py dft_3d bench.jsonl --ids ../data/sciglass_dft.csv
for i in $(seq 0 109); do
    python mlff_benchmark/uff_mq.py --tasks bench.jsonl --index $i \
        --model orb-v3-cons-inf-omat --outdir runs --device cuda
done
python mlff_benchmark/collect.py runs
