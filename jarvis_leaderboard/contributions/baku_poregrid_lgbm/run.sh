#!/bin/bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/ubuntu/baku_matbench/venv/bin/python
$PY -u runs/hmof_co2_final.py val && $PY -u runs/hmof_co2_final.py test
echo EXIT $?
