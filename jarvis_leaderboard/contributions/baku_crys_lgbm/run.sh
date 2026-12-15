#!/bin/bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NJ=4 CRYS_MD=0
PY=/home/ubuntu/baku_matbench/venv/bin/python
$PY -u runs/hc_stageA.py test
echo EXIT $?
