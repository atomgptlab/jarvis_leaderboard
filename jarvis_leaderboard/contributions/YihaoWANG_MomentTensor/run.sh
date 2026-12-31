#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON:-python}" -B "$here/run.py" "$@"
