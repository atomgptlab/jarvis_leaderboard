#!/usr/bin/env bash
# JARVIS-Leaderboard reproduction script for STEM-FlowMM
# (faridf/microscopygpt-stem-generative-tier100).
#
# Regenerates the seven AI-AtomGen c2db_stem submission archives by running
# inference from the five shipped fold checkpoints of the published source
# repository, pinned to commit fd34cc59f68f3dae1215ba366c5626d3ea77ba07.
#
# The regenerated archives are written to ./reproduced/ and compared with the
# submitted archives in this directory. Sampling draws random noise, and results
# can depend on the hardware backend, so regenerated predictions may differ
# slightly from the submitted files. The submitted archives are the ones scored.
#
# Environment variables:
#   PYTHON_BIN  Python interpreter to use (default: python3)
#   WORKERS     process-pool workers for the guidance step (default: 6)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_URL="https://github.com/faridf/microscopygpt-stem-generative-tier100.git"
SRC_COMMIT="fd34cc59f68f3dae1215ba366c5626d3ea77ba07"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORKERS="${WORKERS:-6}"

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/stem_flowmm_repro_XXXXXX")"
echo "[run.sh] Cloning ${SRC_URL} at ${SRC_COMMIT} into ${WORK_DIR}"
git clone "${SRC_URL}" "${WORK_DIR}/src"
cd "${WORK_DIR}/src"
git checkout --quiet "${SRC_COMMIT}"

echo "[run.sh] Installing requirements"
"${PYTHON_BIN}" -m pip install -r requirements.txt

echo "[run.sh] Running inference from the shipped checkpoints and packaging submissions"
PY="${PYTHON_BIN}" WORKERS="${WORKERS}" bash ./reproduce.sh

OUT_DIR="${HERE}/reproduced"
mkdir -p "${OUT_DIR}"
cp runs/submission/AI-AtomGen-stem*-c2db-test-*.csv.zip "${OUT_DIR}/"

echo "[run.sh] Evaluating regenerated submission files"
"${PYTHON_BIN}" scripts/evaluate_submission.py --submission-dir "${OUT_DIR}"

echo "[run.sh] Comparing regenerated archives with submitted archives"
"${PYTHON_BIN}" - "${HERE}" "${OUT_DIR}" <<'PY'
import csv
import io
import sys
import zipfile
from pathlib import Path

submitted, regenerated = map(Path, sys.argv[1:3])
names = [
    "AI-AtomGen-stem-c2db-test-rmse.csv.zip",
    "AI-AtomGen-stem_a-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_b-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_c-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_alpha-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_beta-c2db-test-mae.csv.zip",
    "AI-AtomGen-stem_gamma-c2db-test-mae.csv.zip",
]

def rows(path):
    with zipfile.ZipFile(path) as z:
        text = z.read(z.namelist()[0]).decode()
    return {r["id"]: r for r in csv.DictReader(io.StringIO(text))}

for name in names:
    a = rows(submitted / name)
    b = rows(regenerated / name)
    common = sorted(set(a) & set(b))
    same = sum(a[i]["prediction"] == b[i]["prediction"] for i in common)
    line = f"{name}: submitted={len(a)} regenerated={len(b)} identical_predictions={same}/{len(common)}"
    if "rmse" not in name and common:
        diffs = [abs(float(a[i]["prediction"]) - float(b[i]["prediction"])) for i in common]
        line += f" mean_abs_prediction_difference={sum(diffs)/len(diffs):.6f}"
    print(line)
PY

echo "[run.sh] Working copy kept at ${WORK_DIR}/src"
