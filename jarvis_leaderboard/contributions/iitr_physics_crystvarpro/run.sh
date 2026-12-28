#!/usr/bin/env bash
set -euo pipefail

# JARVIS-Leaderboard reproduction script for CrystVarPro-DualViewL1
# Benchmark: AI-AtomGen-stem_a-c2db-test-mae (knc6/microscopygpt-c2db-stem, 352 test images)
#
# Provenance and pinned artifact digests:
#   Source repository:       https://github.com/akp0008/MicroscopyGPT
#   Source code ref:         v1.0.2 (packaging/documentation commit layered on v1.0.0-frozen-science)
#   Frozen science commit:   988c9e465b0d51157e9288a56e36e93ddd26b5f7 (tag: v1.0.0-frozen-science)
#   Model bundle release:    https://github.com/akp0008/MicroscopyGPT/releases/download/v1.0.0/phase3_model_bundle.pkl
#   Model bundle SHA256:     968c1cf29f3288540bcb8eb8b2b2ea56b5cc9761a7684d7acd9694e6dee16900
#   Dataset (HuggingFace):   knc6/microscopygpt-c2db-stem @ 0db756fb10712364f3f870e17dea2ae18442ee37
#   Prediction zip SHA256:   a1d0927688bc324262b3cc514fa5259221e04cf10c15f3da44865b4a20fba446
#
# Execution modes:
#   1. Inside a MicroscopyGPT checkout (`../../scripts/make_submission.sh` present):
#      runs `scripts/make_submission.sh` to a temporary archive and compares it against
#      `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` using `scripts/verify_frozen_predictions.py`.
#   2. Standalone inside `jarvis_leaderboard/contributions/iitr_physics_crystvarpro/`:
#      clones `https://github.com/akp0008/MicroscopyGPT.git` at `MICROSCOPYGPT_REF` (default `v1.0.2`),
#      downloads and SHA256-verifies the `v1.0.0` model bundle and pinned test input images/questions,
#      regenerates the 352 predictions, and checks exact agreement (`max_abs_diff == 0.0`) against
#      `AI-AtomGen-stem_a-c2db-test-mae.csv.zip` without reading test targets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MICROSCOPYGPT_GIT_URL="${MICROSCOPYGPT_GIT_URL:-https://github.com/akp0008/MicroscopyGPT.git}"
MICROSCOPYGPT_REF="${MICROSCOPYGPT_REF:-77097b9a9360737e5ada0f554ae020dc277bb5f5}"  # tag: v1.0.2

if [ -z "${PYTHON_BIN:-}" ]; then
  if command -v python3 >/dev/null 2>&1 && python3 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  elif [ -x "/usr/bin/python3.8" ] && /usr/bin/python3.8 -c "import numpy, scipy, sklearn, pandas, PIL, ase" >/dev/null 2>&1; then
    PYTHON_BIN="/usr/bin/python3.8"
  else
    PYTHON_BIN="python3"
  fi
fi
export PYTHON_BIN

if [ -f "${CANDIDATE_REPO_ROOT}/scripts/make_submission.sh" ] && [ -f "${CANDIDATE_REPO_ROOT}/scripts/predict_submission.py" ]; then
  cd "${CANDIDATE_REPO_ROOT}"
  TEMP_OUT="$(mktemp "${TMPDIR:-/tmp}/crystvarpro_repro_XXXXXX.csv.zip")"
  trap 'rm -f "${TEMP_OUT}"' EXIT
  bash "${CANDIDATE_REPO_ROOT}/scripts/make_submission.sh" "${TEMP_OUT}"
  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip" ]; then
    "${PYTHON_BIN}" "${CANDIDATE_REPO_ROOT}/scripts/verify_frozen_predictions.py" \
      --candidate "${TEMP_OUT}" \
      --reference "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
  else
    cp "${TEMP_OUT}" "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
  fi
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/microscopygpt_standalone_XXXXXX")"
  trap 'rm -rf "${WORK_DIR}"' EXIT
  echo "[run.sh] Cloning ${MICROSCOPYGPT_GIT_URL} (ref=${MICROSCOPYGPT_REF})..."
  git clone "${MICROSCOPYGPT_GIT_URL}" "${WORK_DIR}/MicroscopyGPT"
  cd "${WORK_DIR}/MicroscopyGPT"
  git checkout "${MICROSCOPYGPT_REF}"

  REGEN_ZIP="${WORK_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
  bash scripts/make_submission.sh "${REGEN_ZIP}"

  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip" ]; then
    "${PYTHON_BIN}" scripts/verify_frozen_predictions.py \
      --candidate "${REGEN_ZIP}" \
      --reference "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
  else
    cp "${REGEN_ZIP}" "${SCRIPT_DIR}/AI-AtomGen-stem_a-c2db-test-mae.csv.zip"
  fi
fi
