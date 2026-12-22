#!/usr/bin/env bash
set -euo pipefail

# JARVIS-Leaderboard reproduction script for CrystalFlowNet (iitr_physics_condcrystalflow).
# Benchmarks (7 AI-AtomGen C2DB STEM archives, 352 test micrographs):
#   AI-AtomGen-stem-c2db-test-rmse.csv.zip
#   AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MICROSCOPYGPT_GIT_URL="${MICROSCOPYGPT_GIT_URL:-https://github.com/akp0008/MicroscopyGPT.git}"
MICROSCOPYGPT_REF="${MICROSCOPYGPT_REF:-v5.0.2}"
MICROSCOPYGPT_COMMIT_SHA="${MICROSCOPYGPT_COMMIT_SHA:-d324dc88025c197891d9e50d17338e9b08eb2661}"
export CRYSTALFLOWNET_BUNDLE_SHA256="${CRYSTALFLOWNET_BUNDLE_SHA256:-54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHON_BIN

VERIFY_EXTRA_ARGS=(--allow-nonexact-poscar --allow-nonexact-sha)
GPU_NAME="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>/dev/null || echo "")"
if [ "${CRYSTALFLOWNET_ALLOW_CROSS_DEVICE_TOL:-0}" = "1" ] || [ "${CRYSTALFLOWNET_DEVICE:-auto}" = "cpu" ] || [ -z "${GPU_NAME}" ] || [[ "${GPU_NAME}" != *"Quadro P2200"* ]]; then
  VERIFY_EXTRA_ARGS+=(--scalar-tol 0.5)
else
  VERIFY_EXTRA_ARGS+=(--scalar-tol 0.05)
fi

if [ -f "${CANDIDATE_REPO_ROOT}/scripts/run_inference.sh" ] && \
   [ -f "${CANDIDATE_REPO_ROOT}/scripts/predict.py" ]; then
  cd "${CANDIDATE_REPO_ROOT}"
  TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crystalflownet_repro_XXXXXX")"
  trap 'rm -rf "${TEMP_DIR}"' EXIT
  bash "${CANDIDATE_REPO_ROOT}/scripts/run_inference.sh" "${TEMP_DIR}"
  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" "${CANDIDATE_REPO_ROOT}/scripts/verify_archives.py" \
      --candidate-dir "${TEMP_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${TEMP_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/microscopygpt_standalone_XXXXXX")"
  trap 'rm -rf "${WORK_DIR}"' EXIT
  echo "[run.sh] Cloning ${MICROSCOPYGPT_GIT_URL} (ref=${MICROSCOPYGPT_REF})..."
  git clone "${MICROSCOPYGPT_GIT_URL}" "${WORK_DIR}/MicroscopyGPT"
  cd "${WORK_DIR}/MicroscopyGPT"
  git checkout "${MICROSCOPYGPT_REF}"
  ACTUAL_COMMIT_SHA="$(git rev-parse HEAD)"
  if [ -n "${MICROSCOPYGPT_COMMIT_SHA}" ] && [ "${ACTUAL_COMMIT_SHA}" != "${MICROSCOPYGPT_COMMIT_SHA}" ]; then
    echo "[run.sh] Commit SHA mismatch: expected ${MICROSCOPYGPT_COMMIT_SHA}, got ${ACTUAL_COMMIT_SHA}" >&2
    exit 1
  fi

  if ! "${PYTHON_BIN}" -c "import torch, jarvis, pymatgen, pyarrow" >/dev/null 2>&1; then
    "${PYTHON_BIN}" -m pip install -r requirements.txt
  fi

  REGEN_DIR="${WORK_DIR}/regen_archives"
  mkdir -p "${REGEN_DIR}"
  bash scripts/run_inference.sh "${REGEN_DIR}"

  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" scripts/verify_archives.py \
      --candidate-dir "${REGEN_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${REGEN_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
fi
