#!/usr/bin/env bash
set -euo pipefail

# JARVIS-Leaderboard reproduction script for CrystalFlowNet-V5 (v5.0.0-neural).
# Benchmarks (7 AI-AtomGen C2DB STEM archives, 352 test micrographs):
#   AI-AtomGen-stem-c2db-test-rmse.csv.zip
#   AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip
#
# Execution modes:
#   1. Inside a MicroscopyGPT checkout (`../../scripts/neural_gen/make_neural_submission.sh` present):
#      regenerates all 7 archives into a temporary directory and compares them against this
#      directory (`contributions/iitr_physics_condcrystalflow`) using `verify_generative_archives.py`.
#   2. Standalone inside `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`:
#      clones `MICROSCOPYGPT_GIT_URL` at `MICROSCOPYGPT_REF` (default `v5.0.0-neural`),
#      downloads and SHA-256 checks `crystalflownet_v5_neural_bundle.pt.gz` and the test inputs (`id`, `image`, `question`),
#      regenerates all 7 archives, and compares them against `SCRIPT_DIR`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MICROSCOPYGPT_GIT_URL="${MICROSCOPYGPT_GIT_URL:-https://github.com/akp0008/MicroscopyGPT.git}"
MICROSCOPYGPT_REF="${MICROSCOPYGPT_REF:-v5.0.0-neural}"
MICROSCOPYGPT_COMMIT_SHA="${MICROSCOPYGPT_COMMIT_SHA:-fab2527c224d82d4bcadbfbe963080002c430b1e}"
export CRYSTALFLOWNET_V5_BUNDLE_SHA256="${CRYSTALFLOWNET_V5_BUNDLE_SHA256:-54176b1059d96a61e481695180fe0c5df31a5910cc6024e42214726e66ec6d53}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHON_BIN

VERIFY_EXTRA_ARGS=(--allow-nonexact-poscar --allow-nonexact-sha)
GPU_NAME="$("${PYTHON_BIN}" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>/dev/null || echo "")"
if [ "${CRYSTALFLOWNET_ALLOW_CROSS_DEVICE_TOL:-0}" = "1" ] || [ "${CRYSTALFLOWNET_DEVICE:-auto}" = "cpu" ] || [ -z "${GPU_NAME}" ] || [[ "${GPU_NAME}" != *"Quadro P2200"* ]]; then
  VERIFY_EXTRA_ARGS+=(--scalar-tol 0.5)
else
  VERIFY_EXTRA_ARGS+=(--scalar-tol 0.05)
fi

if [ -f "${CANDIDATE_REPO_ROOT}/scripts/neural_gen/make_neural_submission.sh" ] && \
   [ -f "${CANDIDATE_REPO_ROOT}/scripts/neural_gen/predict_v5_submission.py" ]; then
  cd "${CANDIDATE_REPO_ROOT}"
  TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/crystalflownet_v5_repro_XXXXXX")"
  trap 'rm -rf "${TEMP_DIR}"' EXIT
  bash "${CANDIDATE_REPO_ROOT}/scripts/neural_gen/make_neural_submission.sh" "${TEMP_DIR}"
  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" "${CANDIDATE_REPO_ROOT}/scripts/generative/verify_generative_archives.py" \
      --candidate-dir "${TEMP_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${TEMP_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/microscopygpt_v5_standalone_XXXXXX")"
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
    "${PYTHON_BIN}" -m pip install -r requirements-neural.txt
  fi

  REGEN_DIR="${WORK_DIR}/regen_archives"
  mkdir -p "${REGEN_DIR}"
  bash scripts/neural_gen/make_neural_submission.sh "${REGEN_DIR}"

  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" scripts/generative/verify_generative_archives.py \
      --candidate-dir "${REGEN_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${REGEN_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
fi
