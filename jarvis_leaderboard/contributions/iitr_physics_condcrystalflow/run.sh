#!/usr/bin/env bash
set -euo pipefail

# JARVIS-Leaderboard reproduction script for CondCrystalFlowV2-FixedCellRefined
# Benchmarks (7 self-consistent AtomGen C2DB STEM archives, 352 official test images):
#   AI-AtomGen-stem-c2db-test-rmse.csv.zip
#   AI-AtomGen-stem_{a,b,c,alpha,beta,gamma}-c2db-test-mae.csv.zip
#
# Execution modes:
#   1. Inside a MicroscopyGPT checkout (`../../scripts/generative/make_generative_submission.sh` present):
#      runs `scripts/generative/make_generative_submission.sh` into a temporary directory and verifies
#      exact 7-archive parity against this contribution directory via
#      `scripts/generative/verify_generative_archives.py` without reading test targets.
#   2. Standalone inside `jarvis_leaderboard/contributions/iitr_physics_condcrystalflow/`:
#      clones `MICROSCOPYGPT_GIT_URL` at `MICROSCOPYGPT_REF` (default `v2.0.0-atomgen`),
#      downloads and SHA256-verifies `condcrystalflow_v2_bundle.pkl.gz` and pinned test inputs
#      (projecting only `id`, `image`, `question`), regenerates all 7 archives, and verifies parity
#      against this directory without reading test targets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANDIDATE_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

MICROSCOPYGPT_GIT_URL="${MICROSCOPYGPT_GIT_URL:-https://github.com/akp0008/MicroscopyGPT.git}"
MICROSCOPYGPT_REF="${MICROSCOPYGPT_REF:-v2.0.0-atomgen}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTHON_BIN

VERIFY_EXTRA_ARGS=()
HAS_CUDA="$("${PYTHON_BIN}" -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>/dev/null || echo "0")"
if [ "${CONDCRYSTALFLOW_ALLOW_CROSS_DEVICE_TOL:-0}" = "1" ] || [ "${CONDCRYSTALFLOW_DEVICE:-auto}" = "cpu" ] || [ "${HAS_CUDA}" = "0" ]; then
  VERIFY_EXTRA_ARGS+=(--scalar-tol 0.5 --allow-nonexact-poscar --allow-nonexact-sha)
fi

if [ -f "${CANDIDATE_REPO_ROOT}/scripts/generative/make_generative_submission.sh" ] && \
   [ -f "${CANDIDATE_REPO_ROOT}/scripts/generative/predict_generative_submission.py" ]; then
  cd "${CANDIDATE_REPO_ROOT}"
  TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/condcrystalflow_repro_XXXXXX")"
  trap 'rm -rf "${TEMP_DIR}"' EXIT
  bash "${CANDIDATE_REPO_ROOT}/scripts/generative/make_generative_submission.sh" "${TEMP_DIR}"
  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" "${CANDIDATE_REPO_ROOT}/scripts/generative/verify_generative_archives.py" \
      --candidate-dir "${TEMP_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${TEMP_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/microscopygpt_gen_standalone_XXXXXX")"
  trap 'rm -rf "${WORK_DIR}"' EXIT
  echo "[run.sh] Cloning ${MICROSCOPYGPT_GIT_URL} (ref=${MICROSCOPYGPT_REF})..."
  git clone "${MICROSCOPYGPT_GIT_URL}" "${WORK_DIR}/MicroscopyGPT"
  cd "${WORK_DIR}/MicroscopyGPT"
  git checkout "${MICROSCOPYGPT_REF}"

  REGEN_DIR="${WORK_DIR}/regen_archives"
  mkdir -p "${REGEN_DIR}"
  bash scripts/generative/make_generative_submission.sh "${REGEN_DIR}"

  if [ -f "${SCRIPT_DIR}/AI-AtomGen-stem-c2db-test-rmse.csv.zip" ]; then
    "${PYTHON_BIN}" scripts/generative/verify_generative_archives.py \
      --candidate-dir "${REGEN_DIR}" \
      --reference-dir "${SCRIPT_DIR}" \
      "${VERIFY_EXTRA_ARGS[@]}"
  else
    cp "${REGEN_DIR}"/AI-AtomGen-stem*-c2db-test-*.csv.zip "${SCRIPT_DIR}/"
  fi
fi
