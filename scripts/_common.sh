#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export COAT_DATA_DIR="${COAT_DATA_DIR:-${REPO_ROOT}/data}"
export COAT_RESULTS_DIR="${COAT_RESULTS_DIR:-${REPO_ROOT}/results}"
export COAT_MODELS_DIR="${COAT_MODELS_DIR:-${REPO_ROOT}/models}"
export COAT_NUM_THREADS="${COAT_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${COAT_NUM_THREADS}}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${COAT_NUM_THREADS}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-${COAT_NUM_THREADS}}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-${COAT_NUM_THREADS}}"
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-${COAT_NUM_THREADS}}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-${COAT_NUM_THREADS}}"

resolve_python() {
  if [ -n "${COAT_PYTHON:-}" ]; then
    echo "${COAT_PYTHON}"
  elif [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
    echo "${REPO_ROOT}/.venv/bin/python"
  else
    command -v python3
  fi
}

PYTHON_BIN="$(resolve_python)"
