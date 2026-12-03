#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "$@"
  fi
}

run_cmd python3 -m venv "${REPO_ROOT}/.venv"
run_cmd "${REPO_ROOT}/.venv/bin/pip" install --upgrade pip
run_cmd "${REPO_ROOT}/.venv/bin/pip" install -r "${REPO_ROOT}/requirements.txt"
run_cmd "${REPO_ROOT}/.venv/bin/pip" install -e "${REPO_ROOT}" --no-deps

run_cmd python3 -m venv "${REPO_ROOT}/.venv-baselines"
run_cmd "${REPO_ROOT}/.venv-baselines/bin/pip" install --upgrade pip
run_cmd "${REPO_ROOT}/.venv-baselines/bin/pip" install -r "${REPO_ROOT}/requirements-baselines.txt"
