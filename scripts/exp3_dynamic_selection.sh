#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
DATASET=""
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    --dataset=*) DATASET="${arg#*=}" ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

if [ -n "${DATASET}" ]; then
  DATASETS=("${DATASET}")
elif [ "${MODE}" = "smoke" ]; then
  DATASETS=("scienceworld")
else
  DATASETS=("alfworld" "scienceworld" "webshop")
fi

for ds in "${DATASETS[@]}"; do
  CMD=("${PYTHON_BIN}" -m coat.experiments.run_dynamic_selection --dataset "${ds}" --mode "${MODE}" --out "${COAT_RESULTS_DIR}/exp3_dynamic_selection/${ds}")
  echo "+ ${CMD[*]}"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "${CMD[@]}"
  fi
done
