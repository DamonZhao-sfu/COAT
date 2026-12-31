#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

if [ "${MODE}" = "smoke" ]; then
  PAIRS=("alfworld:scienceworld")
else
  PAIRS=("alfworld:scienceworld" "scienceworld:alfworld" "alfworld:webshop" "scienceworld:webshop" "webshop:alfworld" "webshop:scienceworld")
fi

for pair in "${PAIRS[@]}"; do
  SRC="${pair%%:*}"
  TGT="${pair##*:}"
  CMD=("${PYTHON_BIN}" -m coat.experiments.run_transfer --source "${SRC}" --target "${TGT}" --mode "${MODE}" --out "${COAT_RESULTS_DIR}/exp5_transfer/${SRC}_to_${TGT}")
  echo "+ ${CMD[*]}"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "${CMD[@]}"
  fi
done
