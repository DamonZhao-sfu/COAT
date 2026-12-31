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

CMD=("${PYTHON_BIN}" -m coat.experiments.run_memory_baselines --mode "${MODE}" --out "${COAT_RESULTS_DIR}/exp1_memory_baselines")
echo "+ ${CMD[*]}"
if [ "${DRY_RUN}" -eq 0 ]; then
  "${CMD[@]}"
fi
