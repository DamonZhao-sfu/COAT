#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
LATENT_DIM=32
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    --d=*) LATENT_DIM="${arg#*=}" ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

OUT_DIR="${COAT_RESULTS_DIR}/phase1_vae"
CMD=("${PYTHON_BIN}" -m coat.vae.train --out "${OUT_DIR}" --d "${LATENT_DIM}")
if [ "${MODE}" = "smoke" ]; then
  CMD+=(--smoke)
fi

echo "+ ${CMD[*]}"
if [ "${DRY_RUN}" -eq 0 ]; then
  "${CMD[@]}"
fi
