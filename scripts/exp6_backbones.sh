#!/usr/bin/env bash
set -euo pipefail

# Experiment 6: Cross-LLM-Agents Evaluation (Paper Section 7.7, Table 8).
# Runs COAT's 50-evaluation exploration + dynamic selector calibration per LLM backbone.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
BACKBONE="${COAT_AGENT_MODEL:-Qwen/Qwen3.8-27B}"
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    --model=*) BACKBONE="${arg#*=}" ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

export COAT_AGENT_MODEL="${BACKBONE}"
SAFE_TAG="$(echo "${BACKBONE}" | tr '/: ' '___')"

if [ "${MODE}" = "smoke" ]; then
  DATASETS=("scienceworld")
else
  DATASETS=("alfworld" "scienceworld" "webshop")
fi

for ds in "${DATASETS[@]}"; do
  EXP2_OUT="${COAT_RESULTS_DIR}/exp6_backbones/${SAFE_TAG}/exp2/${ds}"
  EXP3_OUT="${COAT_RESULTS_DIR}/exp6_backbones/${SAFE_TAG}/exp3/${ds}"
  CMD1=("${PYTHON_BIN}" -m coat.experiments.run_plan_exploration --dataset "${ds}" --methods coat --mode "${MODE}" --out "${EXP2_OUT}")
  CMD2=("${PYTHON_BIN}" -m coat.experiments.run_dynamic_selection --dataset "${ds}" --mode "${MODE}" --exp2-dir "${EXP2_OUT}" --out "${EXP3_OUT}")
  echo "+ ${CMD1[*]}"
  echo "+ ${CMD2[*]}"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "${CMD1[@]}"
    "${CMD2[@]}"
  fi
done
