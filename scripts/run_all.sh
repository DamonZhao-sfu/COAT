#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")

bash "${SCRIPT_DIR}/prepare_data.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/train_vae.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp1_memory_baselines.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp2_plan_exploration.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp3_dynamic_selection.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp4_ablations.sh" "${ARGS[@]}"
bash "${SCRIPT_DIR}/exp5_transfer.sh" "${ARGS[@]}"
