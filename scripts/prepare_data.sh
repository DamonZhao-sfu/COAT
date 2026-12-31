#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

MODE="full"
DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --smoke) MODE="smoke" ;;
    --dry-run) DRY_RUN=1 ;;
    --full) MODE="full" ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "$@"
  fi
}

if [ "${MODE}" = "smoke" ]; then
  run_cmd "${PYTHON_BIN}" -m coat.data.prepare --mode smoke --data-dir "${COAT_DATA_DIR}" --datasets alfworld scienceworld webshop
  exit 0
fi

RAW_DIR="${COAT_DATA_DIR}/raw"
run_cmd mkdir -p "${RAW_DIR}"

if [ ! -d "${RAW_DIR}/alfworld" ]; then
  run_cmd git clone --depth 1 https://github.com/alfworld/alfworld.git "${RAW_DIR}/alfworld"
fi
if [ ! -d "${RAW_DIR}/ScienceWorld" ]; then
  run_cmd git clone --depth 1 https://github.com/allenai/ScienceWorld.git "${RAW_DIR}/ScienceWorld"
fi
if [ ! -d "${RAW_DIR}/WebShop" ]; then
  run_cmd git clone --depth 1 https://github.com/princeton-nlp/WebShop.git "${RAW_DIR}/WebShop"
fi
if [ ! -d "${RAW_DIR}/AgentGym" ]; then
  run_cmd git clone --depth 1 https://github.com/WooooDyy/AgentGym.git "${RAW_DIR}/AgentGym"
fi
if [ ! -d "${RAW_DIR}/AgentTraj-L" ]; then
  run_cmd "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='AgentGym/AgentTraj-L', repo_type='dataset', local_dir='${RAW_DIR}/AgentTraj-L')"
fi

run_cmd "${PYTHON_BIN}" -m coat.data.prepare --mode full --data-dir "${COAT_DATA_DIR}" --datasets alfworld scienceworld webshop
