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

AGENT_MODEL="${COAT_AGENT_MODEL:-Qwen/Qwen3.8-27B}"
EMBED_MODEL="${COAT_EMBED_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
COLBERT_MODEL="${COAT_COLBERT_MODEL:-lightonai/GTE-ModernColBERT-v1}"
RERANK_MODEL="${COAT_RERANK_MODEL:-Qwen/Qwen3-Reranker-0.6B}"

mkdir -p "${COAT_MODELS_DIR}"

download_hf() {
  local repo_id="$1"
  local target_dir="${COAT_MODELS_DIR}/${repo_id//\//__}"
  echo "+ hf_download https://huggingface.co/${repo_id} -> ${target_dir}"
  if [ "${DRY_RUN}" -eq 0 ]; then
    "${PYTHON_BIN}" -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${repo_id}', local_dir='${target_dir}')"
  fi
}

download_hf "${EMBED_MODEL}"
download_hf "${COLBERT_MODEL}"
download_hf "${RERANK_MODEL}"
download_hf "${AGENT_MODEL}"
