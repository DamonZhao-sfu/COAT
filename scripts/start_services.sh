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
RERANK_MODEL="${COAT_RERANK_MODEL:-Qwen/Qwen3-Reranker-0.6B}"
COLBERT_MODEL="${COAT_COLBERT_MODEL:-lightonai/GTE-ModernColBERT-v1}"

echo "vLLM Agent Server: vllm serve ${AGENT_MODEL} --port 8000 --data-parallel-size 2"
echo "Embedding Server: vllm serve ${EMBED_MODEL} --task embed --port 8021"
echo "Reranker Server: vllm serve ${RERANK_MODEL} --task score --port 8041"
echo "ColBERT Server (PyLate / FastAPI /v1/rerank): python -m coat.services.colbert_server --model ${COLBERT_MODEL} --port 8042"
echo "AgentGym Env Servers (start separately per benchmark):"
echo "  alfworld     -> ${COAT_ALFWORLD_ENV_URL:-http://127.0.0.1:36001}"
echo "  scienceworld -> ${COAT_SCIENCEWORLD_ENV_URL:-http://127.0.0.1:36002}"
echo "  webshop      -> ${COAT_WEBSHOP_ENV_URL:-http://127.0.0.1:36003}"
echo "PostgreSQL + pgvector DSN: ${COAT_DB_DSN:-postgresql://postgres@127.0.0.1:5432/coat_tridb}"

if [ "${DRY_RUN}" -eq 1 ]; then
  exit 0
fi

command -v vllm >/dev/null 2>&1 || { echo "vllm binary not found in PATH" >&2; exit 1; }
vllm serve "${AGENT_MODEL}" --port 8000 --data-parallel-size 2 &
vllm serve "${EMBED_MODEL}" --task embed --port 8021 &
vllm serve "${RERANK_MODEL}" --task score --port 8041 &
if "${PYTHON_BIN}" -c "import pylate, fastapi, uvicorn" >/dev/null 2>&1; then
  "${PYTHON_BIN}" -m coat.services.colbert_server --model "${COLBERT_MODEL}" --port 8042 &
else
  echo "WARNING: pylate/fastapi/uvicorn not installed; start your ColBERT /v1/rerank service on port 8042." >&2
fi
wait
