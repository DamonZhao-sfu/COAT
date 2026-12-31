import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@dataclass(frozen=True)
class RuntimeConfig:
    data_dir: Path
    results_dir: Path
    models_dir: Path
    db_dsn: str
    vllm_url: str
    agent_model: str
    agent_api_key: str
    embed_url: str
    embed_model: str
    rerank_url: str
    rerank_model: str
    colbert_url: str
    colbert_model: str
    proposer_url: str
    proposer_model: str
    proposer_api_key: str
    alfworld_env_url: str
    scienceworld_env_url: str
    webshop_env_url: str
    temperature: float = 0.0
    top_p: float = 1.0


def load_runtime_config() -> RuntimeConfig:
    defaults = load_json_config("coat_default.json").get("serving", {})
    default_temp = float(defaults.get("temperature", 0.0))
    default_top_p = float(defaults.get("top_p", 1.0))
    return RuntimeConfig(
        data_dir=Path(os.environ.get("COAT_DATA_DIR", str(REPO_ROOT / "data"))),
        results_dir=Path(
            os.environ.get("COAT_RESULTS_DIR", str(REPO_ROOT / "results"))
        ),
        models_dir=Path(os.environ.get("COAT_MODELS_DIR", str(REPO_ROOT / "models"))),
        db_dsn=os.environ.get(
            "COAT_DB_DSN", "postgresql://postgres@127.0.0.1:5432/coat_tridb"
        ),
        vllm_url=os.environ.get("COAT_VLLM_URL", "http://127.0.0.1:8000/v1"),
        agent_model=os.environ.get("COAT_AGENT_MODEL", "Qwen/Qwen3.8-27B"),
        agent_api_key=os.environ.get(
            "COAT_AGENT_API_KEY",
            os.environ.get("OPENAI_API_KEY", os.environ.get("ANTHROPIC_API_KEY", "")),
        ),
        embed_url=os.environ.get("COAT_EMBED_URL", "http://127.0.0.1:8021/v1"),
        embed_model=os.environ.get("COAT_EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
        rerank_url=os.environ.get("COAT_RERANK_URL", "http://127.0.0.1:8041/v1"),
        rerank_model=os.environ.get("COAT_RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B"),
        colbert_url=os.environ.get("COAT_COLBERT_URL", "http://127.0.0.1:8042/v1"),
        colbert_model=os.environ.get(
            "COAT_COLBERT_MODEL", "lightonai/GTE-ModernColBERT-v1"
        ),
        proposer_url=os.environ.get(
            "COAT_PROPOSER_URL",
            os.environ.get("COAT_VLLM_URL", "http://127.0.0.1:8000/v1"),
        ),
        proposer_model=os.environ.get(
            "COAT_PROPOSER_MODEL",
            os.environ.get("COAT_AGENT_MODEL", "Qwen/Qwen3.8-27B"),
        ),
        proposer_api_key=os.environ.get(
            "COAT_PROPOSER_API_KEY", os.environ.get("OPENAI_API_KEY", "")
        ),
        alfworld_env_url=os.environ.get(
            "COAT_ALFWORLD_ENV_URL", "http://127.0.0.1:36001"
        ),
        scienceworld_env_url=os.environ.get(
            "COAT_SCIENCEWORLD_ENV_URL", "http://127.0.0.1:36002"
        ),
        webshop_env_url=os.environ.get(
            "COAT_WEBSHOP_ENV_URL", "http://127.0.0.1:36003"
        ),
        temperature=float(os.environ.get("COAT_TEMPERATURE", str(default_temp))),
        top_p=float(os.environ.get("COAT_TOP_P", str(default_top_p))),
    )


def load_json_config(name: str) -> dict:
    path = CONFIG_DIR / name
    return json.loads(path.read_text(encoding="utf-8"))


def configure_cpu_threads(default_threads: int = 4) -> int:
    n = max(1, int(os.environ.get("COAT_NUM_THREADS", str(default_threads))))
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(var, str(n))
    try:
        import torch

        torch.set_num_threads(n)
    except Exception:
        pass
    return n
