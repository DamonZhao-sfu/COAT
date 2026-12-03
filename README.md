# COAT: Co-Optimizing Agent Trajectory Retrieval

Official VLDB artifact repository for **COAT: Co-Optimizing Agent Trajectory Retrieval**.

COAT is a multi-objective optimizer that jointly optimizes cross-storage trajectory retrieval plans and operator configurations over a unified vector--graph--relational store, and dynamically selects per-query plans at serving time.

## Repository Structure

```text
COAT-VLDB-Artifact/
├── coat/
│   ├── grammar/          # Phase I: Typed operator algebra, canonical serialization, DP sampler
│   ├── vae/              # Phase I: Value-aware grammar-masked Transformer VAE
│   ├── optimizer/        # Phase II: Structure Tanimoto GP, qLogNEHVI, pCN MCMC, LLM Proposer, pruning, baselines
│   ├── router/           # Phase III: Near-frontier relaxation, 5-family ensemble, OOF scale & lambda replay
│   ├── store/            # Unified PostgreSQL 16 + pgvector + TriDB executor, rerankers, agent evaluator
│   ├── baselines/        # Experience-memory baselines (NoMemory, ExpeL, Mem^p, A-MEM, ExpHarness, EXG, G-Memory)
│   ├── data/             # Benchmark ingestion, 80/20 splitting, and deterministic smoke simulator
│   └── experiments/      # Unified CLI entry points for Experiments 1-5 and ablations
├── configs/              # Benchmark specs, COAT hyperparameters, baseline configs
├── sql/                  # PostgreSQL 16 + pgvector + TriDB DDL and indexes
├── data/                 # Dataset inventory, official download links, schema notes
├── scripts/              # End-to-end setup, download, data prep, experiment, and smoke-test scripts
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── requirements-baselines.txt
└── REPRODUCIBILITY.md
```

## Hardware and Software Requirements

- **OS**: Linux (tested on Ubuntu 22.04 / 24.04)
- **Python**: 3.11+
- **Full-Scale GPU Experiments (Paper §7.1)**:
  - 2× NVIDIA RTX PRO 6000 GPUs (96 GB VRAM each) or equivalent multi-GPU node for vLLM serving (`Qwen/Qwen3.8-27B`) and local retrieval models
  - 40 CPU cores, 125 GB RAM
  - PostgreSQL 16 with [`pgvector`](https://github.com/pgvector/pgvector) and [`TriDB`](https://github.com/ConsultingFuture4200/tridb) native graph extension
- **Quick Smoke Test (CPU-Only)**:
  - Any modern CPU with >= 8 GB RAM (completes in ~1 minute with zero external GPUs or API keys)

## Quick Start: Kick-the-Tires Smoke Test

Verify the full codebase, grammar engine, Phase I VAE training & masked decoding, Phase II decoupled BO & baselines, Phase III 5-family ensemble router & offline replay calibration, and cross-dataset transfer on CPU:

```bash
bash scripts/smoke_test.sh
```

To run with a specific Python interpreter (e.g., an existing virtualenv):

```bash
COAT_PYTHON=/path/to/python bash scripts/smoke_test.sh
```

## Claims-to-Artifact Mapping

| Paper Section | Figures / Tables | Script | Primary Output |
| :--- | :--- | :--- | :--- |
| §4 & Appendix B | Table 9 (VAE dim reconstruction) | `scripts/train_vae.sh` | `results/phase1_vae/vae_d32_metrics.json` |
| §7.2 End-to-End Memory Systems | Fig. 7, Table 3, Table 13 | `scripts/exp1_memory_baselines.sh` | `results/exp1_memory_baselines/memory_baselines_summary.json` |
| §7.3 Multi-Objective Plan Exploration | Figs. 8–9, Tables 4–5 | `scripts/exp2_plan_exploration.sh` | `results/exp2_plan_exploration/<dataset>/exploration_summary.json` |
| §7.4 Dynamic Plan Selection | Tables 5–6, Fig. 14 | `scripts/exp3_dynamic_selection.sh` | `results/exp3_dynamic_selection/<dataset>/dynamic_selection_report.json` |
| §7.5 & Appendices A–E Ablations | Fig. 4, Fig. 10, Fig. 11, Fig. 13, Tables 7–8, 10–12 | `scripts/exp4_ablations.sh` | `results/exp4_ablations/scienceworld/ablations_summary.json` |
| §7.6 Cross-Dataset Transfer | Fig. 12 | `scripts/exp5_transfer.sh` | `results/exp5_transfer/<src>_to_<tgt>/transfer_summary.json` |

## Full Reproduction Guide

### 1. Environment Installation

```bash
bash scripts/setup_env.sh
```

Alternatively, build and run via Docker:

```bash
docker build -t coat-vldb .
docker run --rm coat-vldb
```

### 2. Model Downloads

Download the open-weights agent, embedding, ColBERT, and cross-encoder models from Hugging Face:

```bash
bash scripts/download_models.sh
```

| Role | Model | Official Link |
| :--- | :--- | :--- |
| Agent Backbone | `Qwen/Qwen3.8-27B` | https://huggingface.co/Qwen/Qwen3.8-27B |
| Dense Embedding (1024-d) | `Qwen/Qwen3-Embedding-0.6B` | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B |
| ColBERT Reranker | `lightonai/GTE-ModernColBERT-v1` | https://huggingface.co/lightonai/GTE-ModernColBERT-v1 |
| Cross-Encoder Reranker | `Qwen/Qwen3-Reranker-0.6B` | https://huggingface.co/Qwen/Qwen3-Reranker-0.6B |

### 3. Data and Database Preparation

See [data/README.md](data/README.md) for full benchmark specifications, official download URLs, and PostgreSQL 16 + `pgvector` + TriDB setup.

```bash
psql "$COAT_DB_DSN" -f sql/schema.sql
bash scripts/prepare_data.sh
```

### 4. Launch Local Serving Backends

```bash
export COAT_DB_DSN="postgresql://postgres@127.0.0.1:5432/coat_tridb"
export COAT_PROPOSER_API_KEY="<your-api-key>"
bash scripts/start_services.sh
```

### 5. Run Experiments

Run all experiments sequentially or individually:

```bash
bash scripts/run_all.sh
```

Or step by step:

```bash
bash scripts/train_vae.sh
bash scripts/exp1_memory_baselines.sh
bash scripts/exp2_plan_exploration.sh
bash scripts/exp3_dynamic_selection.sh
bash scripts/exp4_ablations.sh
bash scripts/exp5_transfer.sh
```

Every script also supports `--smoke` (fast CPU end-to-end validation) and `--dry-run` (command inspection).

## Configuration via Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COAT_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by all shell scripts |
| `COAT_DATA_DIR` | `./data` | Benchmark datasets and split files |
| `COAT_RESULTS_DIR` | `./results` | Output directory for experiment metrics and checkpoints |
| `COAT_MODELS_DIR` | `./models` | Local Hugging Face model cache directory |
| `COAT_DB_DSN` | `postgresql://postgres@127.0.0.1:5432/coat_tridb` | Unified PostgreSQL 16 + TriDB connection string |
| `COAT_VLLM_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible vLLM endpoint for agent rollouts |
| `COAT_EMBED_URL` | `http://127.0.0.1:8021/v1` | Dense embedding service URL |
| `COAT_RERANK_URL` | `http://127.0.0.1:8041/v1` | Cross-encoder reranker endpoint |
| `COAT_COLBERT_URL` | `http://127.0.0.1:8042/v1` | ColBERT late-interaction reranker endpoint |
| `COAT_PROPOSER_URL` | `$COAT_VLLM_URL` | LLM Proposer API base URL |
| `COAT_PROPOSER_MODEL` | `gpt-5.6-luna` | LLM Proposer model name |
| `COAT_PROPOSER_API_KEY` | `$OPENAI_API_KEY` | API key for remote LLM Proposer |

## Citation

```bibtex
@article{zhao2027coat,
  title={COAT: Co-Optimizing Agent Trajectory Retrieval},
  author={Zhao, Haikai and Miao, Zhengjie and Fang, Zhenman},
  journal={Proceedings of the VLDB Endowment},
  volume={20},
  year={2027}
}
```

## License

Released under the [MIT License](LICENSE).
