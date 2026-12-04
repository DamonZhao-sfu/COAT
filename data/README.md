# Benchmark Datasets, Trajectory Corpora, and Storage Schema

## 1. Benchmark Inventory (Paper Table 2)

| Benchmark | Total Tasks | TRAIN (70%) | DEV (20%) | TEST (10%) | Avg. Stored Steps | Eval Step Limit | Quality Metric ($Q$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ALFWorld** | 3,992 | 2,794 | 798 | 400 | 9.0 | 30 | Success rate $\in [0, 1]$ |
| **ScienceWorld** | 2,276 | 1,593 | 455 | 228 | 46.7 | 30 | Score / 100 $\in [0, 1]$ |
| **WebShop** | 4,130 | 2,891 | 826 | 413 | 5.1 | 10 | Match reward $\in [0, 1]$ |

Each benchmark is partitioned into three strictly disjoint pools with distinct roles:
- **TRAIN (70%)**: Populates the unified experience store (`task`, `session`, `step`, `hub`, `edge_prop`) exclusively.
- **DEV (20%)**: Used for offline Phase II plan exploration (all optimizers and ablations) and Phase III predictor training / $\lambda^*$ calibration.
- **TEST (10%)**: Strictly held out for final online deployment evaluation.

## 2. Official Download Links

### Interactive Agent Environments
- **ALFWorld**: https://github.com/alfworld/alfworld (`pip install alfworld && alfworld-download`)
- **ScienceWorld**: https://github.com/allenai/ScienceWorld (`pip install scienceworld`, requires Java 11+)
- **WebShop**: https://github.com/princeton-nlp/WebShop
- **AgentGym Environment Servers**: https://github.com/WooooDyy/AgentGym

### Historical Trajectory Corpora
- **AgentTraj-L (Hugging Face)**: https://huggingface.co/datasets/AgentGym/AgentTraj-L
- **ALFWorld Expert Walkthroughs**: Bundled via `alfworld-download`
- **ScienceWorld Gold Sequences**: Bundled with the `scienceworld` package

### Unified Database Engine
- **PostgreSQL 16**: https://www.postgresql.org/download/
- **pgvector**: https://github.com/pgvector/pgvector
- **TriDB (Native Graph Extension on PostgreSQL)**: https://github.com/ConsultingFuture4200/tridb

### Open-Weights Models
- **Agent LLM (`Qwen3.8-27B`)**: https://huggingface.co/Qwen/Qwen3.8-27B
- **Dense Embedder (`Qwen3-Embedding-0.6B`, 1,024-d)**: https://huggingface.co/Qwen/Qwen3-Embedding-0.6B
- **ColBERT Reranker (`GTE-ModernColBERT-v1`)**: https://huggingface.co/lightonai/GTE-ModernColBERT-v1
- **Cross-Encoder Reranker (`Qwen3-Reranker-0.6B`)**: https://huggingface.co/Qwen/Qwen3-Reranker-0.6B

## 3. Data Preparation Workflow

### Smoke Fixtures (CPU, Zero Downloads)

```bash
bash scripts/prepare_data.sh --smoke
```

Generates deterministic `splits.json`, `embeddings.npz`, and `manifest.json` under `data/smoke/{alfworld,scienceworld,webshop}/`.

### Full Benchmark Setup

1. Initialize the PostgreSQL 16 database with `pgvector` and TriDB:
   ```bash
   createdb coat_tridb
   psql "$COAT_DB_DSN" -f sql/schema.sql
   ```
2. Download raw benchmarks and AgentTraj-L trajectories and load normalized TRAIN JSONL into PostgreSQL:
   ```bash
   bash scripts/prepare_data.sh --full
   ```
3. Only the 70% TRAIN trajectories (`split = 'train'`, `held_out = FALSE`) are indexed into the experience store (`task`, `session`, `step`, `hub`, and `edge_prop`); both the 20% DEV tasks (`split = 'dev'`, `held_out = TRUE`) and the 10% TEST tasks (`split = 'test'`, `held_out = TRUE`) are strictly excluded from experience-store retrieval. Offline Phase II exploration and Phase III calibration run exclusively on DEV, and final online deployment metrics are evaluated on held-out TEST.

## 4. Schema Summary (`sql/schema.sql`)

- `task`: Task descriptions, environment metadata (`env`, `task_type`, `topic`, `object`, `recep`, `scene`, `room`), `held_out` flag, and 1,024-d HNSW embedding `emb`.
- `session`: Historical agent rollouts linked via `task_id` foreign key, with `success`, `final_score`, `n_steps`, `summary`, and 1,024-d HNSW embedding `emb`.
- `step`: Ordered trajectory turns (`session_id`, `ord`, `thought`, `action`, `observation`, `score`) and step-level 1,024-d HNSW embedding `emb`.
- `hub` & `edge_prop`: Shared semantic/entity hubs and weighted similarity/temporal edges backing native graph traversal (`BFS`, `Best-first`, `Beam`).
