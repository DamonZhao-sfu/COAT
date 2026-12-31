# Benchmark Datasets, Trajectory Corpora, and Storage Schema

## 1. Benchmark Inventory (Paper Table 2)

| Benchmark | Total Tasks | TRAIN (75%) | DEV (15%) | TEST (10%) | Stored Traj. | Avg. Stored Steps | Eval Step Limit | Quality Metric ($Q$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **ALFWorld** | 3,992 | 2,992 | 600 | 400 | 6,247 | 9.0 | 30 | Success rate $\in [0, 1]$ |
| **ScienceWorld** | 2,276 | 1,707 | 341 | 228 | 8,771 | 46.7 | 30 | Score / 100 $\in [0, 1]$ |
| **WebShop** | 4,130 | 3,097 | 620 | 413 | 3,930 | 5.1 | 10 | Match reward $\in [0, 1]$ |

Each benchmark is partitioned into three strictly disjoint pools with distinct roles:
- **TRAIN (75%)**: Populates the unified experience store (`task`, `session`, `step`, `hub`, `edge_prop`) exclusively.
- **DEV (15%)**: Used for offline Phase II plan exploration (all optimizers and ablations) and Phase III predictor training / $\lambda^*$ calibration.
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
- **TriDB (Optional Native Graph Extension on PostgreSQL; artifact runs portable SQL on standard PostgreSQL 16)**: https://github.com/ConsultingFuture4200/tridb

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

1. Initialize the PostgreSQL 16 database with `pgvector`:
   ```bash
   createdb coat_tridb
   psql "$COAT_DB_DSN" -f sql/schema.sql
   ```
2. Download raw benchmarks and AgentTraj-L trajectories and load normalized TRAIN JSONL into PostgreSQL (start the embedding server via `bash scripts/start_services.sh` first so `prepare.py` can populate `emb` / `emb_ivf` and build post-load IVFFlat indexes):
   ```bash
   bash scripts/prepare_data.sh --full
   ```
   To include additional reference walkthroughs or failed rollout trajectories (backing `filter:outcome outcome:failure` and contrastive `join:key_pair` plans), append them to `data/<dataset>/normalized/{tasks,sessions,steps}.jsonl` with `"success": false` before running `python -m coat.data.prepare --mode full`.
3. Only the 75% TRAIN trajectories (`split = 'train'`, `held_out = FALSE`) are indexed into the experience store (`task`, `session`, `step`, `hub`, and `edge_prop`); both the 15% DEV tasks (`split = 'dev'`, `held_out = TRUE`) and the 10% TEST tasks (`split = 'test'`, `held_out = TRUE`) are strictly excluded from experience-store retrieval. Offline Phase II exploration and Phase III calibration run exclusively on DEV, and final online deployment metrics are evaluated on held-out TEST.

## 4. Schema Summary (`sql/schema.sql`)

- `task`: Task descriptions, environment metadata (`env`, `split`, `task_type`, `topic`, `object`, `recep`, `scene`, `room`), `held_out` flag, and 1,024-d HNSW (`emb`) and IVFFlat (`emb_ivf`) embeddings.
- `session`: Historical agent rollouts linked via `task_id` foreign key, with `success`, `final_score`, `n_steps`, `summary`, and 1,024-d HNSW (`emb`) and IVFFlat (`emb_ivf`) embeddings.
- `step`: Ordered trajectory turns (`session_id`, `ord`, `thought`, `action`, `observation`, `score`) and step-level 1,024-d HNSW (`emb`) and IVFFlat (`emb_ivf`) embeddings.
- `edge_prop` (plus optional `hub` table for custom graph builders): Globally disjoint node IDs across benchmarks and entity types (`task`, `session`, `step`) with typed weighted similarity and temporal edges (`edge_type` 0/1/2) backing graph traversal (`BFS`, `Best-first`, `Beam`). IVFFlat indexes are created/reindexed in `coat/data/prepare.py` after bulk data insertion so k-means centroids reflect populated vectors.
