<div align="center">

# COAT: Co-Optimizing Agent Trajectory Retrieval

**Multi-Objective Joint Optimization of Cross-Storage Trajectory Retrieval Plans and Configurations for LLM Agents**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791?logo=postgresql&logoColor=white)](sql/schema.sql)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-ALFWorld%20%7C%20ScienceWorld%20%7C%20WebShop-2ea44f)](data/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Overview](#overview) •
[Background & Motivation](#background--motivation) •
[Technical Architecture](#technical-architecture) •
[Key Results](#key-results) •
[Repository Structure](#repository-structure) •
[Reproduction Guide](#full-reproduction-guide) •
[Configuration](#configuration-via-environment-variables)

</div>

---

## Overview

**COAT** (**C**o-**O**ptimizing **A**gent **T**rajectory Retrieval) is a multi-objective optimizer that jointly searches **query plan structures** and **operator configurations** for cross-storage LLM agent trajectory retrieval over a unified **vector–graph–relational** experience store, and dynamically adapts the retrieval plan per incoming query at serving time.

| Metric | COAT Highlight |
| :--- | :--- |
| **vs. No-Memory Agent** | **1.37× – 5.09×** task quality with **18.1% – 37.7%** fewer tokens and **25.5% – 46.6%** lower latency |
| **vs. 6 Agent Memory Systems** | Higher mean quality across all benchmarks with up to **64.2%** fewer tokens and **60.3%** lower latency |
| **vs. 5 Design-Space Optimizers** | Up to **+113.6%** higher normalized hypervolume (NHV) under the same evaluation budget ($B=50$) |
| **Design-Space Pruning** | Cuts offline exploration wall-clock time by **20.7%** and tokens by **16.1%** with zero quality loss |
| **Online Serving Overhead** | **< 1 ms** per-query plan selection (**< 0.1%** latency), **zero** extra profiling runs or serving-time LLM calls |

<div align="center">
  <img src="docs/assets/motivation_ladder.png" alt="Fixed retrieval plans vs COAT on ScienceWorld" width="660">
  <br>
  <em><b>Why naive retrieval pipelines fail (ScienceWorld):</b> Vector search (<code>V</code>) improves quality and cuts cost by avoiding early trial-and-error, but stacking untuned graph traversal (<code>G</code>), reranking (<code>R</code>), and semantic LLM stages (<code>V+G+R+LLM</code>) inflates tokens to 153k and latency to 107s while quality stalls. COAT reaches <b>0.938</b> quality with <b>62% fewer tokens</b> and <b>57% lower latency</b>.</em>
</div>

---

## Background & Motivation

### 1. Agent Trajectories as a Unified Experience Graph

Long-horizon LLM agents solving interactive benchmarks (e.g., ALFWorld, ScienceWorld, WebShop) generate persistent execution trajectories consisting of:
- **Tasks** (natural-language goals and environment metadata),
- **Branching Sessions** (both failed and successful multi-step attempts), and
- **Ordered Steps** (thought, action, observation, intermediate reward, and execution lineage).

Rather than discarding raw details via lossy write-time summarization, COAT stores immutable trajectories inside a **single PostgreSQL 16 database instance** integrating three engines:
- **Vector Store (`pgvector`)**: Semantic HNSW/IVFFlat search over 1,024-d task and step embeddings.
- **Graph Store (`edge_prop` / TriDB-compatible schema)**: Hierarchical task–session–step lineage and typed similarity/temporal traversal (`BFS`, `Best-first`, `Beam`) over PostgreSQL 16.
- **Relational Store (`PostgreSQL 16`)**: Exact foreign-key joins and metadata/outcome filters (`success`, `fail`, `max_steps`).

<div align="center">
  <img src="docs/assets/coat_stack.png" alt="Logical experience graph and COAT system stack" width="100%">
  <br>
  <em><b>Logical Experience Graph &amp; COAT Stack:</b> Cross-storage operators compose into unified execution plans over a single vector–graph–relational store. COAT outputs a Pareto-optimal plan frontier and a runtime dynamic plan selector calibrated to a user-specified quality target.</em>
</div>

### 2. Why Relational Query Optimization Does Not Directly Apply

In classical relational query optimization, logically equivalent rewrites preserve the exact query answer and differ only in execution cost. In agent trajectory retrieval, **changing either the plan topology or any operator parameter alters the retrieved memory injected into the agent**, changing the agent's downstream reasoning path, episode length, and task success.

Because the agent rereads the injected memory at every step of an episode, total episode token consumption obeys:

$$T(p, q) = T_{\text{ret}}(p, q) + \sum_{s=1}^{S(p, q)} \Bigl(|M(p, q)| + H_s + O_s\Bigr)$$

where $T_{\text{ret}}(p, q)$ is retrieval-time LLM token cost, $|M(p, q)|$ is the injected memory size per step, $S(p, q)$ is the number of agent steps, and $H_s, O_s$ are interaction history and output tokens at step $s$. The product $|M(p, q)| \cdot S(p, q)$ forms the **memory injection tax**:
- **Relevant trajectories** prevent early trial-and-error, shrinking $S(p, q)$ enough to reduce total tokens despite longer prompts.
- **Noisy or oversized trajectories** inflate $|M(p, q)|$ and distract the agent into detours, increasing both $|M(p, q)|$ and $S(p, q)$ simultaneously.

### 3. Three Core Optimization Challenges

1. **Expensive End-to-End Black-Box Evaluation**: Retrieval relevance alone cannot predict downstream episode outcomes. Scoring a candidate plan requires running multi-step agent rollouts with repeated LLM calls, constraining the offline profiling budget to only a few dozen plans ($B = 50$).
2. **Vast Coupled Plan–Configuration Design Space**: Valid cross-storage plans span linear chains, step-level subgoal merges, and two-branch contrastive fork–join trees ($8.25 \times 10^{30}$ raw combinations; $1.74 \times 10^{20}$ grammar-valid plans). Plan structure dictates which parameters exist and can even **reverse** a parameter's effect: across our benchmarks, **46.4%** of single-parameter changes flip sign across plan structures, causing staged or alternating tuners to stall at local optima.
3. **Query-Level Memory Heterogeneity**: Tasks within the same workload vary widely in horizon and failure modes—a repeatable wiring task benefits from a single successful task-level trace, whereas an ambiguous classification task benefits from contrasting success and failure traces, and long-horizon episodes require token-budgeted injection instead of fixed Top-$k$.

<div align="center">
  <img src="docs/assets/retrieval_plans.png" alt="Initial retrieval plan examples vs COAT optimized plan" width="100%">
  <br>
  <em><b>Retrieval Plan Diversity (Left vs. Right):</b> Plan A performs task-level success reuse, Plan B merges task and step-level subgoal retrieval, and Plan C contrasts failed and successful trajectories via fork–join. Right: a compact COAT-discovered plan on ScienceWorld (<code>Q = 0.918, 58.6k tokens, 50.0s</code>) that pushes relational filtering before semantic extraction and switches to a 4,096-token budget.</em>
</div>

---

## Technical Architecture

COAT operates in **three decoupled phases**: offline **Latent Space Creation**, budget-efficient **Multi-Objective Plan Exploration**, and zero-LLM **Query-Level Runtime Memory Adaptation**.

<div align="center">
  <img src="docs/assets/coat_three_phase.png" alt="Three-phase COAT architecture" width="700">
  <br>
  <em><b>Three-Phase COAT Architecture:</b> Phase I learns a grammar-constrained continuous latent space; Phase II decouples latent candidate generation from structure-space Gaussian Process surrogates under three-stage pruning; Phase III reuses exploration logs to train lightweight per-query predictors and calibrate a dynamic selector.</em>
</div>

```mermaid
flowchart LR
    subgraph P1["Phase I: Latent Space Creation (Offline, Once)"]
        G["Grammar & Postfix\nSerializer (99 tokens)"] --> VAE["Value-Aware 6-Layer\nTransformer VAE (d=32)"]
        VAE --> DEC["Grammar-Masked\nDecoder Γ(z)\n(100% Valid Plans)"]
    end

    subgraph P2["Phase II: Decoupled Multi-Objective BO (Budget B=50)"]
        GEN["3-Channel Candidates\n• Sobol Global (1,024)\n• LLM Proposer (≤8)\n• pCN Local Refinement"] --> DEC2["Valid Unseen\nCandidate Pool S_t"]
        DEC2 --> GP["Structure-Space\nTanimoto GP\nψ(p) → (Q, -ln T, -ln L)"]
        GP --> ACQ["qLogNEHVI\nAcquisition"]
        ACQ --> EVAL["Pruned Profiling\n• Prompt-Hash Reuse\n• 5% Batch Early Pruning"]
        EVAL -->|"Refit GP & Update Log D_exp"| GP
    end

    subgraph P3["Phase III: Runtime Memory Adaptation (<1 ms)"]
        NF["Near-Frontier Set C\n(ε_Q=0.02, ε_C=0.25)"] --> ENS["5-Family Stacked\nPredictors [ψ(c); e(q)]"]
        ENS --> CAL["Offline λ-Sweep\nCalibration for Q_target"]
        CAL --> SEL["Online Per-Query\nSelector π_λ*(q)"]
    end

    DEC -. "Shared VAE" .-> GEN
    EVAL -->|"Pareto Frontier F & Logs D_exp"| NF
```

### Phase I — Latent Space Creation (`coat/grammar/`, `coat/vae/`)

- **Canonical Postfix Serialization**: Variable-length query plan trees—including two-branch fork–join topologies with lexicographically ordered branches—are serialized into unique postfix integer sequences over a 99-token vocabulary covering operator types, physical implementations, and active parameter slots.
- **Value-Aware Numeric Embeddings**: Instead of treating numeric knob values (e.g., `depth=2` vs. `depth=3`) as unrelated discrete IDs, COAT embeds each field–value pair as $e_f + g(\phi_f(v))$ using a learned field vector $e_f$ and shared MLP $g$ over normalized field position $\phi_f(v) \in [0, 1]$.
- **Ordinal-Aligned Transformer VAE**: A 6-layer Transformer encoder–decoder ($d_{\text{model}}=128$, 8 heads, $d=32$) is trained once offline on 1M grammar-sampled plans (~20 min on a single GPU) with reconstruction loss, KL regularization ($\beta=0.1$), and an auxiliary linear ordinal regression head ($\gamma=1.0$), reaching **95.2%** exact reconstruction accuracy.
- **Grammar-Masked Decoding**: A lightweight finite-state machine tracks branch output types, remaining operator budgets, and active parameter slots at every decoding step, guaranteeing **100% syntactically valid plans** from any $z \in \mathbb{R}^{32}$ without post-hoc repair.

### Phase II — Multi-Objective Plan Exploration (`coat/optimizer/`)

- **Three-Stage Design-Space Pruning**:
  1. *Rule-Based Grammar Pruning*: Enforces dataflow type validity, caps plan complexity ($\le 2$ branches, $\le 10$ operators, $\le 4$ LLM operators), and removes inactive/redundant operators ($8.25 \times 10^{30} \to 1.74 \times 10^{20}$ valid plans).
  2. *Lossless Materialization Reuse*: Executes cheap database retrieval first and hashes `(formatted_prompt, task_id, model, decoding_cfg)` to skip redundant agent rollouts whenever two plans materialize identical prompts.
  3. *Dynamic Pareto Early Pruning*: Profiles each candidate in 5% task mini-batches; once $n_p \ge \lceil N/2 \rceil$, builds a 95% optimistic confidence bound $(\bar{Q}+1.96\,\text{SE}_Q,\; \bar{T}-1.96\,\text{SE}_T,\; \bar{L}-1.96\,\text{SE}_L)$ and aborts evaluation early if dominated by any completed frontier plan.
- **Decoupled Structure-Space Surrogates**: Pure latent-space GPs suffer from representation mismatch (distant latent points decoding to the same plan receive inconsistent predictions). COAT decouples generation from modeling: it maps every decoded plan $p$ to a canonical structural descriptor $\psi(p) \in [0, 1]^{d_\psi}$ (operator implementation counts, topology features, pairwise ordering indicators, and active parameter values) and fits heteroscedastic **MinMax Tanimoto GPs** over $(\bar{Q}, -\ln\bar{T}, -\ln\bar{L})$ scored by Monte Carlo **qLogNEHVI**.
- **Three-Channel Candidate Generation**: Each BO round unites (i) **Global Search** (1,024 unseen plans decoded from scrambled Sobol draws), (ii) **LLM Proposer** (up to 8 structured plans informed by profiling history), and (iii) **Local Refinement** (6 starting points × 16 preconditioned Crank–Nicolson MCMC steps in latent space).

### Phase III — Query-Level Runtime Memory Adaptation (`coat/router/`)

- **Near-Frontier Relaxation**: Expands the Pareto frontier $F$ into a compact serving candidate set $C$ retaining plans within $\varepsilon_Q = 0.02$ quality and $\varepsilon_C = 0.25$ cost of a frontier plan, preserving query-level specialists.
- **Shared 5-Family Stacked Predictors**: Reuses the offline exploration log $\mathcal{D}_{\text{exp}}$ (zero extra rollouts) to train shared predictors over concatenated plan–query embeddings $[\psi(c); e(q)]$ using non-negative convex stacking across **Regularized Linear, RBF Kernel, Shallow MLP, Random Forest, and LightGBM** via task-grouped 5-fold OOF validation.
- **Offline $\lambda$-Calibration & Sub-Millisecond Serving**: Sweeps utility trade-off $\lambda \in [10^{-3}, 10^{1.5}]$ on OOF predictions to choose $\lambda^*$ meeting $Q_{\text{target}}$ at minimal normalized token/latency cost $U_\lambda(c, q) = \hat{Q}(c, q) - \lambda\left(w_T \frac{\hat{T}(c, q)}{T_{\text{ref}}} + w_L \frac{\hat{L}(c, q)}{L_{\text{ref}}}\right)$. Online selection scores all $c \in C$ in **< 1 ms** before step 1 with **no serving-time LLM calls**.

### Cross-Storage Retrieval Design Space

| Dimension | Supported Operators / Configuration Space |
| :--- | :--- |
| **Plan Topology** | Task-level reuse (chain) · Step-level subgoal (merge) · Contrastive success+failure (fork–join) |
| **Vector Search** | `HNSW`, `IVFFlat` · Granularity: `{task, step}` · Seeds $n \in \{4, 8, 16, 32, 64, 128\}$ · Threshold $\{\text{None}, 0.5, 0.6, 0.7\}$ |
| **Graph Traversal** | `None`, `BFS`, `Best-first`, `Beam` · Granularity: `{task, session, step}` · Depth/Fanout `1–6` · Dir `{fwd, bwd, both}` · Beam `{1, 2, 4, 8}` |
| **Join** | `None`, Foreign-key (`task`/`step`/`session`), LLM-based |
| **Filter** | `None`, Relational (`outcome ∈ {succ., fail.}`, `max_steps ∈ {10, 20, 40}`), LLM (`τ ∈ {0.4, 0.6, 0.8}`) |
| **Rerank** | `None`, Relational (`utility`), `ColBERT`, `Cross-encoder`, `LLM` |
| **Map** | `None`, Rule-based (`compact`, `step window ∈ {3, 5, 8}`, `actions`, `action+obs`), LLM (`subgoals`, `extract`, `summary`, `contrast`) |
| **LLM Coverage & View** | Top-$N \in \{4, 8, 16, 32, 64, \text{all}\}$ · View `{task, summary, actions, action+obs, full}` |
| **Injection Policy** | `Top-k ∈ {3, 5, 8, 10}` · Token-budget `{4, 8, 16, 32}k` tokens |

---

## Key Results

### End-to-End Performance (`Qwen3.8-27B`, Held-Out TEST Split, 3-Seed Mean)

*`COAT (fixed)` reports the highest-quality static TEST plan (Table 5 100% anchor), and `COAT (dynamic)` reports the peak-quality dynamic TEST operating point (Fig. 7 & Table 8); at the Table 5 100% target (`Q ≥ 0.920 / 0.918 / 0.564`), `COAT (dynamic)` achieves `0.925 / 39.2k / 30.3s` on ALFWorld, `0.938 / 58.4k / 46.1s` on ScienceWorld, and `0.580 / 24.5k / 35.0s` on WebShop.*

| Benchmark | Method | Quality ($Q \uparrow$) | Tokens / Task (k $\downarrow$) | Latency / Task (s $\downarrow$) | Avg. Steps ($\downarrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ALFWorld** (400 test) | NoMemory | 0.692 | 66.6 | 66.7 | 19.1 |
| | COAT (fixed) | 0.920 | 44.1 | 48.7 | — |
| | **COAT (dynamic)** | **0.945** *(+36.6%)* | **41.5** *(−37.7%)* | **35.6** *(−46.6%)* | **10.1** *(−47.1%)* |
| **ScienceWorld** (228 test) | NoMemory | 0.646 | 87.2 | 61.9 | 22.2 |
| | COAT (fixed) | 0.918 | 58.6 | 50.0 | — |
| | **COAT (dynamic)** | **0.938** *(+45.2%)* | **58.4** *(−33.0%)* | **46.1** *(−25.5%)* | **13.3** *(−40.1%)* |
| **WebShop** (413 test) | NoMemory | 0.114 | 29.9 | 50.7 | 9.5 |
| | COAT (fixed) | 0.564 | 25.4 | 46.6 | — |
| | **COAT (dynamic)** | **0.580** *(5.09×)* | **24.5** *(−18.1%)* | **35.0** *(−31.0%)* | **7.1** *(−25.3%)* |

<div align="center">
  <img src="docs/assets/memory_baselines.png" alt="Memory-system comparison across ALFWorld, ScienceWorld, and WebShop" width="100%">
  <br>
  <em><b>Comparison Against Experience-Memory Baselines (Mem<sup>p</sup>, ExpeL, A-MEM, ExpHarness, EXG, G-Memory):</b> COAT achieves the highest TEST quality with lower token usage, latency, and interaction steps on all three benchmarks.</em>
</div>

<br>

<div align="center">
  <img src="docs/assets/test_pareto.png" alt="TEST Pareto frontiers across design-space search baselines" width="760">
  <br>
  <em><b>TEST Pareto Frontiers vs. Design-Space Search Baselines (Sobol, MO-TPE, SMAC3, GP+qLogNParEGO, RAG-PE):</b> COAT shifts the quality–token and quality–latency frontiers outward across all three benchmarks, and dynamic selection further improves over static deployment at every quality target.</em>
</div>

---

## Repository Structure

```text
COAT/
├── coat/
│   ├── grammar/          # Phase I: Typed operator algebra, canonical serialization, DP sampler
│   ├── vae/              # Phase I: Value-aware grammar-masked Transformer VAE
│   ├── optimizer/        # Phase II: Structure Tanimoto GP, qLogNEHVI, pCN MCMC, LLM Proposer, pruning, baselines
│   ├── router/           # Phase III: 3D near-frontier relaxation, 5-family ensemble, linear utility & lambda-sweep calibration
│   ├── store/            # Unified PostgreSQL 16 + pgvector executor, SQL graph store, rerankers, agent evaluator
│   ├── baselines/        # Experience-memory baselines (NoMemory, ExpeL, Mem^p, A-MEM, ExpHarness, EXG, G-Memory)
│   ├── services/         # Local FastAPI PyLate ColBERT /v1/rerank HTTP server
│   ├── data/             # Benchmark ingestion, 75/15/10 TRAIN/DEV/TEST splitting, and smoke simulator
│   └── experiments/      # Unified CLI entry points for Experiments 1–5 and ablations
├── configs/              # Benchmark specs, COAT hyperparameters, memory & optimizer baseline configs
├── sql/                  # PostgreSQL 16 + pgvector DDL and HNSW/graph indexes (TriDB-compatible vid columns)
├── data/                 # Dataset inventory, official download links, and schema notes
├── docs/assets/          # Paper architecture, plan, and result figures
├── scripts/              # End-to-end setup, download, data prep, experiment, and smoke-test scripts
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── requirements-baselines.txt
└── REPRODUCIBILITY.md
```

---

## Hardware and Software Requirements

- **OS**: Linux (tested on Ubuntu 22.04 / 24.04)
- **Python**: 3.11+
- **Full-Scale GPU Experiments**:
  - 2× NVIDIA RTX PRO 6000 GPUs (96 GB VRAM each) or equivalent multi-GPU node for vLLM serving (`Qwen/Qwen3.8-27B`) and local retrieval models
  - 40 CPU threads, 125 GB RAM
  - PostgreSQL 16 with [`pgvector`](https://github.com/pgvector/pgvector) (v0.8.0); `sql/schema.sql` retains optional `vid` columns compatible with [`TriDB`](https://github.com/ConsultingFuture4200/tridb)
- **Fast CPU-Only Verification (`--smoke`)**:
  - Any modern CPU with ≥ 8 GB RAM — runs the entire Phase I–III algorithmic stack and Experiments 1–5 in ~1 minute with zero external GPUs or API keys.

---

## Full Reproduction Guide

For detailed timing tables, protocol invariants, and the artifact evaluation checklist, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

### 1. Environment Installation

```bash
bash scripts/setup_env.sh
```

Or build and run the containerized environment via Docker:

```bash
docker build -t coat-vldb .
docker run --rm coat-vldb
```

To verify your installation end-to-end on CPU (~1 min):

```bash
bash scripts/smoke_test.sh
```

### 2. Model Downloads

Download the open-weights agent, dense embedding, ColBERT, and cross-encoder models from Hugging Face:

```bash
bash scripts/download_models.sh
```

| Role | Model | Official Link |
| :--- | :--- | :--- |
| Agent Backbone & LLM Proposer | `Qwen/Qwen3.8-27B` | https://huggingface.co/Qwen/Qwen3.8-27B |
| Dense Embedding (1,024-d) | `Qwen/Qwen3-Embedding-0.6B` | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B |
| ColBERT Reranker | `lightonai/GTE-ModernColBERT-v1` | https://huggingface.co/lightonai/GTE-ModernColBERT-v1 |
| Cross-Encoder Reranker | `Qwen/Qwen3-Reranker-0.6B` | https://huggingface.co/Qwen/Qwen3-Reranker-0.6B |

### 3. Launch Local Serving Backends

Start the local vLLM (agent, embedding, cross-encoder) and PyLate ColBERT servers before database ingestion so `prepare_data.sh` can compute 1,024-d embeddings on port `8021`:

```bash
export COAT_DB_DSN="postgresql://postgres@127.0.0.1:5432/coat_tridb"
export COAT_PROPOSER_API_KEY="<your-api-key>"
bash scripts/start_services.sh
```

### 4. Data and Database Preparation

See [data/README.md](data/README.md) for benchmark split sizes, official download links, and PostgreSQL 16 + `pgvector` setup.

```bash
psql "$COAT_DB_DSN" -f sql/schema.sql
bash scripts/prepare_data.sh --full
```

> **Implementation note:** `TriDBStore` (`coat/store/pg_store.py`) executes portable SQL vector (`pgvector` HNSW/IVFFlat) and typed graph (`edge_prop`) queries on standard PostgreSQL 16 without requiring custom server binaries; the optional `vid` columns in `sql/schema.sql` maintain schema compatibility with TriDB's native graph storage extension. Each Table 3 experience-memory baseline (`coat/baselines/memory_systems.py`) implements its published default memory architecture—including Mem<sup>p</sup> offline proceduralization, ExpeL offline insight extraction with success-only trajectory retrieval, A-MEM Zettelkasten note linking, ExpHarness DEV-fitted single-objective policy selection, EXG experience-graph + neural reranking, and G-Memory three-tier hierarchical graph with LLM reranking and insight synthesis—over the shared TRAIN corpus and local serving backends.

### 5. Run Experiments

Run the entire suite sequentially:

```bash
bash scripts/run_all.sh
```

Or run individual stages step by step:

```bash
bash scripts/train_vae.sh                # Phase I: Train 32-d grammar-masked Transformer VAE
bash scripts/exp1_memory_baselines.sh    # Exp 1: End-to-end comparison vs. 6 memory systems
bash scripts/exp2_plan_exploration.sh    # Exp 2: Multi-objective BO vs. 5 search baselines
bash scripts/exp3_dynamic_selection.sh   # Exp 3: Query-level dynamic vs. fixed deployment
bash scripts/exp4_ablations.sh           # Exp 4: Component, pruning, and staged-search ablations
bash scripts/exp5_transfer.sh            # Exp 5: Cross-dataset zero-shot and Transfer+20
bash scripts/exp6_backbones.sh           # Exp 6: Cross-LLM-agent evaluation (Table 8)
```

Every experiment script above supports `--smoke` (CPU-only end-to-end validation) and `--dry-run` (command inspection without execution).

---

## Configuration via Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `COAT_PYTHON` | `.venv/bin/python` or `python3` | Python interpreter used by all shell scripts |
| `COAT_DATA_DIR` | `./data` | Benchmark datasets and split files |
| `COAT_RESULTS_DIR` | `./results` | Output directory for experiment metrics and checkpoints |
| `COAT_MODELS_DIR` | `./models` | Local Hugging Face model cache directory |
| `COAT_DB_DSN` | `postgresql://postgres@127.0.0.1:5432/coat_tridb` | Unified PostgreSQL 16 + `pgvector` connection string |
| `COAT_VLLM_URL` | `http://127.0.0.1:8000/v1` | OpenAI-compatible vLLM/LLM endpoint for agent rollouts |
| `COAT_AGENT_MODEL` | `Qwen/Qwen3.8-27B` | Agent backbone LLM model name |
| `COAT_AGENT_API_KEY` | `$OPENAI_API_KEY` | Bearer API key when calling remote/closed-source agent backbones (Table 8) |
| `COAT_EMBED_URL` | `http://127.0.0.1:8021/v1` | Dense embedding service URL (`Qwen/Qwen3-Embedding-0.6B`) |
| `COAT_RERANK_URL` | `http://127.0.0.1:8041/v1` | Cross-encoder reranker endpoint (`Qwen/Qwen3-Reranker-0.6B`) |
| `COAT_COLBERT_URL` | `http://127.0.0.1:8042/v1` | ColBERT late-interaction reranker endpoint (`lightonai/GTE-ModernColBERT-v1`) |
| `COAT_PROPOSER_URL` | `$COAT_VLLM_URL` | LLM Proposer API base URL |
| `COAT_PROPOSER_MODEL` | `Qwen/Qwen3.8-27B` | LLM Proposer model name |
| `COAT_PROPOSER_API_KEY` | `$OPENAI_API_KEY` | API key for remote LLM Proposer |
| `COAT_ALFWORLD_ENV_URL` | `http://127.0.0.1:36001` | AgentGym ALFWorld environment HTTP server |
| `COAT_SCIENCEWORLD_ENV_URL` | `http://127.0.0.1:36002` | AgentGym ScienceWorld environment HTTP server |
| `COAT_WEBSHOP_ENV_URL` | `http://127.0.0.1:36003` | AgentGym WebShop environment HTTP server |

---

## License

Released under the [MIT License](LICENSE).
