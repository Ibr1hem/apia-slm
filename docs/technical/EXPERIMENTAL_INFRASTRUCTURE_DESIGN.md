# Experimental Infrastructure, Benchmark, Cost Model & Statistical Design

---

## 1. Benchmark Infrastructure (`benchmark/`)

### 1.1. Task Domains & Tool Coverage
Bounded, practical local-processing domains with deterministic independent reference oracles:
1. **Tabular Data Processing (CSV):** Filtering (`eq`, `neq`, `gt`, `lt`, `gte`, `lte`), column selection, numeric & lexical sorting, top-$k$, grouped aggregations, mapping formatting.
2. **Numerical & Statistical Computing:** Descriptive statistics (`sum`, `mean`, `median`, `std`, `min`, `max`, `count`), conditional aggregations, column normalization/scaling, multi-step ratios.
3. **Structured JSON Transformation:** Nested key extraction, array filtering, schema key projection, grouped JSON summaries, record flattening.
4. **Text & Document Processing (TXT/MD):** Regex/literal line search, pattern counting, section extraction, line normalization, bounded summary counts.
5. **Bounded Multi-Step Workflows:** 3–6 step compositions combining filtering + transformation + aggregation + output shaping.

### 1.2. Task Categories & Discriminative Oracle Rules
Every benchmark task belongs to one explicit category:
- `exact_recurrence` | `parameter_generalization` | `paraphrase` | `structural_variation` | `novel_supported` | `incompatible_trap` | `ambiguous_request` | `invalid_unsupported` | `edge_case` (nulls, ties, negative numbers, Unicode, single-row, empty-filter).

**Mandatory Discriminative Fixture Rule:** A generator validation suite must assert that **no incompatible operation produces the same output** on a fixture:
- Ascending first ≠ Descending first (`min != max` on distinct keys).
- `sum != mean` (`len(rows) > 1` and `sum != 0`).
- Sorting by column $A$ ≠ sorting by column $B$.
- Filtered aggregation ≠ unfiltered aggregation (`filtered_count < total_count`).
- Search query $q_1$ ≠ search query $q_2$.

**Independent Reference Oracle (`benchmark/oracle.py`):** Computed purely using Python stdlib + `pandas`/`json` **completely independent** of `src/apia/executor/tools.py`. The executing agent never sees reference answers or gold labels.

### 1.3. Strict Partitioning & Leakage Prevention
Five isolated partitions with SHA-256 manifests and automated cross-partition overlap checks (templates, fixtures, instruction hashes, parameter combinations):
1. `acquisition` (used solely to build skills for Regime A Frozen Memory)
2. `qualification` (dev-only test for model JSON/tool-calling eligibility)
3. `dev` (architecture iteration & prompt engineering)
4. `calibration` (threshold tuning, e.g., `semantic_threshold`, separate from `dev` and `eval`)
5. `eval_heldout` (**NOT generated or touched until Phase 7 freeze**)

---

## 2. Config-Driven Experiment Runner (`experiments/`)

- **CLI Execution:** `python -m experiments.run --config configs/<exp>.yaml` (headless, zero GUI).
- **Counterbalanced Block Design:** Executes homogeneous blocks (e.g., 25–40 tasks per block) in counterbalanced/randomized order across modes (`B0`–`B6`) to cancel thermal drift and OS background variance, with `5 s` pre/post idle baselines for NVML energy normalization.
- **Controlled Execution Scenarios (verified at runtime via `ollama ps`):**
  - *GPU Warm-Start:* `keep_alive="15m"`, pre-warmed with 1 dummy inference, `num_ctx=4096`, `think=false`.
  - *GPU Cold-Start:* Unloads all models (`keep_alive=0` or explicit unload check via `ollama ps` returning empty) before block/task.
  - *CPU-Only (`num_gpu=0`):* Passes `options={"num_gpu": 0, "num_thread": <N>}` and **verifies** via `/api/ps` that `size_vram == 0` before scoring! (Candidate models: `lfm3:1.7b-q4_K_M`, `qwen3.5:2b-q4_K_M`, subject to Phase 3 qualification).
  - *Residency Contention:* Alternates planner + `embeddinggemma-2:270m` to measure eviction/reload overhead under `16 GB` RAM.
- **Fault Tolerance & Accounting:** Checkpointed per run in SQLite + append-only `RAW_RUNS.jsonl`. Every attempt receives a deterministic `run_id` and terminal status (`completed`, `rejected_appropriately`, `clarified`, `failed_validation`, `failed_execution`, `timeout`, `infra_error`). **Zero silent drops.**

---

## 3. Preliminary Computational Cost & Break-Even Model (`analysis/cost_model.py`)

Let resource metric $M \in \{\text{Wall Time } T, \text{CPU Time } C, \text{GPU Energy } E, \text{Tokens } K\}$.

For a single incoming task under **Fresh Planning (`B1`)**:
$$M_{\text{fresh}} = M_{\text{understand}} + M_{\text{plan}} + M_{\text{repair}} \cdot p_{\text{repair}} + M_{\text{exec}} + M_{\text{load,fresh}}$$

Under **Verified Procedural Reuse (`B6`)**:
$$M_{\text{reuse}} = M_{\text{understand}} + M_{\text{ret,exact}} + (1 - h_{\text{exact}}) \left[ M_{\text{ret,struct}} + p_{\text{embed}} \big(M_{\text{embed}} + M_{\text{ret,sem}} + M_{\text{load,emb}}\big) \right] + p_{\text{cand}} M_{\text{compat}} + h_{\text{compat}} \big(M_{\text{bind}} + M_{\text{exec}} + M_{\text{postval}}\big) + (1 - h_{\text{compat}}) M_{\text{fallback}} + p_{\text{err}} M_{\text{recover}}$$

where:
- $h_{\text{exact}}$ = exact cache hit probability
- $p_{\text{embed}}$ = probability ≥1 skill passes Stage 2 structural filter (skipping embedding otherwise!)
- $p_{\text{cand}}$ = probability a candidate clears retrieval threshold
- $h_{\text{compat}}$ = probability candidate passes `CompatibilityVerifier` (usable reuse coverage)
- $p_{\text{err}}$ = post-acceptance failure probability triggering quarantine & recovery $M_{\text{recover}}$

### Simplified Single-Task Break-Even (Steady State, Warm Memory)
Ignoring rare recovery ($p_{\text{err}} \approx 0$) and letting $M_{\text{gate}} = M_{\text{ret}} + p_{\text{embed}} M_{\text{embed}} + M_{\text{compat}}$, procedural reuse saves resource $M$ iff:
$$h_{\text{compat}} \cdot \big(M_{\text{plan}} - M_{\text{bind}} - M_{\text{postval}}\big) > M_{\text{gate}}$$
Notice the immediate falsifiable prediction: if $M_{\text{bind}}$ (e.g., `SLMBinder`) + $M_{\text{embed}}$ + model-switching `M_load,emb` approaches $M_{\text{plan}}$ on small 1.7B–2B models, **reuse yields negative net savings** unless Stage 2 filters skip embeddings or `DetBinder` avoids the extra SLM call!

### Cumulative Amortization (Regime B Online Acquisition)
For a skill acquired at total discovery + probe/metamorphic verification cost $M_{\text{acq}}$ and used $N$ times across a workload of $W$ tasks:
$$N^*_M = \left\lceil \frac{M_{\text{acq}} + M_{\text{index}}}{M_{\text{fresh}} - M_{\text{reuse\_hit}}} \right\rceil$$
Acquisition cost is recovered only when $N > N^*_M$ within the operational lifetime before skill deprecation/workload shift.

### Correctness-Normalized Efficiency
For any metric $M$ over a workload block $B$ with $C_B$ correctly completed positive tasks:
$$\text{CNE}_M(B) = \begin{cases} \dfrac{\sum_{i \in B} M_i}{C_B}, & C_B > 0 \\ +\infty \text{ (explicitly flagged)}, & C_B = 0 \end{cases}$$
All failed attempts, false-reject fallbacks, acquisition overhead (in Regime B), and recovery costs remain in the numerator $\sum_{i \in B} M_i$. Appropriate rejection on `invalid`/`ambiguous`/`incompatible` tasks is reported separately (precision/recall/safety), never artificially inflating $C_B$.

---

## 4. Planned Experimental Matrix & Statistical Computation Exports

### Tier 1 — Primary Comparison (All Qualified Models × Held-Out Eval, Regime A Frozen)
- Models: All passing Phase 3 technical qualification (up to 5).
- Core runs: `B1` (Fresh) vs. `B6` (Full APIA-SLM) across all qualified models; plus `B0`, `B2`, `B3`, `B4`, `B5` across representative small/medium/reference models (e.g., 2B, 3B, 9B).

### Tier 2 — Targeted Experiments (Justified Subsets)
- **Binding & Component Ablations:** Primary 3B model (`DetBinder` vs. `SLMBinder`, `-struct`, `-compat`, `-acq_verify`, `-sem`).
- **Online Acquisition & Amortization (Regime B):** Controlled recurrence streams ($r \in \{0.2, 0.5, 0.8\}$) on 2B/3B/9B.
- **Resource-Constrained & Residency:** CPU-only (`lfm3:1.7b`, `qwen3.5:2b`), cold-start vs. warm-start, and planner/embedder eviction stress.
- **Pollution & Scalability:** Faulty-skill injection + memory scaling ($10 \to 50 \to 250$ skills).

### Statistical Computations (`analysis/stats.py`)
- Paired correctness & safety differences with **cluster-aware bootstrap confidence intervals** (resampling at the task-template/family cluster level, not treating paraphrases as independent i.i.d. observations).
- Paired latency/energy/token ratios & Hodges-Lehmann median shifts with bootstrap CIs and Holm-Bonferroni multiplicity adjustments.
- Exact pre-defined non-inferiority & superiority outputs (thresholds/margins locked by researcher before Phase 7 freeze).
