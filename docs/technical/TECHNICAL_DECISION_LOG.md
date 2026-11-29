# Technical Decision Log (TDL)

All major architectural and methodological engineering decisions, rationale, alternatives rejected, and open items awaiting researcher sign-off.

| ID | Decision / Observation | Rationale | Alternatives Considered | Status |
|---|---|---|---|---|
| **TD-01** | **Greenfield codebase (`src/apia/`)** | Historical repo had hardcoded `$file`-only skills, missing output-shape validation, lexical CSV sorting, and buggy gold answers. Clean start avoids technical debt and hidden bias. | Migrating/patching historical FastAPI/React app | **Approved** |
| **TD-02** | **No frontend, FastAPI server, or PyTorch/TF** | Headless CLI experiment runner eliminates web-server/SSE/React overhead, keeps `.venv` <650 MB (critical under 29 GB free disk), and yields cleaner CPU/RAM attribution. | Keeping FastAPI + React dashboard; adding `sentence-transformers`/PyTorch | **Approved** |
| **TD-03** | **SQLite (WAL) + flat NumPy cosine scan for Skill Memory** | For `<1,000` skills, SQLite + NumPy cosine takes `<0.5 ms` with zero extra daemon RAM/disk overhead and supports atomic snapshots/provenance. | FAISS / ChromaDB / Qdrant external server | **Proposed** |
| **TD-04** | **Stage 2 Structural Filter precedes Stage 3 Embedding** | Calling `/api/embed` only when ≥1 skill satisfies input schema & structural constraints eliminates wasted embedding calls and prevents planner VRAM eviction on novel/incompatible tasks. | Always embed every incoming query first | **Proposed** |
| **TD-05** | **Three-way Binding Comparison (`DetBinder` vs `SLMBinder` vs `B1` Fresh)** | Isolates whether a bounded structured SLM slot-extraction call outperforms deterministic slot matching and beats full replanning on cost/accuracy without building a benchmark-specific NL parser. | Deterministic-only binding or SLM-only binding | **Approved** |
| **TD-06** | **Use `nvidia-ml-py` (`nvmlDeviceGetTotalEnergyConsumption`) + Block-Level Capture** | Live verification proved `nvml.dll` exposes cumulative mJ (`rc=0`), whereas `nvidia-smi --query-gpu=energy.total` fails (`rc=2`). Block-level capture with `5 s` pre/post idle baselines solves GeForce `+/-5W` / ~1s sensor lag on sub-second tasks. | Single-task instantaneous `power * dt` polling | **Verified / Proposed** |
| **TD-07** | **Do NOT report CPU Joules; track dynamic Ollama PID tree** | Ryzen 5 7600 on Windows 11 lacks unprivileged standard RAPL counters. Report CPU user+kernel time (s) across `experiment` + `ollama.exe` + dynamic runner children (persisting CPU time on runner exit). | Uncalibrated TDP power models | **Approved** |
| **TD-08** | **Per-process VRAM tracked via Ollama `/api/ps` + device NVML** | Live `nvidia-smi` confirmed per-process GPU memory is `"Not available in WDDM driver model"`. Combining device NVML VRAM with `/api/ps` `size_vram` captures model residency accurately. | Assuming NVML per-process VRAM works on Windows | **Verified** |
| **TD-09** | **Explicit `think=false` default & `num_ctx` cap** | Live `/api/show` proved both `qwen3.5:2b` and `granite4.2:3b` expose `"thinking"` capability and 131k–262k context lengths. Uncontrolled thinking tokens or huge KV caches would distort token/VRAM comparisons. | Leaving Ollama defaults unconfigured | **Proposed** |
| **TD-10** | **Independent Pandas/stdlib Oracle separate from `src/apia/executor`** | Prevents shared-bug false correctness (like lexical sort or missing output mapping) and isolates evaluation truth from system code. | Generating gold answers with executor code | **Approved** |
| **TD-11** | **Verify actual installed models & parameter counts via `/api/show`** | Live check showed `granite4.2:3b-q4_K_M` actually has `3.66B` (`3.7B`) parameters and `qwen3.5:2b-q4_K_M` has `1.88B` (`1.9B`). Four models remain pending download. | Relying on nominal tag labels alone | **Verified / Ongoing** |

---

## Unresolved Technical Decisions Requiring Researcher Sign-Off Before Phase 2/3

1. **U-01 (`B2`/`B3` Fallback Semantics):** Should `B2` (Exact Cache) and `B3` (Semantic Cache) be evaluated in **adaptive-fallback** mode (miss → fresh plan, matching `B6` latency/cost fairness) or **strict no-fallback** mode (miss → fail, isolating cache coverage), or both? *(Recommendation: adaptive-fallback as primary fair efficiency comparison, plus strict hit/safety sub-metrics computed from the same runs.)*
2. **U-02 (Thinking Mode Policy):** Should primary evaluation fix `think=false` across all models, or allow thinking on models that support it? *(Recommendation: `think=false` primary for bounded SLM efficiency; optional `think=true` sensitivity test in Tier 2 if needed.)*
3. **U-03 (Context Cap `num_ctx`):** Recommend locking `num_ctx = 4096` (or `8192`) uniformly across all 5 models to avoid KV-cache memory spikes on `16 GB` RAM under CPU-only / multi-model residency.
4. **U-04 (Git Initialization):** Confirm permission to run `git init` in `c:\Users\Pro\Desktop\apiaslm-v1.1` at the start of Phase 2 (keeping all historical directories untouched and committed as initial baseline).
5. **U-05 (Wait vs. Start Phase 2):** Confirm proceeding to Phase 2 (infrastructure + mock adapters) immediately while the remaining 4 Ollama models finish downloading.
