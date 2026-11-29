# Technical Implementation Roadmap & Dependency Plan

---

## 1. Proposed Minimal Python Dependency Stack

Isolated environment via `python -m venv .venv` with exact locked versions (`requirements.lock` generated at Phase 2 setup). **No PyTorch, TensorFlow, CUDA Toolkit, or frontend/Node.js.**

| Package | Role | Justification |
|---|---|---|
| `pydantic>=2.10,<3` | Typed contracts (`TaskRequest`, `SkillIR`, `Plan`, `Telemetry`) | Strict schema validation & JSON Schema export for Ollama |
| `httpx>=0.27,<1` | Sync/async Ollama REST client | Connection pooling, explicit connect/read timeouts |
| `psutil>=6.0,<8` | System & process-tree CPU/RAM monitoring | Standard lightweight cross-platform process metrics (not yet installed) |
| `nvidia-ml-py>=12.560` | Official NVIDIA NVML bindings (`pynvml`) | Required for `nvmlDeviceGetTotalEnergyConsumption` & GPU telemetry (not yet installed) |
| `numpy>=2.0,<3` | Cosine similarity scans, percentiles, bootstrap | Lightweight vector ops without ML framework bloat |
| `scipy>=1.14,<2` | Paired tests, CIs, bootstrap helpers | Statistical computation module |
| `pandas>=2.2,<3` | Independent benchmark reference oracle (`benchmark/oracle.py`) | Separate from `src/apia/executor` |
| `pyyaml>=6.0,<7` | Experiment config files | Readable frozen experiment definitions |
| `matplotlib>=3.9,<4` | Automated reproducible figures | Publication-ready CLI plot generation |
| `pytest>=8.0`, `hypothesis>=6.100`, `ruff` | Automated unit/property/metamorphic testing & linting | `hypothesis` needed for property-based executor/skill tests |

*Estimated `.venv` disk footprint:* ~400–650 MB (well within remaining disk budget).

---

## 2. Incremental Implementation Phases & Validation Gates

### Phase 2 — Experimental Foundation (Unblocked Immediately; Uses `MockInferenceProvider`)
- **Build:**
  1. Initialize Git repository & `.venv` with locked dependencies (`pyproject.toml` + `requirements.lock`).
  2. `src/apia/contracts/`: All Pydantic models & error taxonomy.
  3. `src/apia/executor/`: Allowlisted deterministic tool registry (CSV, JSON, TXT/MD, numeric/stats) with explicit numeric vs. lexical sorting, null policies, and workspace sandboxing.
  4. `benchmark/`: Partitioned schema, discriminative fixture validator, independent `oracle.py`, and small dev-only pilot dataset.
  5. `src/apia/inference/`: `OllamaProvider` + `MockInferenceProvider` + `ResidencyController`.
  6. `src/apia/monitoring/`: `ResourceMonitor` (`psutil` + `nvidia-ml-py` + Windows perf counters + monotonic stage timers + disk guard).
  7. `experiments/`: Config-driven CLI runner, checkpointing, and raw JSONL/SQLite exporters.
- **Validation Gate (Mandatory before Phase 3):**
  - `pytest` passes 100% on unit, numerical edge-case, Hypothesis property-based, and mock end-to-end tests.
  - Independent oracle tests verify executor != oracle code paths and discriminative fixture checks reject colliding negative cases.
  - Sensor validation script confirms NVML cumulative energy repeatability, measures `ResourceMonitor` CPU overhead (`< 2%` of 1 core), and verifies interrupted-run recovery.

### Phase 3 — Model Qualification (Blocked Until All 6 Ollama Downloads Complete)
- **Build & Execute:** Run development-only qualification suite on all 5 SLMs (`lfm3:1.7b-q4_K_M`, `qwen3.5:2b-q4_K_M`, `granite4.2:3b-q4_K_M`, `qwen3.5:4b-q4_K_M`, `qwen3.5:9b-q4_K_M`) + `embeddinggemma-2:270m`.
- **Measure:** JSON schema adherence, `think=false` enforcement, tool selection, multi-step validity, latency, tokens, VRAM, RAM, and CPU-only feasibility (`num_gpu=0` on 1.7B/2B).
- **Validation Gate:** Document exact digests, actual parameter counts, technical eligibility, and hardware ceilings before implementing retrieval thresholds.

### Phase 4 — Procedural Architecture
- **Build:** `understanding/`, `memory/` (SQLite WAL + snapshots), `retrieval/`, `binding/` (`DetBinder` + `SLMBinder`), `verification/` (`CompatibilityVerifier` + postconditions), `acquisition/` (`SkillSynthesizer` + probe/metamorphic gates + quarantine).
- **Validation Gate:** Unit + metamorphic + adversarial incompatibility tests (sort direction/field, metric polarity, filter negation, query literal, output shape) + mock-based skill pollution tests pass 100%.

### Phase 5 — Baselines (`B0`–`B6`)
- **Build:** Shared `BaselineOrchestrator` supporting `B0`–`B6` with strict parity checks (identical planner, repair budget, executor, and monitoring across applicable modes).
- **Validation Gate:** Parity audit test verifies shared components and confirms `B0` handles canonical deterministic templates honestly.

### Phase 6 — Development-Only Pilot Experiments
- **Execute:** Small dev/calibration runs to calibrate `semantic_threshold`, validate block-level GPU energy signal-to-noise ratio, verify residency/eviction behavior, and test Regime A + Regime B end-to-end.

### Phase 7 — Protocol & Benchmark Freeze (Requires Researcher Sign-Off)
- **Freeze:** Git commit hash, `requirements.lock`, exact model digests, generated held-out `eval_heldout` benchmark + SHA-256 manifest, Regime A frozen skill bank snapshot, and statistical analysis script.

### Phase 8 & 9 — Final Execution & Reproducibility Export
- **Execute & Export:** Counterbalanced Tier 1 + Tier 2 blocks, raw immutable JSONL/SQLite archives, automated CSV/JSON/table/figure exports, and complete reproduction instructions.
