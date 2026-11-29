# APIA-SLM Technical Architecture Specification (v1.1)

**Scope:** Greenfield, modular, model-agnostic local execution architecture for frozen Small Language Models (SLMs) via Ollama.  
**Design Principle:** All baselines (`B0`–`B6`) share one common `TaskContext`, `Planner`, `ToolRegistry`, `Executor`, `Verifier`, and `ResourceMonitor` codebase so experimental differences isolate *only* the procedural memory / routing intervention.

---

## 1. End-to-End Execution Pipeline

```mermaid
flowchart TD
    Req["Task Request (instruction + input artifact ref)"] --> TU["1. Task Understanding (Schema + Explicit Constraint Extraction)"]
    TU --> Router{"Mode Router (B0..B6)"}

    Router -->|"B0"| Det["Deterministic Workflow Router"]
    Router -->|"B1"| Plan["Structured Generative Planner (Ollama)"]
    Router -->|"B2 / B3 / B5 / B6"| Ret["2. Hierarchical Retrieval"]

    Ret -->|"Stage 1: Exact Hash/Canonical"| Hit1{"Match?"}
    Hit1 -->|"Yes"| Compat
    Hit1 -->|"No (B2 stops)"| Stage2["Stage 2: Structural & Schema Filter"]

    Stage2 -->|"Candidates > 0"| Stage3["Stage 3: Semantic Candidate Ranking (EmbeddingGemma 2)"]
    Stage2 -->|"0 Candidates"| Fallback{"Fallback allowed?"}
    Stage3 -->|"Top-k >= threshold"| Compat["3. Compatibility Verification"]
    Stage3 -->|"No candidate"| Fallback

    Compat -->|"Pass"| Bind["4. Parameter Binding (Deterministic or Bounded SLM)"]
    Compat -->|"Fail"| Fallback

    Bind -->|"Valid Bindings"| Exec["5. Deterministic Typed Executor"]
    Bind -->|"Ambiguous / Bind Fail"| Fallback

    Fallback -->|"B4: RAG-guided"| PlanRAG["Planner + Retrieved Skill Context"]
    Fallback -->|"B1/B5/B6"| Plan
    Fallback -->|"No fallback (B2/B3 strict) or Reject"| Reject["Explicit Reject / Clarify Outcome"]

    Plan --> Exec
    PlanRAG --> Exec
    Det --> Exec

    Exec --> PostV["6. Post-Execution Contract Verification"]
    PostV -->|"Online Regime B & Fresh Plan Passed"| Acq["7. Candidate Skill Acquisition & Quarantine/Admission"]
    PostV -->|"Done"| Out["Structured Trace + Resource Record"]
```

---

## 2. Package & Module Layout

```text
src/apia/
  contracts/        # Pydantic v2 schemas: TaskRequest, InputArtifact, Plan, SkillIR, Outcome, Telemetry
  inference/        # OllamaClient (HTTP/REST), MockInferenceAdapter, ModelRegistry, ResidencyController
  understanding/    # Minimal input schema inspector & explicit constraint/ambiguity pre-checks
  planner/          # Structured JSON/grammar-constrained plan generator & bounded 1-step repair
  memory/           # SQLite + JSONL procedural skill store, versioning, quarantine, snapshots
  retrieval/        # Hierarchical retriever (Exact -> Structural/Schema -> Semantic cosine)
  binding/          # Parameter binders: DeterministicBinder, SLMStructuredBinder
  verification/     # Pre-execution compatibility checker, runtime contract guards, metamorphic acquisition verifier
  acquisition/      # Trace-to-SkillIR synthesizer, parameterizer, probe runner, admission gate
  executor/         # Allowlisted deterministic tool registry & linear pipeline executor (workspace-isolated)
  baselines/        # Unified runner modes for B0..B6 sharing all common modules
  monitoring/       # psutil + nvidia-ml-py (NVML) + monotonic stage timers + disk/residency tracker
benchmark/          # Dataset loaders, independent reference oracles (separate from executor!), leakage validators
experiments/        # Config-driven runner, block scheduler, checkpoint/resume, manifest generator
analysis/           # Aggregation, correctness-normalized efficiency, break-even solver, cluster bootstrap stats
tests/              # Unit, property (Hypothesis), metamorphic, mock-inference, monitoring overhead tests
configs/            # Frozen YAML/JSON experiment specs
docs/technical/     # Technical specifications and decision logs
```

---

## 3. Core Subsystem Specifications

### 3.1. Task Understanding (`src/apia/understanding/`)
- **Role:** Extracts strictly *objective* input metadata and lightweight syntactic cues without acting as a full rule-based solver:
  - **Input Inspector:** File type (`.csv`, `.json`, `.txt`, `.md`), CSV headers & inferred column types (`numeric`, `string`, `boolean`, `date-like`, `nullable`), JSON top-level keys/depth, text line count & byte size.
  - **Constraint & Ambiguity Detector:** Detects missing/unreadable files, unsupported file formats, explicit missing-column references when column names are unambiguous, or under-specified requests lacking required target fields/metrics.
- **Anti-Confound Rule:** Does **not** map arbitrary natural language paraphrases to complete tool chains (`B0` handles deterministic rule routing separately to measure that exact boundary). Shared identically across `B1`–`B6`.

### 3.2. Inference Layer (`src/apia/inference/`)
- **Interface:** Abstract `InferenceProvider` with two implementations:
  1. `OllamaProvider`: Uses `httpx` against local `127.0.0.1:11434` (`/api/generate` or `/api/chat` with `format` JSON schema, `/api/embed`, `/api/tags`, `/api/show`, `/api/ps`).
  2. `MockInferenceProvider`: Deterministic scriptable mock returning recorded/fixture responses and synthetic token/timing metadata for offline CI and Phase 2 testing.
- **Controlled Inference Parameters:**
  - Explicitly sets `temperature=0.0`, `seed` (logged), `num_ctx` (capped consistently, e.g., `4096` or `8192`), `think` (`false` by default for primary runs to prevent unbounded `<think>` token inflation; explicitly configurable), and `keep_alive` (explicitly controlled for warm-start vs. cold-start vs. residency experiments).
- **Residency Policy:** Tracks `ollama ps` before and after inference calls to record `model_load_duration`, eviction events, and `size_vram` allocation.

### 3.3. Structured Generative Planner (`src/apia/planner/`)
- **Schema-Constrained Output:** Passes a strict JSON Schema via Ollama's `format` field specifying `{"steps": [{"tool": <enum>, "args": <object>}]}` (plus optional `"clarify"` or `"reject"` terminal action with reason code).
- **Bounded Repair:** Configurable `max_repairs` (default `1`, identical across `B1` and `B6` fallbacks). Triggered only on plan schema/type validation failure or missing-column runtime errors on side-effect-free plans, receiving the exact validator diagnostic.
- **Safety:** Never executes generated Python, shell, eval, or dynamic imports.

### 3.4. Deterministic Tool Registry & Executor (`src/apia/executor/`)
- **Model:** Bounded linear pipeline (`MAX_STEPS = 12`) passing a single typed `DataEnvelope` (`rows`, `record`, `mapping`, `scalar`, `text`, `json_obj`, `list_str`) with explicit runtime type tags between steps.
- **Fixes over Historical Design:**
  - Explicit **numeric vs. lexical sort comparator** (`sort_rows(..., numeric: bool = True/auto-typed)`), rejecting silent string comparison (`"10" < "2"`) on numeric columns.
  - Explicit **null/NaN policy** (`drop`, `fail`, `zero`) declared per aggregation/filter step.
  - Deterministic tie-breaking and canonical JSON serialization (sorted keys where order is unordered, stable row order where ordered).
  - Read-only workspace sandboxing: tool `file` arguments accept only relative artifact IDs resolved inside the task's sandbox directory.

### 3.5. Retrieval & Compatibility Pipeline (`src/apia/retrieval/`, `src/apia/verification/`)
1. **Stage 1 — Exact / Canonical Cache (`O(1)` hash):** Normalized instruction + canonical input schema signature hash. Zero embedding calls.
2. **Stage 2 — Structural & Schema Filter (`O(K)` CPU, `<1 ms`):** Filters active `SkillIR` entries whose `input_contract` (file kind, required column types, cardinality) is satisfiable by the current `InputArtifact`. **Crucial:** If zero skills pass structural compatibility, **skip embedding inference completely** and route directly to fallback/planner.
3. **Stage 3 — Semantic Candidate Ranking:** Embeds the user instruction *only* when ≥1 structurally compatible candidate exists (and not resolved by exact match). Computes cosine similarity against stored `SkillIR` embeddings, returning top-`k` above `semantic_threshold` (calibrated on dev set only).
4. **Stage 4 — Operational Compatibility Check (`CompatibilityVerifier`):** Independently validates:
   - Operation & polarity match (e.g., `sum` ≠ `mean`, `asc` ≠ `desc`, `equals` ≠ `not_equals`).
   - Required parameter slot extractability & type match against input schema.
   - Output shape contract match (`mapping` vs. `list` vs. `scalar` vs. `record`).
   - Rejection of ambiguous or out-of-domain constraints (e.g., unsupported regex/window operations).
5. **Stage 5 — Parameter Binding (`src/apia/binding/`):** Populates the `SkillIR` parameter slots (`DetBinder` vs. `SLMBinder`) and re-validates the instantiated plan through the *same* `PlanValidator` used by Fresh Planning.
6. **Stage 6 — Fallback / Reject:** If no skill is safely bindable, `B6` invokes Fresh Planning (or rejects/clarifies if Task Understanding / Planner flags invalid/ambiguous input).

---

## 4. Baseline Mapping (Shared Codebase)

All seven configurations execute through one `BaselineOrchestrator` parameterized by a `ModeConfig`:

| ID | Configuration | Retrieval | Binding | LLM Call | Fallback |
|---|---|---|---|---|---|
| `B0` | Deterministic Workflow Router | Rule/pattern signature matcher | Deterministic slot extractor | None | Reject (`UNSUPPORTED`) |
| `B1` | Fresh LLM Planning | Disabled | N/A | Full plan generation (+ repair) | Fail / Reject |
| `B2` | Exact Plan Cache | Exact normalized instruction + schema hash | `$file` only | On cache miss? **B2-strict:** fail miss (or **B2-fallback:** fresh plan—configurable) | Configurable |
| `B3` | Semantic Plan Cache | Exact + Embedding cosine ≥ threshold | `$file` only (no typed slot rebinding) | On cache miss (if adaptive) or never (strict) | Configurable |
| `B4` | RAG-Based Procedural Guidance | Structural + Semantic top-`k` retrieval | N/A | Full plan generation conditioned on retrieved `SkillIR` examples | N/A (always generates) |
| `B5` | Structural Procedural Retrieval | Stage 1 + Stage 2 + Stage 4 (no embedding model) | Deterministic or SLM binder | On miss/incompatible | Fresh plan |
| `B6` | Full APIA-SLM | Stage 1 + 2 + 3 + 4 + Verified Skill Memory | Deterministic or SLM binder (ablated) | Only on miss or SLM-bind | Fresh plan |

*Note:* Comparing `B2`/`B3` (cache-with-fallback) vs. `B1` cleanly isolates reuse savings, while strict non-fallback `B2`/`B3` isolates pure hit-rate/safety. Both modes are supported via config flags.
