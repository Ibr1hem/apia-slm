# Procedural Skill Representation, Parameter Binding, Acquisition & Verification Specification

---

## 1. Typed Procedural Skill IR (`SkillIR`)

A skill is a declarative, versioned, typed linear pipeline with explicit parameter slots, contracts, and provenance—**never** raw Python code or unparameterized plan JSON.

```json
{
  "skill_id": "sk_csv_group_agg_mapping_v1",
  "version": 1,
  "status": "verified",
  "operation_signature": "csv.filter_eq -> csv.group_agg -> records_to_mapping",
  "description": "Filter CSV rows by an equality condition, aggregate a numeric column by a grouping key, and return a key->value mapping.",
  "canonical_templates": [
    "Filter {filter_col}={filter_val}, compute {metric} of {value_col} by {group_col}, return mapping."
  ],
  "parameters": {
    "file":       {"type": "artifact_ref", "required": true, "source": "request.input"},
    "filter_col": {"type": "column_name",  "required": true, "constraints": ["in_schema"]},
    "filter_val": {"type": "scalar",       "required": true},
    "group_col":  {"type": "column_name",  "required": true, "constraints": ["in_schema"]},
    "value_col":  {"type": "column_name",  "required": true, "constraints": ["in_schema", "numeric_col"]},
    "metric":     {"type": "enum",         "required": true, "allowed": ["sum", "mean", "min", "max", "count"]}
  },
  "input_contract": {
    "artifact_kind": "csv",
    "min_rows": 1,
    "required_column_roles": ["filter_col", "group_col", "value_col"],
    "numeric_roles": ["value_col"]
  },
  "output_contract": {
    "envelope_type": "mapping",
    "key_type": "string",
    "value_type": "float"
  },
  "steps": [
    {"tool": "read_csv",          "args": {"file": "$file"}},
    {"tool": "filter_rows",       "args": {"field": "$filter_col", "op": "eq", "value": "$filter_val"}},
    {"tool": "group_aggregate",   "args": {"group_by": "$group_col", "value": "$value_col", "metric": "$metric"}},
    {"tool": "records_to_mapping","args": {"key": "$group_col", "value": "$metric"}}
  ],
  "preconditions": ["value_col != group_col", "len(steps) <= 12"],
  "postconditions": ["output.envelope_type == 'mapping'", "all_finite_numbers(output.values)"],
  "provenance": {
    "acquired_from_run_id": "...",
    "planner_model": "granite4.2:3b-q4_K_M",
    "planner_digest": "...",
    "acquisition_regime": "offline_acq_partition",
    "created_at": "..."
  },
  "verification": {
    "schema_checked": true,
    "probe_passed": 4,
    "probe_failed": 0,
    "metamorphic_passed": 3,
    "metamorphic_failed": 0,
    "quarantine_strikes": 0
  }
}
```

### Lifecycle States
`candidate` → `verified` (admitted to active retrieval) → `quarantined` (excluded from reuse after runtime contract violation or repeated post-admission failure) | `rejected` (failed acquisition verification). Every mutation creates an immutable audit row in SQLite.

---

## 2. Parameter Binding Design (Three-Way Comparison)

To evaluate whether parameter binding is cheaper and safer than full planning without building a benchmark-solving regex parser, we implement two binders sharing the same `SkillIR.parameters` schema, compared against fresh planning:

| Approach | Mechanism | LLM / Embedding Calls | Confound Control |
|---|---|---|---|
| **A. Deterministic Binder (`DetBinder`)** | Matches slot types against **observed input schema** (exact/case-insensitive column name match in instruction + typed literal extraction for numbers/quoted strings/direction tokens `asc`/`desc`, metric keywords). If any required slot is ambiguous (e.g., 2 numeric columns match or 0 match) → **returns `BIND_AMBIGUOUS`** and escalates. | `0` LLM calls | Must NOT contain task-template-specific regexes; operates strictly on `SkillIR.parameters` + `InputArtifact.columns`. |
| **B. SLM-Assisted Binder (`SLMBinder`)** | Calls the **same** evaluated Ollama model with a minimal JSON schema containing *only* the `SkillIR.parameters` keys (plus `"compatible": bool`) and `InputArtifact` headers/types. `max_tokens` tightly bounded (e.g., 96–128 tokens). | `1` short SLM call (no tool catalog, no step synthesis) | Uses the exact same model, quantization, `think` policy, and `num_ctx` as `B1`. |
| **C. Fresh Planning (`B1` / Fallback)** | Full tool catalog prompt + multi-step `{"steps": [...]}` generation (+ optional 1 repair). | `1`–`2` full SLM calls | Shared baseline planner. |

**Key Measurement:** Compare `SLMBinder` vs. `DetBinder` vs. `B1` on input tokens, output tokens, latency, GPU energy, binding accuracy, and false-binding rate.

---

## 3. Compatibility Verification (`CompatibilityVerifier`)

Semantic similarity **never** authorizes execution alone. A candidate skill must pass all five deterministic checks before binding/execution:

1. **Input Artifact & Schema Compatibility:** File format matches `input_contract.artifact_kind`; sufficient typed columns exist (`>= count(numeric_roles)` numeric columns if numeric roles exist).
2. **Operation Polarity & Intent Check:** Deterministic extraction of explicit operation/polarity cues from instruction vs. skill's `operation_signature` and `steps` (e.g., reject if instruction requests `descending`/`highest`/`top` and skill hardcodes `ascending` with no `descending` parameter; reject if instruction requests `sum`/`total` and skill has `metric` locked to `mean`; reject if instruction requires `filter` or `group_by` and skill pipeline lacks `filter_rows` / `group_aggregate`).
3. **Output Shape Compatibility:** Checks explicit output cues (`mapping`/`dictionary`/`key-value`, `single number`/`total`, `list`/`lines`, `first row`/`record`) against `skill.output_contract.envelope_type`.
4. **Parameter Bindability & Preconditions:** Every required slot resolves to a valid value satisfying `constraints` (`in_schema`, `numeric_col`, `allowed` enum) and `preconditions`. Any unresolved or conflicting slot rejects the skill (triggering fallback in `B6`, or error in strict modes).
5. **Unsupported / Ambiguous Guard:** Explicit rejection of multi-file joins, unsupported statistical tests, or ambiguous instructions lacking target columns/metrics when multiple plausible columns exist.

---

## 4. Skill Acquisition & Multi-Stage Verification

### 4.1. Controlled Acquisition Pipeline
1. **Fresh Execution:** Model generates plan `P` on an acquisition task; `PlanValidator` validates schema/types; `Executor` runs `P` and produces output `Y`.
2. **Generalization / Parameterization (`SkillSynthesizer`):** Abstracts `file` → `$file` and promotes literal column/metric/direction/query arguments into typed parameter slots with schema-derived constraints (`in_schema`, `numeric_col`). Records the canonical template and instruction embedding.
3. **Verification Gate (Required for Admission `candidate` → `verified`):**
   - **Check V1 — Structural & Contract Completeness:** Output envelope type matches request cues; no dangling columns; all pipeline types valid.
   - **Check V2 — Synthetic Acquisition Probe Suite (Disjoint Probes):** Runs the parameterized `SkillIR` on **2–3 small generated probe artifacts** (created from `SkillIR.input_contract`, never from held-out eval data!) to verify it executes cleanly across varied column names, varied values, and varied row counts without crashing or returning empty/NaN outputs.
   - **Check V3 — Metamorphic Invariance Checks (Domain-Specific Properties):**
     - *Row-permutation invariance* for unordered aggregations (`sum`, `mean`, `min`, `max`, `count`, `group_aggregate`): shuffling input rows must yield identical output.
     - *Linear scaling / sign test* for `sum` / `mean`: multiplying numeric target column by `2.0` must scale output by `2.0` (within `1e-9` rel tol).
     - *Order reversal check* for `sort_rows(..., descending=True/False) -> first_record`: flipping `descending` on a probe with distinct values must change the selected first record from min-key to max-key.
     - *Query sensitivity check* for `search_text`: running with a present token vs. an absent sentinel token must produce different match sets.
4. **Admission / Rejection:** Only if V1 + V2 + V3 pass is the skill promoted to `verified`. Otherwise it is stored as `rejected` (with failure reason and cost logged!).
5. **External Feedback Distinction:** Any run where human/oracle feedback is used during acquisition is explicitly flagged `acquisition_supervision="feedback_assisted"` vs. `"unsupervised_metamorphic"`.

### 4.2. Skill Pollution & Runtime Quarantine
- **Runtime Verification:** Every reused execution runs `postconditions` (output type, non-empty where required, finite numeric values, schema invariants).
- **Quarantine Policy:** If a `verified` skill fails a runtime postcondition or throws an unexpected execution error on a valid schema (`quarantine_strikes >= threshold`, e.g., `1` or `2`), it is immediately transitioned to `quarantined`, removed from active retrieval, and the task falls back to Fresh Planning (logging recovery cost).
- **Controlled Pollution Test Support:** Supports injecting deliberately flawed skills (e.g., missing `records_to_mapping`, wrong sort polarity, hardcoded query) into a test bank to measure error amplification vs. quarantine mitigation.
