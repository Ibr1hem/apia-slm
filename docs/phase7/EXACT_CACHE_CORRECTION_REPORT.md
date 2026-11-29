# Exact Cache Correction Report

## 1. Root Cause in Phase 6
`PlanCacheStore.save_entry` and `lookup_exact` keyed exclusively on `norm_instruction = ProceduralMemoryStore.normalize_instruction(instruction)`, which retained literal source filenames (e.g., `p6_acq_orders.csv` vs `p6_eval_shipments.csv`). Consequently, `B2_EXACT_STRICT` achieved `0/104` hits on disjoint evaluation fixtures.

## 2. Canonicalization Rule (`canonicalize_instruction_for_exact_cache`)
Implemented in `src/apia/baselines/plan_cache_store.py` and wired into `B2ExactCacheRunner`:
- Collapses whitespace and lowercases (`normalize_instruction`).
- Replaces **only** exact token-bounded occurrences (`(?<![a-z0-9_])<filename>(?![a-z0-9_])`) of the declared `InputArtifact.filename` with `<artifact_file>`.
- Does **not** generalize column names, aggregation metrics, sort directions, filter values, numeric constants, output shapes, or undeclared secondary filenames.
- Auto-migrates and backfills `canonical_cache_key` in existing SQLite caches without mutating historical files.

## 3. Regression & Dev Diagnostic Verification
- Unit tests (`tests/test_phase7_audit.py::test_exact_cache_canonicalization_and_collision_guards`): all 8 required conditions pass (identical file, renamed file, column mismatch, metric mismatch, sort-direction mismatch, output-shape mismatch, multi-file guard, substring collision guard).
- Real-model dev diagnostic (`runs/phase7_prep/exact_cache_diag/p7_b2_strict_renamed_probe`): `3/3` hits (`0` generative tokens) across renamed CSV fixtures (`p7_orders_renamed.csv`, `p7_sensors_renamed.csv`).
