# Final Baseline Specification (Phase 7 Freeze)

1. **B0 (`b0_deterministic`):** Frozen rule-based router (`phase5_frozen_b0`, 12 authored workflows, 0 LLM/embedding calls, models unloaded prior to run).
2. **B1 (`b1_fresh`):** Fresh generative planning (`StructuredPlanner` with `max_repairs=1`) + `DeterministicExecutor`.
3. **B2 (`b2_exact_fallback` / `b2_exact_strict`):** Normalized exact plan cache with artifact-filename canonicalization (`<artifact_file>`) and step-0 filename rebinding + `PlanValidator(check_alignment=True)`. Strict reports `FAILED_CACHE_MISS`; fallback invokes shared `StructuredPlanner`.
4. **B3 (`b3_semantic_fallback` / `b3_semantic_strict`):** Cosine-similarity semantic plan cache (`semantic_threshold=0.85`, `embeddinggemma-2:270m`), step-0 filename rebinding + `PlanValidator`.
5. **B4 (`b4_rag_guidance`):** Retrieval-augmented fresh planning (`semantic_threshold=0.50`, `rag_context_budget_chars=3200`, exemplar plans injected into `StructuredPlanner`).
6. **B5 (`b5_structural`):** Structural procedural retrieval (`enable_semantic_retrieval=False`, `BindingMode.DETERMINISTIC`), full `CompatibilityVerifier`, `RuntimePostconditionChecker`, and `StructuredPlanner` fallback.
7. **B6 (`b6_apia_slm`):** Full APIA-SLM (`BindingMode.HYBRID` common configuration; `DETERMINISTIC` and `SLM_ASSISTED` predefined secondary). Includes exact lookup, structural filtering, semantic ranking (`0.70`), parameter binding, operational compatibility verification, runtime postcondition checking, and fresh-planning fallback.
