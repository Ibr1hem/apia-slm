# Controlled Ablation Specification

## 1. Phase 6 & Initial Phase 7 Ablation Audit Findings
1. Phase 6 `minus_compat_guard_b3_unguarded` and `minus_param_gen_b2_fallback` substituted separate baselines (`B3`, `B2`) rather than toggling single components inside `ApiaProceduralEngine`.
2. `ApiaProceduralEngine.__init__` previously forced `binding_mode = BindingMode.DETERMINISTIC` whenever `disable_semantic=True`.
3. The initial `_build_matched_unverified_snapshot` read `valid_plan` instead of `final_plan` + `execution_outcome.status == "completed"`, yielding `0` skills. Fixed in `experiments/phase7_prep_diag.py` to synthesize all `29` completed acquisition trajectories (25 verified + 4 unverified) with `29` embeddings (`unverified_matched_snap.json`).

## 2. Corrected Single-Component Switches (`ExperimentConfig`)
All 5 switches default to `True` and are logged per attempt in `task_received` events:
- `enable_exact_lookup`: toggles Stage 1 exact lookup in `HierarchicalRetriever`.
- `enable_semantic_retrieval`: toggles Stage 3 embedding ranking without overriding `binding_mode`.
- `enable_parameter_generalization`: restricts `HierarchicalRetriever` to Stage 1 exact matches when `False` while retaining `ApiaProceduralEngine` fallback.
- `enable_operational_compatibility`: toggles `CompatibilityVerifier.assess_operational_coverage` pre-execution gate while retaining `DeterministicExecutor` allowlist, `PlanValidator`, and workspace isolation.
- `enable_acquisition_verification`: toggles `SkillVerifier.verify_and_admit` (and uses the 29-skill/29-embedding `unverified_matched_snap.json` for frozen-memory ablations).
- `binding_mode`: `HYBRID` vs `DETERMINISTIC` for SLM-assisted binding ablation.

## 3. Verified Dev Validation Results (Qwen 3.5 4B, 16-task subset, 14 supported)
| Variant | Correct | Gen Tokens | Emb Tokens | Reused | Incompat Exec | Verified Switch |
| --- | --- | --- | --- | --- | --- | --- |
| `full_b6_hybrid` | 10/14 | 27,011 | 256 | 8 | 0 | all `True`, `hybrid` |
| `no_exact_lookup` | 10/14 | 27,011 | 256 | 8 | 0 | `exact_lookup=False` |
| `no_semantic_retrieval` | 10/14 | 27,011 | 0 | 8 | 0 | `semantic=False`, `hybrid` |
| `no_param_generalization` | 10/14 | 39,762 | 0 | 0 | 0 | `param_gen=False` |
| `no_operational_compat` | 10/14 | 30,488 | 256 | 8 | 0 | `compat_guard=False` |
| `no_slm_binding` | 10/14 | 26,491 | 256 | 8 | 0 | `binding_mode=deterministic` |
| `no_acq_verification_v2` | 10/14 | 27,011 | 256 | 8 | 0 | `acq_verify=False` (29 skills/29 emb) |
