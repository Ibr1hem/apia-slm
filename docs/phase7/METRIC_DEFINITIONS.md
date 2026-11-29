# Metric Definitions (Phase 7 Freeze)

All metrics are computed post-hoc by `analysis/metrics.py` with explicit numerator, denominator, and eligible population:

- **Supported Accuracy:** `supported_tasks_correct / supported_tasks_n` (`expected_action == "execute"`).
- **Appropriate Rejection / Clarification:** `appropriate_rejection_ok / appropriate_rejection_n`, `appropriate_clarification_ok / appropriate_clarification_n`.
- **Reliability Rates (11 explicit rates in `reliability`):** `invalid_request_acceptance`, `unsupported_request_acceptance`, `ambiguous_request_execution`, `incompatible_selection`, `incompatible_execution`, `incorrect_procedural_output`, `compatible_selection_rejected_pre_exec`, `false_rejection`, `appropriate_fallback`, `successful_direct_execution`, `successful_slm_assisted_execution`.
- **Lifecycle Reconciliation:** `direct_deterministic_executions + slm_assisted_reuse_executions + fresh_planning_fallbacks + fresh_or_precheck_without_reuse == total_attempts` (`attempt_partition_reconciled == True`).
- **Acquisition Accounting:** Distinguishes `attempted_acquisitions`, `oracle_correct_source_executions`, `skill_candidates_synthesized`, `skills_admitted`, `skills_rejected`, `skill_duplicates`, `unique_verified_skills`.
- **Token & Energy Accounting:** `generative_combined_total` separated from `embedding_tokens` (missing `prompt_eval_count` propagates `None`, never `0`).
