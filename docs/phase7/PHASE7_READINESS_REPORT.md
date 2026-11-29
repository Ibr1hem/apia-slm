# Phase 7 Readiness Report

## 1. Acceptance Criteria Status
- Exact-cache artifact canonicalization implemented, unit-tested, and dev-verified (`3/3` hits, `0` tokens).
- Single-component ablation switches implemented, unit-tested, and dev-verified (`7/7` variants with event-level switch provenance).
- Statistical computation suite (`analysis/statistics.py`) implemented and validated on Phase 6 paired Q4B (`n=104`, `diff=0.0`, 95% CI `[-0.0267, +0.0267]`) and Q9B (`n=104`, `diff=+0.0385`, 95% CI `[-0.0071, +0.0840]`) outcomes.
- All 16 Phase 7 protocol deliverables materialized under `docs/phase7/`.
- Historical evidence (`runs/phase6_6a/`, `runs/phase6_pilot/`, `runs/phase6_audit/`) preserved untouched.
- Held-out final benchmark **not** generated and final execution **not** started.

## 2. Decisions Requiring Researcher Approval Before Phase 8
1. **Final Benchmark Scale:** Choose `Tier_300` (~7.5h), `Tier_450` (~11.0h), or `Tier_600` (~14.5h) and supply the final held-out generation seed.
2. **Primary Non-Inferiority Margin & Power:** Confirm candidate margin (e.g., `5%` requires `83–248` supported tasks at 90% power, `DEFF=1.25`; `3%` under Q9B discordance requires `496–687`).
3. **Model-Specific Binding Policy:** Confirm `B6_HYBRID` as common full-architecture across all 5 models, with `B6_DETERMINISTIC` retained as predefined secondary (particularly for `lfm3:1.7b-q4_K_M`).
4. **Experimental Matrix Authorization:** Approve E1–E8 in `FINAL_EXPERIMENT_MATRIX.csv`.
