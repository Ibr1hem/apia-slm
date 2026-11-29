# Phase 8-9 Protocol Deviations and Source Revision Audit

**Generated:** 2026-11-29T17:45:55.885865+00:00
**Preserved Phase 8 Runs Audited:** `89` (`RUN_REVISION_MANIFEST.csv`)

## 1. Post-Approval Implementation Changes
1. **`eval_heldout` Partition Configuration (`528c505`)**:
   - Initial Phase 8 runner (`f5b3dfc`) omitted `partition="eval_heldout"` on `ExperimentConfig`; patched cleanly in `528c505` before held-out execution completed.
2. **Stale Zero-Attempt Run Handling (`7ed66f8`)**:
   - `_run_or_reuse` originally skipped directories lacking `scheduled_attempts > 0` checks; patched in `7ed66f8` before `E1`, `E2`, `E3`, and `E5` execution.
3. **SQLite `(skill_id, version)` Collision & `save_skill` Fix (`e3085b2`)**:
   - During `E5` (`ONLINE_ACQUISITION`), `p8_e5_rec75_rev_r1_b6` hit `sqlite3.IntegrityError: UNIQUE constraint failed: skills.skill_id, skills.version` in `src/apia/memory/store.py` because a newly synthesized `SkillIR` shared an existing `skill_id` (`sk_{op_family}_{sig_id[:8]}`) with `version=1` but had a different `content_sha256`.
   - Fixed in `e3085b2` by incrementing `version = max_ver + 1` and recomputing `content_sha256` inside `ProceduralMemoryStore.save_skill` (regression test added in `tests/test_phase8_benchmark.py`, `57 passed`).
   - **Affected groups:** `E1`, `E2`, and `E3` ran under `7ed66f8` with `FROZEN_MEMORY`/`NONE` and never invoke `save_skill` online (unaffected). In `E5`, **29/40** runs completed under `7ed66f8` prior to the fix and were reused; **11/40** runs (including the cleared/rerun `p8_e5_rec75_rev_r1_b6`) completed under `e3085b2`. `E6`, `E7`, and `E8` completed under `e3085b2`.
4. **Host/Ollama Restarts & Cleared Incomplete E5 Directory**:
   - `ollama serve` (0.40.19) was managed as a background daemon during Phase 8 execution.
   - Only the crashed partial `p8_e5_rec75_rev_r1_b6` and `rec75_rev_r1_mem` directories were removed prior to resuming `E5` under `e3085b2`; all 29 prior complete `E5` runs and all `E1`, `E2`, `E3` runs were preserved intact.

## 2. Other Protocol Divergences
- **E1/E2/E3 Attempt Count (`22,800` vs `19,200` planned in `FINAL_EXPERIMENT_MATRIX.csv`)**: `E2` executed 16 runs (`9,600` attempts, including `b2_strict` diagnostic) vs 13 planned (`7,800`); `E3` executed 12 runs (`7,200` attempts, including `b4_rag` shared RAG) vs 9 planned (`5,400`).
- **E5 Attempt Count (`800` actual vs `1,000` planned)**: `5` recurrence levels x `20` tasks x `2` orderings x `2` reps x `2` baselines (`B1`, `B6`) = `800` evaluation attempts.
- **E7 Partial CPU Placement**: Language models (`lfm3:1.7b-q4_K_M`, `qwen3.5:2b-q4_K_M`) were verified CPU-only (`size_vram_bytes = 0`), but `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).
- **E8 Bank Sizes**: Executed with `30/80/180/380` total skills (`30` native + `0/50/150/350` distractors) vs `25/75/175/375` listed in the Phase 7 matrix.
- **Missing Planned Configurations**: Shared `B5_STRUCTURAL` in `E3`, and matched native `B6_DET`/`B6_SLM` baselines for `lfm3_1.7b`, `qwen3.5_2b`, and `granite4.2_3b`.
