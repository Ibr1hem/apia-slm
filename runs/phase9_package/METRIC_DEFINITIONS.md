# Phase 9 Metric Definitions and Accounting Conventions

1. **Supported Accuracy (`supported_acc`)**: `supported_tasks_correct / 520` (excludes `80` Category F control tasks).
2. **Corrected Control Reliability Denominators**:
   - `invalid_request`: `N = 30` (`task_family == "invalid_request"`)
   - `unsupported_request`: `N = 30` (`task_family == "unsupported_request"`)
   - `ambiguous_request`: `N = 20` (`task_family == "ambiguous_request"`)
   - Prior Phase 8 summaries assigned all `60` rejection controls to `unsupported_request` because `task_category == "invalid_unsupported"` matched `"unsupported" in task_category`. `FINAL_RELIABILITY_BREAKDOWN.csv` corrects this directly from `RAW_RUNS.jsonl`.
3. **Token Accounting**:
   - `generative_combined_tokens` = `generative_input_tokens + generative_output_tokens` (planning + repair + SLM binding).
   - `embedding_tokens` are reported separately (`embeddinggemma-2:270m`) and never silently folded into generative tokens.
4. **Energy & Hardware Telemetry (`100 ms` sampling)**:
   - `block_gross_gpu_energy_j` vs `block_net_gpu_energy_j` (baseline-adjusted GPU board energy, NVML).
   - `ram_baseline_mb`, `ram_peak_sampled_mb`, and `ram_incremental_peak_mb` (`peak - baseline`, sampled at 100 ms, not true instantaneous hardware peak).
   - `vram_avg_mb` and `vram_peak_sampled_mb` reflect device-level VRAM during the block.
5. **Lifecycle Cost Accounting**:
   - `eval_only_*` reflects held-out evaluation (`600` tasks) only; `lifecycle_*` adds `source_acq_*` (`48` acquisition tasks + index/embedding derivation) without double-counting shared source trajectories.
