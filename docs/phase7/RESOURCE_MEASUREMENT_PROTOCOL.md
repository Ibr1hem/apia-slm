# Resource Measurement Protocol (Phase 7 Freeze)

- **Sampling:** `ResourceMonitor` at `100 ms` (`sampling_interval_ms=100`), `post_block_cooldown_s=2.0`, `idle_stabilization_max_wait_s=12.0`.
- **Primary Energy Quantity:** `block_gross_gpu_energy_j` (directly measured NVIDIA GPU board cumulative energy). `block_baseline_adjusted_gpu_energy_j` reported separately.
- **CPU & Memory:** `tracked_cpu_time_total_s` (process user+kernel CPU time), `system_cpu_pct_avg/peak`, `process_cpu_pct_avg_1core`, `ram_baseline_mb`, `ram_avg_mb`, `ram_peak_sampled_max_mb`, `ram_available_min_mb`, `vram_avg_mb`, `vram_peak_sampled_max_mb`.
- **Unsupported Quantities:** Host CPU energy and total-system wall-plug energy are **unavailable on Windows** and are never estimated or claimed.
- **Environmental Readiness:** `low_disk_warn_gb=8.0`, `low_disk_abort_gb=6.0`; `unload_models_before_b0=True`; active Ollama downloads abort preflight.
