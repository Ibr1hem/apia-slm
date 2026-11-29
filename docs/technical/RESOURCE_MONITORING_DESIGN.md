# Resource Monitoring & Energy Instrumentation Design

**Target Platform:** Windows 11 Pro (Build 26200), AMD Ryzen 5 7600 (12 logical CPUs), 16 GB RAM, NVIDIA RTX 5060 Ti (16 GB VRAM, WDDM driver `610.88`), Ollama `0.30.7`.

---

## 1. Verified Sensor Matrix & Explicit Boundaries

| Signal | API / Source | Verified Support | Granularity | Explicit Limitation |
|---|---|---|---|---|
| **GPU Cumulative Energy (mJ)** | `pynvml.nvmlDeviceGetTotalEnergyConsumption` | **Verified Supported** | Device-level monotonic counter | Cannot isolate individual processes on WDDM; includes minimal desktop/idle draw |
| **GPU Power Draw (W)** | `pynvml.nvmlDeviceGetPowerUsage` | **Verified Supported** | Device-level (`mW`), `+/- 5 W` spec | GeForce sensor updates ~100ms–1s averaged; short tasks (<1s) need **block-level** capture |
| **GPU Clocks / Temp / Util / Throttle** | `pynvml` (`GetUtilizationRates`, `GetTemperature`, `GetClockInfo`, `GetCurrentClocksEventReasons`) | **Verified Supported** | Device-level | Same sampling rate limits |
| **Device VRAM** | `pynvml.nvmlDeviceGetMemoryInfo` | **Verified Supported** | Device-level (`used`, `free`, `total`) | Per-process NVML VRAM is **unsupported on WDDM** |
| **Model VRAM & Residency** | Ollama `GET /api/ps` | **Verified Supported** | Per loaded model (`size`, `size_vram`, `expires_at`) | Polled before/after inference stages |
| **System & Process CPU / RAM** | `psutil` (Process tree) | **Pending `.venv` install** | Process + System (`percpu`, `user/kernel` times, `rss`, `uss`/`private`) | Must aggregate `experiment PID` + `ollama.exe` + dynamic runner children (`ollama_llama_server` / `ollama runner`) |
| **Paging / Memory Pressure** | Windows Perf Counters (`\Memory\Pages/sec`, `\Memory\Available MBytes`) + `psutil.swap_memory()` | **Verified Supported** | System-level | Sampled periodically |
| **CPU Energy (J)** | — | **UNSUPPORTED** | N/A | **Never estimate or report CPU Joules.** Report CPU user+kernel seconds separately. |
| **CPU Temperature** | WMI / OS | **Unreliable without kernel driver** | N/A | Report `null` (`unavailable`) if not exposed cleanly by `psutil` |

---

## 2. Sampling Architecture (`ResourceMonitor`)

- **Background Sampler Thread:** Runs at configurable interval `dt = 100 ms` (initial calibration will test `50 ms` vs. `100 ms` overhead in an empty sleep calibration block; target `<1.5%` of 1 logical core CPU overhead).
- **Synchronized Monotonic Clocks:** Every sample and every execution phase event uses `time.perf_counter_ns()` on the same monotonic timeline, paired with UTC wall timestamps for log correlation.
- **Process Tree Discovery:** On each sample tick, discovers active Ollama server and child runner PIDs by process name/parent relationship (`ollama.exe`, `ollama*`), handling newly spawned or exited runner PIDs cleanly:
  - Uses cumulative `cpu_times().user + cpu_times().system` deltas per PID (storing last-seen cumulative time before PID exit so terminated runner CPU time is **never lost**!).
  - CPU `%` normalization explicitly documented: report *both* `100% = 1 core` (process-time ratio) and `100% = all 12 logical cores` (system-wide).
  - Memory deduplication: use `memory_full_info().uss` (Unique Set Size / private memory) alongside `rss` (Working Set) to avoid double-counting shared DLLs across parent/child processes.

---

## 3. Energy Measurement Protocol (Solving Short-Task Sensor Noise)

Because individual procedural reuse tasks complete in `50–500 ms`—shorter than NVML's power averaging window—single-task `power * dt` measurements are noisy. We adopt a **two-level energy protocol**:

1. **Primary Energy Metric (Block-Level Hardware Counter):**
   - Measure `E_start = nvmlDeviceGetTotalEnergyConsumption(handle)` immediately before a homogenous experimental block of $N$ tasks (e.g., $N = 20$–$50$ tasks, duration $\ge 15$–$30$ s) and `E_end` after a fixed **post-block cooldown window** (e.g., `2.0 s` to capture GPU power-tail decay until power returns near idle baseline).
   - $\text{Gross Block Energy (J)} = (E_{\text{end}} - E_{\text{start}}) / 1000$.
   - **Idle Baseline Adjustment:** Immediately before and after each block, measure `P_idle_pre` and `P_idle_post` over `5 s` of desktop/Ollama idle (with identical monitor resolution/no background apps). Report **both** Gross Energy (J) and Baseline-Adjusted Energy $\Delta E = E_{\text{gross}} - \bar{P}_{\text{idle}} \cdot T_{\text{block}}$ separately!
   - **Fallback Validation:** Simultaneously integrate sampled `nvmlDeviceGetPowerUsage` using trapezoidal rule $\sum \frac{P_i + P_{i+1}}{2} \Delta t_i$ and log the discrepancy `|E_hw - E_trapezoid|` as a sensor validation check.
2. **Per-Task Secondary Attribution:** Record `E_hw` deltas at individual task boundaries too (marked as `low_resolution_flag=True` whenever task duration `< 1.0 s`), never misrepresenting short-task deltas as high-precision isolated measurements.
3. **Strict Labeling:** Always label as **GPU Board Energy (NVML)**—never total system energy.

---

## 4. Non-Overlapping Stage Latency Accounting

Every task execution records strictly partitioned, non-overlapping monotonic intervals (`t0 < t1 < ... < tn`) whose sum equals `e2e_worker_ms`:
1. `t_understand_ms` (Task Understanding & input schema inspection)
2. `t_retrieve_exact_ms` (Exact hash lookup)
3. `t_retrieve_struct_ms` (Structural/schema filtering)
4. `t_embed_ms` (Ollama `/api/embed` call, if invoked; `0` if skipped)
5. `t_retrieve_sem_ms` (Vector cosine scoring)
6. `t_compat_ms` (Compatibility verification)
7. `t_bind_ms` (Parameter binding — `DetBinder` or `SLMBinder` HTTP call)
8. `t_plan_ms` (Fresh planning + repair HTTP calls, if invoked)
9. `t_exec_ms` (Deterministic tool pipeline execution + post-verification)
10. `t_acquire_ms` (Online skill synthesis + probe/metamorphic verification, Regime B only)

Within Ollama HTTP responses, also extract and store server-reported nanoseconds: `load_duration`, `prompt_eval_duration`, `eval_duration`, `total_duration`, `prompt_eval_count`, and `eval_count`.

---

## 5. Missing Data & Storage Safeguards

- **Null Semantics:** Unsupported or failed sensor reads store `null` (`None`) + error flag in JSONL—**never `0.0`**.
- **Sampled vs. True Peaks:** Reports explicitly label `sampled_peak_vram_mib` / `sampled_peak_ram_mib` at the recorded `actual_sampling_hz`.
- **Disk Budget Guard:** Before every experimental block, verify `shutil.disk_usage(workspace).free >= 8.0 GB` (warn) and `>= 6.0 GB` (hard stop). Compact JSONL + SQLite WAL checkpointing prevents unbounded log bloat.
