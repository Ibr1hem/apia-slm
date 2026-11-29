# Environment Assessment Report (Phase 1)

**Captured:** 2026-11-28 (read-only live inspection; no dependencies installed, no downloads modified, no inference executed)  
**Status:** Verified local hardware/OS/Ollama facts separated from pending model-download items and estimates.

---

## 1. Verified Hardware & OS Inventory

| Component | Verified Observation | Notes / Constraints |
|---|---|---|
| **Operating System** | Microsoft Windows 11 Pro, `10.0.26200` (Build `26200`) | Desktop OS with WDDM display driver and background DWM/OS services |
| **CPU** | AMD Ryzen 5 7600 6-Core Processor | 6 physical cores, 12 logical processors, 3801 MHz max clock |
| **System RAM** | `15,849,020 KB` (~15.11 GiB / 16.23 GB) total physical | `6,372,256 KB` (~6.08 GiB / 6.53 GB) free at idle during inspection |
| **GPU** | NVIDIA GeForce RTX 5060 Ti | Driver `610.88`, CUDA `13.3`, Driver Model `WDDM` |
| **VRAM** | `16,311 MiB` (~15.93 GiB) total (`BAR1`: `16,384 MiB`) | `1,176 MiB` used / `14,875 MiB` free at idle |
| **Storage (`C:\`)** | `511.06 GB` (`475.96 GiB`) total | **`29.09 GB` (`27.09 GiB`) free** at time of inspection |

---

## 2. Software & Repository Inventory

| Tool / Runtime | Verified Status | Notes |
|---|---|---|
| **Python** | `3.13.15` (`Windows-11-10.0.26200-SP0`) | Global environment has `fastapi`, `httpx`, `pydantic`, `pytest`, `numpy`, `scipy`, `matplotlib`, `pandas`, `openpyxl`, `ruff`. **Missing:** `psutil`, `nvidia-ml-py`, `hypothesis`. Will use isolated `.venv`. |
| **Git** | `2.54.0.windows.1` | Workspace `c:\Users\Pro\Desktop\apiaslm-v1.1` is **not yet initialized** as a Git repository (`fatal: not a git repository`). |
| **Ollama** | `0.30.7` (listening on `127.0.0.1:11434`) | REST API `/api/tags`, `/api/show`, `/api/ps` accessible. |
| **Workspace Contents** | Historical reference folders only | `draft-paper/`, `paper-template/`, `technical-architicture/`, `results/`, `figures/` — preserved read-only. |

---

## 3. Ollama Model Inventory & Availability

Verified via `ollama list`, `ollama ps`, `GET /api/tags`, `POST /api/show`, and `~/.ollama/models/blobs`:

| Requested Tag | Status | Verified Size | Verified Digest | Reported Params / Quant | Context Length | `/api/show` Capabilities |
|---|---|---|---|---|---|---|
| `qwen3.5:2b-q4_K_M` | **Installed** | `1,945,781,358 B` (1.9 GB) | `1e2d21a4f03ab9e4...` | `1.9B` (`1,881,825,088`), `Q4_K_M` | `262,144` | `completion`, `vision`, `tools`, `thinking` |
| `granite4.2:3b-q4_K_M` | **Installed** | `2,244,023,965 B` (2.2 GB) | `40577dc168a3a9ad...` | `3.7B` (`3,659,737,600`), `Q4_K_M` | `131,072` | `tools`, `thinking`, `completion` |
| `lfm3:1.7b-q4_K_M` | **Pending** | — | — | — | — | Pending download completion |
| `qwen3.5:4b-q4_K_M` | **Pending** | — | — | — | — | Pending download completion |
| `qwen3.5:9b-q4_K_M` | **Pending** | — | — | — | — | Pending download completion |
| `embeddinggemma-2:270m` | **Pending** | — | — | — | — | Pending download completion |

### Important Verified Model Anomalies
1. **Actual vs. nominal parameter counts:** `granite4.2:3b-q4_K_M` reports `3,659,737,600` (`3.7B`) parameters in `model_info`; `qwen3.5:2b-q4_K_M` reports `1,881,825,088` (`1.9B`). Always log exact `general.parameter_count` from `/api/show`.
2. **Thinking-mode capability:** Both `qwen3.5:2b-q4_K_M` and `granite4.2:3b-q4_K_M` declare `"thinking"` in `/api/show` capabilities (`ollama/api/tags` omitted `tools` and `thinking` on `granite4.2`, whereas `/api/show` exposed them). Experimental controls must explicitly lock `think` (`false` by default, or tested as an explicit setting) and cap `num_ctx` (since 131k–262k default contexts can overflow 16 GB RAM/VRAM if ever allocated).
3. **Active download blobs:** `~/.ollama/models/blobs` contains 18 files (`4.87 GB` total), including 8 `-partial` chunks for `sha256-e56a899b...` (`0.68 GB` present). No models are currently loaded in `ollama ps`.

---

## 4. Disk-Space Budget Assessment

| Item | Verified / Estimated Size | Basis |
|---|---|---|
| Current free space on `C:\` | **`29.09 GB`** (`27.09 GiB`) | Verified (`shutil.disk_usage`) |
| Already downloaded Ollama blobs | `4.87 GB` (already subtracted from free space) | Verified (`~/.ollama/models/blobs`) |
| Estimated remaining models (`lfm3:1.7b`, `qwen3.5:4b`, `qwen3.5:9b`, `embeddinggemma-2:270m`, minus `0.68 GB` partial) | **~10.0–12.0 GB** (estimate) | Estimate from typical Q4_K_M + 270M sizes |
| Isolated Python `.venv` (no PyTorch/TF) | **~0.4–0.7 GB** (estimate) | Lightweight wheel stack only |
| Benchmark, SQLite DBs, raw JSONL logs, exports | **~0.5–2.0 GB** (estimate) | Compact JSONL + SQLite |
| **Projected post-download free headroom** | **~14.4–18.2 GB** (estimate) | Must reserve >= 8.0 GB safety floor for Windows pagefile & NTFS health |

**Policy:** Hard disk-budget guard in the experiment runner: abort/pause cleanly if free space drops below `6.0 GB` (warning at `8.0 GB`). Never auto-delete user files or model blobs.

---

## 5. Hardware Instrumentation Capabilities (Verified)

| Metric Domain | Mechanism | Verified Status | Limitations / Notes |
|---|---|---|---|
| **GPU Cumulative Energy (mJ)** | `nvmlDeviceGetTotalEnergyConsumption` via `nvml.dll` | **Supported (`rc=0`, `576104336 mJ`)** | Note: `nvidia-smi --query-gpu=energy.total` is NOT supported on CLI, so Python `nvidia-ml-py` (`pynvml`) is mandatory. |
| **GPU Power Draw (W)** | `nvmlDeviceGetPowerUsage` / `power.draw` | **Supported (`14,913 mW` idle)** | NVIDIA docs state `+/- 5 W` accuracy; `power.draw` averages over 1s on Ampere+, `power.draw.instant` also supported. |
| **GPU Clocks / Temp / Util / Throttle** | `nvidia-smi` & NVML (`utilization.gpu`, `utilization.memory`, `temperature.gpu`, `clocks.current.*`, `clocks_event_reasons.active`, `pstate`) | **Supported** | `37 C`, `727/810 MHz`, `P5`, `0x0` throttle at idle. |
| **Device VRAM** | `nvmlDeviceGetMemoryInfo` | **Supported (`16,311 MiB` total)** | — |
| **Per-Process GPU VRAM** | NVML process info | **Unsupported (WDDM)** | `nvidia-smi` reports `"Not available in WDDM driver model"`. Must pair device VRAM with Ollama `/api/ps` (`size_vram`). |
| **CPU & System RAM** | Windows `Get-Counter` + `psutil` (pending venv install) | **WMI/Perf Counters verified; `psutil` pending** | Process-tree tracking needed for dynamic Ollama runner processes. |
| **CPU Energy (J)** | Hardware RAPL | **Unsupported (not exposed cleanly without kernel drivers)** | **Do not report CPU joules.** Report CPU user/kernel time (s) separately. |
| **CPU Temp / Exact Per-Core Freq** | Windows WMI/Perf | **Pending / Unreliable on Ryzen without kernel driver** | Report `psutil.cpu_freq()` if available; mark CPU temp `unavailable` rather than guessing. |

---

## 6. Readiness & Blockers Summary

- **Infrastructure implementation (Phase 2):** **READY** — Python 3.13.15, Git, Ollama API, NVML energy counters, and Windows counters are verified. Mock inference adapters unblock full Phase 2 development while models finish downloading.
- **Model qualification (Phase 3):** **BLOCKED on downloads** — 4 of 6 approved tags (`lfm3:1.7b-q4_K_M`, `qwen3.5:4b-q4_K_M`, `qwen3.5:9b-q4_K_M`, `embeddinggemma-2:270m`) are not yet present in `ollama list`.
