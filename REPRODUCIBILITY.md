# Reproducibility Guide

This document describes the environment, experimental configuration, evidence traceability, and three reproducibility levels for **APIA-SLM v1.0.0**.

---

## 1. Original Experimental Environment

- **Operating System:** `Windows-11-10.0.26200-SP0` (`AMD64`)
- **CPU:** `AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD`
- **GPU & Driver:** `NVIDIA GeForce RTX 5060 Ti` (`16311 MiB` VRAM, driver `610.88`)
- **Python:** `3.13.15` (dependency lock: `requirements.lock` / `requirements.txt`)
- **Ollama:** `0.40.19`
- **Generation & Runtime Settings:**
  - `num_ctx = 4096`, `temperature = 0`, `think = false`, `seed = 42`, `max_repairs = 1`, `task_timeout_s = 60.0`
  - Retrieval: `B6` semantic threshold `0.70`, `max_retrieval_candidates = 3`; `B3` threshold `0.85`; `B4` threshold `0.50`, context budget `3,200` chars
  - Resource monitoring: `psutil` + NVIDIA NVML sampled at `100 ms` intervals, block size `120` tasks (`2.0 s` post-block cooldown)
- **Benchmark Generation:** Seed `20261129`, `48` acquisition tasks (`phase8_acquisition.jsonl`), `600` held-out evaluation tasks (`phase8_heldout_eval.jsonl`: `520` supported + `80` control)

---

## 2. Reproducibility Levels

### Level A — Evidence Verification (Offline, No GPU/Ollama)
Verify SHA-256 checksums, completeness audits, and package integrity:
```bash
pytest -q tests/test_phase9_package.py
python -c "import hashlib, pathlib; root=pathlib.Path('runs/phase9_package'); lines=[l.strip().split('  ',1) for l in (root/'CHECKSUMS.sha256').read_text(encoding='utf-8').splitlines() if l.strip()]; assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for h,p in lines); print('Verified:', len(lines))"
```

### Level B — Offline Analytical Reproduction (No GPU/Ollama)
Regenerate all 18 SVG/PDF/PNG figures and verify non-inference unit tests:
```bash
ruff check .
pytest -q
python -m analysis.phase9.generate_figures
```
*(Note: Full `analysis.phase9.audit_and_export` reads raw `RAW_RUNS.jsonl` traces from the `v1.0.0` GitHub Release asset `APIA-SLM_Complete_Research_Evidence.zip` extracted into `runs/phase8_heldout/`.)*

### Level C — Full Experimental Reproduction (Requires Ollama `0.40.19` + 6 Models + GPU)
Level C was **not** re-executed during public packaging. An independent researcher with Ollama `0.40.19` and the exact model digests listed in `README.md` can run:
```bash
python -m experiments.phase8_runner --stage all
```
*(Exact wall-clock latencies, CPU/RAM peaks, GPU board energy, and non-deterministic hardware scheduling timings will vary across host hardware and driver versions.)*

---

## 3. Evidence Traceability Index

| Group | Description | Config / Runner | Aggregated Output | Phase 9 Export |
|---|---|---|---|---|
| **Acq** | 5-model native acquisition (`48` tasks) | `experiments/phase8_runner.py` (`--stage acq`) | `runs/phase8_heldout/P8_FIVE_MODEL_ACQUISITION.json` | `FINAL_ACQUISITION_RESULTS.csv` |
| **E1** | Native `B1_FRESH` vs `B6_HYBRID` (5 models, `N=600`) | `experiments/phase8_runner.py` (`--stage e1`) | `runs/phase8_heldout/E1_SUMMARIES.json` | `FINAL_NATIVE_MEMORY_RESULTS.csv`, `FINAL_STATISTICAL_RESULTS.csv` |
| **E2** | Baselines `B0`, `B2_STRICT`, `B2_FALLBACK`, `B3`, `B4`, `B5` | `experiments/phase8_runner.py` (`--stage e2`) | `runs/phase8_heldout/E2_SUMMARIES.json` | `FINAL_BASELINE_COMPARISON.csv` |
| **E3** | Shared Qwen-4B verified bank (`3` smaller models) | `experiments/phase8_runner.py` (`--stage e3`) | `runs/phase8_heldout/E3_SUMMARIES.json` | `FINAL_SHARED_MEMORY_RESULTS.csv` |
| **E4** | Co-collected `100 ms` CPU/RAM/VRAM/GPU energy | `src/apia/monitoring/` | `E1`–`E3` summaries | `FINAL_RESOURCE_COMPARISON.csv`, `FINAL_LIFECYCLE_COSTS.csv` |
| **E5** | Online acquisition (`0–100%` recurrence, `40` runs) | `experiments/phase8_runner.py` (`--stage e5`) | `runs/phase8_heldout/E5_ONLINE_RESULTS.json` | `FINAL_ONLINE_RESULTS.csv`, `FINAL_BREAK_EVEN_RESULTS.csv` |
| **E6** | Controlled ablations (`7` variants, `N=120`) | `experiments/phase8_runner.py` (`--stage e6`) | `runs/phase8_heldout/E6_ABLATION_SUMMARIES.json` | `FINAL_ABLATION_RESULTS.csv` |
| **E7** | CPU LM placement (`num_gpu=0`, `N=30`) | `experiments/phase8_runner.py` (`--stage e7_e8`) | `runs/phase8_heldout/E7_CPU_RESULTS.json` | `FINAL_CPU_RESULTS.csv` |
| **E8** | Scalability (`30–380` skills) & pollution (`3/3`) | `experiments/phase8_runner.py` (`--stage e7_e8`) | `runs/phase8_heldout/E8_SCALABILITY_POLLUTION.json` | `FINAL_SCALABILITY_RESULTS.csv` |

## 4. Known Deviations and Limitations

Full details are preserved in `runs/phase9_package/PROTOCOL_DEVIATIONS.md`, `runs/phase9_package/STATISTICAL_VALIDATION_REPORT.md`, and `runs/phase9_package/FINAL_EXPERIMENT_COMPLETENESS_AUDIT.json`:
- **E1–E3 Count (`22,800` vs `19,200` planned):** `E2` included `b2_strict` (`16` runs total) and `E3` included `b4_rag` (`12` runs total).
- **Missing Configurations:** Shared `B5_STRUCTURAL` (`E3`) and matched native `B6_DET`/`B6_SLM` for `lfm3_1.7b`, `qwen3.5_2b`, and `granite4.2_3b`.
- **Online `save_skill` Fix (`e3085b2`):** `29/40` `E5` runs completed prior to the fix under `7ed66f8`; `11/40` `E5` runs plus `E6`–`E8` completed under `e3085b2`.
- **Control Denominator Correction:** Historical Phase 8 summaries misassigned all `60` rejection controls to `unsupported_request` (`invalid_request_n=0`); `FINAL_RELIABILITY_BREAKDOWN.csv` corrects this to `30` invalid + `30` unsupported + `20` ambiguous.
- **CPU Placement Qualification (`E7`):** LMs ran on CPU (`size_vram_bytes=0`), while `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).
- **Clean Public History:** This public repository starts with a clean `main` history; original development revision SHAs are preserved in `runs/phase9_package/RUN_REVISION_MANIFEST.csv` and `CHANGELOG.md`.
