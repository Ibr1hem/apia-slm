# APIA-SLM — Phase 9 Final Technical Audit Report

**Generated:** 2026-11-29T17:45:55.889035+00:00
**Executed Run Manifests Audited:** `89` (`24560` completed eval attempts + `240` acq + `195` E8).
**Benchmark Integrity:** Seed `20261129`, `48` acq + `600` eval (`520` supported + `80` control), LF checksums verified=`True`, acq/eval fixture overlap=`0`.

## 1. Key Audit Findings
- **Completeness (`22,800` vs `19,200` E1-E3):** `E1` (`6,000`) + `E2` (`9,600`, 16 runs) + `E3` (`7,200`, 12 runs) = `22,800` attempts; Phase 7 matrix undercounted E2 (`b2_strict`) and E3 (`b4_rag`).
- **Clustering Audit:** `template_id` has `600` unique task-level IDs; real clusters are `task_family` (`22` supported / `25` total) and `base_template_stem` (`127` supported).
- **Statistical Audit:** Approved cluster-aware primary analysis (`k=22` `task_family`, `10,000` reps) confirms non-inferiority for `lfm3_1.7b` (`p=2.9997e-04`) and `qwen3.5_2b` (`p=2.9997e-04`), while `qwen3.5_4b` (`CI=[-0.0418, +0.0494]`, `Holm p=7.0193e-02`) **does not** establish cluster-aware non-inferiority despite ordinary Wald `p=2.7806e-04`.
- **Control Reliability Audit:** Re-stratified `RAW_RUNS.jsonl` fixes `invalid_request` (`N=30`) vs `unsupported_request` (`N=30`) vs `ambiguous_request` (`N=20`) in `FINAL_RELIABILITY_BREAKDOWN.csv`.
- **E7 Placement:** Language models verified on CPU (`size_vram_bytes=0`), while `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).

## 2. Summary Snapshots
- **E1 Native Memory (`N=520` supported):** 10 runs exported in `FINAL_NATIVE_MEMORY_RESULTS.csv`.
- **E1 Statistical Validation:** 5 comparisons exported in `FINAL_STATISTICAL_RESULTS.csv`.
- **E6 Controlled Ablations (`N=120`):** 7 variants exported in `FINAL_ABLATION_RESULTS.csv` (`no_param_generalization` labeled as combined intervention).
- **E7 CPU Diagnostics (`N=30`):** 4 runs exported in `FINAL_CPU_RESULTS.csv`.
- **E8 Scalability & Pollution:** 4 bank sizes (`30-380` skills, `0` distractor selections, `3/3` polluted skills rejected) exported in `FINAL_SCALABILITY_RESULTS.csv`.

## 3. Deliverable Inventory
All 24 Phase 9 deliverables (reports, CSVs, JSON audits, 18 SVG/PDF/PNG figures in `figures/`, reproducibility metadata, and `CHECKSUMS.sha256`) are located in `runs/phase9_package/`.
