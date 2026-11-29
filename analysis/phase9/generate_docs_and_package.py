"""Generate Phase 9 technical reports, protocol deviation audit, reproducibility metadata, and SHA-256 checksums."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
P8_ROOT = REPO_ROOT / "runs" / "phase8_heldout"
P9_OUT = REPO_ROOT / "runs" / "phase9_package"
REPRO_DIR = P9_OUT / "reproducibility"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (P9_OUT / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_cmd(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"UNAVAILABLE: {exc}"


def write_reproducibility_metadata() -> None:
    REPRO_DIR.mkdir(parents=True, exist_ok=True)
    pip_exe = str(Path(sys.executable).parent / "pip.exe")
    if not Path(pip_exe).exists():
        pip_exe = sys.executable
        freeze_out = _run_cmd([sys.executable, "-m", "pip", "freeze"])
    else:
        freeze_out = _run_cmd([pip_exe, "freeze"])
    (REPRO_DIR / "requirements_freeze.txt").write_text(freeze_out + "\n", encoding="utf-8")

    env_report = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_head": _run_cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": _run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "ollama_version": _run_cmd(["ollama", "--version"]),
        "ollama_list": _run_cmd(["ollama", "list"]),
    }
    (REPRO_DIR / "environment_report.json").write_text(json.dumps(env_report, indent=2), encoding="utf-8")

    git_log = _run_cmd(["git", "log", "-n", "15", "--format=%H %ai %s"])
    (REPRO_DIR / "git_revision_history.txt").write_text(git_log + "\n", encoding="utf-8")


def write_protocol_deviations() -> None:
    rev_rows = _read_csv("RUN_REVISION_MANIFEST.csv")
    e5_pre = sum(1 for r in rev_rows if r["group_dir"] == "e5_runs" and r["pre_save_skill_fix"] == "True")
    e5_post = sum(1 for r in rev_rows if r["group_dir"] == "e5_runs" and r["pre_save_skill_fix"] == "False")

    md = f"""# Phase 8-9 Protocol Deviations and Source Revision Audit

**Generated:** {datetime.now(UTC).isoformat()}
**Preserved Phase 8 Runs Audited:** `{len(rev_rows)}` (`RUN_REVISION_MANIFEST.csv`)

## 1. Post-Approval Implementation Changes
1. **`eval_heldout` Partition Configuration (`528c505`)**:
   - Initial Phase 8 runner (`f5b3dfc`) omitted `partition="eval_heldout"` on `ExperimentConfig`; patched cleanly in `528c505` before held-out execution completed.
2. **Stale Zero-Attempt Run Handling (`7ed66f8`)**:
   - `_run_or_reuse` originally skipped directories lacking `scheduled_attempts > 0` checks; patched in `7ed66f8` before `E1`, `E2`, `E3`, and `E5` execution.
3. **SQLite `(skill_id, version)` Collision & `save_skill` Fix (`e3085b2`)**:
   - During `E5` (`ONLINE_ACQUISITION`), `p8_e5_rec75_rev_r1_b6` hit `sqlite3.IntegrityError: UNIQUE constraint failed: skills.skill_id, skills.version` in `src/apia/memory/store.py` because a newly synthesized `SkillIR` shared an existing `skill_id` (`sk_{{op_family}}_{{sig_id[:8]}}`) with `version=1` but had a different `content_sha256`.
   - Fixed in `e3085b2` by incrementing `version = max_ver + 1` and recomputing `content_sha256` inside `ProceduralMemoryStore.save_skill` (regression test added in `tests/test_phase8_benchmark.py`, `57 passed`).
   - **Affected groups:** `E1`, `E2`, and `E3` ran under `7ed66f8` with `FROZEN_MEMORY`/`NONE` and never invoke `save_skill` online (unaffected). In `E5`, **{e5_pre}/40** runs completed under `7ed66f8` prior to the fix and were reused; **{e5_post}/40** runs (including the cleared/rerun `p8_e5_rec75_rev_r1_b6`) completed under `e3085b2`. `E6`, `E7`, and `E8` completed under `e3085b2`.
4. **Host/Ollama Restarts & Cleared Incomplete E5 Directory**:
   - `ollama serve` (0.40.19) was managed as a background daemon during Phase 8 execution.
   - Only the crashed partial `p8_e5_rec75_rev_r1_b6` and `rec75_rev_r1_mem` directories were removed prior to resuming `E5` under `e3085b2`; all 29 prior complete `E5` runs and all `E1`, `E2`, `E3` runs were preserved intact.

## 2. Other Protocol Divergences
- **E1/E2/E3 Attempt Count (`22,800` vs `19,200` planned in `FINAL_EXPERIMENT_MATRIX.csv`)**: `E2` executed 16 runs (`9,600` attempts, including `b2_strict` diagnostic) vs 13 planned (`7,800`); `E3` executed 12 runs (`7,200` attempts, including `b4_rag` shared RAG) vs 9 planned (`5,400`).
- **E5 Attempt Count (`800` actual vs `1,000` planned)**: `5` recurrence levels x `20` tasks x `2` orderings x `2` reps x `2` baselines (`B1`, `B6`) = `800` evaluation attempts.
- **E7 Partial CPU Placement**: Language models (`lfm3:1.7b-q4_K_M`, `qwen3.5:2b-q4_K_M`) were verified CPU-only (`size_vram_bytes = 0`), but `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).
- **E8 Bank Sizes**: Executed with `30/80/180/380` total skills (`30` native + `0/50/150/350` distractors) vs `25/75/175/375` listed in the Phase 7 matrix.
- **Missing Planned Configurations**: Shared `B5_STRUCTURAL` in `E3`, and matched native `B6_DET`/`B6_SLM` baselines for `lfm3_1.7b`, `qwen3.5_2b`, and `granite4.2_3b`.
"""
    (P9_OUT / "PROTOCOL_DEVIATIONS.md").write_text(md, encoding="utf-8")


def write_statistical_validation_report() -> None:
    stats = _read_csv("FINAL_STATISTICAL_RESULTS.csv")
    lines = [
        "# Phase 9 Statistical Validation Report",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        "**Confirmatory Family:** `lfm3_1.7b`, `qwen3.5_2b`, `qwen3.5_4b` (`granite4.2_3b` and `qwen3.5_9b` exploratory).",
        "**Pre-specified Margin:** `-0.03` (`3.0` percentage points), one-sided `alpha = 0.025`, `10,000` cluster-bootstrap repetitions (`seed=42`).",
        "",
        "## 1. Explanation of the Qwen 3.5 4B Discrepancy",
        "- In Phase 8 (`PHASE8_FINAL_REPORT.md`), `non_inferiority_paired_test()` in `analysis/statistics.py` computed an **ordinary (unclustered) paired Wald z-test** (`p = 2.7806e-04`), ignoring within-cluster correlation across task families.",
        "- Simultaneously, `cluster_bootstrap_ci()` resampled `task_family` clusters (`k = 22` across `520` supported tasks) and yielded a 95% CI of `[-0.041812, +0.049356]`, whose lower bound crosses `-0.03`.",
        "- Under the **approved cluster-aware primary analysis** (`cluster_fam_ni_p_plus1`), Qwen 3.5 4B has raw one-sided cluster-bootstrap `p = 7.0193e-02` (`Holm-adjusted p = 7.0193e-02 > 0.025`) and **does NOT meet the non-inferiority threshold**.",
        "- Sensitivity clustering by `base_template_stem` (`k = 127`) yields the same decision (`[-0.041441, +0.047893]`, `Holm-adjusted p = 7.0393e-02 > 0.025`).",
        "",
        "## 2. Complete Paired Results (`B6_HYBRID` vs `B1_FRESH`, `N = 520`)",
        "",
        "| Model | Role | `n11/n10/n01/n00` | Diff (`B6-B1`) | Rel Diff (%) | Ordinary 95% CI | Cluster (`k=22`) 95% CI | Cluster NI p (`+1`) | Cluster Holm p | NI Decision (Cluster) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in stats:
        lines.append(
            f"| `{r['model']}` | {r['role']} | `{r['n11']}/{r['n10']}/{r['n01']}/{r['n00']}` | "
            f"`{float(r['abs_diff_b6_minus_b1']):+.6f}` | `{r['rel_diff_pct']}%` | "
            f"`[{float(r['ord_ci_low']):+.4f}, {float(r['ord_ci_high']):+.4f}]` | "
            f"`[{float(r['cluster_fam_ci_low']):+.4f}, {float(r['cluster_fam_ci_high']):+.4f}]` | "
            f"`{r['cluster_fam_ni_p_plus1']}` | `{r['cluster_fam_ni_p_holm']}` | **{r['cluster_fam_non_inferior']}** |"
        )
    lines.append("")
    lines.append("*(Note: Failure to demonstrate non-inferiority on Qwen 3.5 4B or 9B is not interpreted as proof of inferiority or equivalence.)*")
    (P9_OUT / "STATISTICAL_VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metric_definitions_and_repro_guide() -> None:
    metrics_md = """# Phase 9 Metric Definitions and Accounting Conventions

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
"""
    (P9_OUT / "METRIC_DEFINITIONS.md").write_text(metrics_md, encoding="utf-8")

    repro_md = """# Phase 9 Reproducibility Guide

## 1. Repository & Environment
- Python `3.13.15` (`.venv`), Ollama `0.40.19`, seed `20261129` (benchmark), inference seed `42`, `temperature=0`, `num_ctx=4096`, `think=false`.
- Environment & dependency lockfiles: `runs/phase9_package/reproducibility/environment_report.json` and `requirements_freeze.txt`.

## 2. Reproducing Phase 9 Audits, Tables, Figures, and Checksums (Read-Only on Phase 8 Raw Data)
```powershell
.venv\\Scripts\\python.exe -m analysis.phase9.audit_and_export
.venv\\Scripts\\python.exe -m analysis.phase9.generate_figures
.venv\\Scripts\\python.exe -m analysis.phase9.generate_docs_and_package
.venv\\Scripts\\pytest.exe -q tests/test_phase9_package.py
```

## 3. Verifying Integrity Checksums
```powershell
.venv\\Scripts\\python.exe -c "import hashlib, pathlib; root=pathlib.Path('runs/phase9_package'); lines=[l.strip().split('  ',1) for l in (root/'CHECKSUMS.sha256').read_text().splitlines() if l.strip()]; assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for h,p in lines); print('ALL CHECKSUMS OK:', len(lines))"
```
"""
    (P9_OUT / "REPRODUCIBILITY_GUIDE.md").write_text(repro_md, encoding="utf-8")


def write_final_technical_report() -> None:
    comp = json.loads((P9_OUT / "FINAL_EXPERIMENT_COMPLETENESS_AUDIT.json").read_text(encoding="utf-8"))
    bm = json.loads((P9_OUT / "BENCHMARK_INTEGRITY_AUDIT.json").read_text(encoding="utf-8"))
    e1 = _read_csv("FINAL_NATIVE_MEMORY_RESULTS.csv")
    e6 = _read_csv("FINAL_ABLATION_RESULTS.csv")
    e7 = _read_csv("FINAL_CPU_RESULTS.csv")
    e8 = _read_csv("FINAL_SCALABILITY_RESULTS.csv")
    stats = _read_csv("FINAL_STATISTICAL_RESULTS.csv")

    lines = [
        "# APIA-SLM — Phase 9 Final Technical Audit Report",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        f"**Executed Run Manifests Audited:** `{comp['executed_manifest_runs_total']}` (`{comp['executed_manifest_completed_attempts']}` completed eval attempts + `{comp['acquisition_summary']['total_attempts']}` acq + `{comp['e8_summary']['scalability_probe_attempts'] + comp['e8_summary']['pollution_tests']}` E8).",
        f"**Benchmark Integrity:** Seed `{bm['seed']}`, `{bm['acquisition_count']}` acq + `{bm['heldout_eval_count']}` eval (`{bm['supported_count']}` supported + `{bm['control_count']}` control), LF checksums verified=`{bm['checksum_match']}`, acq/eval fixture overlap=`{len(bm['acq_eval_fixture_overlap'])}`.",
        "",
        "## 1. Key Audit Findings",
        "- **Completeness (`22,800` vs `19,200` E1-E3):** `E1` (`6,000`) + `E2` (`9,600`, 16 runs) + `E3` (`7,200`, 12 runs) = `22,800` attempts; Phase 7 matrix undercounted E2 (`b2_strict`) and E3 (`b4_rag`).",
        "- **Clustering Audit:** `template_id` has `600` unique task-level IDs; real clusters are `task_family` (`22` supported / `25` total) and `base_template_stem` (`127` supported).",
        "- **Statistical Audit:** Approved cluster-aware primary analysis (`k=22` `task_family`, `10,000` reps) confirms non-inferiority for `lfm3_1.7b` (`p=2.9997e-04`) and `qwen3.5_2b` (`p=2.9997e-04`), while `qwen3.5_4b` (`CI=[-0.0418, +0.0494]`, `Holm p=7.0193e-02`) **does not** establish cluster-aware non-inferiority despite ordinary Wald `p=2.7806e-04`.",
        "- **Control Reliability Audit:** Re-stratified `RAW_RUNS.jsonl` fixes `invalid_request` (`N=30`) vs `unsupported_request` (`N=30`) vs `ambiguous_request` (`N=20`) in `FINAL_RELIABILITY_BREAKDOWN.csv`.",
        "- **E7 Placement:** Language models verified on CPU (`size_vram_bytes=0`), while `embeddinggemma-2:270m` remained GPU-resident (`380,496,772` bytes VRAM).",
        "",
        "## 2. Summary Snapshots",
        f"- **E1 Native Memory (`N=520` supported):** {len(e1)} runs exported in `FINAL_NATIVE_MEMORY_RESULTS.csv`.",
        f"- **E1 Statistical Validation:** {len(stats)} comparisons exported in `FINAL_STATISTICAL_RESULTS.csv`.",
        f"- **E6 Controlled Ablations (`N=120`):** {len(e6)} variants exported in `FINAL_ABLATION_RESULTS.csv` (`no_param_generalization` labeled as combined intervention).",
        f"- **E7 CPU Diagnostics (`N=30`):** {len(e7)} runs exported in `FINAL_CPU_RESULTS.csv`.",
        f"- **E8 Scalability & Pollution:** {len(e8)} bank sizes (`30-380` skills, `0` distractor selections, `3/3` polluted skills rejected) exported in `FINAL_SCALABILITY_RESULTS.csv`.",
        "",
        "## 3. Deliverable Inventory",
        "All 24 Phase 9 deliverables (reports, CSVs, JSON audits, 18 SVG/PDF/PNG figures in `figures/`, reproducibility metadata, and `CHECKSUMS.sha256`) are located in `runs/phase9_package/`.",
    ]
    (P9_OUT / "FINAL_TECHNICAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_checksums() -> int:
    entries: list[str] = []
    for p in sorted(P9_OUT.rglob("*")):
        if p.is_file() and p.name != "CHECKSUMS.sha256":
            rel = p.relative_to(P9_OUT).as_posix()
            entries.append(f"{_sha256_file(p)}  {rel}")
    (P9_OUT / "CHECKSUMS.sha256").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def main() -> None:
    write_reproducibility_metadata()
    write_protocol_deviations()
    write_statistical_validation_report()
    write_metric_definitions_and_repro_guide()
    write_final_technical_report()
    n_files = write_checksums()
    print(f"Phase 9 documentation & reproducibility package complete ({n_files} checksummed files).")


if __name__ == "__main__":
    main()
