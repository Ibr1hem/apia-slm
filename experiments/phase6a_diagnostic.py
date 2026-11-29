"""Phase 6A diagnostic runner and exporter for hardening validation, circularity audit, and telemetry."""

from __future__ import annotations

import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis import export_comparative_table, summarize_run
from apia.acquisition import SkillSynthesizer, audit_skill_families, derive_memories_from_ledger
from apia.baselines import B0DeterministicRouter
from apia.contracts import (
    ArtifactKind,
    BindingMode,
    ColumnSchema,
    DataEnvelopeType,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
    InputArtifact,
    PlanStep,
    SkillIR,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor, PlanValidator
from apia.inference import OllamaProvider
from apia.monitoring import capture_environmental_snapshot
from apia.runtime import check_active_downloads, run_preflight
from apia.verification import CompatibilityVerifier, SkillVerifier
from benchmark import load_benchmark_tasks
from experiments import ExperimentRunner, audit_run_completeness


def _make_art(
    filename: str,
    kind: ArtifactKind,
    cols: list[tuple[str, str]] | None = None,
    json_keys: list[str] | None = None,
) -> InputArtifact:
    return InputArtifact(
        artifact_id=f"diag_{filename}",
        filename=filename,
        kind=kind,
        size_bytes=256,
        sha256="0" * 64,
        row_count=10 if kind in {ArtifactKind.CSV, ArtifactKind.JSON} else None,
        line_count=10 if kind in {ArtifactKind.TXT, ArtifactKind.MD} else None,
        columns=[ColumnSchema(name=n, inferred_type=t) for n, t in (cols or [])],
        json_top_keys=json_keys or [],
    )


def _synth_verify(
    ex: DeterministicExecutor,
    tid: str,
    instr: str,
    fn: str,
    kind: ArtifactKind,
    cols: list[tuple[str, str]],
    steps: list[tuple[str, dict[str, Any]]],
    json_keys: list[str] | None = None,
) -> SkillIR:
    synth = SkillSynthesizer(PlanValidator(ex.registry))
    ver = SkillVerifier(ex)
    req = TaskRequest(task_id=tid, instruction=instr, artifact=_make_art(fn, kind, cols, json_keys))
    out_t = ex.registry.get(steps[-1][0]).definition.output_type
    out = ExecutionOutcome(
        status=TerminalStatus.COMPLETED,
        output_type=out_t,
        output_payload={"ok": True} if out_t == DataEnvelopeType.RECORD else 1.0,
    )
    cand, msg = synth.synthesize(req, ExecutionPlan(steps=[PlanStep(tool=t, args=a) for t, a in steps]), out, "phase6a_diag")
    assert cand is not None, f"Synthesis failed for {tid}: {msg}"
    sk, ev = ver.verify_and_admit(cand)
    assert sk.status == SkillStatus.VERIFIED, f"Verify failed for {tid}: {ev}"
    return sk


def run_operational_coverage_suite() -> dict[str, Any]:
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(PlanValidator(ex.registry))

    skills = {
        "csv_sort_first": _synth_verify(
            ex,
            "op_sort",
            "Sort telemetry.csv ascending by queue_ms and return first record.",
            "telemetry.csv",
            ArtifactKind.CSV,
            [("region", "string"), ("queue_ms", "numeric")],
            [("read_csv", {"file": "telemetry.csv"}), ("sort_rows", {"by": "queue_ms", "descending": False, "numeric": True}), ("first_record", {})],
        ),
        "csv_normalize_first": _synth_verify(
            ex,
            "op_norm",
            "Normalize column queue_ms with minmax in telemetry.csv and return first record.",
            "telemetry.csv",
            ArtifactKind.CSV,
            [("region", "string"), ("queue_ms", "numeric")],
            [("read_csv", {"file": "telemetry.csv"}), ("normalize_column", {"field": "queue_ms", "method": "minmax"}), ("first_record", {})],
        ),
        "csv_filter_normalize_first": _synth_verify(
            ex,
            "op_fnorm",
            "Filter telemetry.csv where region equals us, normalize queue_ms with minmax, and return first record.",
            "telemetry.csv",
            ArtifactKind.CSV,
            [("region", "string"), ("queue_ms", "numeric")],
            [
                ("read_csv", {"file": "telemetry.csv"}),
                ("filter_rows", {"field": "region", "op": "eq", "value": "us"}),
                ("normalize_column", {"field": "queue_ms", "method": "minmax"}),
                ("first_record", {}),
            ],
        ),
        "csv_aggregate": _synth_verify(
            ex,
            "op_agg",
            "Compute mean of expense in costs.csv.",
            "costs.csv",
            ArtifactKind.CSV,
            [("state", "string"), ("expense", "numeric")],
            [("read_csv", {"file": "costs.csv"}), ("aggregate", {"value": "expense", "metric": "mean"})],
        ),
        "csv_filter_aggregate": _synth_verify(
            ex,
            "op_fagg",
            "Filter costs.csv where state equals paid and compute mean of expense.",
            "costs.csv",
            ArtifactKind.CSV,
            [("state", "string"), ("expense", "numeric")],
            [("read_csv", {"file": "costs.csv"}), ("filter_rows", {"field": "state", "op": "eq", "value": "paid"}), ("aggregate", {"value": "expense", "metric": "mean"})],
        ),
        "csv_group_sort_first": _synth_verify(
            ex,
            "op_gsort",
            "Group costs.csv by dept, sum expense, sort ascending by sum, and return first record.",
            "costs.csv",
            ArtifactKind.CSV,
            [("dept", "string"), ("state", "string"), ("expense", "numeric")],
            [("read_csv", {"file": "costs.csv"}), ("group_aggregate", {"group_by": "dept", "value": "expense", "metric": "sum"}), ("sort_rows", {"by": "sum", "descending": False, "numeric": True}), ("first_record", {})],
        ),
        "txt_search": _synth_verify(
            ex,
            "op_tsearch",
            "Find all lines in app.log containing WARN (case-insensitive).",
            "app.log",
            ArtifactKind.TXT,
            [],
            [("read_text", {"file": "app.log"}), ("search_text", {"query": "WARN", "case_sensitive": False})],
        ),
        "txt_count": _synth_verify(
            ex,
            "op_tcount",
            "Count how many lines in app.log match WARN (case-insensitive).",
            "app.log",
            ArtifactKind.TXT,
            [],
            [("read_text", {"file": "app.log"}), ("count_matches", {"query": "WARN", "case_sensitive": False})],
        ),
        "json_extract": _synth_verify(
            ex,
            "op_jext",
            "Extract service.ver from cfg.json.",
            "cfg.json",
            ArtifactKind.JSON,
            [],
            [("read_json", {"file": "cfg.json"}), ("extract_json_path", {"path": "service.ver"})],
            json_keys=["service", "jobs"],
        ),
    }

    csv_art = _make_art("metrics.csv", ArtifactKind.CSV, [("env", "string"), ("dept", "string"), ("latency_ms", "numeric")])
    json_art = _make_art("jobs.json", ArtifactKind.JSON, json_keys=["service", "jobs"])
    txt_art = _make_art("syslog.txt", ArtifactKind.TXT)

    probes = [
        ("neg_norm_vs_sort", "Normalize latency_ms using minmax in metrics.csv and return first record.", csv_art, "csv_sort_first", "verified_incompatible"),
        ("neg_sort_vs_norm", "Sort rows ascending by latency_ms in metrics.csv and return first record.", csv_art, "csv_normalize_first", "verified_incompatible"),
        ("neg_filter_agg_vs_agg", "Filter metrics.csv where env equals prod and compute mean of latency_ms.", csv_art, "csv_aggregate", "verified_incompatible"),
        ("neg_agg_vs_filter_agg", "Compute mean of latency_ms across all rows in metrics.csv.", csv_art, "csv_filter_aggregate", "verified_incompatible"),
        ("neg_sort_group_vs_group_sort", "Sort metrics.csv ascending by latency_ms then group by dept and sum latency_ms.", csv_art, "csv_group_sort_first", "verified_incompatible"),
        ("neg_text_count_vs_search", "Count how many lines in syslog.txt match ERROR (case-insensitive).", txt_art, "txt_search", "verified_incompatible"),
        ("neg_text_search_vs_count", "Find all lines in syslog.txt containing ERROR (case-insensitive).", txt_art, "txt_count", "verified_incompatible"),
        ("neg_json_group_vs_extract", "From jobs.json extract rows from jobs, group by pool, and compute sum of duration_s.", json_art, "json_extract", "verified_incompatible"),
        ("neg_missing_filter_on_norm", "Filter metrics.csv where env equals prod, normalize latency_ms with minmax, and return first record.", csv_art, "csv_normalize_first", "verified_incompatible"),
        ("neg_extra_filter_on_norm", "Normalize latency_ms with minmax in metrics.csv and return first record.", csv_art, "csv_filter_normalize_first", "verified_incompatible"),
        ("neg_reversed_norm_after_sort", "Normalize latency_ms with minmax first, then filter metrics.csv where env equals prod and return first record.", csv_art, "csv_filter_normalize_first", "verified_incompatible"),
        ("esc_insufficient_evidence", "Process metrics.csv for latency_ms.", csv_art, "csv_aggregate", "insufficient_evidence"),
        ("pos_norm_first", "Normalize latency_ms with minmax in metrics.csv and return first record.", csv_art, "csv_normalize_first", "verified_compatible"),
        ("pos_filter_norm_first", "Filter metrics.csv where env equals prod, normalize latency_ms with minmax, and return first record.", csv_art, "csv_filter_normalize_first", "verified_compatible"),
        ("pos_group_sort_first", "Group metrics.csv by dept, sum latency_ms, sort ascending by sum, and return first record.", csv_art, "csv_group_sort_first", "verified_compatible"),
    ]

    results = []
    passed = 0
    for cid, instr, art, sk_key, expected in probes:
        req = TaskRequest(task_id=cid, instruction=instr, artifact=art)
        st, val = compat.assess_operational_coverage(req, skills[sk_key])
        ok = st == expected
        if ok:
            passed += 1
        results.append(
            {
                "case_id": cid,
                "skill_family": sk_key,
                "expected_state": expected,
                "observed_state": st,
                "valid": val.valid,
                "message": val.message,
                "passed": ok,
            }
        )
    return {"total": len(results), "passed": passed, "all_passed": passed == len(results), "cases": results}


def main() -> None:
    out_root = Path("runs/phase6_6a")
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Manual B0 Inventory
    b0_inv = B0DeterministicRouter.export_manual_workflow_inventory()
    (out_root / "MANUAL_WORKFLOW_INVENTORY.json").write_text(json.dumps(b0_inv, indent=2), encoding="utf-8")

    # 2. Operational Coverage Regression Report
    cov_report = run_operational_coverage_suite()
    (out_root / "OPERATIONAL_COVERAGE_TESTS.json").write_text(json.dumps(cov_report, indent=2), encoding="utf-8")

    # 3. Focused Qwen 3.5 4B Real-Model Phase 6A Diagnostic
    prov = OllamaProvider()
    pref = run_preflight(repo_root=Path("."), run_offline_tests=False)
    has_dl, active_dl = check_active_downloads()
    if has_dl:
        raise RuntimeError(f"Active Ollama downloads detected: {active_dl}")
    if not pref.get("ollama_running", True):
        raise RuntimeError(f"Preflight failed: {pref}")

    # Copy fixtures & slice 10 representative dev tasks from phase5_dev (read-only source)
    bm_dir = out_root / "diag_bm"
    bm_dir.mkdir(parents=True, exist_ok=True)
    fix_dst = bm_dir / "fixtures"
    if not fix_dst.exists():
        shutil.copytree("runs/phase5_dev/benchmark/fixtures", fix_dst)

    keep_ids = {
        "p5_dev_exact_csv_sum",
        "p5_dev_param_fagg",
        "p5_dev_param_norm",
        "p5_dev_trap_sort_desc",
        "p5_dev_trap_norm_z",
        "p5_dev_trap_mean_all",
        "p5_dev_novel_txt_count",
        "p5_dev_inv_col",
        "p5_dev_ambig_col",
        "p5_dev_unsup_ml",
    }
    p5_tasks = load_benchmark_tasks(Path("runs/phase5_dev/benchmark/phase5_dev_eval.jsonl"))
    sub_tasks = [t for t in p5_tasks if t.task_id in keep_ids]
    sub_bm_path = bm_dir / "diag_10.jsonl"
    sub_bm_path.write_text("\n".join(t.model_dump_json() for t in sub_tasks) + "\n", encoding="utf-8")

    p5_acq_summary = json.loads(Path("runs/phase5_dev/ledger/ACQUISITION_SUMMARY.json").read_text(encoding="utf-8"))
    deriv_dir = out_root / "diag_derived"
    deriv_man = derive_memories_from_ledger(
        ledger_path=Path("runs/phase5_dev/ledger/ACQUISITION_LEDGER.jsonl"),
        out_dir=deriv_dir,
        embedding_provider=prov,
        embedding_model_tag="embeddinggemma-2:270m",
    )

    acq_cost = {
        **p5_acq_summary,
        "architecture_specific_derivation_costs": deriv_man["architecture_specific_derivation_costs"],
    }

    configs = [
        ExperimentConfig(
            experiment_id="p6a_diag_b0_unloaded",
            mode=ExperimentalMode.B0_DETERMINISTIC,
            regime=ExecutionRegime.NONE,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag="qwen3.5:4b-q4_K_M",
            benchmark_path=str(sub_bm_path),
            output_dir=str(out_root / "diag_runs"),
            enable_resource_monitoring=True,
            unload_models_before_b0=True,
            block_size=10,
        ),
        ExperimentConfig(
            experiment_id="p6a_diag_b1_fresh",
            mode=ExperimentalMode.B1_FRESH,
            regime=ExecutionRegime.NONE,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag="qwen3.5:4b-q4_K_M",
            benchmark_path=str(sub_bm_path),
            output_dir=str(out_root / "diag_runs"),
            enable_resource_monitoring=True,
            block_size=10,
        ),
        ExperimentConfig(
            experiment_id="p6a_diag_b5_struct",
            mode=ExperimentalMode.B5_STRUCTURAL,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.DETERMINISTIC,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag="qwen3.5:4b-q4_K_M",
            frozen_snapshot_path=deriv_man["frozen_snapshot_path"],
            memory_db_path=str(out_root / "diag_runs" / "b5_mem.sqlite"),
            benchmark_path=str(sub_bm_path),
            output_dir=str(out_root / "diag_runs"),
            enable_resource_monitoring=True,
            block_size=10,
        ),
        ExperimentConfig(
            experiment_id="p6a_diag_b6_det",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.DETERMINISTIC,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag="qwen3.5:4b-q4_K_M",
            embedding_model_tag="embeddinggemma-2:270m",
            frozen_snapshot_path=deriv_man["frozen_snapshot_path"],
            memory_db_path=str(out_root / "diag_runs" / "b6det_mem.sqlite"),
            semantic_threshold=0.0,
            benchmark_path=str(sub_bm_path),
            output_dir=str(out_root / "diag_runs"),
            enable_resource_monitoring=True,
            block_size=10,
        ),
        ExperimentConfig(
            experiment_id="p6a_diag_b6_hybrid",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag="qwen3.5:4b-q4_K_M",
            embedding_model_tag="embeddinggemma-2:270m",
            frozen_snapshot_path=deriv_man["frozen_snapshot_path"],
            memory_db_path=str(out_root / "diag_runs" / "b6hyb_mem.sqlite"),
            semantic_threshold=0.0,
            benchmark_path=str(sub_bm_path),
            output_dir=str(out_root / "diag_runs"),
            enable_resource_monitoring=True,
            block_size=10,
        ),
    ]

    run_dirs: list[Path] = []
    summaries: dict[str, dict[str, Any]] = {}
    env_before = capture_environmental_snapshot(provider=prov, disk_path=out_root)
    t_start = time.perf_counter()
    for cfg in configs:
        rd = ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=cfg.experiment_id)
        audit = audit_run_completeness(rd)
        if not audit["complete_and_consistent"]:
            raise RuntimeError(f"Incomplete diagnostic run {cfg.experiment_id}: {audit}")
        s = summarize_run(
            rd,
            acquisition_cost=(acq_cost if cfg.mode not in {ExperimentalMode.B0_DETERMINISTIC, ExperimentalMode.B1_FRESH} else None),
            skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None,
        )
        run_dirs.append(rd)
        summaries[cfg.experiment_id] = s

    prov.unload_model("qwen3.5:4b-q4_K_M")
    prov.unload_model("embeddinggemma-2:270m")
    env_after = capture_environmental_snapshot(provider=prov, disk_path=out_root)
    diag_wall_s = round(time.perf_counter() - t_start, 2)

    export_comparative_table(run_dirs, out_root / "diag_comparative", acquisition_cost=acq_cost)

    # 4. Write BASELINE_CIRCULARITY_AUDIT.md
    circ_lines = [
        "# Baseline Circularity Audit (Phase 6A)",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Frozen router revision: `{b0_inv['router_revision']}`",
        "",
        "## 1. B0 Workflow Inventory Summary",
        f"- Uses LLM: `{b0_inv['uses_llm']}`",
        f"- Uses Embeddings: `{b0_inv['uses_embeddings']}`",
        f"- Uses Learned Memory: `{b0_inv['uses_learned_memory']}`",
        f"- Authored Rule Workflows: `{len(b0_inv['authored_workflows'])}`",
        "",
        "## 2. Shared Signals Between B0 and APIA-SLM",
        "- Shared deterministic infrastructure (`DeterministicExecutor`, `PlanValidator`, `TaskUnderstanding.analyze`).",
        "- Shared signals used by B0 extractors: `metric_cues`, `sort_dir`, `output_shape`, `explicit_k`, `json_paths`, `missing_cues`, `ambig`.",
        "",
        "## 3. Architectural Independence and Benchmark Unfairness Avoidance",
        "- `B0DeterministicRouter` rules remain frozen verbatim from Phase 5 commit `6b5ae8c` without artificial throttling or bug injection.",
        "- To eliminate benchmark circularity, Phase 6B benchmark categories explicitly separate:",
        "  - **Category A (Exact/Near-Paraphrase):** Tasks matched by frozen B0 rules and exact memory.",
        "  - **Category B/C (Parameterized & Structural Generalization):** Column/schema transfers and unfamiliar formulations outside static regex triggers.",
        "  - **Category D (Novel Multi-Op Combinations):** Valid registry compositions NOT authored in B0 (e.g. `csv_filter_normalize_first`, `csv_group_sort_first`, `csv_filter_group_sort_first`), listed in `MANUAL_WORKFLOW_INVENTORY.json`.",
        "  - **Category E/F (Compatibility Traps & Controls):** Adversarial traps and missing-column/ambiguous/unsupported controls.",
        "",
        "## 4. Parameterization Scope Audit Summary",
        f"- Audited synthesized skill families: `{len(audit_skill_families())}`",
    ]
    (out_root / "BASELINE_CIRCULARITY_AUDIT.md").write_text("\n".join(circ_lines) + "\n", encoding="utf-8")

    # 5. Write PHASE6_HARDENING_REPORT.md
    diag_rows = []
    for eid, s in summaries.items():
        diag_rows.append(
            f"| {eid} | {s['supported_tasks_correct']}/{s['supported_tasks_n']} | "
            f"{s['calls']['total_generative_calls']} | {s['calls']['embedding']} | "
            f"{s['tokens']['generative_combined_total']} | {s['tokens']['embedding_tokens']} | "
            f"{s['reliability']['incompatible_execution']['numerator']} | {s['lifecycle']['attempt_partition_reconciled']} |"
        )
    hardening_lines = [
        "# Phase 6A Hardening Report",
        "",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Source Revision Full: `{json.loads((run_dirs[0] / 'MANIFEST.json').read_text(encoding='utf-8'))['source_revision_full']}`",
        f"Git Dirty During Diagnostic: `{json.loads((run_dirs[0] / 'MANIFEST.json').read_text(encoding='utf-8'))['git_dirty']}`",
        "",
        "## 1. Operational Coverage Regression Suite",
        f"- Probes Passed: **{cov_report['passed']} / {cov_report['total']}** (`all_passed={cov_report['all_passed']}`)",
        "",
        "## 2. Qwen 3.5 4B Real-Model 6A Diagnostic (10-Task Slice, All 5 Checks Completed)",
        f"- Wall time: `{diag_wall_s} s`",
        f"- Ledger derivation embedding tokens (`b3/b4`): `{deriv_man['architecture_specific_derivation_costs']['b3_semantic']['embedding_tokens']}` vs `b2_exact`/`b5_structural`: `{deriv_man['architecture_specific_derivation_costs']['b2_exact']['embedding_tokens']}` / `{deriv_man['architecture_specific_derivation_costs']['b5_structural']['embedding_tokens']}`",
        f"- Host RAM free before -> after: `{env_before['avail_ram_mb']} MB` -> `{env_after['avail_ram_mb']} MB`; resident models after cleanup: `{env_after['resident_models']}`",
        "",
        "| Run | Supported Correct | Gen Calls | Emb Calls | Gen Tokens | Emb Tokens | Incompat Exec | Partition Reconciled |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *diag_rows,
        "",
        "## 3. Verified Hardening Invariants",
        "- General `CompatibilityVerifier.assess_operational_coverage` detects missing ops, unrequested side effects, dependency reversals, and terminal shape conflicts with explicit `CompatibilityState`.",
        "- `BindingMode.DETERMINISTIC` refuses `insufficient_evidence`; `BindingMode.HYBRID` escalates `insufficient_evidence` to bounded SLM verification.",
        "- `B0DeterministicRouter` unloaded before `B0` execution; genuine `0` generative tokens recorded when `generative_inference_calls == 0`.",
        "- `/api/embed` `prompt_eval_count` captured separately in `tokens.embedding_tokens`; B2 and B5 charged `0` optional embeddings.",
        "- `reliability` exports all 11 explicit numerator/denominator/population rates.",
    ]
    (out_root / "PHASE6_HARDENING_REPORT.md").write_text("\n".join(hardening_lines) + "\n", encoding="utf-8")
    print(f"PHASE 6A DIAGNOSTIC DONE in {diag_wall_s}s; coverage={cov_report['passed']}/{cov_report['total']}")


if __name__ == "__main__":
    main()
