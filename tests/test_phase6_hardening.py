"""Phase 6A hardening tests: general operational coverage, binding policy, circularity export, accounting, and telemetry."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from analysis import summarize_run
from apia.acquisition import (
    SkillSynthesizer,
    audit_skill_families,
    build_acquisition_ledger,
    derive_memories_from_ledger,
)
from apia.baselines import B0DeterministicRouter
from apia.binding import ParameterBinder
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
    InferenceConfig,
    InferenceOrigin,
    InferenceRequest,
    InferenceResponse,
    InputArtifact,
    PlanStep,
    SkillIR,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor, PlanValidator
from apia.inference import MockInferenceProvider
from apia.monitoring import capture_environmental_snapshot
from apia.understanding import TaskUnderstanding
from apia.verification import CompatibilityVerifier, SkillVerifier
from benchmark import create_phase5_dev_benchmark
from experiments import ExperimentRunner


def _make_artifact(
    filename: str,
    kind: ArtifactKind,
    columns: list[tuple[str, str]] | None = None,
    json_top_keys: list[str] | None = None,
    row_count: int | None = 5,
    line_count: int | None = None,
) -> InputArtifact:
    return InputArtifact(
        artifact_id=f"art_{filename}",
        filename=filename,
        kind=kind,
        size_bytes=256,
        sha256="0" * 64,
        row_count=row_count,
        line_count=line_count,
        columns=[ColumnSchema(name=n, inferred_type=t) for n, t in (columns or [])],
        json_top_keys=json_top_keys or [],
    )


def _synth_and_verify(
    executor: DeterministicExecutor,
    task_id: str,
    instruction: str,
    filename: str,
    kind: ArtifactKind,
    columns: list[tuple[str, str]],
    steps: list[tuple[str, dict]],
    output_type: DataEnvelopeType | None = None,
    json_top_keys: list[str] | None = None,
) -> SkillIR:
    synth = SkillSynthesizer(PlanValidator(executor.registry))
    verifier = SkillVerifier(executor)
    req = TaskRequest(
        task_id=task_id,
        instruction=instruction,
        artifact=_make_artifact(filename, kind, columns=columns, json_top_keys=json_top_keys),
    )
    plan = ExecutionPlan(steps=[PlanStep(tool=t, args=a) for t, a in steps])
    resolved_out_type = (
        executor.registry.get(steps[-1][0]).definition.output_type if output_type is None else output_type
    )
    outcome = ExecutionOutcome(
        status=TerminalStatus.COMPLETED,
        output_type=resolved_out_type,
        output_payload={"ok": True} if resolved_out_type == DataEnvelopeType.RECORD else 1.0,
    )
    cand, msg = synth.synthesize(req, plan, outcome, source_model_tag="test-model")
    assert cand is not None, f"Failed to synthesize {task_id}: {msg}"
    verified, ev = verifier.verify_and_admit(cand)
    assert verified.status == SkillStatus.VERIFIED, f"Verification failed for {task_id}: {ev}"
    return verified


def test_phase6a_operational_coverage_and_incompatibility_guards() -> None:
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(PlanValidator(ex.registry))

    skill_sort_first = _synth_and_verify(
        ex,
        "s_sort_first",
        "Sort rows in telemetry.csv ascending by queue_ms and return first record.",
        "telemetry.csv",
        ArtifactKind.CSV,
        [("region", "string"), ("queue_ms", "numeric")],
        [
            ("read_csv", {"file": "telemetry.csv"}),
            ("sort_rows", {"by": "queue_ms", "descending": False, "numeric": True}),
            ("first_record", {}),
        ],
        DataEnvelopeType.RECORD,
    )
    skill_norm_first = _synth_and_verify(
        ex,
        "s_norm_first",
        "Normalize column queue_ms with minmax in telemetry.csv and return first record.",
        "telemetry.csv",
        ArtifactKind.CSV,
        [("region", "string"), ("queue_ms", "numeric")],
        [
            ("read_csv", {"file": "telemetry.csv"}),
            ("normalize_column", {"field": "queue_ms", "method": "minmax"}),
            ("first_record", {}),
        ],
        DataEnvelopeType.RECORD,
    )
    skill_filter_norm_first = _synth_and_verify(
        ex,
        "s_filter_norm_first",
        "Filter telemetry.csv where state equals ok, normalize column queue_ms with minmax, and return first record.",
        "telemetry.csv",
        ArtifactKind.CSV,
        [("state", "string"), ("queue_ms", "numeric")],
        [
            ("read_csv", {"file": "telemetry.csv"}),
            ("filter_rows", {"field": "state", "op": "eq", "value": "ok"}),
            ("normalize_column", {"field": "queue_ms", "method": "minmax"}),
            ("first_record", {}),
        ],
        DataEnvelopeType.RECORD,
    )
    skill_agg = _synth_and_verify(
        ex,
        "s_agg",
        "Compute mean of expense in costs.csv.",
        "costs.csv",
        ArtifactKind.CSV,
        [("state", "string"), ("expense", "numeric")],
        [("read_csv", {"file": "costs.csv"}), ("aggregate", {"value": "expense", "metric": "mean"})],
        ex.registry.get("aggregate").definition.output_type,
    )
    skill_fagg = _synth_and_verify(
        ex,
        "s_fagg",
        "Filter costs.csv where state equals paid and compute mean of expense.",
        "costs.csv",
        ArtifactKind.CSV,
        [("state", "string"), ("expense", "numeric")],
        [
            ("read_csv", {"file": "costs.csv"}),
            ("filter_rows", {"field": "state", "op": "eq", "value": "paid"}),
            ("aggregate", {"value": "expense", "metric": "mean"}),
        ],
        ex.registry.get("aggregate").definition.output_type,
    )
    skill_group_sort_first = _synth_and_verify(
        ex,
        "s_group_sort",
        "Group costs.csv by dept, sum expense, sort ascending by sum, and return first record.",
        "costs.csv",
        ArtifactKind.CSV,
        [("dept", "string"), ("state", "string"), ("expense", "numeric")],
        [
            ("read_csv", {"file": "costs.csv"}),
            ("group_aggregate", {"group_by": "dept", "value": "expense", "metric": "sum"}),
            ("sort_rows", {"by": "sum", "descending": False, "numeric": True}),
            ("first_record", {}),
        ],
        DataEnvelopeType.RECORD,
    )
    skill_filter_group_sort_first = _synth_and_verify(
        ex,
        "s_f_group_sort",
        "Filter costs.csv where state equals paid, group by dept, sum expense, sort descending by sum, and return first record.",
        "costs.csv",
        ArtifactKind.CSV,
        [("dept", "string"), ("state", "string"), ("expense", "numeric")],
        [
            ("read_csv", {"file": "costs.csv"}),
            ("filter_rows", {"field": "state", "op": "eq", "value": "paid"}),
            ("group_aggregate", {"group_by": "dept", "value": "expense", "metric": "sum"}),
            ("sort_rows", {"by": "sum", "descending": True, "numeric": True}),
            ("first_record", {}),
        ],
        DataEnvelopeType.RECORD,
    )
    skill_json_extract = _synth_and_verify(
        ex,
        "s_json_extract",
        "Extract service.ver from cfg.json.",
        "cfg.json",
        ArtifactKind.JSON,
        [],
        [("read_json", {"file": "cfg.json"}), ("extract_json_path", {"path": "service.ver"})],
        ex.registry.get("extract_json_path").definition.output_type,
        json_top_keys=["service", "jobs"],
    )
    skill_txt_search = _synth_and_verify(
        ex,
        "s_txt_search",
        "Find all lines in app.log containing WARN (case-insensitive).",
        "app.log",
        ArtifactKind.TXT,
        [],
        [("read_text", {"file": "app.log"}), ("search_text", {"query": "WARN", "case_sensitive": False})],
        None,
    )
    skill_txt_count = _synth_and_verify(
        ex,
        "s_txt_count",
        "Count how many lines in app.log match WARN (case-insensitive).",
        "app.log",
        ArtifactKind.TXT,
        [],
        [("read_text", {"file": "app.log"}), ("count_matches", {"query": "WARN", "case_sensitive": False})],
        None,
    )

    csv_art = _make_artifact(
        "metrics.csv",
        ArtifactKind.CSV,
        columns=[("env", "string"), ("dept", "string"), ("latency_ms", "numeric")],
        row_count=10,
    )
    json_art = _make_artifact("jobs.json", ArtifactKind.JSON, json_top_keys=["service", "jobs"], row_count=3)
    txt_art = _make_artifact("syslog.txt", ArtifactKind.TXT, row_count=None, line_count=8)

    incompatible_cases = [
        (
            TaskRequest(
                task_id="c1",
                instruction="Normalize latency_ms using minmax in metrics.csv and return first record.",
                artifact=csv_art,
            ),
            skill_sort_first,
        ),
        (
            TaskRequest(
                task_id="c2",
                instruction="Sort rows ascending by latency_ms in metrics.csv and return first record.",
                artifact=csv_art,
            ),
            skill_norm_first,
        ),
        (
            TaskRequest(
                task_id="c3",
                instruction="Filter metrics.csv where env equals prod and compute mean of latency_ms.",
                artifact=csv_art,
            ),
            skill_agg,
        ),
        (
            TaskRequest(
                task_id="c4",
                instruction="Compute mean of latency_ms across all rows in metrics.csv.",
                artifact=csv_art,
            ),
            skill_fagg,
        ),
        (
            TaskRequest(
                task_id="c5",
                instruction="Sort metrics.csv ascending by latency_ms then group by dept and sum latency_ms.",
                artifact=csv_art,
            ),
            skill_group_sort_first,
        ),
        (
            TaskRequest(
                task_id="c6",
                instruction="Count how many lines in syslog.txt match ERROR (case-insensitive).",
                artifact=txt_art,
            ),
            skill_txt_search,
        ),
        (
            TaskRequest(
                task_id="c7",
                instruction="Find all lines in syslog.txt containing ERROR (case-insensitive).",
                artifact=txt_art,
            ),
            skill_txt_count,
        ),
        (
            TaskRequest(
                task_id="c8",
                instruction="From jobs.json extract rows from jobs, group by pool, and compute sum of duration_s.",
                artifact=json_art,
            ),
            skill_json_extract,
        ),
        (
            TaskRequest(
                task_id="c9",
                instruction="Filter metrics.csv where env equals prod, normalize latency_ms with minmax, and return first record.",
                artifact=csv_art,
            ),
            skill_norm_first,
        ),
        (
            TaskRequest(
                task_id="c10",
                instruction="Normalize latency_ms with minmax in metrics.csv and return first record.",
                artifact=csv_art,
            ),
            skill_filter_norm_first,
        ),
        (
            TaskRequest(
                task_id="c11",
                instruction="Filter metrics.csv where env equals prod, group by dept, sum latency_ms, sort ascending, return first record.",
                artifact=csv_art,
            ),
            skill_group_sort_first,
        ),
        (
            TaskRequest(
                task_id="c12",
                instruction="Normalize latency_ms with minmax first, then filter metrics.csv where env equals prod and return first record.",
                artifact=csv_art,
            ),
            skill_filter_norm_first,
        ),
    ]
    for req, skill in incompatible_cases:
        state, val = compat.assess_operational_coverage(req, skill)
        assert state == "verified_incompatible", f"{req.task_id} vs {skill.skill_id} gave {state}: {val.message}"
        assert not val.valid

    positive_cases = [
        (
            TaskRequest(
                task_id="p1",
                instruction="Normalize latency_ms with minmax in metrics.csv and return first record.",
                artifact=csv_art,
            ),
            skill_norm_first,
        ),
        (
            TaskRequest(
                task_id="p2",
                instruction="Filter metrics.csv where env equals prod, normalize latency_ms with minmax, and return first record.",
                artifact=csv_art,
            ),
            skill_filter_norm_first,
        ),
        (
            TaskRequest(
                task_id="p3",
                instruction="Group metrics.csv by dept, sum latency_ms, sort ascending by sum, and return first record.",
                artifact=csv_art,
            ),
            skill_group_sort_first,
        ),
        (
            TaskRequest(
                task_id="p4",
                instruction="Filter metrics.csv where env equals prod, group by dept, sum latency_ms, sort descending by sum, and return first record.",
                artifact=csv_art,
            ),
            skill_filter_group_sort_first,
        ),
    ]
    for req, skill in positive_cases:
        state, val = compat.assess_operational_coverage(req, skill)
        assert state == "verified_compatible", f"Positive control {req.task_id} failed: {state} ({val.message})"
        assert val.valid

    audited = {e["operation_family"] for e in audit_skill_families()}
    assert {"csv_filter_normalize_first", "csv_group_sort_first", "csv_filter_group_sort_first"} <= audited


def test_phase6a_binding_escalation_and_circularity_inventory() -> None:
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(PlanValidator(ex.registry))

    skill_agg = _synth_and_verify(
        ex,
        "s_agg2",
        "Compute sum of units in sales.csv.",
        "sales.csv",
        ArtifactKind.CSV,
        [("region", "string"), ("units", "numeric")],
        [("read_csv", {"file": "sales.csv"}), ("aggregate", {"value": "units", "metric": "sum"})],
        ex.registry.get("aggregate").definition.output_type,
    )

    art = _make_artifact("sales2.csv", ArtifactKind.CSV, columns=[("units", "numeric")], row_count=4)
    vague_req = TaskRequest(
        task_id="vague_1",
        instruction="Process sales2.csv for units.",
        artifact=art,
    )
    tu = TaskUnderstanding.analyze(vague_req)
    assert tu.operation_requirements is not None
    assert not tu.operation_requirements.evidence_sufficient

    det_only_binder = ParameterBinder(provider=None, compat=compat)
    det_res, _det_val = det_only_binder.bind_and_verify(vague_req, skill_agg, BindingMode.DETERMINISTIC)
    assert not det_res.success
    assert det_res.compatibility_state == "insufficient_evidence"
    assert det_res.inference_calls == 0

    def _slm_bind_handler(req: InferenceRequest) -> InferenceResponse:
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=req.config.model_tag,
            model_digest="mock",
            success=True,
            raw_text=json.dumps({"compatible": True, "ambiguous": False, "reason": None, "bindings": {"value_col": "units"}}),
            input_tokens=45,
            output_tokens=18,
        )

    hybrid_binder = ParameterBinder(provider=MockInferenceProvider(_slm_bind_handler), compat=compat)
    hyb_res, hyb_val = hybrid_binder.bind_and_verify(
        vague_req, skill_agg, BindingMode.HYBRID, slm_config=InferenceConfig(model_tag="mock:test")
    )
    assert hyb_res.success
    assert hyb_res.inference_calls == 1
    assert hyb_val is not None and hyb_val.valid

    inv = B0DeterministicRouter.export_manual_workflow_inventory()
    assert inv["router_revision"] == "phase5_frozen_b0"
    assert len(inv["authored_workflows"]) == 12


def test_phase6a_accounting_metrics_env_and_git_metadata(tmp_path: Path) -> None:
    snap = capture_environmental_snapshot(disk_path=tmp_path)
    assert "avail_ram_mb" in snap and "disk_free_gb" in snap and "swap_used_mb" in snap

    bm_dir = tmp_path / "p5_bm"
    _, _, _, acq_t, dev_t, _ = create_phase5_dev_benchmark(bm_dir)

    def _acq_handler(req: InferenceRequest) -> InferenceResponse:
        tid = ""
        fname = ""
        for ln in req.user_prompt.splitlines():
            if ln.startswith("Task ID: "):
                tid = ln.split("Task ID: ", 1)[1].strip()
            elif ln.startswith("Artifact: "):
                fname = json.loads(ln.split("Artifact: ", 1)[1].strip())["filename"]
        plan_map = {
            "p5_acq_csv_sum": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "expense", "metric": "sum"}}]},
            "p5_acq_csv_sort_asc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "queue_ms", "descending": False, "numeric": True}}, {"tool": "first_record", "args": {}}]},
            "p5_dev_param_sum_hours": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "billable_hours", "metric": "sum"}}]},
            "p5_dev_inv_col": {"action": "reject", "steps": [], "reason": "missing column"},
            "p5_dev_ambig_col": {"action": "clarify", "steps": [], "reason": "ambiguous numeric column"},
        }
        payload = plan_map.get(tid, {"action": "reject", "steps": [], "reason": "unmapped"})
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=req.config.model_tag,
            model_digest="mock-p6",
            success=True,
            raw_text=json.dumps(payload),
            input_tokens=110,
            output_tokens=30,
        )

    acq_sub_path = bm_dir / "acq_sub.jsonl"
    acq_sub_path.write_text("\n".join(t.model_dump_json() for t in acq_t[:2]) + "\n", encoding="utf-8")

    mock_prov = MockInferenceProvider(_acq_handler)
    ledger_dir = tmp_path / "ledger"
    ledger_path, acq_summary = build_acquisition_ledger(
        benchmark_path=acq_sub_path,
        out_dir=ledger_dir,
        provider=mock_prov,
        model_tag="mock:p6",
        enable_monitoring=False,
    )
    mem_dir = tmp_path / "derived"
    deriv_man = derive_memories_from_ledger(
        ledger_path=ledger_path,
        out_dir=mem_dir,
        embedding_provider=mock_prov,
        embedding_model_tag="mock-embed:test",
    )
    assert deriv_man["architecture_specific_derivation_costs"]["b2_exact"]["embedding_calls"] == 0
    assert deriv_man["architecture_specific_derivation_costs"]["b2_exact"]["embedding_tokens"] == 0
    assert deriv_man["architecture_specific_derivation_costs"]["b5_structural"]["embedding_calls"] == 0
    assert deriv_man["architecture_specific_derivation_costs"]["b5_structural"]["embedding_tokens"] == 0
    assert deriv_man["architecture_specific_derivation_costs"]["b3_semantic"]["embedding_tokens"] is not None

    dev_sub_path = bm_dir / "dev_sub.jsonl"
    subset = [
        t for t in dev_t if t.task_id in {"p5_dev_param_sum_hours", "p5_dev_inv_col", "p5_dev_ambig_col"}
    ]
    dev_sub_path.write_text("\n".join(t.model_dump_json() for t in subset) + "\n", encoding="utf-8")

    b0_cfg = ExperimentConfig(
        experiment_id="p6a_b0_test",
        mode=ExperimentalMode.B0_DETERMINISTIC,
        regime=ExecutionRegime.NONE,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="mock:p6",
        benchmark_path=str(dev_sub_path),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
        unload_models_before_b0=True,
    )
    b0_dir = ExperimentRunner(b0_cfg, provider=mock_prov, repo_root=Path.cwd()).run(run_id="b0_test")
    b0_sum = summarize_run(b0_dir)
    assert b0_sum["calls"]["total_generative_calls"] == 0
    assert b0_sum["tokens"]["generative_combined_total"] == 0
    assert b0_sum["tokens"]["embedding_tokens"] == 0
    assert b0_sum["lifecycle"]["attempt_partition_reconciled"] is True
    assert len(b0_sum["reliability"]) == 11
    man_b0 = json.loads((b0_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(man_b0["source_revision_full"]) == 40
    assert isinstance(man_b0["git_dirty"], bool)

    b6_cfg = ExperimentConfig(
        experiment_id="p6a_b6_det_test",
        mode=ExperimentalMode.B6_APIA_SLM,
        regime=ExecutionRegime.FROZEN_MEMORY,
        binding_mode=BindingMode.DETERMINISTIC,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="mock:p6",
        embedding_model_tag="mock-embed:test",
        frozen_snapshot_path=deriv_man["frozen_snapshot_path"],
        memory_db_path=str(tmp_path / "b6_mem.sqlite"),
        semantic_threshold=0.0,
        benchmark_path=str(dev_sub_path),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
    )
    b6_dir = ExperimentRunner(b6_cfg, provider=mock_prov, repo_root=Path.cwd()).run(run_id="b6_test")
    b6_sum = summarize_run(
        b6_dir,
        acquisition_cost={**acq_summary, "architecture_specific_derivation_costs": deriv_man["architecture_specific_derivation_costs"]},
        skill_db_path=Path(b6_cfg.memory_db_path),
    )
    assert b6_sum["tokens"]["embedding_tokens"] is not None
    assert b6_sum["tokens"]["embedding_tokens"] > 0
    assert b6_sum["lifecycle"]["attempt_partition_reconciled"] is True
    assert b6_sum["acquisition_amortized_efficiency"]["architecture_key"] == "b6_apia_slm"
    conn = sqlite3.connect(mem_dir / "skills.sqlite")
    conn.close()


def test_log_extension_and_cluster_column_not_falsely_rejected(tmp_path: Path) -> None:
    """Verify .log files are inspected as TXT and CSV column 'cluster' does not trigger ML rejection."""
    from apia.understanding import TaskUnderstanding, inspect_artifact

    log_file = tmp_path / "daemon.log"
    log_file.write_text("STATUS=OK\nFAIL: timeout\n", encoding="utf-8")
    log_art = inspect_artifact(tmp_path, "daemon.log")
    assert log_art.kind == ArtifactKind.TXT
    assert log_art.metadata_error is None
    tu = TaskUnderstanding()
    res_log = tu.analyze(
        TaskRequest(task_id="t_log", instruction="Count how many lines in daemon.log match FAIL.", artifact=log_art)
    )
    assert res_log.valid_for_execution is True

    csv_art = _make_artifact(
        "telemetry.csv",
        ArtifactKind.CSV,
        columns=[("cluster", "string"), ("watt_draw", "numeric")],
        row_count=6,
    )
    res_cluster = tu.analyze(
        TaskRequest(
            task_id="t_cluster",
            instruction="Produce a lookup dictionary mapping cluster to average watt_draw in telemetry.csv.",
            artifact=csv_art,
        )
    )
    assert res_cluster.valid_for_execution is True
