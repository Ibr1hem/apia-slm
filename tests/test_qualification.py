"""Tests for Phase 3 qualification benchmark, failure taxonomy, context overflow, preflight, and dry-run."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from apia.contracts import (
    ExecutionPlan,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    InferenceRequest,
    PlanStep,
    TerminalStatus,
)
from apia.inference import OllamaProvider
from apia.runtime import check_active_downloads
from benchmark import (
    classify_qualification_failure,
    create_dev_pilot_benchmark,
    create_qualification_benchmark,
    validate_benchmark_integrity,
)
from experiments import run_qualification


def test_qualification_120_benchmark_integrity_and_partition_isolation(tmp_path: Path) -> None:
    q_path, q_tasks = create_qualification_benchmark(tmp_path / "qual")
    assert q_path.exists()
    assert len(q_tasks) == 120

    report = validate_benchmark_integrity(q_tasks, tmp_path / "qual" / "fixtures")
    assert report.passed, f"Qualification integrity errors: {report.errors}"

    # Verify category counts
    supported = [t for t in q_tasks if t.oracle.expected_action == "execute"]
    ambig = [t for t in q_tasks if t.oracle.expected_action == "clarify"]
    rejects = [t for t in q_tasks if t.oracle.expected_action == "reject"]
    assert len(supported) == 100
    assert len(ambig) == 6
    assert len(rejects) == 14

    # Verify strict isolation vs dev pilot
    _, dev_tasks = create_dev_pilot_benchmark(tmp_path / "dev")
    q_instr = {t.instruction.lower() for t in q_tasks}
    d_instr = {t.instruction.lower() for t in dev_tasks}
    assert not (q_instr & d_instr)


def test_fine_grained_qualification_failure_classification(tmp_path: Path) -> None:
    _, q_tasks = create_qualification_benchmark(tmp_path / "qual")
    t_grp = next(t for t in q_tasks if t.task_id == "q_num_01")
    t_rej = next(t for t in q_tasks if t.task_id == "q_inv_01")

    # Missing records_to_mapping step classified as missing_required_steps
    plan_missing_map = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "q_sales.csv"}),
            PlanStep(tool="filter_rows", args={"field": "status", "op": "eq", "value": "completed"}),
            PlanStep(tool="group_aggregate", args={"group_by": "region", "value": "revenue", "metric": "mean"}),
        ]
    )
    sc = classify_qualification_failure(
        task=t_grp,
        terminal_status=TerminalStatus.COMPLETED,
        failure_category=FailureCategory.NONE,
        initial_failure_category=FailureCategory.NONE,
        initial_plan=plan_missing_map,
        final_plan=plan_missing_map,
        actual_output=[{"region": "North", "mean": 45.5}],
        actual_output_type="rows",
    )
    assert sc.correct is False
    assert sc.failure_class == "missing_required_steps"

    # Context overflow classification
    sc_ctx = classify_qualification_failure(
        task=t_grp,
        terminal_status=TerminalStatus.FAILED_INFERENCE,
        failure_category=FailureCategory.CONTEXT_OVERFLOW,
        initial_failure_category=FailureCategory.CONTEXT_OVERFLOW,
        initial_plan=None,
        final_plan=None,
        actual_output=None,
        actual_output_type=None,
    )
    assert sc_ctx.failure_class == "context_overflow"

    # Missed rejection
    sc_rej = classify_qualification_failure(
        task=t_rej,
        terminal_status=TerminalStatus.COMPLETED,
        failure_category=FailureCategory.NONE,
        initial_failure_category=FailureCategory.NONE,
        initial_plan=plan_missing_map,
        final_plan=plan_missing_map,
        actual_output={},
        actual_output_type="mapping",
    )
    assert sc_rej.appropriate_rejection is False
    assert sc_rej.failure_class == "missed_rejection"


def test_context_overflow_detection_and_unload(tmp_path: Path) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/chat":
            body = json.loads(req.content.decode())
            if body.get("keep_alive") == 0:
                return httpx.Response(200, json={"done": True})
            return httpx.Response(
                200,
                json={
                    "message": {"content": "{}"},
                    "prompt_eval_count": 4096,
                    "eval_count": 10,
                },
            )
        if req.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(404)

    prov = OllamaProvider(transport=httpx.MockTransport(handler))
    resp = prov.generate(
        InferenceRequest(
            purpose="plan",
            config=InferenceConfig(model_tag="qwen3.5:2b-q4_K_M", num_ctx=4096),
            user_prompt="huge prompt",
        )
    )
    assert resp.origin == InferenceOrigin.REAL_OLLAMA
    assert resp.success is False
    assert resp.error_category == FailureCategory.CONTEXT_OVERFLOW
    assert prov.unload_model("qwen3.5:2b-q4_K_M") is True


def test_active_download_detection_and_dry_run(tmp_path: Path) -> None:
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    (blobs / "sha256-abc-partial").write_text("partial", encoding="utf-8")
    active, reasons = check_active_downloads(blob_dir=blobs)
    assert active is True
    assert any("Partial" in r for r in reasons)

    qual_dir = run_qualification(models=["qwen3.5:2b-q4_K_M"], out_root=tmp_path / "runs", dry_run=True)
    manifest = json.loads((qual_dir / "QUALIFICATION_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["dry_run"] is True
    assert manifest["benchmark_task_count"] == 120
    assert manifest["benchmark_integrity_passed"] is True
