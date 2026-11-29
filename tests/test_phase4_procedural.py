"""Comprehensive behavioral tests for Phase 4 verified procedural memory architecture."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apia.acquisition import SkillSynthesizer
from apia.binding import DeterministicBinder, ParameterBinder
from apia.contracts import (
    BindingMode,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    FailureCategory,
    InferenceConfig,
    InferenceOrigin,
    InferenceRequest,
    InferenceResponse,
    MonitoringScope,
    PlanStep,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import MockInferenceProvider
from apia.memory import FrozenMemoryViolationError, ProceduralMemoryStore
from apia.monitoring import compute_gpu_energy
from apia.planner import StructuredPlanner
from apia.retrieval import HierarchicalRetriever
from apia.runtime import ApiaProceduralEngine, inspect_artifact
from apia.verification import CompatibilityVerifier, SkillVerifier
from benchmark import (
    classify_qualification_failure,
    create_phase4_dev_benchmark,
    create_qualification_benchmark,
    validate_benchmark_integrity,
)
from experiments import ExperimentRunner, audit_run_completeness


def _acquire_test_skills(tmp_path: Path) -> tuple[ProceduralMemoryStore, Path, list]:
    bm_dir = tmp_path / "bm"
    _, _, acq_tasks, dev_tasks = create_phase4_dev_benchmark(bm_dir)
    fix_dir = bm_dir / "fixtures"
    report = validate_benchmark_integrity(acq_tasks + dev_tasks, fix_dir)
    assert report.passed, f"Phase 4 dev benchmark integrity errors: {report.errors}"

    # Deterministic mock returning canonical acquisition plans
    def mock_handler(req: InferenceRequest) -> InferenceResponse:
        tid = ""
        fname = ""
        for ln in req.user_prompt.splitlines():
            if ln.startswith("Task ID: "):
                tid = ln.split("Task ID: ", 1)[1].strip()
            elif ln.startswith("Artifact: "):
                fname = json.loads(ln.split("Artifact: ", 1)[1].strip())["filename"]
        plans = {
            "p4_acq_csv_sum": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "cost", "metric": "sum"}}]},
            "p4_acq_csv_grp": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "filter_rows", "args": {"field": "status", "op": "eq", "value": "completed"}}, {"tool": "group_aggregate", "args": {"group_by": "dept", "value": "cost", "metric": "mean"}}, {"tool": "records_to_mapping", "args": {"key": "dept", "value": "mean"}}]},
            "p4_acq_csv_sort_asc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "rank_score", "descending": False, "numeric": True}}, {"tool": "first_record", "args": {}}]},
            "p4_acq_json_grp": {"action": "execute", "steps": [{"tool": "read_json", "args": {"file": fname}}, {"tool": "json_to_rows", "args": {"key_path": "records"}}, {"tool": "group_aggregate", "args": {"group_by": "bucket", "value": "dur_ms", "metric": "sum"}}, {"tool": "records_to_mapping", "args": {"key": "bucket", "value": "sum"}}]},
            "p4_acq_txt_search": {"action": "execute", "steps": [{"tool": "read_text", "args": {"file": fname}}, {"tool": "search_text", "args": {"query": "ERROR", "case_sensitive": False}}]},
            "p4_acq_txt_count": {"action": "execute", "steps": [{"tool": "read_text", "args": {"file": fname}}, {"tool": "count_matches", "args": {"query": "ERROR", "case_sensitive": False}}]},
        }
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=req.config.model_tag,
            model_digest="mock-p4",
            success=True,
            raw_text=json.dumps(plans[tid]),
            input_tokens=150,
            output_tokens=50,
        )

    store = ProceduralMemoryStore(tmp_path / "skills.sqlite")
    prov = MockInferenceProvider(handler=mock_handler)
    ex = DeterministicExecutor()
    planner = StructuredPlanner(prov, ex.validator)
    engine = ApiaProceduralEngine(
        memory=store,
        provider=prov,
        executor=ex,
        planner=planner,
        embedding_model_tag="embeddinggemma-2:270m",
        embedding_model_digest="mock-embed-digest",
        regime=ExecutionRegime.ONLINE_ACQUISITION,
    )
    cfg = InferenceConfig(model_tag="qwen3.5:4b-q4_K_M")
    for t in acq_tasks:
        req = t.to_public_task_request(fix_dir)
        out, sk, _ = engine.acquire_from_fresh_run(req, fix_dir, cfg, run_id="t_acq")
        assert out.status == TerminalStatus.COMPLETED
        assert sk is not None and sk.status == SkillStatus.VERIFIED
    return store, bm_dir, dev_tasks


def test_skill_synthesis_constant_classification_and_duplicate_detection(tmp_path: Path) -> None:
    store, _bm_dir, _ = _acquire_test_skills(tmp_path)
    verified = store.list_active_skills()
    assert len(verified) == 6

    sort_sk = next(s for s in verified if s.signature.operation_family == "csv_sort_first")
    assert sort_sk.signature.operational_constraints["sort_direction_locked"] == "asc"
    assert sort_sk.parameters["sort_by"].constant_class == "bindable_parameter"

    # Saving identical skill triggers duplicate detection cleanly
    _, is_dup = store.save_skill(sort_sk)
    assert is_dup is True


def test_embedding_dimension_and_digest_invalidation(tmp_path: Path) -> None:
    store, _, _ = _acquire_test_skills(tmp_path)
    skills = store.list_active_skills()
    for sk in skills:
        store.save_embedding(sk.skill_id, sk.version, "embeddinggemma-2:270m", "dig_v1", [0.1] * 768)

    # Matching digest & 768 dim succeeds
    valid, errs = store.get_compatible_embeddings("embeddinggemma-2:270m", "dig_v1", expected_dim=768)
    assert len(valid) == len(skills) and not errs

    # Metadata-like 512 dim rejected without padding or truncation
    valid_512, errs_512 = store.get_compatible_embeddings("embeddinggemma-2:270m", "dig_v1", expected_dim=512)
    assert not valid_512 and any("dim_mismatch" in e for e in errs_512)

    # Stale digest rejected
    valid_stale, errs_stale = store.get_compatible_embeddings("embeddinggemma-2:270m", "dig_v2", expected_dim=768)
    assert not valid_stale and any("stale_digest" in e for e in errs_stale)


def test_retrieval_skips_embedding_and_rejects_adversarial_traps(tmp_path: Path) -> None:
    store, bm_dir, dev_tasks = _acquire_test_skills(tmp_path)
    fix_dir = bm_dir / "fixtures"
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    prov = MockInferenceProvider()
    ret = HierarchicalRetriever(
        memory=store,
        compat=compat,
        provider=prov,
        embedding_model_tag="embeddinggemma-2:270m",
        embedding_model_digest="mock-embed-digest",
        semantic_threshold=0.0,  # even if semantic score passes, compat must reject traps!
    )

    # 1. Exact/structural/semantic compatible reuse + deterministic binding across unseen file & columns
    t_param = next(t for t in dev_tasks if t.task_id == "p4_dev_param_sum_hours")
    tr = ret.retrieve(t_param.to_public_task_request(fix_dir))
    assert tr.candidates and tr.candidates[0].skill.signature.operation_family == "csv_aggregate"
    binder = DeterministicBinder()
    bres = binder.bind(t_param.to_public_task_request(fix_dir), tr.candidates[0].skill)
    assert bres.success and bres.bound_params["value_col"] == "hours"

    # 2. Opposite sort direction trap MUST be rejected at Stage 2 without even calling embedder!
    t_trap_desc = next(t for t in dev_tasks if t.task_id == "p4_dev_trap_sort_desc")
    tr_desc = ret.retrieve(t_trap_desc.to_public_task_request(fix_dir))
    assert not tr_desc.candidates
    assert tr_desc.embedding_calls == 0
    assert tr_desc.embedding_skipped_reason == "zero_structural_survivors"

    # 3. Metric conflict trap (mean vs sum) MUST NOT reuse sum skill
    t_trap_mean = next(t for t in dev_tasks if t.task_id == "p4_dev_trap_mean")
    tr_mean = ret.retrieve(t_trap_mean.to_public_task_request(fix_dir))
    assert not tr_mean.candidates
    assert tr_mean.embedding_calls == 0

    # 4. Ambiguous request refuses deterministic guessing
    t_amb = next(t for t in dev_tasks if t.task_id == "p4_dev_ambig")
    sum_sk = next(s for s in store.list_active_skills() if s.signature.operation_family == "csv_aggregate")
    b_amb = binder.bind(t_amb.to_public_task_request(fix_dir), sum_sk)
    assert not b_amb.success and b_amb.ambiguous is True


def test_faulty_skill_rejection_and_online_pollution_quarantine(tmp_path: Path) -> None:
    ex = DeterministicExecutor()
    syn = SkillSynthesizer(ex.validator)
    ver = SkillVerifier(ex)

    # Syntactically valid & executable csv_group_mapping, but intentionally missing records_to_mapping
    (tmp_path / "f.csv").write_text("team,status,rev\nA,completed,10\nB,completed,20\n", encoding="utf-8")
    req = TaskRequest(task_id="bad_acq", instruction="Filter status=completed, mean rev by team", artifact=inspect_artifact(tmp_path, "f.csv"))
    bad_plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "f.csv"}),
            PlanStep(tool="filter_rows", args={"field": "status", "op": "eq", "value": "completed"}),
            PlanStep(tool="group_aggregate", args={"group_by": "team", "value": "rev", "metric": "mean"}),
        ]
    )
    out = ex.execute(bad_plan, req, tmp_path)
    assert out.status == TerminalStatus.COMPLETED

    cand, _ = syn.synthesize(req, bad_plan, out, source_model_tag="qwen3.5:4b-q4_K_M")
    assert cand is not None
    # Simulate a skill claiming mapping output_type while actually returning rows
    faulty_cand = cand.model_copy(update={"output_type": out.output_type.__class__("mapping")})
    admitted_or_rej, _ev = ver.verify_and_admit(faulty_cand)
    assert admitted_or_rej.status == SkillStatus.REJECTED

    # Now test Online Quarantine when a verified polluted skill fails runtime postcondition
    store = ProceduralMemoryStore(tmp_path / "pollute.sqlite", frozen=False)
    # Force-store polluted skill as verified in test DB
    cand.model_copy(update={"skill_id": "sk_polluted", "status": SkillStatus.VERIFIED, "postconditions": ["output_type == 'mapping'"]})
    # Make output_type claim rows while postcondition mismatches or force failure via bad column
    bad_exec = cand.model_copy(
        update={
            "skill_id": "sk_polluted_col",
            "status": SkillStatus.VERIFIED,
            "steps": [
                PlanStep(tool="read_csv", args={"file": "$file"}),
                PlanStep(tool="aggregate", args={"value": "missing_hardcoded_col", "metric": "sum"}),
            ],
        }
    )
    store.save_skill(bad_exec)
    new_st = store.record_usage("sk_polluted_col", 1, success=False, strike_quarantine_limit=1)
    assert new_st == SkillStatus.QUARANTINED


def test_frozen_memory_immutability_and_slm_binding_mock(tmp_path: Path) -> None:
    store, bm_dir, dev_tasks = _acquire_test_skills(tmp_path)
    snap_path = tmp_path / "frozen_snap.json"
    store.export_frozen_snapshot(snap_path)

    frozen_store = ProceduralMemoryStore.from_frozen_snapshot(snap_path, tmp_path / "eval_frozen.sqlite")
    assert frozen_store.verify_frozen_integrity(snap_path) is True

    # Frozen memory blocks all mutations
    with pytest.raises(FrozenMemoryViolationError):
        frozen_store.update_status(frozen_store.list_active_skills()[0].skill_id, 1, SkillStatus.QUARANTINED, "illegal")
    with pytest.raises(FrozenMemoryViolationError):
        frozen_store.record_usage(frozen_store.list_active_skills()[0].skill_id, 1, success=True)

    # Test SLM-assisted binder via mock
    fix_dir = bm_dir / "fixtures"
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    slm_mock = MockInferenceProvider(
        responses=[
            InferenceResponse(
                origin=InferenceOrigin.MOCK,
                model_tag="qwen3.5:4b-q4_K_M",
                success=True,
                raw_text=json.dumps(
                    {
                        "compatible": True,
                        "ambiguous": False,
                        "reason": None,
                        "bindings": {"value_col": "hours"},
                    }
                ),
                input_tokens=110,
                output_tokens=22,
            )
        ]
    )
    t_param = next(t for t in dev_tasks if t.task_id == "p4_dev_param_sum_hours")
    sum_sk = next(s for s in frozen_store.list_active_skills() if s.signature.operation_family == "csv_aggregate")
    res, val = ParameterBinder(slm_mock, compat).bind_and_verify(
        t_param.to_public_task_request(fix_dir),
        sum_sk,
        BindingMode.SLM_ASSISTED,
        slm_config=InferenceConfig(model_tag="qwen3.5:4b-q4_K_M"),
    )
    assert res.success and res.inference_calls == 1 and val.valid
    assert res.bound_params["value_col"] == "hours"


def test_b6_full_runner_mock_frozen_with_fallback_and_energy_baseline_fix(tmp_path: Path) -> None:
    store, bm_dir, _ = _acquire_test_skills(tmp_path)
    snap_path = tmp_path / "frozen.json"
    store.export_frozen_snapshot(snap_path)
    dev_jsonl = bm_dir / "phase4_dev_reuse.jsonl"

    # Mock planner handles fallback cases ONLY (reused skills must consume 0 planning calls!)
    def fallback_mock(req: InferenceRequest) -> InferenceResponse:
        tid = ""
        fname = ""
        for ln in req.user_prompt.splitlines():
            if ln.startswith("Task ID: "):
                tid = ln.split("Task ID: ", 1)[1].strip()
            elif ln.startswith("Artifact: "):
                fname = json.loads(ln.split("Artifact: ", 1)[1].strip())["filename"]
        fb_plans = {
            "p4_dev_trap_sort_desc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "latency", "descending": True, "numeric": True}}, {"tool": "first_record", "args": {}}]},
            "p4_dev_trap_mean": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "amount", "metric": "mean"}}]},
            "p4_dev_trap_grp_sum": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "filter_rows", "args": {"field": "status", "op": "eq", "value": "completed"}}, {"tool": "group_aggregate", "args": {"group_by": "region", "value": "amount", "metric": "sum"}}, {"tool": "records_to_mapping", "args": {"key": "region", "value": "sum"}}]},
            "p4_dev_novel_txt_stats": {"action": "execute", "steps": [{"tool": "read_text", "args": {"file": fname}}, {"tool": "text_stats", "args": {}}]},
            "p4_dev_invalid_col": {"action": "reject", "steps": [], "reason": "missing column margin"},
            "p4_dev_ambig": {"action": "clarify", "steps": [], "reason": "ambiguous numeric column"},
        }
        return InferenceResponse(
            origin=InferenceOrigin.MOCK,
            model_tag=req.config.model_tag,
            model_digest="mock-fb",
            success=True,
            raw_text=json.dumps(fb_plans.get(tid, {"action": "reject", "steps": [], "reason": "unmapped"})),
            input_tokens=140,
            output_tokens=45,
        )

    cfg = ExperimentConfig(
        experiment_id="p4_b6_mock",
        mode=ExperimentalMode.B6_APIA_SLM,
        regime=ExecutionRegime.FROZEN_MEMORY,
        inference_origin=InferenceOrigin.MOCK,
        model_tag="qwen3.5:4b-q4_K_M",
        embedding_model_tag="embeddinggemma-2:270m",
        binding_mode=BindingMode.DETERMINISTIC,
        frozen_snapshot_path=str(snap_path),
        memory_db_path=str(tmp_path / "frozen_eval.sqlite"),
        semantic_threshold=0.0,
        partition="dev",
        block_size=14,
        benchmark_path=str(dev_jsonl),
        output_dir=str(tmp_path / "runs"),
        enable_resource_monitoring=False,
    )
    runner = ExperimentRunner(cfg, provider=MockInferenceProvider(handler=fallback_mock), repo_root=tmp_path)
    run_dir = runner.run(run_id="b6_mock_run")
    audit = audit_run_completeness(run_dir)
    assert audit["complete_and_consistent"] is True

    recs = [json.loads(ln) for ln in (run_dir / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 14
    by_id = {r["task_id"]: r for r in recs}

    # Verify direct parameterized reuse used 0 planning calls & 0 binding calls (DetBinder)
    assert by_id["p4_dev_param_sum_hours"]["planning_calls"] == 0
    assert by_id["p4_dev_param_sum_hours"]["scoring"]["correct"] is True
    assert by_id["p4_dev_param_fgrp"]["planning_calls"] == 0
    assert by_id["p4_dev_param_fgrp"]["scoring"]["correct"] is True
    assert by_id["p4_dev_param_sort_asc"]["planning_calls"] == 0
    assert by_id["p4_dev_param_sort_asc"]["scoring"]["correct"] is True

    # Verify adversarial traps fell back cleanly and passed oracle
    assert by_id["p4_dev_trap_sort_desc"]["fallback_triggered"] is True
    assert by_id["p4_dev_trap_sort_desc"]["planning_calls"] == 1
    assert by_id["p4_dev_trap_sort_desc"]["scoring"]["correct"] is True

    # Verify frozen snapshot remained 100% immutable after execution
    assert runner._memory_store.verify_frozen_integrity(snap_path) is True

    # Regression checks for Phase 3 fixes:
    # 1. Negative adjusted GPU energy flagged invalid & raw preserved (never clamped to 0)
    neg_e = compute_gpu_energy(100_000, 110_000, [], duration_s=2.0, idle_power_w=20.0, idle_baseline_valid=True, scope=MonitoringScope.BLOCK)
    assert neg_e.gross_gpu_energy_j == 10.0
    assert neg_e.baseline_adjusted_gpu_energy_j == -30.0
    assert neg_e.baseline_valid is False

    # 2. Consistent task-defined complexity across qualification tasks & workspace_violation -> invalid_arguments
    _, q_tasks = create_qualification_benchmark(tmp_path / "qbm")
    assert all(t.complexity in {"single_step", "multi_step", "control"} for t in q_tasks)
    sc_wv = classify_qualification_failure(
        task=q_tasks[0],
        terminal_status=TerminalStatus.FAILED_VALIDATION,
        failure_category=FailureCategory.WORKSPACE_VIOLATION,
        initial_failure_category=FailureCategory.WORKSPACE_VIOLATION,
        initial_plan=None,
        final_plan=None,
        actual_output=None,
        actual_output_type=None,
    )
    assert sc_wv.failure_class == "invalid_arguments"
