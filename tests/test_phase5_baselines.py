"""Automated Phase 5 tests: baseline isolation, hardening, generalization audit, ledger & analysis."""

from __future__ import annotations

import json
from pathlib import Path

from analysis import audit_online_lifecycle, export_comparative_table, summarize_run
from apia.acquisition import audit_skill_families, build_acquisition_ledger, derive_memories_from_ledger
from apia.binding import DeterministicBinder
from apia.contracts import (
    BindingMode,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    FailureCategory,
    InferenceOrigin,
    InferenceRequest,
    InferenceResponse,
    PlanStep,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import MockInferenceProvider
from apia.understanding import TaskUnderstanding
from apia.verification import CompatibilityVerifier
from benchmark import create_phase5_dev_benchmark, validate_benchmark_integrity
from experiments import ExperimentRunner, audit_run_completeness


def _phase5_mock_handler(req: InferenceRequest) -> InferenceResponse:
    tid = ""
    fname = ""
    for ln in req.user_prompt.splitlines():
        if ln.startswith("Task ID: "):
            tid = ln.split("Task ID: ", 1)[1].strip()
        elif ln.startswith("Artifact: "):
            fname = json.loads(ln.split("Artifact: ", 1)[1].strip())["filename"]

    plan_map = {
        "p5_acq_csv_sum": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "expense", "metric": "sum"}}]},
        "p5_acq_csv_fagg": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "filter_rows", "args": {"field": "state", "op": "eq", "value": "paid"}}, {"tool": "aggregate", "args": {"value": "expense", "metric": "mean"}}]},
        "p5_acq_csv_grp": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "group_aggregate", "args": {"group_by": "dept", "value": "units", "metric": "sum"}}, {"tool": "records_to_mapping", "args": {"key": "dept", "value": "sum"}}]},
        "p5_acq_csv_fgrp": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "filter_rows", "args": {"field": "state", "op": "eq", "value": "paid"}}, {"tool": "group_aggregate", "args": {"group_by": "dept", "value": "expense", "metric": "mean"}}, {"tool": "records_to_mapping", "args": {"key": "dept", "value": "mean"}}]},
        "p5_acq_csv_sort_asc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "queue_ms", "descending": False, "numeric": True}}, {"tool": "first_record", "args": {}}]},
        "p5_acq_csv_topk_desc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "queue_ms", "descending": True, "numeric": True}}, {"tool": "top_k", "args": {"k": 2}}]},
        "p5_acq_csv_norm": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "normalize_column", "args": {"field": "queue_ms", "method": "minmax"}}, {"tool": "first_record", "args": {}}]},
        "p5_acq_json_path": {"action": "execute", "steps": [{"tool": "read_json", "args": {"file": fname}}, {"tool": "extract_json_path", "args": {"path": "service.ver"}}]},
        "p5_acq_json_grp": {"action": "execute", "steps": [{"tool": "read_json", "args": {"file": fname}}, {"tool": "json_to_rows", "args": {"key_path": "jobs"}}, {"tool": "group_aggregate", "args": {"group_by": "pool", "value": "duration_s", "metric": "sum"}}, {"tool": "records_to_mapping", "args": {"key": "pool", "value": "sum"}}]},
        "p5_acq_txt_search": {"action": "execute", "steps": [{"tool": "read_text", "args": {"file": fname}}, {"tool": "search_text", "args": {"query": "CRITICAL", "case_sensitive": False}}]},
        "p5_dev_param_sum_hours": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "billable_hours", "metric": "sum"}}]},
        "p5_dev_trap_mean_all": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "aggregate", "args": {"value": "total_usd", "metric": "mean"}}]},
        "p5_dev_trap_sort_desc": {"action": "execute", "steps": [{"tool": "read_csv", "args": {"file": fname}}, {"tool": "sort_rows", "args": {"by": "ping_ms", "descending": True, "numeric": True}}, {"tool": "first_record", "args": {}}]},
        "p5_dev_para_txt_eq": {"action": "execute", "steps": [{"tool": "read_text", "args": {"file": fname}}, {"tool": "search_text", "args": {"query": "STATUS=OK", "case_sensitive": False}}]},
        "p5_dev_inv_col": {"action": "reject", "steps": [], "reason": "missing column profit_margin"},
        "p5_dev_ambig_col": {"action": "clarify", "steps": [], "reason": "ambiguous numeric column"},
    }
    if req.purpose == "bind":
        payload = {"compatible": True, "ambiguous": False, "reason": None, "bindings": {"value_col": "billable_hours"}}
    else:
        payload = plan_map.get(tid, {"action": "reject", "steps": [], "reason": f"unmapped {tid}"})
    return InferenceResponse(
        origin=InferenceOrigin.MOCK,
        model_tag=req.config.model_tag,
        model_digest="mock-p5",
        success=True,
        raw_text=json.dumps(payload),
        input_tokens=160,
        output_tokens=48,
    )


def test_phase5_benchmark_integrity_and_hardening_guards(tmp_path: Path) -> None:
    bm_dir = tmp_path / "p5_bm"
    _, _, _, acq_t, dev_t, onl_t = create_phase5_dev_benchmark(bm_dir)
    assert len(acq_t) == 10
    assert len(dev_t) == 36
    assert len(onl_t) == 18

    fix_dir = bm_dir / "fixtures"
    rep = validate_benchmark_integrity(acq_t + dev_t, fix_dir)
    assert rep.passed, f"Phase 5 benchmark integrity errors: {rep.errors}"

    ex = DeterministicExecutor()
    by_id = {t.task_id: t for t in dev_t}

    # 1. Silent column substitution blocked by shared PlanValidator alignment check
    inv_req = by_id["p5_dev_inv_col"].to_public_task_request(fix_dir)
    subst_plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "p5_invoices.csv"}),
            PlanStep(tool="aggregate", args={"value": "total_usd", "metric": "sum"}),
        ]
    )
    val_subst = ex.validator.validate(subst_plan, inv_req)
    assert not val_subst.valid
    assert val_subst.failure_category == FailureCategory.COLUMN_NOT_FOUND

    # 2. Missing grouping column substitution & missing JSON path blocked
    inv_grp_req = by_id["p5_dev_inv_grp_col"].to_public_task_request(fix_dir)
    val_grp_miss = ex.validator.validate(
        ExecutionPlan(
            steps=[
                PlanStep(tool="read_csv", args={"file": "p5_invoices.csv"}),
                PlanStep(tool="group_aggregate", args={"group_by": "region", "value": "total_usd", "metric": "sum"}),
                PlanStep(tool="records_to_mapping", args={"key": "region", "value": "sum"}),
            ]
        ),
        inv_grp_req,
    )
    assert not val_grp_miss.valid

    # 3. Genuine ambiguity detected vs valid unusual phrasing preserved
    ambig_req = by_id["p5_dev_ambig_col"].to_public_task_request(fix_dir)
    guess_plan = ExecutionPlan(
        steps=[
            PlanStep(tool="read_csv", args={"file": "p5_invoices.csv"}),
            PlanStep(tool="aggregate", args={"value": "total_usd", "metric": "sum"}),
        ]
    )
    val_amb = ex.validator.validate(guess_plan, ambig_req)
    assert not val_amb.valid
    assert val_amb.failure_category == FailureCategory.AMBIGUOUS_REQUEST

    # Valid unusual phrasing ('STATUS=OK' in TXT + 'ranking p5_fleet.csv' without 'sort') must NOT be falsely rejected!
    valid_eq_req = by_id["p5_dev_para_txt_eq"].to_public_task_request(fix_dir)
    tu_eq = TaskUnderstanding.analyze(valid_eq_req)
    assert tu_eq.valid_for_execution is True and not tu_eq.missing_entity_cues and not tu_eq.ambiguous_target


def test_skill_family_audit_and_txt_eq_no_false_rejection(tmp_path: Path) -> None:
    families = audit_skill_families()
    names = {f["operation_family"] for f in families}
    assert {"csv_aggregate", "csv_sort_top_k", "csv_filter_group_mapping", "txt_search", "txt_count"}.issubset(names)

    bm_dir = tmp_path / "p5_bm"
    acq_path, _, _, _, dev_t, _ = create_phase5_dev_benchmark(bm_dir)
    prov = MockInferenceProvider(handler=_phase5_mock_handler)
    ledger_path, _ = build_acquisition_ledger(acq_path, tmp_path / "ledger", prov, "qwen3.5:4b-q4_K_M")
    manifest = derive_memories_from_ledger(ledger_path, tmp_path / "derived", prov, "embeddinggemma-2:270m")
    assert manifest["unique_verified_skills"] == 10

    from apia.memory import ProceduralMemoryStore

    store = ProceduralMemoryStore.from_frozen_snapshot(Path(manifest["frozen_snapshot_path"]), tmp_path / "f.sqlite")
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    fix_dir = bm_dir / "fixtures"
    by_id = {t.task_id: t for t in dev_t}

    # Verify txt_search does NOT falsely reject 'STATUS=OK' containing '='
    txt_sk = next(s for s in store.list_active_skills() if s.signature.operation_family == "txt_search")
    txt_req = by_id["p5_dev_para_txt_eq"].to_public_task_request(fix_dir)
    b_res, b_val = DeterministicBinder().bind(txt_req, txt_sk), None
    assert b_res.success and b_res.bound_params["query"] == "STATUS=OK"
    b_val = compat.check_bound(txt_req, txt_sk, b_res.bound_params)
    assert b_val.valid

    # Verify csv_sort_top_k generalizes across k=2 -> k=3 cleanly
    topk_sk = next(s for s in store.list_active_skills() if s.signature.operation_family == "csv_sort_top_k")
    topk_req = by_id["p5_dev_param_topk_3"].to_public_task_request(fix_dir)
    tk_res = DeterministicBinder().bind(topk_req, topk_sk)
    assert tk_res.success and tk_res.bound_params["k"] == 3 and tk_res.bound_params["sort_by"] == "cpu_pct"
    assert compat.check_bound(topk_req, topk_sk, tk_res.bound_params).valid


def test_all_seven_baselines_isolation_and_ledger_comparison(tmp_path: Path) -> None:
    bm_dir = tmp_path / "p5_bm"
    acq_path, _, _, _, dev_t, _ = create_phase5_dev_benchmark(bm_dir)

    # Create a focused 6-task subset JSONL covering exact hit, param hit, trap, txt '=', inv, ambig
    keep_ids = {
        "p5_dev_exact_csv_sum",
        "p5_dev_param_sum_hours",
        "p5_dev_trap_mean_all",
        "p5_dev_para_txt_eq",
        "p5_dev_inv_col",
        "p5_dev_ambig_col",
    }
    sub_path = bm_dir / "sub_dev.jsonl"
    sub_tasks = [t for t in dev_t if t.task_id in keep_ids]
    sub_path.write_text("\n".join(t.model_dump_json() for t in sub_tasks) + "\n", encoding="utf-8")

    prov = MockInferenceProvider(handler=_phase5_mock_handler)
    ledger_path, acq_summary = build_acquisition_ledger(acq_path, tmp_path / "ledger", prov, "qwen3.5:4b-q4_K_M")
    derived = derive_memories_from_ledger(ledger_path, tmp_path / "derived", prov, "embeddinggemma-2:270m")

    def _run(mode: ExperimentalMode, eid: str, **extra) -> tuple[Path, list[dict]]:
        cfg = ExperimentConfig(
            experiment_id=eid,
            mode=mode,
            regime=extra.pop("regime", ExecutionRegime.FROZEN_MEMORY if mode in {ExperimentalMode.B5_STRUCTURAL, ExperimentalMode.B6_APIA_SLM} else ExecutionRegime.NONE),
            inference_origin=InferenceOrigin.MOCK,
            model_tag="qwen3.5:4b-q4_K_M",
            embedding_model_tag="embeddinggemma-2:270m",
            plan_cache_path=derived["plan_cache_db"],
            frozen_snapshot_path=derived["frozen_snapshot_path"],
            memory_db_path=str(tmp_path / f"{eid}_mem.sqlite"),
            semantic_threshold=extra.pop("semantic_threshold", 0.0),
            partition="dev",
            block_size=6,
            benchmark_path=str(sub_path),
            output_dir=str(tmp_path / "runs"),
            enable_resource_monitoring=False,
            **extra,
        )
        p = MockInferenceProvider(handler=_phase5_mock_handler)
        rd = ExperimentRunner(cfg, provider=p, repo_root=tmp_path).run(run_id=eid)
        assert audit_run_completeness(rd)["complete_and_consistent"] is True
        recs = [json.loads(ln) for ln in (rd / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines()]
        return rd, recs

    # 1. B0 never invokes LLM or embeddings
    rd_b0, recs_b0 = _run(ExperimentalMode.B0_DETERMINISTIC, "b0", regime=ExecutionRegime.NONE)
    assert all(r["planning_calls"] == 0 and r["embedding_calls"] == 0 and r["total_model_api_calls"] == 0 for r in recs_b0)
    assert all(r["inference_origin"] == "deterministic_no_llm" for r in recs_b0)
    assert summarize_run(rd_b0)["supported_tasks_correct"] == 4

    # 2. B2-Strict & B2-Fallback never invoke embeddings; exact hit skips planning; strict miss fails explicitly
    rd_b2s, recs_b2s = _run(ExperimentalMode.B2_EXACT_STRICT, "b2s")
    assert all(r["embedding_calls"] == 0 and r["planning_calls"] == 0 for r in recs_b2s)
    b2s_map = {r["task_id"]: r for r in recs_b2s}
    assert b2s_map["p5_dev_exact_csv_sum"]["scoring"]["correct"] is True
    assert b2s_map["p5_dev_param_sum_hours"]["terminal_status"] == TerminalStatus.FAILED_CACHE_MISS.value

    rd_b2f, recs_b2f = _run(ExperimentalMode.B2_EXACT_FALLBACK, "b2f")
    b2f_map = {r["task_id"]: r for r in recs_b2f}
    assert b2f_map["p5_dev_exact_csv_sum"]["planning_calls"] == 0
    assert b2f_map["p5_dev_param_sum_hours"]["fallback_triggered"] is True and b2f_map["p5_dev_param_sum_hours"]["planning_calls"] == 1

    # 3. B3-Strict & B3-Fallback invoke embeddings; B4 always calls planner using retrieved examples
    rd_b3s, recs_b3s = _run(ExperimentalMode.B3_SEMANTIC_STRICT, "b3s")
    assert all(r["embedding_calls"] == 1 and r["planning_calls"] == 0 for r in recs_b3s)
    rd_b3f, recs_b3f = _run(ExperimentalMode.B3_SEMANTIC_FALLBACK, "b3f")
    assert all(r["embedding_calls"] == 1 for r in recs_b3f)

    rd_b4, recs_b4 = _run(ExperimentalMode.B4_RAG_GUIDANCE, "b4")
    assert all(r["embedding_calls"] == 1 and r["planning_calls"] == 1 and r["retrieved_example_ids"] for r in recs_b4)

    # 4. B5 Structural NEVER invokes embeddings yet reuses SkillIR across unseen parameters cleanly!
    rd_b5, recs_b5 = _run(ExperimentalMode.B5_STRUCTURAL, "b5")
    b5_map = {r["task_id"]: r for r in recs_b5}
    assert all(r["embedding_calls"] == 0 and r["binding_calls"] == 0 for r in recs_b5)
    assert b5_map["p5_dev_param_sum_hours"]["planning_calls"] == 0 and b5_map["p5_dev_param_sum_hours"]["scoring"]["correct"] is True
    assert b5_map["p5_dev_para_txt_eq"]["planning_calls"] == 0 and b5_map["p5_dev_para_txt_eq"]["scoring"]["correct"] is True
    assert b5_map["p5_dev_trap_mean_all"]["fallback_triggered"] is True  # metric sum!=mean blocked structurally!

    # 5. B6 Hybrid & Comparative Export
    rd_b6, recs_b6 = _run(ExperimentalMode.B6_APIA_SLM, "b6", binding_mode=BindingMode.HYBRID)
    b6_map = {r["task_id"]: r for r in recs_b6}
    assert b6_map["p5_dev_param_sum_hours"]["planning_calls"] == 0 and b6_map["p5_dev_param_sum_hours"]["scoring"]["correct"] is True

    # 6. B6 Online lifecycle audit distinguishes unique skills vs reuse events
    rd_onl, _ = _run(ExperimentalMode.B6_APIA_SLM, "b6_onl", regime=ExecutionRegime.ONLINE_ACQUISITION, repetitions=2)
    lc = audit_online_lifecycle(rd_onl, skill_db_path=tmp_path / "b6_onl_mem.sqlite")
    assert lc["reuse_events"] >= lc["distinct_reused_skills"] >= 1
    assert lc["db_unique_verified_skills"] == lc["acquired_candidates_admitted"]

    cmp_csv, cmp_json = export_comparative_table(
        [rd_b0, rd_b2s, rd_b2f, rd_b3s, rd_b3f, rd_b4, rd_b5, rd_b6],
        tmp_path / "cmp",
        acquisition_cost=acq_summary,
    )
    assert cmp_csv.exists() and cmp_json.exists()
