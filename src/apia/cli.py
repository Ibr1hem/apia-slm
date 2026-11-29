"""Command-line interface for APIA-SLM experimental infrastructure."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from analysis import export_comparative_table, export_run_tables, summarize_run
from apia.acquisition import audit_skill_families, build_acquisition_ledger, derive_memories_from_ledger
from apia.binding import ParameterBinder
from apia.contracts import (
    APPROVED_EMBEDDING_MODEL,
    APPROVED_LANGUAGE_MODELS,
    BindingMode,
    ExecutionRegime,
    ExperimentConfig,
    InferenceConfig,
    InferenceOrigin,
    SkillBankOrigin,
)
from apia.executor import DeterministicExecutor
from apia.inference import InferenceProvider, MockInferenceProvider, OllamaProvider
from apia.memory import ProceduralMemoryStore
from apia.monitoring import detect_monitoring_capabilities
from apia.monitoring.calibration import run_controlled_calibration
from apia.planner import StructuredPlanner
from apia.retrieval import HierarchicalRetriever
from apia.runtime import ApiaProceduralEngine, inspect_artifact, run_preflight
from apia.verification import CompatibilityVerifier
from benchmark import (
    create_dev_pilot_benchmark,
    create_phase4_dev_benchmark,
    create_phase5_dev_benchmark,
    load_benchmark_tasks,
    validate_benchmark_integrity,
)
from experiments import (
    ExperimentRunner,
    audit_run_completeness,
    qualify_embedding_model,
    run_qualification,
    run_smoke_tests,
)


def _cmd_env(_args: argparse.Namespace) -> int:
    u = shutil.disk_usage(Path("."))
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "disk_free_gb": round(u.free / 1e9, 2),
        "disk_total_gb": round(u.total / 1e9, 2),
        "monitoring": detect_monitoring_capabilities(),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_models(_args: argparse.Namespace) -> int:
    prov = OllamaProvider()
    ok, msg = prov.health_check()
    if not ok:
        print(json.dumps({"ollama_reachable": False, "error": msg}, indent=2))
        return 1
    entries = prov.list_models(include_show=True)
    installed = {e.name for e in entries}
    required = [*list(APPROVED_LANGUAGE_MODELS), APPROVED_EMBEDDING_MODEL]
    missing = [m for m in required if m not in installed]
    residency = prov.get_residency()
    print(
        json.dumps(
            {
                "ollama_reachable": True,
                "installed_models": [e.__dict__ for e in entries],
                "missing_approved_models": missing,
                "resident_models": [r.__dict__ for r in residency],
            },
            indent=2,
        )
    )
    return 0


def _cmd_monitor_check(_args: argparse.Namespace) -> int:
    print(json.dumps(detect_monitoring_capabilities(), indent=2))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    res = run_preflight(Path("."), run_offline_tests=args.with_tests)
    print(json.dumps(res, indent=2))
    return 0 if res["complete_qualification_ready"] else 2


def _cmd_calibrate_monitor(args: argparse.Namespace) -> int:
    csv_path = run_controlled_calibration(
        Path(args.out_dir),
        repetitions=args.reps,
        include_real_inference_model=args.with_model,
    )
    print(json.dumps({"calibration_csv": str(csv_path)}, indent=2))
    return 0


def _cmd_smoke_test(args: argparse.Namespace) -> int:
    models = [args.model] if args.model else None
    out = run_smoke_tests(models=models, num_ctx=args.num_ctx)
    print((out / "SMOKE_SUMMARY.json").read_text(encoding="utf-8"))
    return 0


def _cmd_qualify(args: argparse.Namespace) -> int:
    if args.all_approved:
        models = list(APPROVED_LANGUAGE_MODELS)
    elif args.model:
        models = [args.model]
    else:
        models = None
    cfg_path = Path(args.config) if args.config else None
    qual_dir = run_qualification(models=models, config_path=cfg_path, dry_run=args.dry_run)
    print(json.dumps({"qualification_dir": str(qual_dir), "dry_run": args.dry_run}, indent=2))
    return 0


def _cmd_qualify_embedding(_args: argparse.Namespace) -> int:
    emb_dir = qualify_embedding_model()
    print((emb_dir / "EMBEDDING_SUMMARY.json").read_text(encoding="utf-8"))
    return 0


def _cmd_skills(args: argparse.Namespace) -> int:
    if args.action == "load":
        frozen = ProceduralMemoryStore.from_frozen_snapshot(Path(args.snapshot), Path(args.db))
        ok = frozen.verify_frozen_integrity(Path(args.snapshot))
        print(json.dumps({"loaded_frozen": True, "integrity_ok": ok, "verified_skills": len(frozen.list_active_skills())}, indent=2))
        return 0 if ok else 1
    store = ProceduralMemoryStore(Path(args.db))
    if args.action == "list":
        skills = store.list_skills()
        out = [
            {
                "skill_id": s.skill_id,
                "version": s.version,
                "status": s.status.value,
                "operation_signature": s.operation_signature,
                "source_model_tag": s.source_model_tag,
                "stats": store.get_stats(s.skill_id, s.version),
            }
            for s in skills
        ]
        print(json.dumps({"skills": out, "storage": store.storage_metrics()}, indent=2))
        return 0
    if args.action == "export":
        snap = store.export_frozen_snapshot(Path(args.out))
        print(json.dumps({"snapshot": str(args.out), "sha256": snap["snapshot_sha256"], "verified_skills": len(snap["skills"])}, indent=2))
        return 0
    return 1


def _resolve_emb_digest(prov: InferenceProvider, tag: str | None) -> str | None:
    if not tag or prov.origin != InferenceOrigin.REAL_OLLAMA:
        return None
    for e in prov.list_models(include_show=False):
        if e.name == tag:
            return e.digest
    return None


def _cmd_acquire(args: argparse.Namespace) -> int:
    bm_root = Path(args.bm_dir)
    acq_path, _, acq_tasks, _ = create_phase4_dev_benchmark(bm_root)
    fix_root = bm_root / "fixtures"
    store = ProceduralMemoryStore(Path(args.db))
    prov = MockInferenceProvider() if args.mock else OllamaProvider()
    ex = DeterministicExecutor()
    planner = StructuredPlanner(prov, ex.validator, max_repairs=1)
    emb_digest = _resolve_emb_digest(prov, args.embedding_model)
    engine = ApiaProceduralEngine(
        memory=store,
        provider=prov,
        executor=ex,
        planner=planner,
        embedding_model_tag=args.embedding_model,
        embedding_model_digest=emb_digest,
        regime=ExecutionRegime.ONLINE_ACQUISITION,
    )
    cfg = InferenceConfig(model_tag=args.model, num_ctx=4096, think=False)
    results = []
    for t in acq_tasks:
        req = t.to_public_task_request(fix_root)
        out, sk, meta = engine.acquire_from_fresh_run(req, fix_root, cfg, run_id="cli_acq")
        results.append(
            {
                "task_id": t.task_id,
                "exec_status": out.status.value,
                "skill_id": sk.skill_id if sk else None,
                "skill_status": meta.get("skill_status"),
            }
        )
    snap_info = None
    if args.snapshot:
        snap = store.export_frozen_snapshot(Path(args.snapshot))
        snap_info = {"path": args.snapshot, "sha256": snap["snapshot_sha256"]}
    print(json.dumps({"acquisition_path": str(acq_path), "results": results, "attempts": store.list_acquisition_attempts(), "snapshot": snap_info}, indent=2))
    return 0


def _cmd_retrieve_diag(args: argparse.Namespace) -> int:
    fpath = Path(args.file).resolve()
    art = inspect_artifact(fpath.parent, fpath.name, artifact_id="diag")
    from apia.contracts import TaskRequest

    req = TaskRequest(task_id="diag", instruction=args.instruction, artifact=art)
    store = ProceduralMemoryStore(Path(args.db))
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    prov = None if args.no_embed else OllamaProvider()
    emb_tag = None if args.no_embed else APPROVED_EMBEDDING_MODEL
    ret = HierarchicalRetriever(
        memory=store,
        compat=compat,
        provider=prov,
        embedding_model_tag=emb_tag,
        embedding_model_digest=_resolve_emb_digest(prov, emb_tag) if prov else None,
        semantic_threshold=args.threshold,
    )
    tr = ret.retrieve(req)
    print(
        json.dumps(
            {
                "route_taken": tr.route_taken,
                "embedding_calls": tr.embedding_calls,
                "embedding_skipped_reason": tr.embedding_skipped_reason,
                "stage2_survivor_count": tr.stage2_survivor_count,
                "candidates": [
                    {
                        "skill_id": c.skill.skill_id,
                        "stage": c.stage,
                        "semantic_score": c.semantic_score,
                        "reason": c.structural_reason,
                    }
                    for c in tr.candidates
                ],
            },
            indent=2,
        )
    )
    return 0


def _cmd_bind_test(args: argparse.Namespace) -> int:
    fpath = Path(args.file).resolve()
    art = inspect_artifact(fpath.parent, fpath.name, artifact_id="bind_diag")
    from apia.contracts import TaskRequest

    req = TaskRequest(task_id="bind_diag", instruction=args.instruction, artifact=art)
    store = ProceduralMemoryStore(Path(args.db))
    sk = store.get_skill(args.skill_id)
    if sk is None:
        print(json.dumps({"error": f"Skill {args.skill_id!r} not found"}))
        return 1
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    mode = BindingMode(args.mode)
    prov = None if mode == BindingMode.DETERMINISTIC else OllamaProvider()
    binder = ParameterBinder(prov, compat)
    slm_cfg = InferenceConfig(model_tag=args.model, num_ctx=4096, think=False) if prov else None
    res, val = binder.bind_and_verify(req, sk, mode, slm_config=slm_cfg)
    print(
        json.dumps(
            {
                "binding": res.model_dump(mode="json"),
                "compatibility_valid": val.valid if val else False,
                "compatibility_reason": val.message if val else res.reason,
            },
            indent=2,
        )
    )
    return 0


def _cmd_run_apia(args: argparse.Namespace) -> int:
    cfg = ExperimentRunner.load_config(Path(args.config))
    runner = ExperimentRunner(cfg)
    run_dir = runner.run()
    audit = audit_run_completeness(run_dir)
    sp, cp = export_run_tables(run_dir)
    print(json.dumps({"run_dir": str(run_dir), "audit": audit, "summary": str(sp), "csv": str(cp)}, indent=2))
    return 0 if audit["complete_and_consistent"] else 1


def _cmd_create_phase5_benchmark(args: argparse.Namespace) -> int:
    acq, dev, online, at, dt, ot = create_phase5_dev_benchmark(Path(args.out_dir))
    rep = validate_benchmark_integrity(at + dt, Path(args.out_dir) / "fixtures")
    print(
        json.dumps(
            {
                "acquisition_path": str(acq),
                "dev_eval_path": str(dev),
                "online_workload_path": str(online),
                "counts": {"acquisition": len(at), "dev_eval": len(dt), "online": len(ot)},
                "integrity_passed": rep.passed,
                "errors": rep.errors,
            },
            indent=2,
        )
    )
    return 0 if rep.passed else 1


def _cmd_build_ledger(args: argparse.Namespace) -> int:
    prov = MockInferenceProvider() if args.mock else OllamaProvider()
    lpath, summary = build_acquisition_ledger(
        benchmark_path=Path(args.benchmark),
        out_dir=Path(args.out_dir),
        provider=prov,
        model_tag=args.model,
        partition=args.partition,
        enable_monitoring=args.monitor,
    )
    print(json.dumps({"ledger_path": str(lpath), "summary": summary}, indent=2))
    return 0


def _cmd_derive_memories(args: argparse.Namespace) -> int:
    prov = MockInferenceProvider() if args.mock else OllamaProvider()
    manifest = derive_memories_from_ledger(
        ledger_path=Path(args.ledger),
        out_dir=Path(args.out_dir),
        embedding_provider=prov,
        embedding_model_tag=args.embedding_model,
        skill_bank_origin=SkillBankOrigin(args.origin),
    )
    print(json.dumps(manifest, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    acq = json.loads(Path(args.acq_summary).read_text(encoding="utf-8")) if args.acq_summary else None
    cp, jp = export_comparative_table([Path(r) for r in args.runs], Path(args.out_dir), acquisition_cost=acq)
    print(json.dumps({"comparative_csv": str(cp), "comparative_json": str(jp)}, indent=2))
    return 0


def _cmd_audit_calls(args: argparse.Namespace) -> int:
    summary = summarize_run(Path(args.run_dir), skill_db_path=Path(args.db) if args.db else None)
    print(json.dumps({"calls": summary["calls"], "tokens": summary["tokens"], "lifecycle": summary["lifecycle"]}, indent=2))
    return 0


def _cmd_family_audit(_args: argparse.Namespace) -> int:
    print(json.dumps({"skill_families": audit_skill_families()}, indent=2))
    return 0


def _cmd_pilot_mock(args: argparse.Namespace) -> int:
    pilot_root = Path(args.pilot_dir)
    manifest_path, _ = create_dev_pilot_benchmark(pilot_root)
    cfg = ExperimentRunner.load_config(Path(args.config))
    cfg.benchmark_path = str(manifest_path)
    runner = ExperimentRunner(cfg)
    run_dir = runner.run()
    audit = audit_run_completeness(run_dir)
    summary_path, csv_path = export_run_tables(run_dir)
    summary = summarize_run(run_dir)
    print(
        json.dumps(
            {
                "run_dir": str(run_dir),
                "audit": audit,
                "summary_path": str(summary_path),
                "csv_path": str(csv_path),
                "summary": summary,
            },
            indent=2,
        )
    )
    return 0 if audit["complete_and_consistent"] else 1


def _cmd_validate_benchmark(args: argparse.Namespace) -> int:
    bm_path = Path(args.benchmark)
    tasks = load_benchmark_tasks(bm_path)
    report = validate_benchmark_integrity(tasks, bm_path.parent / "fixtures")
    print(
        json.dumps(
            {"passed": report.passed, "task_count": report.task_count, "errors": report.errors},
            indent=2,
        )
    )
    return 0 if report.passed else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    res = audit_run_completeness(Path(args.run_dir))
    print(json.dumps(res, indent=2))
    return 0 if res["complete_and_consistent"] else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    manifest_data = json.loads((run_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    cfg = ExperimentConfig.model_validate(manifest_data["config"])
    runner = ExperimentRunner(cfg)
    runner.resume(run_dir)
    audit = audit_run_completeness(run_dir)
    print(json.dumps(audit, indent=2))
    return 0 if audit["complete_and_consistent"] else 1


def _cmd_export(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    sp, cp = export_run_tables(run_dir, Path(args.out_dir) if args.out_dir else None)
    print(json.dumps({"summary_json": str(sp), "attempts_csv": str(cp)}, indent=2))
    return 0


def _cmd_test(_args: argparse.Namespace) -> int:
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q"], check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="apia", description="APIA-SLM experimental CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("env", help="Inspect environment and monitoring capabilities").set_defaults(func=_cmd_env)
    sub.add_parser("models", help="Inspect local Ollama approved models and residency").set_defaults(func=_cmd_models)
    sub.add_parser("monitor-check", help="Check CPU/RAM/GPU/NVML/disk monitoring sensors").set_defaults(func=_cmd_monitor_check)

    pf = sub.add_parser("preflight", help="Check multi-gate readiness for real-model execution")
    pf.add_argument("--with-tests", action="store_true")
    pf.set_defaults(func=_cmd_preflight)

    cm = sub.add_parser("calibrate-monitor", help="Run controlled monitoring overhead calibration")
    cm.add_argument("--out-dir", default="runs/calibration")
    cm.add_argument("--reps", type=int, default=2)
    cm.add_argument("--with-model", default=None, help="Optional approved model for real-inference calibration block")
    cm.set_defaults(func=_cmd_calibrate_monitor)

    st = sub.add_parser("smoke-test", help="Run small 6-task real-model smoke tests")
    st.add_argument("--model", default=None)
    st.add_argument("--num-ctx", type=int, default=4096)
    st.set_defaults(func=_cmd_smoke_test)

    ql = sub.add_parser("qualify", help="Run or dry-run the 120-task qualification benchmark")
    ql.add_argument("--config", default=None)
    ql.add_argument("--model", default=None)
    ql.add_argument("--all-approved", action="store_true")
    ql.add_argument("--dry-run", action="store_true")
    ql.set_defaults(func=_cmd_qualify)

    sub.add_parser("qualify-embedding", help="Qualify approved embedding model independently").set_defaults(
        func=_cmd_qualify_embedding
    )

    # Phase 4 procedural memory & APIA-SLM commands
    sk = sub.add_parser("skills", help="Inspect, export, or load procedural skill memory")
    sk.add_argument("action", choices=["list", "export", "load"])
    sk.add_argument("--db", required=True)
    sk.add_argument("--out", default="runs/snapshot.json")
    sk.add_argument("--snapshot", default="runs/snapshot.json")
    sk.set_defaults(func=_cmd_skills)

    acq = sub.add_parser("acquire", help="Acquire and verify skills on Phase 4 acquisition tasks")
    acq.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    acq.add_argument("--embedding-model", default=APPROVED_EMBEDDING_MODEL)
    acq.add_argument("--db", default="runs/phase4_acq/skills.sqlite")
    acq.add_argument("--bm-dir", default="runs/phase4_dev_benchmark")
    acq.add_argument("--snapshot", default=None)
    acq.add_argument("--mock", action="store_true")
    acq.set_defaults(func=_cmd_acquire)

    rd = sub.add_parser("retrieve-diag", help="Run hierarchical retrieval diagnostics on a task")
    rd.add_argument("--db", required=True)
    rd.add_argument("--instruction", required=True)
    rd.add_argument("--file", required=True)
    rd.add_argument("--threshold", type=float, default=0.70)
    rd.add_argument("--no-embed", action="store_true")
    rd.set_defaults(func=_cmd_retrieve_diag)

    bt = sub.add_parser("bind-test", help="Test deterministic, SLM, or hybrid parameter binding")
    bt.add_argument("--db", required=True)
    bt.add_argument("--skill-id", required=True)
    bt.add_argument("--instruction", required=True)
    bt.add_argument("--file", required=True)
    bt.add_argument("--mode", choices=["deterministic", "slm_assisted", "hybrid"], default="deterministic")
    bt.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    bt.set_defaults(func=_cmd_bind_test)

    ra = sub.add_parser("run-apia", help="Execute a B6 APIA-SLM or baseline config")
    ra.add_argument("--config", required=True)
    ra.set_defaults(func=_cmd_run_apia)

    rb = sub.add_parser("run-baseline", help="Execute any configured experimental mode (B0-B6)")
    rb.add_argument("--config", required=True)
    rb.set_defaults(func=_cmd_run_apia)

    p5b = sub.add_parser("create-phase5-benchmark", help="Materialize and validate Phase 5 dev benchmark")
    p5b.add_argument("--out-dir", default="runs/phase5_dev/benchmark")
    p5b.set_defaults(func=_cmd_create_phase5_benchmark)

    bl = sub.add_parser("build-ledger", help="Build canonical acquisition trajectory ledger")
    bl.add_argument("--benchmark", required=True)
    bl.add_argument("--out-dir", required=True)
    bl.add_argument("--model", default="qwen3.5:4b-q4_K_M")
    bl.add_argument("--partition", default="acquisition")
    bl.add_argument("--monitor", action="store_true")
    bl.add_argument("--mock", action="store_true")
    bl.set_defaults(func=_cmd_build_ledger)

    dm = sub.add_parser("derive-memories", help="Derive plan cache and verified skill bank from ledger")
    dm.add_argument("--ledger", required=True)
    dm.add_argument("--out-dir", required=True)
    dm.add_argument("--embedding-model", default=APPROVED_EMBEDDING_MODEL)
    dm.add_argument("--origin", choices=["native", "shared_reference"], default="native")
    dm.add_argument("--mock", action="store_true")
    dm.set_defaults(func=_cmd_derive_memories)

    cp_cmd = sub.add_parser("compare", help="Export comparative tables across baseline runs")
    cp_cmd.add_argument("--runs", nargs="+", required=True)
    cp_cmd.add_argument("--out-dir", required=True)
    cp_cmd.add_argument("--acq-summary", default=None)
    cp_cmd.set_defaults(func=_cmd_compare)

    ac_cmd = sub.add_parser("audit-calls", help="Audit inference calls, tokens, and online lifecycle")
    ac_cmd.add_argument("--run-dir", required=True)
    ac_cmd.add_argument("--db", default=None)
    ac_cmd.set_defaults(func=_cmd_audit_calls)

    sub.add_parser("family-audit", help="Export explicit skill-family generalization audit").set_defaults(
        func=_cmd_family_audit
    )

    sub.add_parser("test", help="Run automated pytest suite").set_defaults(func=_cmd_test)

    pm = sub.add_parser("pilot-mock", help="Run dev-only pilot using MockInferenceProvider")
    pm.add_argument("--config", default="configs/dev_pilot_b1_mock.yaml")
    pm.add_argument("--pilot-dir", default="runs/dev_pilot_benchmark")
    pm.set_defaults(func=_cmd_pilot_mock)

    vb = sub.add_parser("validate-benchmark", help="Validate benchmark partition isolation and discriminative fixtures")
    vb.add_argument("benchmark", help="Path to benchmark JSONL file")
    vb.set_defaults(func=_cmd_validate_benchmark)

    au = sub.add_parser("audit", help="Audit run completeness and checkpoint consistency")
    au.add_argument("run_dir", help="Path to run output directory")
    au.set_defaults(func=_cmd_audit)

    rs = sub.add_parser("resume", help="Resume an interrupted experiment idempotently")
    rs.add_argument("run_dir", help="Path to interrupted run directory")
    rs.set_defaults(func=_cmd_resume)

    ex = sub.add_parser("export", help="Export technical SUMMARY.json and ATTEMPTS.csv")
    ex.add_argument("run_dir", help="Path to run output directory")
    ex.add_argument("--out-dir", default=None)
    ex.set_defaults(func=_cmd_export)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
