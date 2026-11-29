"""Canonical source trajectory ledger and fair derived-memory builder (Phase 5 Sec 13-14)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from apia.acquisition.synthesizer import SkillSynthesizer
from apia.contracts import (
    AcquisitionLedgerEntry,
    ExecutionOutcome,
    ExecutionPlan,
    InferenceConfig,
    InferenceOrigin,
    MonitoringScope,
    SkillBankOrigin,
    SkillStatus,
    TerminalStatus,
    ValidationOutcome,
)
from apia.executor import DeterministicExecutor
from apia.inference import InferenceProvider
from apia.memory import ProceduralMemoryStore
from apia.monitoring import ResourceMonitor
from apia.planner import StructuredPlanner
from benchmark import load_benchmark_tasks, score_attempt


def _resolve_model_digest(provider: InferenceProvider, tag: str | None) -> str | None:
    if not tag or provider.origin != InferenceOrigin.REAL_OLLAMA:
        return None
    for e in provider.list_models(include_show=False):
        if e.name == tag:
            return e.digest
    return None


def build_acquisition_ledger(
    benchmark_path: Path,
    out_dir: Path,
    provider: InferenceProvider,
    model_tag: str,
    partition: str = "acquisition",
    num_ctx: int = 4096,
    think: bool | None = False,
    seed: int = 42,
    enable_monitoring: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Run fresh generative planning once over acquisition tasks to build a shared fair ledger."""
    bm_path = benchmark_path.resolve()
    fixtures_root = bm_path.parent / "fixtures"
    tasks = [t for t in load_benchmark_tasks(bm_path) if (not partition or t.partition == partition)]

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "ACQUISITION_LEDGER.jsonl"
    summary_path = out_dir / "ACQUISITION_SUMMARY.json"

    ex = DeterministicExecutor()
    planner = StructuredPlanner(provider, ex.validator, max_repairs=1)
    cfg = InferenceConfig(model_tag=model_tag, num_ctx=num_ctx, think=think, seed=seed)
    monitor = ResourceMonitor(sampling_interval_ms=100, enable_gpu=enable_monitoring)

    idle_w: float | None = None
    idle_valid = False
    idle_note: str | None = None
    if enable_monitoring:
        idle_w, idle_valid, idle_note = monitor.measure_verified_idle_baseline(sample_s=1.0, max_wait_s=6.0)

    entries: list[AcquisitionLedgerEntry] = []
    valid_plans = 0
    completed_execs = 0
    oracle_correct = 0
    plan_calls = 0
    repair_calls = 0
    in_toks = 0
    out_toks = 0

    blk_gross_j: float | None = None
    blk_adj_j: float | None = None
    blk_cpu_s: float | None = None

    with monitor.monitor_session(
        scope=MonitoringScope.BLOCK,
        block_id="acq_ledger",
        idle_power_w=idle_w,
        idle_baseline_valid=idle_valid,
        idle_uncertainty_note=idle_note,
        post_tail_cooldown_s=1.5 if enable_monitoring else 0.0,
    ) as blk_sess:
        for task in tasks:
            req = task.to_public_task_request(fixtures_root)
            t0 = time.perf_counter()
            if enable_monitoring:
                with monitor.monitor_session(scope=MonitoringScope.TASK, block_id="acq_ledger") as t_sess:
                    psum = planner.plan(req, cfg)
                    if psum.plan is not None:
                        outcome = ex.execute(psum.plan, req, fixtures_root)
                        val = psum.validation or ValidationOutcome(valid=True)
                    else:
                        outcome = ExecutionOutcome(
                            status=TerminalStatus.FAILED_VALIDATION,
                            failure_category=psum.failure_category,
                            error_message=psum.error_message,
                        )
                        val = psum.validation or ValidationOutcome(
                            valid=False, failure_category=psum.failure_category, message=psum.error_message or ""
                        )
                t_res = t_sess.build_measurement()
            else:
                psum = planner.plan(req, cfg)
                if psum.plan is not None:
                    outcome = ex.execute(psum.plan, req, fixtures_root)
                    val = psum.validation or ValidationOutcome(valid=True)
                else:
                    outcome = ExecutionOutcome(
                        status=TerminalStatus.FAILED_VALIDATION,
                        failure_category=psum.failure_category,
                        error_message=psum.error_message,
                    )
                    val = psum.validation or ValidationOutcome(
                        valid=False, failure_category=psum.failure_category, message=psum.error_message or ""
                    )
                t_res = None

            lat_ms = (time.perf_counter() - t0) * 1000.0
            # Offline post-hoc diagnostic score ONLY (never used for admission decisions)
            sc = score_attempt(
                task,
                outcome.status,
                outcome.output_payload,
                actual_output_type=outcome.output_type.value if outcome.output_type else None,
            )
            if val.valid:
                valid_plans += 1
            if outcome.status == TerminalStatus.COMPLETED:
                completed_execs += 1
            if sc.correct is True:
                oracle_correct += 1
            plan_calls += psum.planning_calls
            repair_calls += psum.repair_calls
            if psum.total_input_tokens is not None:
                in_toks += psum.total_input_tokens
            if psum.total_output_tokens is not None:
                out_toks += psum.total_output_tokens

            entries.append(
                AcquisitionLedgerEntry(
                    task_id=task.task_id,
                    instruction=task.instruction,
                    artifact_summary=req.artifact,
                    model_tag=model_tag,
                    model_digest=psum.model_digest,
                    initial_plan=psum.initial_plan,
                    final_plan=psum.plan,
                    execution_outcome=outcome,
                    validation_outcome=val,
                    oracle_correct=sc.correct,
                    latency_ms=lat_ms,
                    planning_calls=psum.planning_calls,
                    repair_calls=psum.repair_calls,
                    input_tokens=psum.total_input_tokens,
                    output_tokens=psum.total_output_tokens,
                    cpu_time_s=t_res.cpu.tracked_total_cpu_time_s if t_res else None,
                    ram_peak_mb=t_res.ram.system_used_peak_sampled_mb if t_res else None,
                    vram_peak_mb=t_res.vram.peak_sampled_vram_used_mb if t_res else None,
                )
            )

    blk_res = blk_sess.build_measurement()
    monitor.close()
    if enable_monitoring:
        blk_gross_j = blk_res.energy.gross_gpu_energy_j
        blk_adj_j = blk_res.energy.baseline_adjusted_gpu_energy_j
        blk_cpu_s = blk_res.cpu.tracked_total_cpu_time_s

    with ledger_path.open("w", encoding="utf-8") as f:
        for e in entries:
            f.write(e.model_dump_json() + "\n")

    summary: dict[str, Any] = {
        "ledger_path": str(ledger_path),
        "benchmark_path": str(bm_path),
        "partition": partition,
        "model_tag": model_tag,
        "model_digest": entries[0].model_digest if entries else None,
        "attempted_acquisitions": len(entries),
        "valid_source_plans": valid_plans,
        "completed_source_executions": completed_execs,
        "oracle_correct_source_executions": oracle_correct,
        "planning_calls": plan_calls,
        "repair_calls": repair_calls,
        "total_generative_calls": plan_calls + repair_calls,
        "input_tokens": in_toks,
        "output_tokens": out_toks,
        "combined_tokens": in_toks + out_toks,
        "total_latency_ms": round(sum(e.latency_ms for e in entries), 3),
        "tracked_cpu_time_s": blk_cpu_s,
        "block_gross_gpu_energy_j": blk_gross_j,
        "block_baseline_adjusted_gpu_energy_j": blk_adj_j,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return ledger_path, summary


def load_acquisition_ledger(ledger_path: Path) -> list[AcquisitionLedgerEntry]:
    return [
        AcquisitionLedgerEntry.model_validate_json(ln)
        for ln in ledger_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def derive_memories_from_ledger(
    ledger_path: Path,
    out_dir: Path,
    embedding_provider: InferenceProvider,
    embedding_model_tag: str,
    skill_bank_origin: SkillBankOrigin = SkillBankOrigin.NATIVE,
    embedding_model_digest: str | None = None,
) -> dict[str, Any]:
    """Build PlanCacheStore (B2/B3/B4) AND Verified Skill Snapshot (B5/B6) from the identical ledger."""
    from apia.baselines.plan_cache_store import PlanCacheStore
    from apia.contracts import TaskRequest

    entries = load_acquisition_ledger(ledger_path)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plan_cache_db = out_dir / "plan_cache.sqlite"
    skills_db = out_dir / "skills.sqlite"
    snapshot_path = out_dir / "frozen_snapshot.json"
    for p in (plan_cache_db, skills_db):
        for sfx in ("", "-wal", "-shm"):
            fp = Path(f"{p}{sfx}")
            if fp.exists():
                fp.unlink()

    emb_digest = embedding_model_digest or _resolve_model_digest(embedding_provider, embedding_model_tag)
    cache_store = PlanCacheStore(plan_cache_db)
    skill_store = ProceduralMemoryStore(skills_db, frozen=False)
    ex = DeterministicExecutor()
    from apia.verification import SkillVerifier

    synth = SkillSynthesizer(ex.validator)
    verifier = SkillVerifier(ex)

    cache_entries_admitted = 0
    cache_emb_calls = 0
    cache_emb_tokens = 0
    skill_candidates = 0
    skills_admitted = 0
    skills_rejected = 0
    skill_duplicates = 0
    skill_emb_calls = 0
    skill_emb_tokens = 0
    probe_total = 0
    meta_total = 0

    t0 = time.perf_counter()
    for e in entries:
        plan: ExecutionPlan | None = e.final_plan
        if plan is None or plan.action != "execute" or e.execution_outcome.status != TerminalStatus.COMPLETED:
            skill_store.record_acquisition_attempt(
                attempt_key=f"ledger_{e.task_id}",
                source_run_id="ledger",
                task_id=e.task_id,
                model_tag=e.model_tag,
                outcome="ineligible_source_trajectory",
                reason=e.execution_outcome.error_message or e.execution_outcome.failure_category.value,
            )
            continue

        # 1. Populate PlanCacheStore for B2 (exact), B3 (semantic), B4 (RAG) from identical trajectory
        entry_id = f"pc_{e.task_id}"
        cache_store.save_entry(
            entry_id=entry_id,
            task_id=e.task_id,
            instruction=e.instruction,
            artifact_kind=e.artifact_summary.kind,
            artifact_summary=e.artifact_summary,
            plan=plan,
            source_model_tag=e.model_tag,
            source_model_digest=e.model_digest,
        )
        cache_entries_admitted += 1
        emb = embedding_provider.embed(embedding_model_tag, e.instruction)
        cache_emb_calls += 1
        if emb.input_tokens:
            cache_emb_tokens += emb.input_tokens
        if emb.success and emb.embedding:
            d_eff = emb_digest or emb.model_digest or "unknown"
            cache_store.save_embedding(entry_id, embedding_model_tag, d_eff, emb.embedding)

        # 2. Synthesize & verify generalized SkillIR for B5 / B6 from identical trajectory
        req = TaskRequest(task_id=e.task_id, instruction=e.instruction, artifact=e.artifact_summary)
        cand, syn_msg = synth.synthesize(
            request=req,
            plan=plan,
            outcome=e.execution_outcome,
            source_model_tag=e.model_tag,
            source_model_digest=e.model_digest,
            source_run_id="ledger",
            source_regime=skill_bank_origin,
        )
        if cand is None:
            skills_rejected += 1
            skill_store.record_acquisition_attempt(
                attempt_key=f"ledger_{e.task_id}",
                source_run_id="ledger",
                task_id=e.task_id,
                model_tag=e.model_tag,
                outcome="synthesis_rejected",
                reason=syn_msg,
            )
            continue

        skill_candidates += 1
        checked, ev = verifier.verify_and_admit(cand)
        probe_total += int(ev.get("probes_passed", 0)) + int(ev.get("probes_failed", 0))
        meta_total += int(ev.get("metamorphic_passed", 0)) + int(ev.get("metamorphic_failed", 0))
        stored, is_dup = skill_store.save_skill(checked)
        if stored.status == SkillStatus.VERIFIED:
            if is_dup:
                skill_duplicates += 1
            else:
                skills_admitted += 1
                sk_emb = embedding_provider.embed(embedding_model_tag, stored.canonical_instruction)
                skill_emb_calls += 1
                if sk_emb.input_tokens:
                    skill_emb_tokens += sk_emb.input_tokens
                if sk_emb.success and sk_emb.embedding:
                    d_eff = emb_digest or sk_emb.model_digest or "unknown"
                    skill_store.save_embedding(stored.skill_id, stored.version, embedding_model_tag, d_eff, sk_emb.embedding)
        else:
            skills_rejected += 1

        skill_store.record_acquisition_attempt(
            attempt_key=f"ledger_{e.task_id}",
            source_run_id="ledger",
            task_id=e.task_id,
            model_tag=e.model_tag,
            outcome="duplicate_existing" if is_dup else ("admitted" if stored.status == SkillStatus.VERIFIED else "rejected"),
            reason=ev.get("rejection_reason", "verified"),
            skill_id=stored.skill_id,
            skill_version=stored.version,
            probes_passed=int(ev.get("probes_passed", 0)),
            probes_failed=int(ev.get("probes_failed", 0)),
            metamorphic_passed=int(ev.get("metamorphic_passed", 0)),
            metamorphic_failed=int(ev.get("metamorphic_failed", 0)),
        )

    snap = skill_store.export_frozen_snapshot(snapshot_path)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    manifest = {
        "ledger_path": str(ledger_path),
        "plan_cache_db": str(plan_cache_db),
        "skills_db": str(skills_db),
        "frozen_snapshot_path": str(snapshot_path),
        "frozen_snapshot_sha256": snap["snapshot_sha256"],
        "skill_bank_origin": skill_bank_origin.value,
        "embedding_model_tag": embedding_model_tag,
        "embedding_model_digest": emb_digest,
        "plan_cache_entries": cache_entries_admitted,
        "plan_cache_storage": cache_store.storage_metrics(),
        "skill_candidates_synthesized": skill_candidates,
        "skills_admitted": skills_admitted,
        "skills_rejected": skills_rejected,
        "skill_duplicates": skill_duplicates,
        "unique_verified_skills": len(skill_store.list_active_skills()),
        "covered_operation_families": sorted({s.signature.operation_family for s in skill_store.list_active_skills()}),
        "skills_storage": skill_store.storage_metrics(),
        "architecture_specific_derivation_costs": {
            "b2_exact": {
                "cache_entries": cache_entries_admitted,
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "note": "Normalized exact instruction lookup; zero embeddings required",
            },
            "b3_semantic": {
                "cache_entries": cache_entries_admitted,
                "embedding_calls": cache_emb_calls,
                "embedding_tokens": cache_emb_tokens if cache_emb_tokens else None,
            },
            "b4_rag": {
                "cache_entries": cache_entries_admitted,
                "embedding_calls": cache_emb_calls,
                "embedding_tokens": cache_emb_tokens if cache_emb_tokens else None,
            },
            "b5_structural": {
                "verified_skills": len(skill_store.list_active_skills()),
                "verification_probes_executed": probe_total,
                "metamorphic_checks_executed": meta_total,
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "note": "Structural procedural bank only; zero embeddings required",
            },
            "b6_apia_slm": {
                "verified_skills": len(skill_store.list_active_skills()),
                "verification_probes_executed": probe_total,
                "metamorphic_checks_executed": meta_total,
                "embedding_calls": skill_emb_calls,
                "embedding_tokens": skill_emb_tokens if skill_emb_tokens else None,
            },
        },
        "derivation_costs": {
            "cache_embedding_calls": cache_emb_calls,
            "cache_embedding_tokens": cache_emb_tokens or None,
            "skill_embedding_calls": skill_emb_calls,
            "skill_embedding_tokens": skill_emb_tokens or None,
            "verification_probes_executed": probe_total,
            "metamorphic_checks_executed": meta_total,
            "derivation_wall_ms": elapsed_ms,
        },
        "created_utc": datetime.now(UTC).isoformat(),
    }
    (out_dir / "DERIVED_MEMORIES_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
