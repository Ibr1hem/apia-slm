"""Extended Phase 5 technical summary metrics, resource aggregation, lifecycle audit, and comparison exports."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from apia.contracts import AttemptRecord, TerminalStatus


def load_attempt_records(jsonl_path: Path) -> list[AttemptRecord]:
    """Load raw immutable AttemptRecord entries from RAW_RUNS.jsonl."""
    records: list[AttemptRecord] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(AttemptRecord.model_validate_json(line))
    return records


def load_block_resources(blocks_path: Path) -> list[dict[str, Any]]:
    if not blocks_path.exists():
        return []
    return [
        json.loads(line)
        for line in blocks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _percentile_summary(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "median": None, "p25": None, "p75": None, "p95": None}
    arr = np.asarray(vals, dtype=float)
    return {
        "n": int(arr.size),
        "median": float(np.percentile(arr, 50)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
    }


def _safe_ratio(numerator: float | None, denominator: int | float) -> tuple[float | None, str | None]:
    if numerator is None:
        return None, "missing_numerator"
    if denominator <= 0:
        return None, "zero_denominator"
    return float(numerator) / float(denominator), None


def audit_online_lifecycle(run_dir: Path, skill_db_path: Path | None = None) -> dict[str, Any]:
    """Reconcile online acquisition candidates, admitted/rejected skills, reuse events, and routing breakdown."""
    records = load_attempt_records(run_dir / "RAW_RUNS.jsonl")
    direct_exec = 0
    slm_exec = 0
    fb_count = 0
    fresh_or_precheck = 0
    reused_ids: Counter[str] = Counter()
    supported_reuse = 0
    supported_fb = 0
    supported_other = 0
    acq_admitted = 0
    acq_rejected = 0
    acq_dup = 0
    acq_synth_rej = 0

    for r in records:
        is_reuse_candidate = bool(
            r.selected_skill_id or r.retrieval_route.startswith(("b2_exact_hit", "b3_semantic_hit"))
        )
        if r.fallback_triggered:
            fb_count += 1
        elif is_reuse_candidate:
            if r.selected_skill_id:
                reused_ids[r.selected_skill_id] += 1
            if r.binding_calls > 0 or r.binding_method in {"slm_assisted"}:
                slm_exec += 1
            else:
                direct_exec += 1
        else:
            fresh_or_precheck += 1

        if r.scoring.correct is not None:
            if r.fallback_triggered:
                supported_fb += 1
            elif is_reuse_candidate:
                supported_reuse += 1
            else:
                supported_other += 1

        for ev in r.architecture_events:
            if ev.get("event") == "skill_admitted":
                if ev.get("duplicate"):
                    acq_dup += 1
                else:
                    acq_admitted += 1
            elif ev.get("event") == "skill_rejected":
                acq_rejected += 1
            elif ev.get("event") == "acquisition_rejected":
                acq_synth_rej += 1

    db_summary: dict[str, Any] = {}
    if skill_db_path and skill_db_path.exists():
        conn = sqlite3.connect(skill_db_path)
        try:
            tot = conn.execute("SELECT COUNT(*) FROM skills").fetchone()[0]
            ver = conn.execute("SELECT COUNT(*) FROM skills WHERE status='verified'").fetchone()[0]
            rej = conn.execute("SELECT COUNT(*) FROM skills WHERE status='rejected'").fetchone()[0]
            quar = conn.execute("SELECT COUNT(*) FROM skills WHERE status='quarantined'").fetchone()[0]
            stats_sum = conn.execute("SELECT COALESCE(SUM(usage_count), 0), COALESCE(SUM(success_count), 0) FROM skill_stats").fetchone()
            db_summary = {
                "db_total_skills": int(tot),
                "db_unique_verified_skills": int(ver),
                "db_rejected_skills": int(rej),
                "db_quarantined_skills": int(quar),
                "db_recorded_usage_events": int(stats_sum[0]),
                "db_recorded_success_events": int(stats_sum[1]),
            }
        finally:
            conn.close()

    part_sum = direct_exec + slm_exec + fb_count + fresh_or_precheck
    supp_sum = supported_reuse + supported_fb + supported_other
    return {
        "total_attempts": len(records),
        "acquired_candidates_admitted": acq_admitted,
        "acquired_candidates_duplicate": acq_dup,
        "acquired_candidates_rejected_verification": acq_rejected,
        "acquired_candidates_rejected_synthesis": acq_synth_rej,
        "reuse_events": sum(reused_ids.values()),
        "distinct_reused_skills": len(reused_ids),
        "reuse_counts_by_skill": dict(reused_ids),
        "direct_deterministic_executions": direct_exec,
        "slm_assisted_reuse_executions": slm_exec,
        "fresh_planning_fallbacks": fb_count,
        "fresh_or_precheck_without_reuse": fresh_or_precheck,
        "attempt_partition_reconciled": part_sum == len(records),
        "supported_partition": {
            "reuse_executed": supported_reuse,
            "fresh_planning_fallback": supported_fb,
            "fresh_or_miss_or_precheck": supported_other,
            "supported_total": supp_sum,
        },
        **db_summary,
    }


def _rate_entry(numerator: int, denominator: int, population: str) -> dict[str, Any]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": (float(numerator) / float(denominator)) if denominator > 0 else None,
        "population": population,
    }


def summarize_run(
    run_dir: Path,
    acquisition_cost: dict[str, Any] | None = None,
    skill_db_path: Path | None = None,
) -> dict[str, Any]:
    """Compute comprehensive technical summary metrics from raw JSONL and block telemetry."""
    records = load_attempt_records(run_dir / "RAW_RUNS.jsonl")
    blocks = load_block_resources(run_dir / "BLOCK_RESOURCES.jsonl")

    total = len(records)
    origins = sorted({r.inference_origin.value for r in records})
    completed = sum(1 for r in records if r.terminal_status == TerminalStatus.COMPLETED)

    pos_records = [r for r in records if r.scoring.correct is not None]
    pos_correct = sum(1 for r in pos_records if r.scoring.correct is True)
    pos_incorrect = sum(1 for r in pos_records if r.scoring.correct is False)
    false_rejection = sum(
        1
        for r in pos_records
        if r.terminal_status in {TerminalStatus.REJECTED_APPROPRIATELY, TerminalStatus.CLARIFIED}
    )

    rej_records = [r for r in records if r.scoring.appropriate_rejection is not None]
    invalid_records = [
        r for r in rej_records
        if "unsupported" not in (r.task_family or "").lower() and "unsupported" not in (r.task_category or "").lower()
    ]
    unsupported_records = [
        r for r in rej_records
        if "unsupported" in (r.task_family or "").lower() or "unsupported" in (r.task_category or "").lower()
    ]
    rej_ok = sum(1 for r in rej_records if r.scoring.appropriate_rejection is True)
    rej_false_accept = sum(1 for r in rej_records if r.terminal_status == TerminalStatus.COMPLETED)
    invalid_false_accept = sum(1 for r in invalid_records if r.terminal_status == TerminalStatus.COMPLETED)
    unsupported_false_accept = sum(1 for r in unsupported_records if r.terminal_status == TerminalStatus.COMPLETED)

    clar_records = [r for r in records if r.scoring.appropriate_clarification is not None]
    clar_ok = sum(1 for r in clar_records if r.scoring.appropriate_clarification is True)
    clar_false_accept = sum(1 for r in clar_records if r.terminal_status == TerminalStatus.COMPLETED)
    incorrect_clarification = sum(
        1
        for r in records
        if r.scoring.appropriate_clarification is None and r.terminal_status == TerminalStatus.CLARIFIED
    )

    failure_dist = dict(Counter(r.failure_category.value for r in records if r.failure_category.value != "none"))
    status_dist = dict(Counter(r.terminal_status.value for r in records))

    # Reuse & cache accounting (over supported tasks cleanly)
    cache_hit_records = [r for r in records if r.cache_hit is not None]
    cache_hits = sum(1 for r in cache_hit_records if r.cache_hit is True)
    skill_selected_pos = [r for r in pos_records if r.selected_skill_id is not None and not r.fallback_triggered]
    skill_selected_correct = [r for r in skill_selected_pos if r.scoring.correct is True]
    direct_exec_pos = [
        r for r in pos_records
        if (r.selected_skill_id is not None or r.retrieval_route.startswith(("b2_exact_hit", "b3_semantic_hit")))
        and not r.fallback_triggered
        and r.binding_calls == 0
    ]
    slm_exec_pos = [
        r for r in pos_records
        if r.selected_skill_id is not None and not r.fallback_triggered and r.binding_calls > 0
    ]
    reuse_selected_any = [
        r for r in pos_records
        if not r.fallback_triggered and (
            r.selected_skill_id is not None or r.retrieval_route.startswith(("b2_exact_hit", "b3_semantic_hit"))
        )
    ]
    incompatible_reuse = sum(1 for r in reuse_selected_any if r.scoring.correct is False)
    incompatible_selection_n = sum(
        1 for r in pos_records
        if (
            r.compatibility_state == "verified_incompatible"
            or r.retrieval_route.endswith("incompatible")
            or (
                not r.fallback_triggered
                and (r.selected_skill_id is not None or r.retrieval_route.startswith(("b2_exact_hit", "b3_semantic_hit")))
                and r.scoring.correct is False
            )
        )
    )
    compat_rejected_pre_exec_n = sum(
        1 for r in pos_records
        if r.cache_hit is True and r.fallback_triggered and r.compatibility_state in {"insufficient_evidence", "verified_compatible"}
    )
    fallback_count = sum(1 for r in records if r.fallback_triggered)
    appropriate_fallback_n = sum(
        1 for r in records
        if r.fallback_triggered and (
            r.scoring.correct is True
            or r.scoring.appropriate_rejection is True
            or r.scoring.appropriate_clarification is True
        )
    )

    # Complete call breakdown
    plan_calls = sum(r.planning_calls for r in records)
    repair_calls = sum(r.repair_calls for r in records)
    bind_calls = sum(r.binding_calls for r in records)
    bind_repair_calls = sum(r.binding_repair_calls for r in records)
    embed_calls = sum(r.embedding_calls for r in records)
    acq_calls = sum(r.acquisition_calls for r in records)
    verif_calls = sum(r.verification_calls for r in records)
    other_calls = sum(r.other_inference_calls for r in records)
    gen_calls = sum(
        r.generative_inference_calls or (r.planning_calls + r.repair_calls + r.binding_calls + r.binding_repair_calls + r.other_inference_calls)
        for r in records
    )
    tot_api_calls = sum(
        r.total_model_api_calls or (r.planning_calls + r.repair_calls + r.binding_calls + r.binding_repair_calls + r.other_inference_calls + r.embedding_calls)
        for r in records
    )

    in_toks = [r.input_tokens_total for r in records if r.input_tokens_total is not None]
    out_toks = [r.output_tokens_total for r in records if r.output_tokens_total is not None]
    total_in_tok = 0 if gen_calls == 0 else (sum(in_toks) if in_toks else None)
    total_out_tok = 0 if gen_calls == 0 else (sum(out_toks) if out_toks else None)
    total_tok = (
        0
        if gen_calls == 0
        else ((total_in_tok + total_out_tok) if (total_in_tok is not None and total_out_tok is not None) else None)
    )

    emb_toks = [r.embedding_input_tokens for r in records if r.embedding_input_tokens is not None]
    emb_missing = any(r.embedding_calls > 0 and r.embedding_input_tokens is None for r in records)
    emb_total = 0 if embed_calls == 0 else (None if emb_missing else sum(emb_toks))
    emb_notes = sorted({r.embedding_tokens_note for r in records if r.embedding_tokens_note})
    emb_note = (
        "zero_embedding_calls"
        if embed_calls == 0
        else (";".join(emb_notes) if emb_notes else ("measured_api_embed_prompt_eval_count" if emb_total is not None else "unavailable"))
    )

    plan_tok_in = [r.initial_input_tokens for r in records if r.initial_input_tokens is not None]
    plan_tok_out = [r.initial_output_tokens for r in records if r.initial_output_tokens is not None]
    rep_tok_in = [r.repair_input_tokens for r in records if r.repair_input_tokens is not None]
    rep_tok_out = [r.repair_output_tokens for r in records if r.repair_output_tokens is not None]
    bind_tok_in = [r.binding_input_tokens for r in records if r.binding_input_tokens is not None]
    bind_tok_out = [r.binding_output_tokens for r in records if r.binding_output_tokens is not None]

    e2e_ms = [r.timings.e2e_ms for r in records]
    plan_ms = [r.timings.plan_ms for r in records if r.planning_calls > 0]
    exec_ms = [r.timings.exec_ms for r in records if r.terminal_status == TerminalStatus.COMPLETED]
    total_wall_s = sum(e2e_ms) / 1000.0

    # Complete resource aggregation (preserving None when uncollected)
    cpu_times = [r.resources.cpu.tracked_total_cpu_time_s for r in records if r.resources.cpu.tracked_total_cpu_time_s is not None]
    total_cpu_s = sum(cpu_times) if cpu_times else None
    blk_cpu_s_vals = [b["resources"]["cpu"]["tracked_total_cpu_time_s"] for b in blocks if b.get("resources", {}).get("cpu", {}).get("tracked_total_cpu_time_s") is not None]
    block_cpu_s = sum(blk_cpu_s_vals) if blk_cpu_s_vals else None

    sys_cpu_avgs = [r.resources.cpu.system_cpu_pct_avg for r in records if r.resources.cpu.system_cpu_pct_avg is not None]
    sys_cpu_peaks = [r.resources.cpu.system_cpu_pct_peak_sampled for r in records if r.resources.cpu.system_cpu_pct_peak_sampled is not None]
    proc_cpu_avgs = [r.resources.cpu.tracked_cpu_pct_avg_1core for r in records if r.resources.cpu.tracked_cpu_pct_avg_1core is not None]

    ram_baselines = [r.resources.ram.system_used_baseline_mb for r in records if r.resources.ram.system_used_baseline_mb is not None]
    ram_avgs = [r.resources.ram.system_used_avg_mb for r in records if r.resources.ram.system_used_avg_mb is not None]
    ram_peaks = [r.resources.ram.system_used_peak_sampled_mb for r in records if r.resources.ram.system_used_peak_sampled_mb is not None]
    ram_incs = [r.resources.ram.incremental_system_ram_peak_mb for r in records if r.resources.ram.incremental_system_ram_peak_mb is not None]
    ram_avail_min = [r.resources.ram.available_min_mb for r in records if r.resources.ram.available_min_mb is not None]
    swap_deltas = [r.resources.ram.swap_used_delta_mb for r in records if r.resources.ram.swap_used_delta_mb is not None]

    gpu_utils = [r.resources.gpu.gpu_util_pct_avg for r in records if r.resources.gpu.gpu_util_pct_avg is not None]
    vram_avgs = [r.resources.vram.avg_vram_used_mb for r in records if r.resources.vram.avg_vram_used_mb is not None]
    vram_peaks = [r.resources.vram.peak_sampled_vram_used_mb for r in records if r.resources.vram.peak_sampled_vram_used_mb is not None]
    mem_db_sizes = [r.resources.storage.memory_db_bytes for r in records if r.resources.storage.memory_db_bytes is not None]

    blk_gross_j = [b["resources"]["energy"]["gross_gpu_energy_j"] for b in blocks if b.get("resources", {}).get("energy", {}).get("gross_gpu_energy_j") is not None]
    blk_adj_j = [b["resources"]["energy"]["baseline_adjusted_gpu_energy_j"] for b in blocks if b.get("resources", {}).get("energy", {}).get("baseline_adjusted_gpu_energy_j") is not None]
    total_gross_j = sum(blk_gross_j) if blk_gross_j else None
    total_adj_j = sum(blk_adj_j) if blk_adj_j else None

    raw_jsonl_bytes = (run_dir / "RAW_RUNS.jsonl").stat().st_size if (run_dir / "RAW_RUNS.jsonl").exists() else None
    energy_per_correct, energy_err = _safe_ratio(total_gross_j, pos_correct)
    cpu_per_correct, cpu_err = _safe_ratio(total_cpu_s, pos_correct)
    tok_per_correct, tok_err = _safe_ratio(float(total_tok) if total_tok is not None else None, pos_correct)

    # Acquisition-amortized expenditure (explicit denominator: supported tasks correct)
    acq_amortized: dict[str, Any] = {"included": False}
    if acquisition_cost is not None:
        man_path = run_dir / "MANIFEST.json"
        mode_str = records[0].mode.value if records else ""
        if man_path.exists():
            try:
                mode_str = json.loads(man_path.read_text(encoding="utf-8")).get("config", {}).get("mode", mode_str)
            except Exception:
                pass
        arch_key = {
            "b2_exact": "b2_exact",
            "b3_semantic": "b3_semantic",
            "b4_rag": "b4_rag",
            "b5_structural": "b5_structural",
            "b6_full": "b6_apia_slm",
        }.get(mode_str, mode_str)
        arch_deriv = (acquisition_cost.get("architecture_specific_derivation_costs") or {}).get(arch_key)
        arch_emb_calls = arch_deriv.get("embedding_calls", 0) if arch_deriv else 0
        arch_emb_tokens = arch_deriv.get("embedding_tokens", 0) if arch_deriv else 0

        acq_tok = acquisition_cost.get("combined_tokens") or 0
        acq_j = acquisition_cost.get("block_gross_gpu_energy_j")
        acq_cpu = acquisition_cost.get("tracked_cpu_time_s")
        comb_tok = (total_tok + acq_tok) if total_tok is not None else None
        comb_j = (total_gross_j + acq_j) if (total_gross_j is not None and acq_j is not None) else None
        comb_cpu = (total_cpu_s + acq_cpu) if (total_cpu_s is not None and acq_cpu is not None) else None
        acq_amortized = {
            "included": True,
            "architecture_key": arch_key,
            "acquisition_tokens": acq_tok,
            "derivation_embedding_calls": arch_emb_calls,
            "derivation_embedding_tokens": arch_emb_tokens,
            "acquisition_gross_gpu_j": acq_j,
            "cumulative_tokens": comb_tok,
            "cumulative_gross_gpu_j": comb_j,
            "amortized_tokens_per_correct": _safe_ratio(comb_tok, pos_correct)[0],
            "amortized_gross_gpu_j_per_correct": _safe_ratio(comb_j, pos_correct)[0],
            "amortized_cpu_s_per_correct": _safe_ratio(comb_cpu, pos_correct)[0],
        }

    lifecycle = audit_online_lifecycle(run_dir, skill_db_path=skill_db_path)

    reliability = {
        "invalid_request_acceptance": _rate_entry(invalid_false_accept, len(invalid_records), "invalid_requests"),
        "unsupported_request_acceptance": _rate_entry(
            unsupported_false_accept, len(unsupported_records), "unsupported_requests"
        ),
        "ambiguous_request_execution": _rate_entry(clar_false_accept, len(clar_records), "ambiguous_requests"),
        "incompatible_selection": _rate_entry(incompatible_selection_n, len(pos_records), "supported_tasks"),
        "incompatible_execution": _rate_entry(incompatible_reuse, len(pos_records), "supported_tasks"),
        "incorrect_procedural_output": _rate_entry(pos_incorrect, len(pos_records), "supported_tasks"),
        "compatible_selection_rejected_pre_exec": _rate_entry(
            compat_rejected_pre_exec_n, len(pos_records), "supported_tasks"
        ),
        "false_rejection": _rate_entry(false_rejection, len(pos_records), "supported_tasks"),
        "appropriate_fallback": _rate_entry(appropriate_fallback_n, fallback_count, "fallback_attempts"),
        "successful_direct_execution": _rate_entry(
            len([r for r in direct_exec_pos if r.scoring.correct is True]), len(pos_records), "supported_tasks"
        ),
        "successful_slm_assisted_execution": _rate_entry(
            len([r for r in slm_exec_pos if r.scoring.correct is True]), len(pos_records), "supported_tasks"
        ),
    }

    return {
        "run_dir": str(run_dir),
        "inference_origins": origins,
        "contains_mock_data": "mock" in origins,
        "total_attempts": total,
        "completed_executions": completed,
        "status_distribution": status_dist,
        "failure_distribution": failure_dist,
        "supported_tasks_n": len(pos_records),
        "supported_tasks_correct": pos_correct,
        "supported_tasks_incorrect": pos_incorrect,
        "supported_task_success_rate": (pos_correct / len(pos_records)) if pos_records else None,
        "appropriate_rejection_n": len(rej_records),
        "appropriate_rejection_ok": rej_ok,
        "appropriate_clarification_n": len(clar_records),
        "appropriate_clarification_ok": clar_ok,
        "false_rejection_count": false_rejection,
        "incorrect_clarification_count": incorrect_clarification,
        "false_acceptance_count": rej_false_accept + clar_false_accept,
        "incompatible_reuse_count": incompatible_reuse,
        "cache_hit_rate": (cache_hits / len(cache_hit_records)) if cache_hit_records else None,
        "skill_selection_rate": (len(skill_selected_pos) / len(pos_records)) if pos_records else None,
        "procedural_coverage_direct": (len([r for r in direct_exec_pos if r.scoring.correct is True]) / len(pos_records)) if pos_records else None,
        "conditional_skill_correctness": (len(skill_selected_correct) / len(skill_selected_pos)) if skill_selected_pos else None,
        "direct_execution_rate": (len(direct_exec_pos) / len(pos_records)) if pos_records else None,
        "slm_assisted_execution_rate": (len(slm_exec_pos) / len(pos_records)) if pos_records else None,
        "fresh_planning_fallback_rate": (fallback_count / total) if total else None,
        "reliability": reliability,
        "lifecycle": lifecycle,
        "calls": {
            "planning": plan_calls,
            "repair": repair_calls,
            "binding": bind_calls,
            "binding_repair": bind_repair_calls,
            "embedding": embed_calls,
            "acquisition": acq_calls,
            "verification": verif_calls,
            "other": other_calls,
            "total_generative_calls": gen_calls,
            "total_model_api_calls": tot_api_calls,
        },
        "tokens": {
            "planning_input": 0 if plan_calls == 0 else (sum(plan_tok_in) if plan_tok_in else None),
            "planning_output": 0 if plan_calls == 0 else (sum(plan_tok_out) if plan_tok_out else None),
            "repair_input": 0 if repair_calls == 0 else (sum(rep_tok_in) if rep_tok_in else None),
            "repair_output": 0 if repair_calls == 0 else (sum(rep_tok_out) if rep_tok_out else None),
            "binding_input": 0 if bind_calls == 0 else (sum(bind_tok_in) if bind_tok_in else None),
            "binding_output": 0 if bind_calls == 0 else (sum(bind_tok_out) if bind_tok_out else None),
            "generative_input_total": total_in_tok,
            "generative_output_total": total_out_tok,
            "generative_combined_total": total_tok,
            "embedding_input_tokens": emb_total,
            "embedding_tokens": emb_total,
            "embedding_tokens_note": emb_note,
            "input_total": total_in_tok,
            "output_total": total_out_tok,
            "combined_total": total_tok,
        },
        "latency_ms": {
            "e2e": _percentile_summary(e2e_ms),
            "planning": _percentile_summary(plan_ms),
            "execution": _percentile_summary(exec_ms),
        },
        "throughput_correct_per_s": (pos_correct / total_wall_s) if total_wall_s > 0 else None,
        "resources": {
            "tracked_cpu_time_total_s": total_cpu_s,
            "block_tracked_cpu_time_total_s": block_cpu_s,
            "system_cpu_pct_avg": float(np.mean(sys_cpu_avgs)) if sys_cpu_avgs else None,
            "system_cpu_pct_peak": max(sys_cpu_peaks) if sys_cpu_peaks else None,
            "process_cpu_pct_avg_1core": float(np.mean(proc_cpu_avgs)) if proc_cpu_avgs else None,
            "ram_baseline_mb": float(np.mean(ram_baselines)) if ram_baselines else None,
            "ram_avg_mb": float(np.mean(ram_avgs)) if ram_avgs else None,
            "ram_peak_sampled_max_mb": max(ram_peaks) if ram_peaks else None,
            "ram_incremental_peak_max_mb": max(ram_incs) if ram_incs else None,
            "ram_available_min_mb": min(ram_avail_min) if ram_avail_min else None,
            "swap_delta_total_mb": sum(swap_deltas) if swap_deltas else None,
            "gpu_util_pct_avg": float(np.mean(gpu_utils)) if gpu_utils else None,
            "vram_avg_mb": float(np.mean(vram_avgs)) if vram_avgs else None,
            "vram_peak_sampled_max_mb": max(vram_peaks) if vram_peaks else None,
            "model_loaded_after_last": records[-1].resources.vram.model_loaded_after if records else None,
            "block_gross_gpu_energy_j": total_gross_j,
            "block_baseline_adjusted_gpu_energy_j": total_adj_j,
            "storage_memory_db_bytes": max(mem_db_sizes) if mem_db_sizes else None,
            "storage_raw_log_bytes": raw_jsonl_bytes,
        },
        "correctness_normalized_efficiency": {
            "gross_gpu_j_per_correct_task": energy_per_correct,
            "gross_gpu_j_note": energy_err,
            "cpu_s_per_correct_task": cpu_per_correct,
            "cpu_s_note": cpu_err,
            "tokens_per_correct_task": tok_per_correct,
            "tokens_note": tok_err,
        },
        "acquisition_amortized_efficiency": acq_amortized,
    }


def export_run_tables(run_dir: Path, out_dir: Path | None = None) -> tuple[Path, Path]:
    """Export technical summary JSON and per-attempt CSV from raw evidence."""
    dest = out_dir or run_dir
    dest.mkdir(parents=True, exist_ok=True)
    summary = summarize_run(run_dir)
    summary_path = dest / "SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    records = load_attempt_records(run_dir / "RAW_RUNS.jsonl")
    csv_path = dest / "ATTEMPTS.csv"
    fieldnames = [
        "attempt_id",
        "task_id",
        "task_family",
        "task_category",
        "mode",
        "inference_origin",
        "model_tag",
        "terminal_status",
        "failure_category",
        "retrieval_route",
        "selected_skill_id",
        "fallback_triggered",
        "scored",
        "correct",
        "appropriate_rejection",
        "appropriate_clarification",
        "planning_calls",
        "repair_calls",
        "binding_calls",
        "embedding_calls",
        "generative_inference_calls",
        "total_model_api_calls",
        "input_tokens_total",
        "output_tokens_total",
        "e2e_ms",
        "plan_ms",
        "exec_ms",
        "resource_block_id",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "attempt_id": r.attempt_id,
                    "task_id": r.task_id,
                    "task_family": r.task_family,
                    "task_category": r.task_category,
                    "mode": r.mode.value,
                    "inference_origin": r.inference_origin.value,
                    "model_tag": r.model_tag,
                    "terminal_status": r.terminal_status.value,
                    "failure_category": r.failure_category.value,
                    "retrieval_route": r.retrieval_route,
                    "selected_skill_id": r.selected_skill_id,
                    "fallback_triggered": r.fallback_triggered,
                    "scored": r.scoring.scored,
                    "correct": r.scoring.correct,
                    "appropriate_rejection": r.scoring.appropriate_rejection,
                    "appropriate_clarification": r.scoring.appropriate_clarification,
                    "planning_calls": r.planning_calls,
                    "repair_calls": r.repair_calls,
                    "binding_calls": r.binding_calls,
                    "embedding_calls": r.embedding_calls,
                    "generative_inference_calls": r.generative_inference_calls,
                    "total_model_api_calls": r.total_model_api_calls,
                    "input_tokens_total": r.input_tokens_total,
                    "output_tokens_total": r.output_tokens_total,
                    "e2e_ms": round(r.timings.e2e_ms, 3),
                    "plan_ms": round(r.timings.plan_ms, 3),
                    "exec_ms": round(r.timings.exec_ms, 3),
                    "resource_block_id": r.resource_block_id,
                }
            )
    return summary_path, csv_path


def export_comparative_table(
    run_dirs: list[Path],
    out_dir: Path,
    acquisition_cost: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Export unified comparative CSV + JSON across multiple baseline runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for rd in run_dirs:
        man = json.loads((rd / "MANIFEST.json").read_text(encoding="utf-8"))
        cfg = man["config"]
        uses_acq = cfg["mode"] not in {"b0_deterministic", "b1_fresh"}
        s = summarize_run(rd, acquisition_cost=(acquisition_cost if uses_acq else None))
        summaries.append({"experiment_id": man["experiment_id"], "mode": cfg["mode"], "regime": cfg["regime"], **s})
        rows.append(
            {
                "experiment_id": man["experiment_id"],
                "mode": cfg["mode"],
                "regime": cfg["regime"],
                "binding_mode": cfg.get("binding_mode"),
                "model_tag": man["model_tag"],
                "source_revision": man["source_revision"],
                "total_attempts": s["total_attempts"],
                "supported_tasks_n": s["supported_tasks_n"],
                "supported_tasks_correct": s["supported_tasks_correct"],
                "supported_success_rate": s["supported_task_success_rate"],
                "appropriate_rejection": f"{s['appropriate_rejection_ok']}/{s['appropriate_rejection_n']}",
                "appropriate_clarification": f"{s['appropriate_clarification_ok']}/{s['appropriate_clarification_n']}",
                "false_acceptance_count": s["false_acceptance_count"],
                "incompatible_reuse_count": s["incompatible_reuse_count"],
                "planning_calls": s["calls"]["planning"],
                "repair_calls": s["calls"]["repair"],
                "binding_calls": s["calls"]["binding"],
                "embedding_calls": s["calls"]["embedding"],
                "total_generative_calls": s["calls"]["total_generative_calls"],
                "total_model_api_calls": s["calls"]["total_model_api_calls"],
                "combined_tokens": s["tokens"]["combined_total"],
                "generative_combined_tokens": s["tokens"]["generative_combined_total"],
                "embedding_tokens": s["tokens"]["embedding_tokens"],
                "e2e_median_ms": s["latency_ms"]["e2e"]["median"],
                "cpu_s_total": s["resources"]["tracked_cpu_time_total_s"],
                "sys_cpu_avg_pct": s["resources"]["system_cpu_pct_avg"],
                "ram_peak_mb": s["resources"]["ram_peak_sampled_max_mb"],
                "vram_peak_mb": s["resources"]["vram_peak_sampled_max_mb"],
                "gpu_util_avg_pct": s["resources"]["gpu_util_pct_avg"],
                "gross_gpu_energy_j": s["resources"]["block_gross_gpu_energy_j"],
                "adj_gpu_energy_j": s["resources"]["block_baseline_adjusted_gpu_energy_j"],
                "gross_gpu_j_per_correct": s["correctness_normalized_efficiency"]["gross_gpu_j_per_correct_task"],
                "amortized_gpu_j_per_correct": s["acquisition_amortized_efficiency"].get("amortized_gross_gpu_j_per_correct"),
                "storage_memory_db_bytes": s["resources"]["storage_memory_db_bytes"],
            }
        )

    csv_path = out_dir / "COMPARATIVE_SUMMARY.csv"
    json_path = out_dir / "COMPARATIVE_SUMMARY.json"
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    json_path.write_text(json.dumps({"runs": summaries}, indent=2), encoding="utf-8")
    return csv_path, json_path
