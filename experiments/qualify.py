"""Phase 3 qualification runner, embedding qualification, smoke testing, and report exports."""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from analysis import load_attempt_records, load_block_resources
from apia.contracts import (
    APPROVED_EMBEDDING_MODEL,
    APPROVED_LANGUAGE_MODELS,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
    MonitoringScope,
    TerminalStatus,
)
from apia.inference import OllamaProvider
from apia.monitoring import ResourceMonitor
from apia.runtime import run_preflight
from benchmark import (
    create_qualification_benchmark,
    validate_benchmark_integrity,
)
from experiments.runner import ExperimentRunner, audit_run_completeness


def _percentile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, dtype=float), q))


def _unload_all_models(prov: OllamaProvider) -> None:
    for m in prov.get_residency():
        is_emb = "embed" in m.name.lower()
        prov.unload_model(m.name, is_embedding=is_emb)


def run_warmup_probe(
    prov: OllamaProvider,
    model_tag: str,
    num_ctx: int = 4096,
    think: bool | None = False,
    keep_alive: str = "15m",
) -> dict[str, Any]:
    """Run two small unscored warm-up requests and verify residency/config acceptance."""
    from apia.contracts import InferenceConfig, InferenceRequest
    from apia.planner import PLAN_JSON_SCHEMA

    cfg = InferenceConfig(
        model_tag=model_tag,
        temperature=0.0,
        seed=42,
        num_ctx=num_ctx,
        num_predict=128,
        think=think,
        keep_alive=keep_alive,
        timeout_seconds=120.0,
    )
    records = []
    for idx in range(2):
        resp = prov.generate(
            InferenceRequest(
                purpose="plan",
                config=cfg,
                system_prompt='Output JSON: {"action": "reject", "steps": [], "reason": "warmup"}',
                user_prompt=f"Warmup probe {idx + 1}. Return reject action JSON.",
                json_schema=PLAN_JSON_SCHEMA,
            )
        )
        records.append(
            {
                "probe": idx + 1,
                "success": resp.success,
                "client_e2e_ms": round(resp.client_e2e_ms, 2),
                "server_load_ms": round(resp.server_load_ms, 2) if resp.server_load_ms is not None else None,
                "server_total_ms": round(resp.server_total_ms, 2) if resp.server_total_ms is not None else None,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "thinking_observed": bool(resp.thinking_text),
                "unsupported_options": resp.unsupported_options,
                "error_category": resp.error_category.value,
            }
        )
    residency = [r.__dict__ for r in prov.get_residency() if r.name == model_tag]
    return {"model_tag": model_tag, "probes": records, "resident_after_warmup": residency}


def run_smoke_tests(
    models: list[str] | None = None,
    out_root: Path = Path("runs"),
    num_ctx: int = 4096,
    think: bool | None = False,
) -> Path:
    """Run a small 6-task real-model smoke test per model in an isolated directory."""
    smoke_dir = out_root / f"smoke_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    bm_dir = smoke_dir / "benchmark"
    _bm_path, tasks = create_qualification_benchmark(bm_dir)
    # Select 6 representative tasks (csv agg, group map, sort, json, txt, invalid)
    pick_ids = {"q_tab_01", "q_num_01", "q_tab_11", "q_json_17", "q_txt_01", "q_inv_01"}
    smoke_tasks = [t for t in tasks if t.task_id in pick_ids]
    smoke_bm = bm_dir / "smoke_6.jsonl"
    smoke_bm.write_text("\n".join(t.model_dump_json() for t in smoke_tasks) + "\n", encoding="utf-8")

    prov = OllamaProvider()
    target_models = models or list(APPROVED_LANGUAGE_MODELS)
    summary: dict[str, Any] = {"smoke_dir": str(smoke_dir), "models": {}}

    for m in target_models:
        _unload_all_models(prov)
        warmup = run_warmup_probe(prov, m, num_ctx=num_ctx, think=think, keep_alive="10m")
        cfg = ExperimentConfig(
            experiment_id="smoke_test",
            mode=ExperimentalMode.B1_FRESH,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=m,
            partition="qualification",
            repetitions=1,
            block_size=6,
            num_ctx=num_ctx,
            think=think,
            keep_alive="10m",
            task_timeout_s=90.0,
            benchmark_path=str(smoke_bm),
            output_dir=str(smoke_dir),
        )
        run_dir = ExperimentRunner(cfg, provider=prov).run(run_id=f"smoke_{m.replace(':', '_')}")
        recs = load_attempt_records(run_dir / "RAW_RUNS.jsonl")
        _unload_all_models(prov)
        summary["models"][m] = {
            "warmup": warmup,
            "run_dir": str(run_dir),
            "attempts": len(recs),
            "correct": sum(1 for r in recs if r.scoring.correct is True),
            "appropriate_rejection": sum(1 for r in recs if r.scoring.appropriate_rejection is True),
            "median_e2e_ms": _percentile([r.timings.e2e_ms for r in recs], 50),
            "thinking_observed_count": sum(1 for r in recs if "think=false_ignored_by_model" in r.unsupported_options),
        }

    (smoke_dir / "SMOKE_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return smoke_dir


def export_qualification_reports(qual_dir: Path, model_run_dirs: dict[str, Path], warmup_info: dict[str, Any], inventory: list[dict[str, Any]]) -> dict[str, Path]:
    """Consolidate per-model runs into all required Phase 3 machine-readable deliverables."""
    qual_dir.mkdir(parents=True, exist_ok=True)
    all_attempts_path = qual_dir / "QUALIFICATION_ATTEMPTS.jsonl"
    all_blocks_path = qual_dir / "RESOURCE_BLOCKS.jsonl"
    summary_csv = qual_dir / "QUALIFICATION_SUMMARY.csv"
    failure_csv = qual_dir / "FAILURE_BREAKDOWN.csv"
    resource_csv = qual_dir / "RESOURCE_SUMMARY.csv"
    config_report_path = qual_dir / "MODEL_CONFIGURATION_REPORT.json"
    inventory_path = qual_dir / "MODEL_INVENTORY.json"
    audit_path = qual_dir / "COMPLETENESS_AUDIT.json"

    inventory_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    summary_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    model_cfg_report: dict[str, Any] = {}
    audits: dict[str, Any] = {}

    with all_attempts_path.open("w", encoding="utf-8") as fa, all_blocks_path.open("w", encoding="utf-8") as fb:
        for model_tag, rdir in model_run_dirs.items():
            audits[model_tag] = audit_run_completeness(rdir)
            recs = load_attempt_records(rdir / "RAW_RUNS.jsonl")
            blocks = load_block_resources(rdir / "RESOURCE_BLOCKS.jsonl" if (rdir / "RESOURCE_BLOCKS.jsonl").exists() else rdir / "BLOCK_RESOURCES.jsonl")
            for r in recs:
                fa.write(r.model_dump_json() + "\n")
            for b in blocks:
                b_out = {"model_tag": model_tag, **b}
                fb.write(json.dumps(b_out) + "\n")

            n = len(recs)
            sup = [r for r in recs if r.scoring.correct is not None]
            sup_ok = sum(1 for r in sup if r.scoring.correct is True)
            multi = [r for r in sup if r.task_complexity == "multi_step"]
            multi_ok = sum(1 for r in multi if r.scoring.correct is True)
            observed_multi = sum(1 for r in sup if r.plan and len(r.plan.steps) >= 3)
            rej = [r for r in recs if r.scoring.appropriate_rejection is not None]
            rej_ok = sum(1 for r in rej if r.scoring.appropriate_rejection is True)
            clar = [r for r in recs if r.scoring.appropriate_clarification is not None]
            clar_ok = sum(1 for r in clar if r.scoring.appropriate_clarification is True)

            init_json_ok = sum(1 for r in recs if r.scoring.initial_json_valid is True)
            final_json_ok = sum(1 for r in recs if r.scoring.final_json_valid is True)
            init_plan_ok = sum(1 for r in recs if r.scoring.initial_plan_valid is True)
            final_plan_ok = sum(1 for r in recs if r.scoring.final_plan_valid is True)
            exec_ok = sum(1 for r in recs if r.terminal_status == TerminalStatus.COMPLETED)
            repair_calls = sum(r.repair_calls for r in recs)
            repair_rescued = sum(
                1
                for r in recs
                if r.repair_calls > 0 and r.scoring.initial_plan_valid is False and r.scoring.final_plan_valid is True
            )

            e2e_vals = [r.timings.e2e_ms for r in recs]
            plan_vals = [r.timings.plan_ms for r in recs if r.planning_calls > 0]
            exec_vals = [r.timings.exec_ms for r in recs if r.terminal_status == TerminalStatus.COMPLETED]
            total_wall_min = sum(e2e_vals) / 60_000.0
            in_toks = [r.input_tokens_total for r in recs if r.input_tokens_total is not None]
            out_toks = [r.output_tokens_total for r in recs if r.output_tokens_total is not None]

            summary_rows.append(
                {
                    "model_tag": model_tag,
                    "attempts": n,
                    "supported_n": len(sup),
                    "supported_correct": sup_ok,
                    "supported_accuracy": round(sup_ok / len(sup), 4) if sup else None,
                    "multistep_n": len(multi),
                    "multistep_correct": multi_ok,
                    "observed_multistep_plans": observed_multi,
                    "rejection_n": len(rej),
                    "appropriate_rejection": rej_ok,
                    "clarification_n": len(clar),
                    "appropriate_clarification": clar_ok,
                    "initial_json_valid": init_json_ok,
                    "final_json_valid": final_json_ok,
                    "initial_plan_valid": init_plan_ok,
                    "final_plan_valid": final_plan_ok,
                    "completed_executions": exec_ok,
                    "repair_calls": repair_calls,
                    "repair_rescued": repair_rescued,
                    "planning_calls": sum(r.planning_calls for r in recs),
                    "input_tokens_total": sum(in_toks) if in_toks else None,
                    "output_tokens_total": sum(out_toks) if out_toks else None,
                    "e2e_median_ms": round(_percentile(e2e_vals, 50) or 0.0, 2),
                    "e2e_p95_ms": round(_percentile(e2e_vals, 95) or 0.0, 2),
                    "plan_median_ms": round(_percentile(plan_vals, 50) or 0.0, 2) if plan_vals else None,
                    "exec_median_ms": round(_percentile(exec_vals, 50) or 0.0, 2) if exec_vals else None,
                    "correct_per_min": round(sup_ok / total_wall_min, 2) if total_wall_min > 0 else None,
                }
            )

            fc_counts = Counter(r.scoring.failure_class or "unknown" for r in recs)
            for fc, cnt in sorted(fc_counts.items()):
                failure_rows.append({"model_tag": model_tag, "failure_class": fc, "count": cnt})

            # Resource summary from block telemetry + per-attempt CPU/RAM/VRAM
            cpu_times = [r.resources.cpu.tracked_total_cpu_time_s for r in recs if r.resources.cpu.tracked_total_cpu_time_s is not None]
            sys_cpu_avgs = [r.resources.cpu.system_cpu_pct_avg for r in recs if r.resources.cpu.system_cpu_pct_avg is not None]
            ram_peaks = [r.resources.ram.system_used_peak_sampled_mb for r in recs if r.resources.ram.system_used_peak_sampled_mb is not None]
            vram_peaks = [r.resources.vram.peak_sampled_vram_used_mb for r in recs if r.resources.vram.peak_sampled_vram_used_mb is not None]
            ollama_vrams = [r.resources.vram.ollama_reported_vram_mb for r in recs if r.resources.vram.ollama_reported_vram_mb is not None]
            gpu_utils = [r.resources.gpu.gpu_util_pct_avg for r in recs if r.resources.gpu.gpu_util_pct_avg is not None]
            blk_gross = [b["resources"]["energy"]["gross_gpu_energy_j"] for b in blocks if b.get("resources", {}).get("energy", {}).get("gross_gpu_energy_j") is not None]
            blk_adj = [b["resources"]["energy"]["baseline_adjusted_gpu_energy_j"] for b in blocks if b.get("resources", {}).get("energy", {}).get("baseline_adjusted_gpu_energy_j") is not None]
            gross_j = sum(blk_gross) if blk_gross else None
            adj_j = sum(blk_adj) if blk_adj else None

            resource_rows.append(
                {
                    "model_tag": model_tag,
                    "blocks": len(blocks),
                    "tracked_cpu_time_total_s": round(sum(cpu_times), 3) if cpu_times else None,
                    "sys_cpu_avg_pct": round(sum(sys_cpu_avgs) / len(sys_cpu_avgs), 2) if sys_cpu_avgs else None,
                    "ram_peak_sampled_mb": round(max(ram_peaks), 1) if ram_peaks else None,
                    "vram_peak_sampled_mb": round(max(vram_peaks), 1) if vram_peaks else None,
                    "ollama_reported_vram_mb": round(max(ollama_vrams), 1) if ollama_vrams else None,
                    "gpu_util_avg_pct": round(sum(gpu_utils) / len(gpu_utils), 2) if gpu_utils else None,
                    "gross_gpu_energy_j": round(gross_j, 3) if gross_j is not None else None,
                    "baseline_adjusted_gpu_energy_j": round(adj_j, 3) if adj_j is not None else None,
                    "gross_j_per_correct": round(gross_j / sup_ok, 3) if (gross_j is not None and sup_ok > 0) else None,
                }
            )

            unsup = sorted({u for r in recs for u in r.unsupported_options})
            timeouts = sum(1 for r in recs if r.terminal_status == TerminalStatus.TIMEOUT)
            ctx_ovf = sum(1 for r in recs if r.scoring.failure_class == "context_overflow")
            evictions = sum(
                1
                for r in recs
                if r.resources.vram.model_loaded_before is False and r.resources.vram.model_loaded_after is True
            )
            model_cfg_report[model_tag] = {
                "warmup": warmup_info.get(model_tag),
                "unsupported_options_observed": unsup,
                "timeouts": timeouts,
                "context_overflows": ctx_ovf,
                "post_warmup_reloads_observed": evictions,
                "max_input_tokens_observed": max(in_toks) if in_toks else None,
                "max_output_tokens_observed": max(out_toks) if out_toks else None,
            }

    for path, rows in [(summary_csv, summary_rows), (failure_csv, failure_rows), (resource_csv, resource_rows)]:
        if rows:
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    config_report_path.write_text(json.dumps(model_cfg_report, indent=2), encoding="utf-8")
    audit_path.write_text(json.dumps(audits, indent=2), encoding="utf-8")

    return {
        "MODEL_INVENTORY": inventory_path,
        "QUALIFICATION_ATTEMPTS": all_attempts_path,
        "QUALIFICATION_SUMMARY": summary_csv,
        "FAILURE_BREAKDOWN": failure_csv,
        "RESOURCE_SUMMARY": resource_csv,
        "RESOURCE_BLOCKS": all_blocks_path,
        "MODEL_CONFIGURATION_REPORT": config_report_path,
        "COMPLETENESS_AUDIT": audit_path,
    }


def run_qualification(
    models: list[str] | None = None,
    config_path: Path | None = None,
    out_root: Path = Path("runs"),
    dry_run: bool = False,
) -> Path:
    """Execute or dry-run the 120-task qualification benchmark across requested models."""
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    qual_dir = out_root / f"qualification_{ts}"
    qual_dir.mkdir(parents=True, exist_ok=True)
    bm_dir = qual_dir / "benchmark"
    bm_path, tasks = create_qualification_benchmark(bm_dir)
    report = validate_benchmark_integrity(tasks, bm_dir / "fixtures")
    if not report.passed:
        raise RuntimeError(f"Qualification benchmark failed integrity check: {report.errors}")

    base_cfg = (
        ExperimentRunner.load_config(config_path)
        if config_path is not None
        else ExperimentConfig(
            experiment_id="qualification_v1",
            mode=ExperimentalMode.B1_FRESH,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=APPROVED_LANGUAGE_MODELS[0],
            partition="qualification",
            repetitions=1,
            block_size=20,
            num_ctx=4096,
            think=False,
            keep_alive="15m",
            task_timeout_s=90.0,
            sampling_interval_ms=100,
            enable_resource_monitoring=True,
            benchmark_path=str(bm_path),
            output_dir=str(qual_dir),
        )
    )
    base_cfg = base_cfg.model_copy(update={"benchmark_path": str(bm_path), "output_dir": str(qual_dir)})

    target_models = models or list(APPROVED_LANGUAGE_MODELS)
    prov = OllamaProvider()
    inv = [e.__dict__ for e in prov.list_models(include_show=True)] if prov.health_check()[0] else []

    if dry_run:
        pre = run_preflight(Path("."))
        manifest = {
            "dry_run": True,
            "created_utc": datetime.now(UTC).isoformat(),
            "benchmark_task_count": len(tasks),
            "benchmark_integrity_passed": report.passed,
            "target_models": target_models,
            "scheduled_attempts_total": len(tasks) * len(target_models),
            "config": base_cfg.model_dump(mode="json"),
            "preflight": pre,
        }
        (qual_dir / "QUALIFICATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (qual_dir / "MODEL_INVENTORY.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
        return qual_dir

    pre = run_preflight(Path("."))
    if pre["downloads_active"]:
        raise RuntimeError(f"Cannot execute qualification while downloads active: {pre['download_reasons']}")

    model_run_dirs: dict[str, Path] = {}
    warmup_info: dict[str, Any] = {}
    for m in target_models:
        _unload_all_models(prov)
        warmup_info[m] = run_warmup_probe(
            prov, m, num_ctx=base_cfg.num_ctx, think=base_cfg.think, keep_alive=base_cfg.keep_alive
        )
        m_cfg = base_cfg.model_copy(update={"model_tag": m})
        runner = ExperimentRunner(m_cfg, provider=prov)
        rid = f"qual_{m.replace(':', '_').replace('.', '_')}"
        model_run_dirs[m] = runner.run(run_id=rid)
        _unload_all_models(prov)

    exported = export_qualification_reports(qual_dir, model_run_dirs, warmup_info, inv)
    manifest = {
        "dry_run": False,
        "created_utc": datetime.now(UTC).isoformat(),
        "benchmark_task_count": len(tasks),
        "target_models": target_models,
        "model_run_dirs": {k: str(v) for k, v in model_run_dirs.items()},
        "warmup": warmup_info,
        "exports": {k: str(v) for k, v in exported.items()},
    }
    (qual_dir / "QUALIFICATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return qual_dir


def _cosine(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def qualify_embedding_model(
    out_root: Path = Path("runs"),
    model_tag: str = APPROVED_EMBEDDING_MODEL,
) -> Path:
    """Independently qualify EmbeddingGemma 2 270M on latency, residency, invalid input, and pair similarity."""
    emb_dir = out_root / f"embedding_qual_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    emb_dir.mkdir(parents=True, exist_ok=True)
    prov = OllamaProvider()
    _unload_all_models(prov)

    mon = ResourceMonitor(sampling_interval_ms=100, enable_gpu=True)
    try:
        # Cold-start call
        cold_resp = prov.embed(model_tag, "Compute total revenue across all rows in sales.csv", keep_alive="10m")
        residency = [r.__dict__ for r in prov.get_residency() if r.name == model_tag]

        # Invalid/empty input handling
        empty_resp = prov.embed(model_tag, "", keep_alive="10m")

        # Dev-only instruction pair suite
        pairs = [
            ("equivalent", "Compute the total revenue across all rows in sales.csv.", "Compute the total revenue across all rows in sales.csv."),
            ("paraphrase", "Compute the total revenue across all rows in sales.csv.", "Sum up the revenue column for every row in sales.csv."),
            ("different_params", "Compute the total revenue across all rows in sales.csv.", "Compute the total units across all rows in orders.csv."),
            ("opposite_sort", "Sort employees by salary ascending and return the first record.", "Sort employees by salary descending and return the first record."),
            ("different_agg", "Filter status=completed and compute the mean revenue by region.", "Filter status=completed and compute the sum of revenue by region."),
            ("different_search", "Find all lines containing ERROR in events.txt.", "Find all lines containing WARN in events.txt."),
            ("different_output_shape", "Compute mean revenue by region and return a mapping.", "Compute mean revenue by region and return a list of records."),
            ("unrelated", "Compute the total revenue across all rows in sales.csv.", "Extract metadata.version from telemetry.json."),
        ]

        pair_rows: list[dict[str, Any]] = []
        warm_latencies: list[float] = []
        idle_w = mon.measure_idle_gpu_power(0.5)
        with mon.monitor_session(scope=MonitoringScope.BLOCK, block_id="emb_pairs", idle_power_w=idle_w) as sess:
            for idx, (cat, a_txt, b_txt) in enumerate(pairs):
                ra = prov.embed(model_tag, a_txt, keep_alive="10m")
                rb = prov.embed(model_tag, b_txt, keep_alive="10m")
                if ra.embedding and rb.embedding:
                    sim = _cosine(ra.embedding, rb.embedding)
                else:
                    sim = float("nan")
                warm_latencies.extend([ra.client_e2e_ms, rb.client_e2e_ms])
                pair_rows.append(
                    {
                        "pair_id": f"emb_p{idx + 1}",
                        "category": cat,
                        "instruction_a": a_txt,
                        "instruction_b": b_txt,
                        "cosine_similarity": round(sim, 6) if not math.isnan(sim) else None,
                        "dim_a": len(ra.embedding) if ra.embedding else 0,
                        "dim_b": len(rb.embedding) if rb.embedding else 0,
                        "e2e_a_ms": round(ra.client_e2e_ms, 2),
                        "e2e_b_ms": round(rb.client_e2e_ms, 2),
                        "server_a_ms": round(ra.server_total_ms, 2) if ra.server_total_ms is not None else None,
                        "server_b_ms": round(rb.server_total_ms, 2) if rb.server_total_ms is not None else None,
                    }
                )
        blk_res = sess.build_measurement()

        # Batch /api/embed test via raw httpx
        t_b0 = time.perf_counter()
        batch_texts = [p[1] for p in pairs]
        with prov._client(30.0) as client:
            b_http = client.post("/api/embed", json={"model": model_tag, "input": batch_texts, "keep_alive": "10m"})
            b_http.raise_for_status()
            b_json = b_http.json()
        batch_ms = (time.perf_counter() - t_b0) * 1000.0
        batch_count = len(b_json.get("embeddings") or [])

        csv_path = emb_dir / "EMBEDDING_QUALIFICATION.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
            w.writeheader()
            w.writerows(pair_rows)

        summary = {
            "model_tag": model_tag,
            "cold_success": cold_resp.success,
            "cold_dim": len(cold_resp.embedding) if cold_resp.embedding else 0,
            "cold_client_e2e_ms": round(cold_resp.client_e2e_ms, 2),
            "cold_server_load_ms": round(cold_resp.server_load_ms, 2) if cold_resp.server_load_ms is not None else None,
            "empty_input_success": empty_resp.success,
            "empty_input_dim": len(empty_resp.embedding) if empty_resp.embedding else 0,
            "warm_individual_median_ms": round(_percentile(warm_latencies, 50) or 0.0, 2),
            "batch_8_total_ms": round(batch_ms, 2),
            "batch_8_returned": batch_count,
            "residency": residency,
            "block_resources": blk_res.model_dump(mode="json"),
        }
        (emb_dir / "EMBEDDING_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        _unload_all_models(prov)
        mon.close()
    return emb_dir
