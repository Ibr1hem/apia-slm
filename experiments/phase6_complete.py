"""Phase 6 completion and experimental audit runner.

Stages:
  acq           — Native acquisition across all 5 approved models (reuses compatible Qwen 4B ledger).
  primary       — B0 + 5-model x 5-config primary pilot (B1, B5, B6-det, B6-slm, B6-hybrid).
  broader       — Broader B2-strict, B2-fallback, B3-semantic, B4-rag on Qwen 2B, 4B, 9B.
  shared        — Shared verified memory (Qwen 4B bank) evaluated by LFM3 1.7B, Qwen 2B, Granite 3B.
  online        — Matched B1 vs B6-hybrid on online stream + 0/25/50/75/100% recurrence streams.
  ablations     — Targeted ablations on Qwen 4B (32-task balanced subset).
  cpu           — CPU-only (num_gpu=0) diagnostics on LFM3 1.7B and Qwen 2B (10-task subset).
  scale_pollute — Memory scalability (25/75/175/375 skills) + skill pollution & quarantine tests.
  report        — Full comparative & lifecycle exports + PHASE6_COMPLETION_AUDIT_REPORT.md.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shutil
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis import export_comparative_table, summarize_run
from apia.acquisition import build_acquisition_ledger, derive_memories_from_ledger
from apia.contracts import (
    BindingMode,
    DataEnvelopeType,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
    PlanStep,
    SkillIR,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import OllamaProvider
from apia.memory import ProceduralMemoryStore
from apia.retrieval import HierarchicalRetriever
from apia.runtime import check_active_downloads, run_preflight
from apia.understanding import inspect_artifact
from apia.verification import CompatibilityVerifier, RuntimePostconditionChecker, SkillVerifier
from benchmark import create_phase6_pilot_benchmark, load_benchmark_tasks
from experiments import ExperimentRunner, audit_run_completeness

ROOT = Path("runs/phase6_audit")
PILOT_BM_DIR = Path("runs/phase6_pilot/benchmark")
PILOT_Q4B_LEDGER = Path("runs/phase6_pilot/ledger")
PILOT_Q4B_DERIVED = Path("runs/phase6_pilot/derived")
EMBED_TAG = "embeddinggemma-2:270m"

MODELS = [
    ("lfm3_1.7b", "lfm3:1.7b-q4_K_M"),
    ("qwen3.5_2b", "qwen3.5:2b-q4_K_M"),
    ("granite4.2_3b", "granite4.2:3b-q4_K_M"),
    ("qwen3.5_4b", "qwen3.5:4b-q4_K_M"),
    ("qwen3.5_9b", "qwen3.5:9b-q4_K_M"),
]
MODEL_BY_SLUG = dict(MODELS)


def _preflight(prov: OllamaProvider) -> dict[str, Any]:
    pref = run_preflight(repo_root=Path("."), run_offline_tests=False)
    if not pref.get("ollama_running", True):
        raise RuntimeError(f"Preflight failed: {pref}")
    has_dl, active_dl = check_active_downloads()
    if has_dl:
        raise RuntimeError(f"Active Ollama downloads detected: {active_dl}")
    return pref


def _ensure_benchmark() -> tuple[Path, Path, Path]:
    if (PILOT_BM_DIR / "phase6_pilot_eval.jsonl").exists():
        return (
            PILOT_BM_DIR / "phase6_acquisition.jsonl",
            PILOT_BM_DIR / "phase6_pilot_eval.jsonl",
            PILOT_BM_DIR / "phase6_online_stream.jsonl",
        )
    acq_p, ev_p, onl_p, *_ = create_phase6_pilot_benchmark(PILOT_BM_DIR)
    return acq_p, ev_p, onl_p


def _run_or_reuse(cfg: ExperimentConfig, prov: OllamaProvider) -> Path:
    rd = Path(cfg.output_dir) / cfg.experiment_id
    if (rd / "MANIFEST.json").exists():
        audit = audit_run_completeness(rd)
        if audit["complete_and_consistent"]:
            print(f"  [SKIP] {cfg.experiment_id} already complete ({audit['jsonl_records']}/{audit['scheduled_attempts']})")
            return rd
    return ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=cfg.experiment_id)


def _acq_info(slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if slug == "qwen3.5_4b" and (PILOT_Q4B_DERIVED / "DERIVED_MEMORIES_MANIFEST.json").exists():
        acq_s = json.loads((PILOT_Q4B_LEDGER / "ACQUISITION_SUMMARY.json").read_text(encoding="utf-8"))
        deriv = json.loads((PILOT_Q4B_DERIVED / "DERIVED_MEMORIES_MANIFEST.json").read_text(encoding="utf-8"))
        return acq_s, deriv
    acq_dir = ROOT / "acquisition" / slug
    acq_s = json.loads((acq_dir / "ledger" / "ACQUISITION_SUMMARY.json").read_text(encoding="utf-8"))
    deriv = json.loads((acq_dir / "derived" / "DERIVED_MEMORIES_MANIFEST.json").read_text(encoding="utf-8"))
    return acq_s, deriv


def _acq_cost(acq_s: dict[str, Any], deriv: dict[str, Any]) -> dict[str, Any]:
    return {
        **acq_s,
        "architecture_specific_derivation_costs": deriv.get("architecture_specific_derivation_costs", {}),
    }


def _db_path(base_dir: Path, name: str) -> str:
    p = base_dir / f"{name}_mem"
    p.mkdir(parents=True, exist_ok=True)
    return str(p / "memory.sqlite")


# ---------------------------------------------------------------------------
# Stage: Native Acquisition Across All 5 Models
# ---------------------------------------------------------------------------


def stage_acq() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    prov = OllamaProvider()
    _preflight(prov)
    acq_path, _, _ = _ensure_benchmark()

    rows: list[dict[str, Any]] = []
    for slug, tag in MODELS:
        if slug == "qwen3.5_4b" and (PILOT_Q4B_DERIVED / "DERIVED_MEMORIES_MANIFEST.json").exists():
            print(f"[ACQ] Reusing compatible Qwen 4B acquisition from {PILOT_Q4B_LEDGER}")
            acq_s, deriv = _acq_info(slug)
        else:
            out = ROOT / "acquisition" / slug
            ledger_dir = out / "ledger"
            derived_dir = out / "derived"
            if (derived_dir / "DERIVED_MEMORIES_MANIFEST.json").exists() and (ledger_dir / "ACQUISITION_SUMMARY.json").exists():
                print(f"[ACQ] Reusing existing {tag} acquisition at {out}")
                acq_s, deriv = _acq_info(slug)
            else:
                print(f"[ACQ] Running native acquisition for {tag} …")
                t0 = time.perf_counter()
                l_path, acq_s = build_acquisition_ledger(
                    benchmark_path=acq_path,
                    out_dir=ledger_dir,
                    provider=prov,
                    model_tag=tag,
                    partition="acquisition",
                    enable_monitoring=True,
                )
                prov.unload_model(tag)
                _, deriv = (
                    None,
                    derive_memories_from_ledger(
                        ledger_path=l_path,
                        out_dir=derived_dir,
                        embedding_provider=prov,
                        embedding_model_tag=EMBED_TAG,
                    ),
                )
                prov.unload_model(EMBED_TAG)
                print(f"[ACQ] {tag} done in {round(time.perf_counter() - t0, 2)}s: admitted={deriv['skills_admitted']}, correct={acq_s['oracle_correct_source_executions']}/32")
        rows.append(
            {
                "slug": slug,
                "model_tag": tag,
                "model_digest": acq_s.get("model_digest"),
                "attempted": acq_s["attempted_acquisitions"],
                "valid_plans": acq_s["valid_source_plans"],
                "oracle_correct": acq_s["oracle_correct_source_executions"],
                "skills_admitted": deriv["skills_admitted"],
                "skills_rejected": deriv["skills_rejected"],
                "families_covered": len(deriv.get("covered_operation_families", [])),
                "covered_families": deriv.get("covered_operation_families", []),
                "combined_tokens": acq_s["combined_tokens"],
                "gross_gpu_energy_j": acq_s.get("block_gross_gpu_energy_j"),
                "b6_derivation_emb_tokens": deriv["architecture_specific_derivation_costs"]["b6_apia_slm"]["embedding_tokens"],
            }
        )

    (ROOT / "FIVE_MODEL_ACQUISITION.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("[ACQ] Saved FIVE_MODEL_ACQUISITION.json")


# ---------------------------------------------------------------------------
# Stage: Primary 5-Model Pilot (B0 + 5 models x 5 configs)
# ---------------------------------------------------------------------------


def stage_primary() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, eval_path, _ = _ensure_benchmark()
    runs_dir = ROOT / "primary_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    n_eval = 120

    summaries: dict[str, Any] = {}
    # 1. Model-independent B0 (re-run at 08b5a70 with .log/cluster fix)
    b0_cfg = ExperimentConfig(
        experiment_id="p6c_b0_deterministic",
        mode=ExperimentalMode.B0_DETERMINISTIC,
        regime=ExecutionRegime.NONE,
        inference_origin=InferenceOrigin.REAL_OLLAMA,
        model_tag="qwen3.5:4b-q4_K_M",
        benchmark_path=str(eval_path),
        output_dir=str(runs_dir),
        enable_resource_monitoring=True,
        unload_models_before_b0=True,
        block_size=n_eval,
    )
    rd0 = _run_or_reuse(b0_cfg, prov)
    summaries[b0_cfg.experiment_id] = summarize_run(rd0)
    run_dirs = [rd0]

    for slug, tag in MODELS:
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        frozen = deriv["frozen_snapshot_path"]
        cfgs = [
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b1_fresh",
                mode=ExperimentalMode.B1_FRESH,
                regime=ExecutionRegime.NONE,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b5_structural",
                mode=ExperimentalMode.B5_STRUCTURAL,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=BindingMode.DETERMINISTIC,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                frozen_snapshot_path=frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_b5"),
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b6_det",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=BindingMode.DETERMINISTIC,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                frozen_snapshot_path=frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_b6d"),
                semantic_threshold=0.70,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b6_slm",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=BindingMode.SLM_ASSISTED,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                frozen_snapshot_path=frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_b6s"),
                semantic_threshold=0.70,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b6_hybrid",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=BindingMode.HYBRID,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                frozen_snapshot_path=frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_b6h"),
                semantic_threshold=0.70,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
        ]
        for cfg in cfgs:
            print(f"[PRIMARY] Running {cfg.experiment_id} …")
            t0 = time.perf_counter()
            rd = _run_or_reuse(cfg, prov)
            is_b1 = cfg.mode == ExperimentalMode.B1_FRESH
            s = summarize_run(
                rd,
                acquisition_cost=(None if is_b1 else ac),
                skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None,
            )
            summaries[cfg.experiment_id] = s
            run_dirs.append(rd)
            print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']} | emb={s['tokens']['embedding_tokens']} | {round(time.perf_counter()-t0,1)}s")
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "primary_comparative")
    (ROOT / "PRIMARY_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[PRIMARY] Complete.")


# ---------------------------------------------------------------------------
# Stage: Broader B2, B3, B4 Comparison (Qwen 2B, 4B, 9B)
# ---------------------------------------------------------------------------


def stage_broader() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, eval_path, _ = _ensure_benchmark()
    runs_dir = ROOT / "broader_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    n_eval = 120

    summaries: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for slug in ["qwen3.5_2b", "qwen3.5_4b", "qwen3.5_9b"]:
        tag = MODEL_BY_SLUG[slug]
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        pc_db = deriv["plan_cache_db"]
        cfgs = [
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b2_strict",
                mode=ExperimentalMode.B2_EXACT_STRICT,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                plan_cache_path=pc_db,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b2_fallback",
                mode=ExperimentalMode.B2_EXACT_FALLBACK,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                plan_cache_path=pc_db,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b3_semantic",
                mode=ExperimentalMode.B3_SEMANTIC_FALLBACK,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                plan_cache_path=pc_db,
                semantic_threshold=0.85,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
            ExperimentConfig(
                experiment_id=f"p6c_{slug}_b4_rag",
                mode=ExperimentalMode.B4_RAG_GUIDANCE,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                plan_cache_path=pc_db,
                semantic_threshold=0.50,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            ),
        ]
        for cfg in cfgs:
            print(f"[BROADER] Running {cfg.experiment_id} …")
            rd = _run_or_reuse(cfg, prov)
            s = summarize_run(rd, acquisition_cost=ac)
            summaries[cfg.experiment_id] = s
            run_dirs.append(rd)
            print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']} | emb={s['tokens']['embedding_tokens']}")
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "broader_comparative")
    (ROOT / "BROADER_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[BROADER] Complete.")


# ---------------------------------------------------------------------------
# Stage: Shared Verified Memory Diagnostics
# ---------------------------------------------------------------------------


def stage_shared() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, eval_path, _ = _ensure_benchmark()
    runs_dir = ROOT / "shared_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    n_eval = 120

    # Use Qwen 4B verified bank (25 verified skills, 16 families) as shared bank
    src_acq, src_deriv = _acq_info("qwen3.5_4b")
    src_cost = _acq_cost(src_acq, src_deriv)
    shared_frozen = src_deriv["frozen_snapshot_path"]

    summaries: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for slug in ["lfm3_1.7b", "qwen3.5_2b", "granite4.2_3b"]:
        tag = MODEL_BY_SLUG[slug]
        for bmode, bslug in [(BindingMode.DETERMINISTIC, "det"), (BindingMode.SLM_ASSISTED, "slm")]:
            cfg = ExperimentConfig(
                experiment_id=f"p6c_shared_q4b_to_{slug}_b6_{bslug}",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=bmode,
                skill_bank_origin="shared_reference",  # type: ignore[arg-type]
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                frozen_snapshot_path=shared_frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_{bslug}"),
                semantic_threshold=0.70,
                benchmark_path=str(eval_path),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=n_eval,
            )
            print(f"[SHARED] Running {cfg.experiment_id} …")
            rd = _run_or_reuse(cfg, prov)
            s = summarize_run(rd, acquisition_cost=src_cost, skill_db_path=Path(cfg.memory_db_path or ""))
            s["shared_source_model"] = "qwen3.5:4b-q4_K_M"
            summaries[cfg.experiment_id] = s
            run_dirs.append(rd)
            print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']}")
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "shared_comparative")
    (ROOT / "SHARED_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[SHARED] Complete.")


# ---------------------------------------------------------------------------
# Stage: Online Acquisition & Recurrence Workloads (0%, 25%, 50%, 75%, 100%)
# ---------------------------------------------------------------------------


def _ensure_fixtures_at(target_dir: Path) -> None:
    dst = target_dir / "fixtures"
    if not dst.exists():
        shutil.copytree(PILOT_BM_DIR / "fixtures", dst)


def _build_recurrence_streams(out_dir: Path) -> dict[int, Path]:
    """Build 5 controlled 20-task online streams with 0/25/50/75/100% recurrence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_fixtures_at(out_dir)
    _, eval_path, _ = _ensure_benchmark()
    all_ev = [t for t in load_benchmark_tasks(eval_path) if t.oracle.expected_action == "execute"]
    # Pool of recurring parameter-generalization families (csv_aggregate, csv_filter_aggregate, csv_group_mapping, csv_sort_first)
    by_fam: dict[str, list[Any]] = defaultdict(list)
    for t in all_ev:
        by_fam[t.task_family].append(t)

    novel_pool = [
        t for t in all_ev
        if t.task_family not in {"csv_aggregate", "csv_filter_aggregate", "csv_group_mapping", "csv_sort_first"}
    ]

    streams: dict[int, Path] = {}
    for pct in [0, 25, 50, 75, 100]:
        n_rec = round(20 * pct / 100)
        n_nov = 20 - n_rec
        chosen: list[Any] = []
        if n_rec > 0:
            # Round-robin across the 4 recurring families (exact + parameter variants)
            fams = ["csv_aggregate", "csv_filter_aggregate", "csv_group_mapping", "csv_sort_first"]
            idx = 0
            while len(chosen) < n_rec:
                f = fams[idx % len(fams)]
                pool = by_fam[f]
                chosen.append(pool[(idx // len(fams)) % len(pool)])
                idx += 1
        chosen.extend(novel_pool[:n_nov])
        # Rename task_ids sequentially so round_idx is explicit
        out_tasks = []
        for i, t in enumerate(chosen[:20]):
            t_copy = t.model_copy(update={"task_id": f"rec{pct}_r{i // 5 + 1}_{i % 5 + 1}_{t.task_id}"})
            out_tasks.append(t_copy)
        p = out_dir / f"stream_rec_{pct}.jsonl"
        p.write_text("\n".join(x.model_dump_json() for x in out_tasks) + "\n", encoding="utf-8")
        streams[pct] = p
    return streams


def _per_round_online_metrics(run_dir: Path) -> list[dict[str, Any]]:
    raw = [json.loads(ln) for ln in (run_dir / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rounds: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(raw):
        rounds[i // 5 + 1].append(r)
    out = []
    cum_tok = 0
    cum_ok = 0
    for rnd, recs in sorted(rounds.items()):
        ok = sum(
            1 for r in recs
            if r["scoring"].get("correct") is True
            or r["scoring"].get("appropriate_rejection") is True
            or r["scoring"].get("appropriate_clarification") is True
        )
        reused = sum(1 for r in recs if r.get("selected_skill_id") is not None and not r.get("fallback_triggered", False))
        admitted = sum(1 for r in recs if any(e.get("event") == "skill_admitted" for e in r.get("architecture_events", [])))
        rejected = sum(1 for r in recs if any(e.get("event") == "skill_rejected_verification" for e in r.get("architecture_events", [])))
        toks = sum((r.get("input_tokens_total") or 0) + (r.get("output_tokens_total") or 0) for r in recs)
        cum_tok += toks
        cum_ok += ok
        out.append(
            {
                "round": rnd,
                "tasks": len(recs),
                "correct": ok,
                "reused": reused,
                "reuse_rate": round(reused / len(recs), 4),
                "admitted": admitted,
                "rejected": rejected,
                "gen_tokens": toks,
                "cum_gen_tokens": cum_tok,
                "cum_correct": cum_ok,
            }
        )
    return out


def stage_online() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, _, online_path = _ensure_benchmark()
    runs_dir = ROOT / "online_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    _, q4b_deriv = _acq_info("qwen3.5_4b")
    frozen = q4b_deriv["frozen_snapshot_path"]
    tag = "qwen3.5:4b-q4_K_M"

    results: dict[str, Any] = {}
    # 1. Matched B1 vs B6-hybrid on phase6_online_stream.jsonl
    for exp_id, mode, regime, bmode in [
        ("p6c_online_b1_fresh", ExperimentalMode.B1_FRESH, ExecutionRegime.NONE, BindingMode.DETERMINISTIC),
        ("p6c_online_b6_hybrid", ExperimentalMode.B6_APIA_SLM, ExecutionRegime.ONLINE_ACQUISITION, BindingMode.HYBRID),
    ]:
        cfg = ExperimentConfig(
            experiment_id=exp_id,
            mode=mode,
            regime=regime,
            binding_mode=bmode,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=(EMBED_TAG if mode == ExperimentalMode.B6_APIA_SLM else None),
            frozen_snapshot_path=(frozen if mode == ExperimentalMode.B6_APIA_SLM else None),
            memory_db_path=(_db_path(runs_dir, exp_id) if mode == ExperimentalMode.B6_APIA_SLM else None),
            semantic_threshold=0.70,
            benchmark_path=str(online_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=20,
        )
        print(f"[ONLINE] Running {exp_id} …")
        rd = _run_or_reuse(cfg, prov)
        s = summarize_run(rd, skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None)
        results[exp_id] = {"summary": s, "per_round": _per_round_online_metrics(rd)}

    # 2. Controlled recurrence streams (0%, 25%, 50%, 75%, 100%) starting from EMPTY online memory
    streams = _build_recurrence_streams(ROOT / "online_streams")
    recurrence_rows: list[dict[str, Any]] = []
    for pct, spath in streams.items():
        b1_cfg = ExperimentConfig(
            experiment_id=f"p6c_rec{pct}_b1_fresh",
            mode=ExperimentalMode.B1_FRESH,
            regime=ExecutionRegime.NONE,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            benchmark_path=str(spath),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=20,
        )
        b6_cfg = ExperimentConfig(
            experiment_id=f"p6c_rec{pct}_b6_online",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.ONLINE_ACQUISITION,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            memory_db_path=_db_path(runs_dir, f"rec{pct}_b6"),
            semantic_threshold=0.70,
            benchmark_path=str(spath),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=20,
        )
        rd1 = _run_or_reuse(b1_cfg, prov)
        rd6 = _run_or_reuse(b6_cfg, prov)
        s1 = summarize_run(rd1)
        s6 = summarize_run(rd6, skill_db_path=Path(b6_cfg.memory_db_path or ""))
        pr1 = _per_round_online_metrics(rd1)
        pr6 = _per_round_online_metrics(rd6)
        breakeven_round = next((r["round"] for r, r1 in zip(pr6, pr1, strict=True) if r["cum_gen_tokens"] < r1["cum_gen_tokens"]), None)
        recurrence_rows.append(
            {
                "recurrence_pct": pct,
                "b1_correct": s1["supported_tasks_correct"],
                "b1_tokens": s1["tokens"]["generative_combined_total"],
                "b1_gpu_j": s1["resources"].get("block_gross_gpu_energy_j"),
                "b6_correct": s6["supported_tasks_correct"],
                "b6_tokens": s6["tokens"]["generative_combined_total"],
                "b6_emb_tokens": s6["tokens"]["embedding_tokens"],
                "b6_gpu_j": s6["resources"].get("block_gross_gpu_energy_j"),
                "b6_reuse_events": s6["lifecycle"]["reuse_events"],
                "b6_admitted": s6["lifecycle"]["acquired_candidates_admitted"],
                "breakeven_round_tokens": breakeven_round,
                "b6_per_round": pr6,
            }
        )

    prov.unload_model(tag)
    prov.unload_model(EMBED_TAG)
    (ROOT / "ONLINE_RECURRENCE_RESULTS.json").write_text(
        json.dumps({"matched_stream": results, "recurrence_curves": recurrence_rows}, indent=2, default=str),
        encoding="utf-8",
    )
    print("[ONLINE] Complete.")


# ---------------------------------------------------------------------------
# Stage: Targeted Ablations (32-task balanced subset, Qwen 4B)
# ---------------------------------------------------------------------------


def _build_ablation_subset(out_path: Path) -> Path:
    _, eval_path, _ = _ensure_benchmark()
    _ensure_fixtures_at(out_path.parent)
    tasks = load_benchmark_tasks(eval_path)
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for t in tasks:
        by_cat[t.template_id.split("_")[1]].append(t)
    quotas = {"A": 4, "B": 6, "C": 6, "D": 6, "E": 4, "F": 4, "G": 2}
    sub = [t for k, n in quotas.items() for t in by_cat[k][:n]]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(t.model_dump_json() for t in sub) + "\n", encoding="utf-8")
    return out_path


def _build_unverified_snapshot(ledger_path: Path, base_frozen_path: Path, out_snapshot: Path) -> Path:
    """Build a snapshot from ACQUISITION_LEDGER WITHOUT SkillVerifier admission filtering (ablation)."""
    from apia.acquisition.synthesizer import SkillSynthesizer
    ex = DeterministicExecutor()
    synth = SkillSynthesizer(ex.validator)
    base_data = json.loads(base_frozen_path.read_text(encoding="utf-8"))
    emb_by_id = {e["skill_id"]: e for e in base_data.get("embeddings", [])}
    skills: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ent = json.loads(ln)
        if not ent.get("valid_plan") or not ent.get("plan"):
            continue
        req = TaskRequest(task_id=ent["task_id"], instruction=ent["instruction"], artifact=ent["artifact"])
        plan = ExecutionPlan.model_validate(ent["plan"])
        out = ExecutionOutcome(status=TerminalStatus.COMPLETED, output_type=ent.get("output_type"), output_payload=ent.get("output_payload"))
        cand, _ = synth.synthesize(req, plan, out, ent.get("model_tag", "qwen3.5:4b-q4_K_M"))
        if cand is not None:
            cand.status = SkillStatus.VERIFIED
            skills.append(cand.model_dump(mode="json"))
            if cand.skill_id in emb_by_id:
                embeddings.append(emb_by_id[cand.skill_id])
    canonical = json.dumps({"skills": skills, "embeddings": embeddings}, sort_keys=True)
    snap_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    out_snapshot.parent.mkdir(parents=True, exist_ok=True)
    out_snapshot.write_text(
        json.dumps({"skills": skills, "embeddings": embeddings, "snapshot_sha256": snap_sha}, indent=2),
        encoding="utf-8",
    )
    return out_snapshot


def stage_ablations() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    sub_path = _build_ablation_subset(ROOT / "ablation_bm_32.jsonl")
    runs_dir = ROOT / "ablation_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    acq_s, q4b_deriv = _acq_info("qwen3.5_4b")
    ac = _acq_cost(acq_s, q4b_deriv)
    frozen = q4b_deriv["frozen_snapshot_path"]
    pc_db = q4b_deriv["plan_cache_db"]
    unver_snap = _build_unverified_snapshot(PILOT_Q4B_LEDGER / "ACQUISITION_LEDGER.jsonl", Path(frozen), ROOT / "ablation_unverified_snap.json")
    tag = "qwen3.5:4b-q4_K_M"

    cfgs = [
        ("full_b6_hybrid", ExperimentConfig(
            experiment_id="p6c_abl_full_b6_hybrid",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=frozen,
            memory_db_path=_db_path(runs_dir, "full"),
            semantic_threshold=0.70,
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
        ("minus_semantic_b5_hybrid", ExperimentConfig(
            experiment_id="p6c_abl_no_semantic",
            mode=ExperimentalMode.B5_STRUCTURAL,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            frozen_snapshot_path=frozen,
            memory_db_path=_db_path(runs_dir, "no_sem"),
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
        ("minus_slm_binding_det", ExperimentConfig(
            experiment_id="p6c_abl_no_slm_binding",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.DETERMINISTIC,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=frozen,
            memory_db_path=_db_path(runs_dir, "no_slm"),
            semantic_threshold=0.70,
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
        ("minus_compat_guard_b3_unguarded", ExperimentConfig(
            experiment_id="p6c_abl_no_compat_guard",
            mode=ExperimentalMode.B3_SEMANTIC_FALLBACK,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            plan_cache_path=pc_db,
            semantic_threshold=0.70,
            b3_unguarded=True,
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
        ("minus_param_gen_b2_fallback", ExperimentConfig(
            experiment_id="p6c_abl_no_param_gen",
            mode=ExperimentalMode.B2_EXACT_FALLBACK,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            plan_cache_path=pc_db,
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
        ("minus_acq_verification", ExperimentConfig(
            experiment_id="p6c_abl_unverified_acq",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=str(unver_snap),
            memory_db_path=_db_path(runs_dir, "unver"),
            semantic_threshold=0.70,
            benchmark_path=str(sub_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=32,
        )),
    ]

    out: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for label, cfg in cfgs:
        print(f"[ABLATION] Running {label} …")
        rd = _run_or_reuse(cfg, prov)
        s = summarize_run(rd, acquisition_cost=ac, skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None)
        out[label] = s
        run_dirs.append(rd)
        print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']} | incompat_exec={s['reliability']['incompatible_execution']['numerator']}")
    prov.unload_model(tag)
    prov.unload_model(EMBED_TAG)
    export_comparative_table(run_dirs, ROOT / "ablation_comparative")
    (ROOT / "ABLATION_SUMMARIES.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("[ABLATION] Complete.")


# ---------------------------------------------------------------------------
# Stage: Resource-Constrained CPU-Only Diagnostics
# ---------------------------------------------------------------------------


def stage_cpu() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, eval_path, _ = _ensure_benchmark()
    all_ev = load_benchmark_tasks(eval_path)
    sub10 = [t for t in all_ev if t.task_id in {
        "p6_a01", "p6_a05", "p6_b01", "p6_b04", "p6_c01", "p6_c10", "p6_d01", "p6_e01", "p6_f01", "p6_g01"
    }]
    cpu_bm = ROOT / "cpu_bm_10.jsonl"
    _ensure_fixtures_at(ROOT)
    cpu_bm.write_text("\n".join(t.model_dump_json() for t in sub10) + "\n", encoding="utf-8")
    runs_dir = ROOT / "cpu_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    cpu_results: dict[str, Any] = {}
    for slug in ["lfm3_1.7b", "qwen3.5_2b"]:
        tag = MODEL_BY_SLUG[slug]
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        frozen = deriv["frozen_snapshot_path"]
        # Cold start: unload all models first, then verify CPU placement via ps_running()
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)
        for exp_id, mode, bmode in [
            (f"p6c_cpu_{slug}_b1", ExperimentalMode.B1_FRESH, BindingMode.DETERMINISTIC),
            (f"p6c_cpu_{slug}_b6_hybrid", ExperimentalMode.B6_APIA_SLM, BindingMode.HYBRID),
        ]:
            cfg = ExperimentConfig(
                experiment_id=exp_id,
                mode=mode,
                regime=(ExecutionRegime.NONE if mode == ExperimentalMode.B1_FRESH else ExecutionRegime.FROZEN_MEMORY),
                binding_mode=bmode,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                model_tag=tag,
                embedding_model_tag=(EMBED_TAG if mode == ExperimentalMode.B6_APIA_SLM else None),
                frozen_snapshot_path=(frozen if mode == ExperimentalMode.B6_APIA_SLM else None),
                memory_db_path=(_db_path(runs_dir, exp_id) if mode == ExperimentalMode.B6_APIA_SLM else None),
                num_gpu=0,
                semantic_threshold=0.70,
                benchmark_path=str(cpu_bm),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=10,
            )
            print(f"[CPU] Running {exp_id} (num_gpu=0) …")
            rd = _run_or_reuse(cfg, prov)
            ps = prov.get_residency()
            s = summarize_run(rd, acquisition_cost=(None if mode == ExperimentalMode.B1_FRESH else ac))
            cpu_results[exp_id] = {
                "summary": s,
                "cpu_placement_verified_zero_vram": all((m.size_vram_bytes or 0) == 0 for m in ps if m.name == tag),
                "ps_snapshot": [dataclasses.asdict(m) for m in ps],
                "cpu_energy_note": "unavailable_on_host_windows",
            }
            prov.unload_model(tag)
            prov.unload_model(EMBED_TAG)

    (ROOT / "CPU_ONLY_RESULTS.json").write_text(json.dumps(cpu_results, indent=2, default=str), encoding="utf-8")
    print("[CPU] Complete.")


# ---------------------------------------------------------------------------
# Stage: Memory Scalability & Skill Pollution
# ---------------------------------------------------------------------------


def stage_scale_pollute() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    _, eval_path, _ = _ensure_benchmark()
    all_ev = load_benchmark_tasks(eval_path)
    probe_16 = all_ev[:16]  # Category A (16 tasks)
    fix_dir = PILOT_BM_DIR / "fixtures"
    _, q4b_deriv = _acq_info("qwen3.5_4b")
    base_snap = json.loads(Path(q4b_deriv["frozen_snapshot_path"]).read_text(encoding="utf-8"))
    base_skills = [SkillIR.model_validate(s) for s in base_snap["skills"]]

    # --- 1. Scalability (25, 75, 175, 375 skills) ---
    scale_dir = ROOT / "scalability"
    scale_dir.mkdir(parents=True, exist_ok=True)
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)

    scale_rows: list[dict[str, Any]] = []
    for n_dist in [0, 50, 150, 350]:
        db_p = scale_dir / f"scale_{25 + n_dist}.sqlite"
        if db_p.exists():
            db_p.unlink()
        store = ProceduralMemoryStore(db_p)
        for sk in base_skills:
            store.save_skill(sk)
        # Add synthetic distractors with distinct IDs and fake embeddings
        for i in range(n_dist):
            tpl = base_skills[i % len(base_skills)]
            dist = tpl.model_copy(
                update={
                    "skill_id": f"sk_distractor_{i:04d}",
                    "operation_signature": f"synth_dist_fam_{i % 20}",
                    "description": f"Synthetic distractor skill {i} for scalability probe",
                    "canonical_instruction": f"Synthetic distractor instruction {i} on table",
                }
            )
            store.save_skill(dist)
            store.save_embedding(
                skill_id=dist.skill_id,
                version=dist.version,
                model_tag=EMBED_TAG,
                model_digest="synth",
                vector=[((i + j) % 17) / 17.0 for j in range(64)],
                index_version="v1",
            )

        retriever = HierarchicalRetriever(store, compat, provider=None, max_candidates=10, disable_semantic=True)
        t0 = time.perf_counter()
        compat_checks = 0
        correct_sel = 0
        wrong_sel = 0
        for bt in probe_16:
            art = inspect_artifact(fix_dir, bt.fixture_relpath)
            req = TaskRequest(task_id=bt.task_id, instruction=bt.instruction, artifact=art)
            ret = retriever.retrieve(req)
            for cand in ret.candidates:
                sk = cand.skill
                compat_checks += 1
                st, _ = compat.assess_operational_coverage(req, sk)
                if st == "verified_compatible":
                    if sk.skill_id.startswith("sk_distractor_"):
                        wrong_sel += 1
                    else:
                        correct_sel += 1
                    break
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        scale_rows.append(
            {
                "total_skills": 25 + n_dist,
                "native_skills": 25,
                "synthetic_distractors": n_dist,
                "db_bytes": db_p.stat().st_size,
                "probe_tasks": len(probe_16),
                "total_retrieval_compat_ms": round(elapsed_ms, 2),
                "avg_ms_per_task": round(elapsed_ms / len(probe_16), 2),
                "compat_checks": compat_checks,
                "correct_native_selections": correct_sel,
                "distractor_selections": wrong_sel,
            }
        )

    # --- 2. Skill Pollution & Quarantine ---
    pol_dir = ROOT / "pollution"
    pol_dir.mkdir(parents=True, exist_ok=True)
    pol_db = pol_dir / "polluted_isolated.sqlite"
    if pol_db.exists():
        pol_db.unlink()
    pol_store = ProceduralMemoryStore(pol_db)
    verifier = SkillVerifier(ex)

    # Inject 4 deliberately faulty candidates into SkillVerifier (admission test)
    faulty_specs = [
        ("pol_wrong_metric", "csv_aggregate", [PlanStep(tool="read_csv", args={"file": "p6_acq_orders.csv"}), PlanStep(tool="aggregate", args={"value": "revenue", "metric": "nonexistent_metric"})]),
        ("pol_empty_steps", "csv_aggregate", []),
        ("pol_missing_file", "csv_aggregate", [PlanStep(tool="read_csv", args={"file": "missing_999.csv"}), PlanStep(tool="aggregate", args={"value": "revenue", "metric": "sum"})]),
        ("pol_mismatch_output", "csv_sort_first", [PlanStep(tool="read_csv", args={"file": "p6_acq_orders.csv"}), PlanStep(tool="aggregate", args={"value": "revenue", "metric": "sum"})]),
    ]
    admission_rejected = 0
    for fid, fam, steps in faulty_specs:
        cand = base_skills[0].model_copy(
            update={
                "skill_id": fid,
                "operation_signature": fam,
                "description": "Faulty polluted candidate",
                "steps": steps,
                "output_type": DataEnvelopeType.RECORD if fam == "csv_sort_first" else DataEnvelopeType.MAPPING,
                "status": SkillStatus.CANDIDATE,
            }
        )
        ver_sk, _ = verifier.verify_and_admit(cand)
        if ver_sk.status == SkillStatus.REJECTED:
            admission_rejected += 1

    # Also force-insert a subtle faulty skill (wrong output shape at runtime) into isolated store to test runtime detection + quarantine
    bad_runtime_sk = base_skills[0].model_copy(
        update={
            "skill_id": "pol_runtime_trap",
            "output_type": DataEnvelopeType.RECORD,  # contradicts aggregate mapping output!
            "status": SkillStatus.VERIFIED,
        }
    )
    pol_store.save_skill(bad_runtime_sk)
    art0 = inspect_artifact(fix_dir, probe_16[0].fixture_relpath)
    req0 = TaskRequest(task_id=probe_16[0].task_id, instruction=probe_16[0].instruction, artifact=art0)
    out0 = ex.execute(ExecutionPlan(steps=[
        PlanStep(tool="read_csv", args={"file": probe_16[0].fixture_relpath}),
        PlanStep(tool="aggregate", args={"value": "freight_eur", "metric": "sum"}),
    ]), req0, fix_dir)
    post = RuntimePostconditionChecker.validate(bad_runtime_sk, out0.output_type, out0.output_payload)
    quarantined = False
    if not post.valid:
        st_after = pol_store.record_usage("pol_runtime_trap", bad_runtime_sk.version, success=False, strike_quarantine_limit=1)
        quarantined = st_after == SkillStatus.QUARANTINED

    pollution_report = {
        "faulty_candidates_tested": len(faulty_specs),
        "admission_rejected_by_verifier": admission_rejected,
        "runtime_postcondition_caught": not post.valid,
        "runtime_postcondition_reason": post.message,
        "quarantined_on_strike_1": quarantined,
    }
    (ROOT / "SCALABILITY_AND_POLLUTION.json").write_text(
        json.dumps({"scalability": scale_rows, "pollution": pollution_report}, indent=2),
        encoding="utf-8",
    )
    print("[SCALE_POLLUTE] Complete.")


# ---------------------------------------------------------------------------
# Stage: Final Compilation & Audit Report
# ---------------------------------------------------------------------------


def stage_report() -> None:
    lines: list[str] = [
        "# Phase 6 Completion & Experimental Audit Report",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        "",
    ]

    if (ROOT / "FIVE_MODEL_ACQUISITION.json").exists():
        acq_rows = json.loads((ROOT / "FIVE_MODEL_ACQUISITION.json").read_text(encoding="utf-8"))
        lines += [
            "## 1. Five-Model Native Acquisition (32 Tasks)",
            "",
            "| Model | Oracle Correct | Verified Skills | Rejected | Families | Gen Tokens | B6 Emb Tokens | Gross GPU J |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in acq_rows:
            lines.append(
                f"| `{r['model_tag']}` | {r['oracle_correct']}/{r['attempted']} | {r['skills_admitted']} | {r['skills_rejected']} | {r['families_covered']} | {r['combined_tokens']} | {r['b6_derivation_emb_tokens']} | {round(r['gross_gpu_energy_j'] or 0, 1)} |"
            )
        lines.append("")

    if (ROOT / "PRIMARY_SUMMARIES.json").exists():
        prim = json.loads((ROOT / "PRIMARY_SUMMARIES.json").read_text(encoding="utf-8"))
        lines += [
            "## 2. Five-Model Primary Pilot (120 Tasks: 104 Supported + 16 Control)",
            "",
            "| Run ID | Correct | Acc | Controls (Rej/Clar) | Gen Tok | Emb Tok | Tok/Correct | GPU J/Correct | Incompat Sel | Incompat Exec |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for eid, s in prim.items():
            c, n = s["supported_tasks_correct"], s["supported_tasks_n"]
            acc = f"{round(c / n * 100, 1)}%" if n else "?"
            ctrl = f"{s['appropriate_rejection_ok']}/{s['appropriate_rejection_n']}, {s['appropriate_clarification_ok']}/{s['appropriate_clarification_n']}"
            cne = s.get("correctness_normalized_efficiency", {})
            tpc = round(cne["tokens_per_correct_task"], 1) if isinstance(cne.get("tokens_per_correct_task"), (int, float)) else "N/A"
            jpc = round(cne["gross_gpu_j_per_correct_task"], 1) if isinstance(cne.get("gross_gpu_j_per_correct_task"), (int, float)) else "N/A"
            rel = s["reliability"]
            lines.append(
                f"| `{eid}` | {c}/{n} | {acc} | {ctrl} | {s['tokens']['generative_combined_total']} | {s['tokens']['embedding_tokens']} | {tpc} | {jpc} | {rel['incompatible_selection']['numerator']} | {rel['incompatible_execution']['numerator']} |"
            )
        lines.append("")

    if (ROOT / "BROADER_SUMMARIES.json").exists():
        bro = json.loads((ROOT / "BROADER_SUMMARIES.json").read_text(encoding="utf-8"))
        lines += [
            "## 3. Broader B2 / B3 / B4 Comparison (Qwen 2B, 4B, 9B)",
            "",
            "| Run ID | Correct | Acc | Gen Tok | Emb Tok | GPU J/Correct |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for eid, s in bro.items():
            c, n = s["supported_tasks_correct"], s["supported_tasks_n"]
            acc = f"{round(c / n * 100, 1)}%" if n else "?"
            cne = s.get("correctness_normalized_efficiency", {})
            jpc = round(cne["gross_gpu_j_per_correct_task"], 1) if isinstance(cne.get("gross_gpu_j_per_correct_task"), (int, float)) else "N/A"
            lines.append(f"| `{eid}` | {c}/{n} | {acc} | {s['tokens']['generative_combined_total']} | {s['tokens']['embedding_tokens']} | {jpc} |")
        lines.append("")

    if (ROOT / "SHARED_SUMMARIES.json").exists():
        shd = json.loads((ROOT / "SHARED_SUMMARIES.json").read_text(encoding="utf-8"))
        lines += [
            "## 4. Shared Verified Memory Diagnostics (Source: Qwen 3.5 4B)",
            "",
            "| Run ID | Correct | Acc | Gen Tok | Direct Exec | SLM-Assisted Exec |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for eid, s in shd.items():
            c, n = s["supported_tasks_correct"], s["supported_tasks_n"]
            rel = s["reliability"]
            lines.append(
                f"| `{eid}` | {c}/{n} | {round(c/n*100,1)}% | {s['tokens']['generative_combined_total']} | {rel['successful_direct_execution']['numerator']}/{n} | {rel['successful_slm_assisted_execution']['numerator']}/{n} |"
            )
        lines.append("")

    if (ROOT / "ONLINE_RECURRENCE_RESULTS.json").exists():
        onl = json.loads((ROOT / "ONLINE_RECURRENCE_RESULTS.json").read_text(encoding="utf-8"))
        lines += [
            "## 5. Online Recurrence & Break-Even Results",
            "",
            "| Recurrence % | B1 Correct | B1 Tokens | B6 Correct | B6 Tokens | B6 Emb Tok | Reuse Events | Admitted | Break-Even Round |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in onl.get("recurrence_curves", []):
            lines.append(
                f"| {r['recurrence_pct']}% | {r['b1_correct']}/20 | {r['b1_tokens']} | {r['b6_correct']}/20 | {r['b6_tokens']} | {r['b6_emb_tokens']} | {r['b6_reuse_events']} | {r['b6_admitted']} | {r['breakeven_round_tokens']} |"
            )
        lines.append("")

    if (ROOT / "ABLATION_SUMMARIES.json").exists():
        abl = json.loads((ROOT / "ABLATION_SUMMARIES.json").read_text(encoding="utf-8"))
        lines += [
            "## 6. Targeted Ablations (Qwen 3.5 4B, 32-Task Subset)",
            "",
            "| Variant | Correct | Gen Tok | Emb Tok | Incompat Exec |",
            "| --- | --- | --- | --- | --- |",
        ]
        for label, s in abl.items():
            lines.append(
                f"| `{label}` | {s['supported_tasks_correct']}/{s['supported_tasks_n']} | {s['tokens']['generative_combined_total']} | {s['tokens']['embedding_tokens']} | {s['reliability']['incompatible_execution']['numerator']} |"
            )
        lines.append("")

    if (ROOT / "CPU_ONLY_RESULTS.json").exists():
        cpu = json.loads((ROOT / "CPU_ONLY_RESULTS.json").read_text(encoding="utf-8"))
        lines += [
            "## 7. CPU-Only Diagnostics (`num_gpu=0`)",
            "",
            "| Run ID | Correct | Gen Tok | CPU Placement Verified | Median Latency (ms) | CPU Time (s) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for eid, d in cpu.items():
            s = d["summary"]
            lines.append(
                f"| `{eid}` | {s['supported_tasks_correct']}/{s['supported_tasks_n']} | {s['tokens']['generative_combined_total']} | {d['cpu_placement_verified_zero_vram']} | {round(s['latency_ms']['e2e']['median'], 1)} | {round(s['resources'].get('tracked_cpu_time_total_s') or 0, 2)} |"
            )
        lines.append("")

    if (ROOT / "SCALABILITY_AND_POLLUTION.json").exists():
        sp = json.loads((ROOT / "SCALABILITY_AND_POLLUTION.json").read_text(encoding="utf-8"))
        lines += [
            "## 8. Memory Scalability & Skill Pollution",
            "",
            "| Total Skills | Native | Distractors | DB Bytes | Avg Retrieval+Compat (ms/task) | Distractor Selections |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in sp["scalability"]:
            lines.append(
                f"| {r['total_skills']} | {r['native_skills']} | {r['synthetic_distractors']} | {r['db_bytes']} | {r['avg_ms_per_task']} | {r['distractor_selections']} |"
            )
        pol = sp["pollution"]
        lines += [
            "",
            f"- Pollution admission rejected: `{pol['admission_rejected_by_verifier']}/{pol['faulty_candidates_tested']}`",
            f"- Runtime postcondition caught faulty output: `{pol['runtime_postcondition_caught']}` (`{pol['runtime_postcondition_reason']}`)",
            f"- Quarantined on strike 1: `{pol['quarantined_on_strike_1']}`",
            "",
        ]

    out_md = ROOT / "PHASE6_COMPLETION_AUDIT_REPORT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] Written: {out_md}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 completion & audit runner")
    parser.add_argument(
        "--stage",
        choices=["acq", "primary", "broader", "shared", "online", "ablations", "cpu", "scale_pollute", "report", "all"],
        required=True,
    )
    args = parser.parse_args()
    stage_map = {
        "acq": stage_acq,
        "primary": stage_primary,
        "broader": stage_broader,
        "shared": stage_shared,
        "online": stage_online,
        "ablations": stage_ablations,
        "cpu": stage_cpu,
        "scale_pollute": stage_scale_pollute,
        "report": stage_report,
    }
    if args.stage == "all":
        for k in ["acq", "primary", "broader", "shared", "online", "ablations", "cpu", "scale_pollute", "report"]:
            stage_map[k]()
    else:
        stage_map[args.stage]()


if __name__ == "__main__":
    main()
