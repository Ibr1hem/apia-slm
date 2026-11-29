"""Phase 8 final held-out experimental execution runner (Tier 600, E1-E8)."""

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
from analysis.statistics import (
    cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    non_inferiority_paired_test,
    paired_difference_ci,
    paired_discordance_table,
)
from apia.acquisition import build_acquisition_ledger, derive_memories_from_ledger
from apia.acquisition.synthesizer import SkillSynthesizer
from apia.contracts import (
    BindingMode,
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
from apia.executor import DeterministicExecutor
from apia.inference import OllamaProvider
from apia.memory import ProceduralMemoryStore
from apia.retrieval import HierarchicalRetriever
from apia.runtime import check_active_downloads, run_preflight
from apia.understanding import inspect_artifact
from apia.verification import CompatibilityVerifier, RuntimePostconditionChecker, SkillVerifier
from benchmark import load_benchmark_tasks
from benchmark.phase8_heldout import HELDOUT_SEED, create_phase8_heldout_benchmark
from experiments import ExperimentRunner, audit_run_completeness

ROOT = Path("runs/phase8_heldout")
BM_DIR = ROOT / "benchmark"
EMBED_TAG = "embeddinggemma-2:270m"

MODELS = [
    ("lfm3_1.7b", "lfm3:1.7b-q4_K_M"),
    ("qwen3.5_2b", "qwen3.5:2b-q4_K_M"),
    ("granite4.2_3b", "granite4.2:3b-q4_K_M"),
    ("qwen3.5_4b", "qwen3.5:4b-q4_K_M"),
    ("qwen3.5_9b", "qwen3.5:9b-q4_K_M"),
]
MODEL_BY_SLUG = dict(MODELS)


def _preflight(prov: OllamaProvider) -> None:
    pref = run_preflight(repo_root=Path("."), run_offline_tests=False)
    if not pref.get("ollama_running", True):
        raise RuntimeError(f"Preflight failed: {pref}")
    has_dl, active_dl = check_active_downloads()
    if has_dl:
        raise RuntimeError(f"Active Ollama downloads detected: {active_dl}")


def _run_or_reuse(cfg: ExperimentConfig, prov: OllamaProvider) -> Path:
    rd = Path(cfg.output_dir) / cfg.experiment_id
    if (rd / "MANIFEST.json").exists():
        audit = audit_run_completeness(rd)
        if audit["complete_and_consistent"] and audit["scheduled_attempts"] > 0:
            print(f"  [SKIP] {cfg.experiment_id} complete ({audit['jsonl_records']}/{audit['scheduled_attempts']})")
            return rd
    return ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=cfg.experiment_id)


def _acq_info(slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    d = ROOT / "acquisition" / slug
    return (
        json.loads((d / "ledger" / "ACQUISITION_SUMMARY.json").read_text(encoding="utf-8")),
        json.loads((d / "derived" / "DERIVED_MEMORIES_MANIFEST.json").read_text(encoding="utf-8")),
    )


def _acq_cost(acq_s: dict[str, Any], deriv: dict[str, Any]) -> dict[str, Any]:
    return {**acq_s, "architecture_specific_derivation_costs": deriv.get("architecture_specific_derivation_costs", {})}


def _db_path(base_dir: Path, name: str) -> str:
    p = base_dir / f"{name}_mem"
    p.mkdir(parents=True, exist_ok=True)
    return str(p / "memory.sqlite")


def _eval_path() -> Path:
    p = BM_DIR / "phase8_heldout_eval.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Held-out benchmark not found at {p}. Run --stage freeze first.")
    return p


def _acq_path() -> Path:
    p = BM_DIR / "phase8_acquisition.jsonl"
    if not p.exists():
        raise FileNotFoundError(f"Acquisition benchmark not found at {p}. Run --stage freeze first.")
    return p


# ---------------------------------------------------------------------------
# Stage: Freeze Held-Out Benchmark (Seed 20261129, Exactly Once)
# ---------------------------------------------------------------------------


def stage_freeze() -> None:
    if (BM_DIR / "HELDOUT_BENCHMARK_MANIFEST.json").exists():
        man = json.loads((BM_DIR / "HELDOUT_BENCHMARK_MANIFEST.json").read_text(encoding="utf-8"))
        print(f"[FREEZE] Already materialized: {man['heldout_eval_count']} eval, seed={man['seed']}, integrity={man['integrity_passed']}")
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    _, _, _, _, man = create_phase8_heldout_benchmark(BM_DIR, seed=HELDOUT_SEED)
    if not man["integrity_passed"]:
        raise RuntimeError(f"Held-out benchmark integrity failed: {man['integrity_errors']}")
    print(f"[FREEZE] Materialized Tier 600 benchmark: acq={man['acquisition_count']}, eval={man['heldout_eval_count']}, clusters={man['template_cluster_count']}")


# ---------------------------------------------------------------------------
# Stage: 5-Model Native Acquisition (48 tasks)
# ---------------------------------------------------------------------------


def stage_acq() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    acq_p = _acq_path()
    rows: list[dict[str, Any]] = []
    for slug, tag in MODELS:
        out = ROOT / "acquisition" / slug
        ledger_dir = out / "ledger"
        derived_dir = out / "derived"
        if (derived_dir / "DERIVED_MEMORIES_MANIFEST.json").exists() and (ledger_dir / "ACQUISITION_SUMMARY.json").exists():
            print(f"[ACQ] Reusing completed {tag} acquisition at {out}")
            acq_s, deriv = _acq_info(slug)
        else:
            print(f"[ACQ] Running native acquisition for {tag} (48 tasks) …")
            l_path, acq_s = build_acquisition_ledger(
                benchmark_path=acq_p,
                out_dir=ledger_dir,
                provider=prov,
                model_tag=tag,
                partition="acquisition",
                enable_monitoring=True,
            )
            prov.unload_model(tag)
            deriv = derive_memories_from_ledger(
                ledger_path=l_path,
                out_dir=derived_dir,
                embedding_provider=prov,
                embedding_model_tag=EMBED_TAG,
            )
            prov.unload_model(EMBED_TAG)
        rows.append(
            {
                "slug": slug,
                "model_tag": tag,
                "attempted": acq_s["attempted_acquisitions"],
                "oracle_correct": acq_s["oracle_correct_source_executions"],
                "skills_admitted": deriv["skills_admitted"],
                "skills_rejected": deriv["skills_rejected"],
                "skill_duplicates": deriv.get("skill_duplicates", 0),
                "families_covered": len(deriv.get("covered_operation_families", [])),
                "combined_tokens": acq_s["combined_tokens"],
                "gross_gpu_energy_j": acq_s.get("block_gross_gpu_energy_j"),
                "b6_derivation_emb_tokens": deriv["architecture_specific_derivation_costs"]["b6_apia_slm"]["embedding_tokens"],
                "frozen_snapshot_sha256": deriv["frozen_snapshot_sha256"],
            }
        )
    (ROOT / "P8_FIVE_MODEL_ACQUISITION.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("[ACQ] Complete.")


# ---------------------------------------------------------------------------
# Stage E1: 5-Model Native Memory (B1_FRESH vs B6_HYBRID)
# ---------------------------------------------------------------------------


def stage_e1() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    ev_p = _eval_path()
    runs_dir = ROOT / "e1_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    run_dirs: list[Path] = []

    for slug, tag in MODELS:
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        frozen = deriv["frozen_snapshot_path"]
        for eid, mode, bmode in [
            (f"p8_e1_{slug}_b1_fresh", ExperimentalMode.B1_FRESH, BindingMode.DETERMINISTIC),
            (f"p8_e1_{slug}_b6_hybrid", ExperimentalMode.B6_APIA_SLM, BindingMode.HYBRID),
        ]:
            is_b1 = mode == ExperimentalMode.B1_FRESH
            cfg = ExperimentConfig(
                experiment_id=eid,
                mode=mode,
                regime=(ExecutionRegime.NONE if is_b1 else ExecutionRegime.FROZEN_MEMORY),
                binding_mode=bmode,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=(None if is_b1 else EMBED_TAG),
                frozen_snapshot_path=(None if is_b1 else frozen),
                memory_db_path=(None if is_b1 else _db_path(runs_dir, eid)),
                semantic_threshold=0.70,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            )
            print(f"[E1] Running {eid} …")
            rd = _run_or_reuse(cfg, prov)
            s = summarize_run(rd, acquisition_cost=(None if is_b1 else ac), skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None)
            summaries[eid] = s
            run_dirs.append(rd)
            print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']}")
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "e1_comparative")
    (ROOT / "E1_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[E1] Complete.")


# ---------------------------------------------------------------------------
# Stage E2: Broader Baseline Comparison (B0 once + Q2B/Q4B/Q9B B2/B3/B4/B5)
# ---------------------------------------------------------------------------


def stage_e2() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    ev_p = _eval_path()
    runs_dir = ROOT / "e2_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}
    run_dirs: list[Path] = []

    b0_cfg = ExperimentConfig(
        experiment_id="p8_e2_b0_deterministic",
        mode=ExperimentalMode.B0_DETERMINISTIC,
        regime=ExecutionRegime.NONE,
        inference_origin=InferenceOrigin.REAL_OLLAMA,
        partition="eval_heldout",
        model_tag="qwen3.5:4b-q4_K_M",
        benchmark_path=str(ev_p),
        output_dir=str(runs_dir),
        enable_resource_monitoring=True,
        unload_models_before_b0=True,
        block_size=120,
    )
    print("[E2] Running p8_e2_b0_deterministic …")
    rd0 = _run_or_reuse(b0_cfg, prov)
    summaries[b0_cfg.experiment_id] = summarize_run(rd0)
    run_dirs.append(rd0)

    for slug in ["qwen3.5_2b", "qwen3.5_4b", "qwen3.5_9b"]:
        tag = MODEL_BY_SLUG[slug]
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        pc_db = deriv["plan_cache_db"]
        frozen = deriv["frozen_snapshot_path"]
        cfgs = [
            ExperimentConfig(
                experiment_id=f"p8_e2_{slug}_b2_strict",
                mode=ExperimentalMode.B2_EXACT_STRICT,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                plan_cache_path=pc_db,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            ),
            ExperimentConfig(
                experiment_id=f"p8_e2_{slug}_b2_fallback",
                mode=ExperimentalMode.B2_EXACT_FALLBACK,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                plan_cache_path=pc_db,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            ),
            ExperimentConfig(
                experiment_id=f"p8_e2_{slug}_b3_semantic",
                mode=ExperimentalMode.B3_SEMANTIC_FALLBACK,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                plan_cache_path=pc_db,
                semantic_threshold=0.85,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            ),
            ExperimentConfig(
                experiment_id=f"p8_e2_{slug}_b4_rag",
                mode=ExperimentalMode.B4_RAG_GUIDANCE,
                regime=ExecutionRegime.FROZEN_MEMORY,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                plan_cache_path=pc_db,
                semantic_threshold=0.50,
                rag_context_budget_chars=3200,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            ),
            ExperimentConfig(
                experiment_id=f"p8_e2_{slug}_b5_structural",
                mode=ExperimentalMode.B5_STRUCTURAL,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=BindingMode.DETERMINISTIC,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                frozen_snapshot_path=frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_b5"),
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            ),
        ]
        for cfg in cfgs:
            print(f"[E2] Running {cfg.experiment_id} …")
            rd = _run_or_reuse(cfg, prov)
            s = summarize_run(rd, acquisition_cost=ac, skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None)
            summaries[cfg.experiment_id] = s
            run_dirs.append(rd)
            print(f"  -> {s['supported_tasks_correct']}/{s['supported_tasks_n']} | gen={s['tokens']['generative_combined_total']}")
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "e2_comparative")
    (ROOT / "E2_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[E2] Complete.")


# ---------------------------------------------------------------------------
# Stage E3: Shared Verified Memory (Qwen 4B Bank -> LFM3, Q2B, Granite 3B)
# ---------------------------------------------------------------------------


def stage_e3() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    ev_p = _eval_path()
    runs_dir = ROOT / "e3_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    src_acq, src_deriv = _acq_info("qwen3.5_4b")
    src_cost = _acq_cost(src_acq, src_deriv)
    shared_frozen = src_deriv["frozen_snapshot_path"]
    shared_pc = src_deriv["plan_cache_db"]

    summaries: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for slug in ["lfm3_1.7b", "qwen3.5_2b", "granite4.2_3b"]:
        tag = MODEL_BY_SLUG[slug]
        for bmode, bslug in [(BindingMode.DETERMINISTIC, "det"), (BindingMode.SLM_ASSISTED, "slm"), (BindingMode.HYBRID, "hybrid")]:
            cfg = ExperimentConfig(
                experiment_id=f"p8_e3_shared_q4b_{slug}_b6_{bslug}",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.FROZEN_MEMORY,
                binding_mode=bmode,
                skill_bank_origin="shared_reference",  # type: ignore[arg-type]
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                frozen_snapshot_path=shared_frozen,
                memory_db_path=_db_path(runs_dir, f"{slug}_{bslug}"),
                semantic_threshold=0.70,
                benchmark_path=str(ev_p),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=120,
            )
            print(f"[E3] Running {cfg.experiment_id} …")
            rd = _run_or_reuse(cfg, prov)
            s = summarize_run(rd, acquisition_cost=src_cost, skill_db_path=Path(cfg.memory_db_path or ""))
            summaries[cfg.experiment_id] = s
            run_dirs.append(rd)
        # Shared B4 RAG alternative using Qwen 4B's plan cache
        b4_cfg = ExperimentConfig(
            experiment_id=f"p8_e3_shared_q4b_{slug}_b4_rag",
            mode=ExperimentalMode.B4_RAG_GUIDANCE,
            regime=ExecutionRegime.FROZEN_MEMORY,
            skill_bank_origin="shared_reference",  # type: ignore[arg-type]
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            partition="eval_heldout",
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            plan_cache_path=shared_pc,
            semantic_threshold=0.50,
            rag_context_budget_chars=3200,
            benchmark_path=str(ev_p),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=120,
        )
        print(f"[E3] Running {b4_cfg.experiment_id} …")
        rd4 = _run_or_reuse(b4_cfg, prov)
        summaries[b4_cfg.experiment_id] = summarize_run(rd4, acquisition_cost=src_cost)
        run_dirs.append(rd4)
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)

    export_comparative_table(run_dirs, ROOT / "e3_comparative")
    (ROOT / "E3_SUMMARIES.json").write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print("[E3] Complete.")


# ---------------------------------------------------------------------------
# Stage E5: Online Acquisition & Recurrence (0/25/50/75/100%)
# ---------------------------------------------------------------------------


def _build_p8_recurrence_streams(out_dir: Path) -> dict[tuple[int, str], Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst_fix = out_dir / "fixtures"
    if not dst_fix.exists():
        shutil.copytree(BM_DIR / "fixtures", dst_fix)
    all_ev = [t for t in load_benchmark_tasks(_eval_path()) if t.oracle.expected_action == "execute"]
    by_fam: dict[str, list[Any]] = defaultdict(list)
    for t in all_ev:
        by_fam[t.task_family].append(t)
    fams = ["csv_aggregate", "csv_filter_aggregate", "csv_group_mapping", "csv_sort_first"]
    novel_pool = [t for t in all_ev if t.task_family not in set(fams)]

    streams: dict[tuple[int, str], Path] = {}
    for pct in [0, 25, 50, 75, 100]:
        n_rec = round(20 * pct / 100)
        n_nov = 20 - n_rec
        chosen: list[Any] = []
        idx = 0
        while len(chosen) < n_rec:
            f = fams[idx % len(fams)]
            chosen.append(by_fam[f][(idx // len(fams)) % len(by_fam[f])])
            idx += 1
        chosen.extend(novel_pool[:n_nov])
        for ord_name, seq in [("fwd", chosen[:20]), ("rev", list(reversed(chosen[:20])))]:
            out_tasks = [t.model_copy(update={"task_id": f"p8_r{pct}_{ord_name}_{i + 1:02d}_{t.task_id}"}) for i, t in enumerate(seq)]
            p = out_dir / f"stream_{pct}_{ord_name}.jsonl"
            p.write_text("\n".join(x.model_dump_json() for x in out_tasks) + "\n", encoding="utf-8")
            streams[(pct, ord_name)] = p
    return streams


def stage_e5() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    runs_dir = ROOT / "e5_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    streams = _build_p8_recurrence_streams(ROOT / "e5_streams")
    tag = "qwen3.5:4b-q4_K_M"
    rows: list[dict[str, Any]] = []

    for (pct, ord_name), spath in sorted(streams.items()):
        for rep in [1, 2]:
            b1_cfg = ExperimentConfig(
                experiment_id=f"p8_e5_rec{pct}_{ord_name}_r{rep}_b1",
                mode=ExperimentalMode.B1_FRESH,
                regime=ExecutionRegime.NONE,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                seed=42 + rep,
                benchmark_path=str(spath),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=20,
            )
            b6_cfg = ExperimentConfig(
                experiment_id=f"p8_e5_rec{pct}_{ord_name}_r{rep}_b6",
                mode=ExperimentalMode.B6_APIA_SLM,
                regime=ExecutionRegime.ONLINE_ACQUISITION,
                binding_mode=BindingMode.HYBRID,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=EMBED_TAG,
                memory_db_path=_db_path(runs_dir, f"rec{pct}_{ord_name}_r{rep}"),
                semantic_threshold=0.70,
                seed=42 + rep,
                benchmark_path=str(spath),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=20,
            )
            rd1 = _run_or_reuse(b1_cfg, prov)
            rd6 = _run_or_reuse(b6_cfg, prov)
            s1 = summarize_run(rd1)
            s6 = summarize_run(rd6, skill_db_path=Path(b6_cfg.memory_db_path or ""))
            rows.append(
                {
                    "recurrence_pct": pct,
                    "ordering": ord_name,
                    "rep": rep,
                    "b1_correct": s1["supported_tasks_correct"],
                    "b1_tokens": s1["tokens"]["generative_combined_total"],
                    "b1_gpu_j": s1["resources"].get("block_gross_gpu_energy_j"),
                    "b6_correct": s6["supported_tasks_correct"],
                    "b6_tokens": s6["tokens"]["generative_combined_total"],
                    "b6_emb_tokens": s6["tokens"]["embedding_tokens"],
                    "b6_gpu_j": s6["resources"].get("block_gross_gpu_energy_j"),
                    "b6_reuse_events": s6["lifecycle"]["reuse_events"],
                    "b6_admitted": s6["lifecycle"]["acquired_candidates_admitted"],
                }
            )
    prov.unload_model(tag)
    prov.unload_model(EMBED_TAG)
    (ROOT / "E5_ONLINE_RESULTS.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("[E5] Complete.")


# ---------------------------------------------------------------------------
# Stage E6: Controlled Ablations (120-task representative subset, Qwen 4B)
# ---------------------------------------------------------------------------


def _build_unverified_snap(ledger_path: Path, base_frozen: Path, out_snap: Path, prov: OllamaProvider) -> Path:
    ex = DeterministicExecutor()
    synth = SkillSynthesizer(ex.validator)
    base_data = json.loads(base_frozen.read_text(encoding="utf-8"))
    emb_by_id = {e["skill_id"]: e for e in base_data.get("embeddings", [])}
    skills: list[dict[str, Any]] = []
    embeddings: list[dict[str, Any]] = []
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ent = json.loads(ln)
        if not ent.get("final_plan") or (ent.get("execution_outcome") or {}).get("status") != TerminalStatus.COMPLETED.value:
            continue
        art = InputArtifact.model_validate(ent["artifact_summary"])
        req = TaskRequest(task_id=ent["task_id"], instruction=ent["instruction"], artifact=art)
        cand, _ = synth.synthesize(req, ExecutionPlan.model_validate(ent["final_plan"]), ExecutionOutcome.model_validate(ent["execution_outcome"]), ent.get("model_tag", "qwen3.5:4b-q4_K_M"))
        if cand is not None:
            cand = cand.model_copy(update={"status": SkillStatus.VERIFIED})
            skills.append(cand.model_dump(mode="json"))
            if cand.skill_id in emb_by_id:
                embeddings.append(emb_by_id[cand.skill_id])
            else:
                er = prov.embed(EMBED_TAG, cand.canonical_instruction)
                if er.success and er.embedding:
                    embeddings.append(
                        {
                            "skill_id": cand.skill_id,
                            "version": cand.version,
                            "embedding_model_tag": EMBED_TAG,
                            "embedding_model_digest": er.model_digest or "unknown",
                            "index_version": "v1",
                            "vector": er.embedding,
                        }
                    )
    sha = hashlib.sha256(json.dumps({"skills": skills, "embeddings": embeddings}, sort_keys=True).encode("utf-8")).hexdigest()
    out_snap.parent.mkdir(parents=True, exist_ok=True)
    out_snap.write_text(json.dumps({"skills": skills, "embeddings": embeddings, "snapshot_sha256": sha}, indent=2), encoding="utf-8")
    return out_snap


def stage_e6() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    runs_dir = ROOT / "e6_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    bm120 = ROOT / "e6_bm_120.jsonl"
    if not (ROOT / "fixtures").exists():
        shutil.copytree(BM_DIR / "fixtures", ROOT / "fixtures")
    all_ev = load_benchmark_tasks(_eval_path())
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for t in all_ev:
        by_cat[t.template_id.split("_")[1]].append(t)
    quotas = {"A": 20, "B": 22, "C": 20, "D": 18, "E": 20, "F": 12, "G": 8}
    sub120 = [t for k, n in quotas.items() for t in by_cat[k][:n]]
    bm120.write_text("\n".join(t.model_dump_json() for t in sub120) + "\n", encoding="utf-8")

    acq_s, q4b_deriv = _acq_info("qwen3.5_4b")
    ac = _acq_cost(acq_s, q4b_deriv)
    frozen = q4b_deriv["frozen_snapshot_path"]
    unver = _build_unverified_snap(ROOT / "acquisition" / "qwen3.5_4b" / "ledger" / "ACQUISITION_LEDGER.jsonl", Path(frozen), ROOT / "e6_unverified_snap.json", prov)
    tag = "qwen3.5:4b-q4_K_M"

    specs = [
        ("full_b6_hybrid", "single_control", {}),
        ("no_exact_lookup", "isolated_single_component", {"enable_exact_lookup": False}),
        ("no_semantic_retrieval", "isolated_single_component", {"enable_semantic_retrieval": False}),
        ("no_param_generalization", "combined_exact_only_no_param_gen_no_semantic_ranking", {"enable_parameter_generalization": False}),
        ("no_operational_compat", "isolated_single_component", {"enable_operational_compatibility": False}),
        ("no_slm_binding", "isolated_single_component", {"binding_mode": BindingMode.DETERMINISTIC}),
        ("no_acq_verification", "isolated_single_component", {"enable_acquisition_verification": False, "frozen_snapshot_path": str(unver)}),
    ]
    out: dict[str, Any] = {}
    run_dirs: list[Path] = []
    for name, intervention_type, ov in specs:
        eid = f"p8_e6_{name}"
        cfg = ExperimentConfig(
            experiment_id=eid,
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=ov.get("binding_mode", BindingMode.HYBRID),
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            partition="eval_heldout",
            model_tag=tag,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=ov.get("frozen_snapshot_path", frozen),
            memory_db_path=_db_path(runs_dir, name),
            semantic_threshold=0.70,
            enable_exact_lookup=ov.get("enable_exact_lookup", True),
            enable_semantic_retrieval=ov.get("enable_semantic_retrieval", True),
            enable_parameter_generalization=ov.get("enable_parameter_generalization", True),
            enable_operational_compatibility=ov.get("enable_operational_compatibility", True),
            enable_acquisition_verification=ov.get("enable_acquisition_verification", True),
            benchmark_path=str(bm120),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=120,
        )
        print(f"[E6] Running {eid} …")
        rd = _run_or_reuse(cfg, prov)
        s = summarize_run(rd, acquisition_cost=ac, skill_db_path=Path(cfg.memory_db_path or ""))
        s["intervention_type"] = intervention_type
        out[name] = s
        run_dirs.append(rd)
    prov.unload_model(tag)
    prov.unload_model(EMBED_TAG)
    export_comparative_table(run_dirs, ROOT / "e6_comparative")
    (ROOT / "E6_ABLATION_SUMMARIES.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("[E6] Complete.")


# ---------------------------------------------------------------------------
# Stage E7 & E8: CPU-Only Diagnostics + Memory Scalability & Pollution
# ---------------------------------------------------------------------------


def stage_e7_e8() -> None:
    prov = OllamaProvider()
    _preflight(prov)
    if not (ROOT / "fixtures").exists():
        shutil.copytree(BM_DIR / "fixtures", ROOT / "fixtures")
    all_ev = load_benchmark_tasks(_eval_path())

    # E7: 30-task subset CPU-only (num_gpu=0)
    sub30 = all_ev[:30]
    bm30 = ROOT / "e7_bm_30.jsonl"
    bm30.write_text("\n".join(t.model_dump_json() for t in sub30) + "\n", encoding="utf-8")
    runs_dir = ROOT / "e7_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    e7_out: dict[str, Any] = {}
    for slug in ["lfm3_1.7b", "qwen3.5_2b"]:
        tag = MODEL_BY_SLUG[slug]
        acq_s, deriv = _acq_info(slug)
        ac = _acq_cost(acq_s, deriv)
        frozen = deriv["frozen_snapshot_path"]
        prov.unload_model(tag)
        prov.unload_model(EMBED_TAG)
        for eid, mode, bmode in [
            (f"p8_e7_{slug}_b1", ExperimentalMode.B1_FRESH, BindingMode.DETERMINISTIC),
            (f"p8_e7_{slug}_b6_hybrid", ExperimentalMode.B6_APIA_SLM, BindingMode.HYBRID),
        ]:
            cfg = ExperimentConfig(
                experiment_id=eid,
                mode=mode,
                regime=(ExecutionRegime.NONE if mode == ExperimentalMode.B1_FRESH else ExecutionRegime.FROZEN_MEMORY),
                binding_mode=bmode,
                inference_origin=InferenceOrigin.REAL_OLLAMA,
                partition="eval_heldout",
                model_tag=tag,
                embedding_model_tag=(EMBED_TAG if mode == ExperimentalMode.B6_APIA_SLM else None),
                frozen_snapshot_path=(frozen if mode == ExperimentalMode.B6_APIA_SLM else None),
                memory_db_path=(_db_path(runs_dir, eid) if mode == ExperimentalMode.B6_APIA_SLM else None),
                num_gpu=0,
                semantic_threshold=0.70,
                benchmark_path=str(bm30),
                output_dir=str(runs_dir),
                enable_resource_monitoring=True,
                block_size=30,
            )
            print(f"[E7] Running {eid} (num_gpu=0) …")
            rd = _run_or_reuse(cfg, prov)
            ps = prov.get_residency()
            e7_out[eid] = {
                "summary": summarize_run(rd, acquisition_cost=(None if mode == ExperimentalMode.B1_FRESH else ac)),
                "lm_cpu_placement_verified": all((m.size_vram_bytes or 0) == 0 for m in ps if m.name == tag),
                "ps_snapshot": [dataclasses.asdict(m) for m in ps],
            }
            prov.unload_model(tag)
            prov.unload_model(EMBED_TAG)
    (ROOT / "E7_CPU_RESULTS.json").write_text(json.dumps(e7_out, indent=2, default=str), encoding="utf-8")

    # E8: Scalability (25, 75, 175, 375) + Isolated Skill Pollution
    _, q4b_deriv = _acq_info("qwen3.5_4b")
    base_skills = [SkillIR.model_validate(s) for s in json.loads(Path(q4b_deriv["frozen_snapshot_path"]).read_text(encoding="utf-8"))["skills"]]
    probe48 = [t for t in all_ev if t.oracle.expected_action == "execute"][:48]
    fix_dir = BM_DIR / "fixtures"
    ex = DeterministicExecutor()
    compat = CompatibilityVerifier(ex.validator)
    scale_dir = ROOT / "e8_scalability"
    scale_dir.mkdir(parents=True, exist_ok=True)
    scale_rows: list[dict[str, Any]] = []
    for n_dist in [0, 50, 150, 350]:
        db_p = scale_dir / f"scale_{len(base_skills) + n_dist}.sqlite"
        if db_p.exists():
            db_p.unlink()
        store = ProceduralMemoryStore(db_p)
        for sk in base_skills:
            store.save_skill(sk)
        for i in range(n_dist):
            tpl = base_skills[i % len(base_skills)]
            dist = tpl.model_copy(
                update={
                    "skill_id": f"sk_dist_{i:04d}",
                    "operation_signature": f"synth_dist_{i % 20}",
                    "description": f"Distractor {i}",
                    "canonical_instruction": f"Distractor instruction {i}",
                }
            )
            store.save_skill(dist)
            store.save_embedding(dist.skill_id, dist.version, EMBED_TAG, "synth", [((i + j) % 17) / 17.0 for j in range(64)], "v1")
        ret = HierarchicalRetriever(store, compat, provider=None, max_candidates=10, disable_semantic=True)
        t0 = time.perf_counter()
        dist_sel = 0
        for bt in probe48:
            art = inspect_artifact(fix_dir, bt.fixture_relpath)
            req = TaskRequest(task_id=bt.task_id, instruction=bt.instruction, artifact=art)
            r = ret.retrieve(req)
            for cand in r.candidates:
                st, _ = compat.assess_operational_coverage(req, cand.skill)
                if st == "verified_compatible":
                    if cand.skill.skill_id.startswith("sk_dist_"):
                        dist_sel += 1
                    break
        ms = (time.perf_counter() - t0) * 1000.0
        scale_rows.append({"total_skills": len(base_skills) + n_dist, "distractors": n_dist, "db_bytes": db_p.stat().st_size, "avg_ms_per_task": round(ms / len(probe48), 2), "distractor_selections": dist_sel})

    pol_db = scale_dir / "pollution.sqlite"
    if pol_db.exists():
        pol_db.unlink()
    pol_store = ProceduralMemoryStore(pol_db)
    verifier = SkillVerifier(ex)
    faulty = [
        ("pol_bad_metric", "csv_aggregate", [PlanStep(tool="read_csv", args={"file": "p8_acq_ledger.csv"}), PlanStep(tool="aggregate", args={"value": "amount_usd", "metric": "bad"})]),
        ("pol_empty", "csv_aggregate", []),
        ("pol_missing_file", "csv_aggregate", [PlanStep(tool="read_csv", args={"file": "nope.csv"}), PlanStep(tool="aggregate", args={"value": "amount_usd", "metric": "sum"})]),
    ]
    rej = sum(
        1 for fid, fam, stps in faulty
        if verifier.verify_and_admit(base_skills[0].model_copy(update={"skill_id": fid, "operation_signature": fam, "steps": stps, "status": SkillStatus.CANDIDATE}))[0].status == SkillStatus.REJECTED
    )
    bad_sk = base_skills[0].model_copy(update={"skill_id": "pol_runtime_trap", "output_type": DataEnvelopeType.RECORD, "status": SkillStatus.VERIFIED})
    pol_store.save_skill(bad_sk)
    art0 = inspect_artifact(fix_dir, probe48[0].fixture_relpath)
    out0 = ex.execute(ExecutionPlan(steps=[PlanStep(tool="read_csv", args={"file": probe48[0].fixture_relpath}), PlanStep(tool="aggregate", args={"value": "tariff_eur", "metric": "sum"})]), TaskRequest(task_id=probe48[0].task_id, instruction=probe48[0].instruction, artifact=art0), fix_dir)
    post = RuntimePostconditionChecker.validate(bad_sk, out0.output_type, out0.output_payload)
    quar = pol_store.record_usage("pol_runtime_trap", bad_sk.version, success=False, strike_quarantine_limit=1) == SkillStatus.QUARANTINED if not post.valid else False
    (ROOT / "E8_SCALABILITY_POLLUTION.json").write_text(
        json.dumps({"scalability": scale_rows, "pollution": {"tested": len(faulty), "admission_rejected": rej, "runtime_caught": not post.valid, "quarantined": quar}}, indent=2),
        encoding="utf-8",
    )
    print("[E7_E8] Complete.")


# ---------------------------------------------------------------------------
# Stage Report: Completeness Audit, Statistical Analysis & Final Report
# ---------------------------------------------------------------------------


def stage_report() -> None:
    ev_tasks = {t.task_id: t for t in load_benchmark_tasks(_eval_path())}
    sup_ids = [tid for tid, t in ev_tasks.items() if t.oracle.expected_action == "execute"]

    # Completeness audit across all Phase 8 run dirs
    audits = []
    for sub in ["e1_runs", "e2_runs", "e3_runs", "e5_runs", "e6_runs", "e7_runs"]:
        p = ROOT / sub
        if not p.exists():
            continue
        for rd in sorted(p.iterdir()):
            if rd.is_dir() and (rd / "MANIFEST.json").exists():
                audits.append(audit_run_completeness(rd))
    all_complete = all(a["complete_and_consistent"] for a in audits)

    # Confirmatory & Exploratory Statistical Analysis on E1 (B1 vs B6_HYBRID)
    conf_models = ["lfm3_1.7b", "qwen3.5_2b", "qwen3.5_4b"]
    exp_models = ["granite4.2_3b", "qwen3.5_9b"]
    stat_rows: list[dict[str, Any]] = []
    conf_ps: list[float] = []
    for slug in conf_models + exp_models:
        r1 = {r["task_id"]: r for r in (json.loads(ln) for ln in (ROOT / "e1_runs" / f"p8_e1_{slug}_b1_fresh" / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        r6 = {r["task_id"]: r for r in (json.loads(ln) for ln in (ROOT / "e1_runs" / f"p8_e1_{slug}_b6_hybrid" / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        a = [bool(r1[tid]["scoring"]["correct"]) for tid in sup_ids]
        b = [bool(r6[tid]["scoring"]["correct"]) for tid in sup_ids]
        tab = paired_discordance_table(a, b)
        mc = mcnemar_exact_test(tab["n10"], tab["n01"])
        ci = paired_difference_ci(a, b)
        ni = non_inferiority_paired_test(a, b, margin=0.03, alpha=0.025)
        by_fam: dict[str, list[float]] = defaultdict(list)
        for tid, xa, xb in zip(sup_ids, a, b, strict=True):
            by_fam[ev_tasks[tid].task_family].append((1.0 if xb else 0.0) - (1.0 if xa else 0.0))
        cb = cluster_bootstrap_ci(by_fam, n_boot=10000, seed=42)
        if slug in conf_models:
            conf_ps.append(ni["p_value"])
        stat_rows.append({"slug": slug, "role": "confirmatory" if slug in conf_models else "exploratory", "tab": tab, "ci": ci, "cb": cb, "mc": mc, "ni": ni})

    holm = holm_bonferroni_adjust(conf_ps)
    for i, sr in enumerate(stat_rows[:3]):
        sr["ni_p_holm"] = holm[i]

    lines = [
        "# Phase 8 Final Held-Out Experimental Report",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        f"**Completeness Audit:** `{len(audits)}` runs audited, `all_complete={all_complete}`",
        "",
        "## 1. E1 Confirmatory & Exploratory Statistical Results (B1 vs B6_HYBRID, N=520 supported)",
        "",
        "| Model | Role | `n11/n10/n01/n00` | Diff (`B6-B1`) | 95% Paired CI | 10k Cluster CI | NI p-val (0.03) | Holm Adj p |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sr in stat_rows:
        t = sr["tab"]
        c = sr["ci"]
        cb = sr["cb"]
        hp = f"{sr['ni_p_holm']:.5f}" if "ni_p_holm" in sr else "N/A (exploratory)"
        lines.append(
            f"| `{sr['slug']}` | {sr['role']} | `{t['n11']}/{t['n10']}/{t['n01']}/{t['n00']}` | `{c['diff_b_minus_a']:+.4f}` | `[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]` | `[{cb['ci_low']:+.4f}, {cb['ci_high']:+.4f}]` | `{sr['ni']['p_value']:.5f}` | `{hp}` |"
        )
    lines.append("")

    for title, fname in [
        ("2. Five-Model Native Acquisition (48 tasks)", "P8_FIVE_MODEL_ACQUISITION.json"),
        ("3. E1 Primary Summaries", "E1_SUMMARIES.json"),
        ("4. E2 Broader Summaries", "E2_SUMMARIES.json"),
        ("5. E3 Shared Memory Summaries", "E3_SUMMARIES.json"),
        ("6. E6 Controlled Ablations", "E6_ABLATION_SUMMARIES.json"),
    ]:
        fp = ROOT / fname
        if fp.exists():
            lines += [f"## {title}", "", f"Artifact: `{fp}`", ""]

    (ROOT / "PHASE8_STATISTICAL_RESULTS.json").write_text(json.dumps({"audits": audits, "all_complete": all_complete, "e1_statistics": stat_rows}, indent=2, default=str), encoding="utf-8")
    (ROOT / "PHASE8_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] Written PHASE8_FINAL_REPORT.md (runs={len(audits)}, all_complete={all_complete})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 held-out experimental execution")
    parser.add_argument("--stage", choices=["freeze", "acq", "e1", "e2", "e3", "e5", "e6", "e7_e8", "report", "all"], required=True)
    args = parser.parse_args()
    stages = {
        "freeze": stage_freeze,
        "acq": stage_acq,
        "e1": stage_e1,
        "e2": stage_e2,
        "e3": stage_e3,
        "e5": stage_e5,
        "e6": stage_e6,
        "e7_e8": stage_e7_e8,
        "report": stage_report,
    }
    if args.stage == "all":
        for k in ["freeze", "acq", "e1", "e2", "e3", "e5", "e6", "e7_e8", "report"]:
            stages[k]()
    else:
        stages[args.stage]()


if __name__ == "__main__":
    main()
