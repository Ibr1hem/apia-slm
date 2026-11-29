"""Phase 6B controlled pilot experiment runner.

Stages:
  acquisition  — Run 32-task acquisition ledger with Qwen 3.5 4B; derive memories.
  pilot        — Run all 7 baselines on 120-task pilot eval; generate comparative tables.
  online       — Run B6-hybrid on 20-task online convergence stream (4 passes).
  report       — Aggregate all summaries and write PHASE6B_PILOT_REPORT.md.
  all          — Execute all stages in order.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from analysis import export_comparative_table, summarize_run
from apia.acquisition import build_acquisition_ledger, derive_memories_from_ledger
from apia.contracts import (
    BindingMode,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
)
from apia.inference import OllamaProvider
from apia.monitoring import capture_environmental_snapshot
from apia.runtime import check_active_downloads, run_preflight
from benchmark import create_phase6_pilot_benchmark
from experiments import ExperimentRunner, audit_run_completeness

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path("runs/phase6_pilot")
MODEL_TAG = "qwen3.5:4b-q4_K_M"
EMBED_TAG = "embeddinggemma-2:270m"
SEMANTIC_THRESHOLD = 0.85

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _preflight(prov: OllamaProvider) -> None:
    pref = run_preflight(repo_root=Path("."), run_offline_tests=False)
    if not pref.get("ollama_running", True):
        raise RuntimeError(f"Preflight failed: {pref}")
    has_dl, active_dl = check_active_downloads()
    if has_dl:
        raise RuntimeError(f"Active Ollama downloads detected — wait for completion: {active_dl}")


def _load_deriv_manifest(derived_dir: Path) -> dict[str, Any]:
    mf = derived_dir / "DERIVED_MEMORIES_MANIFEST.json"
    if not mf.exists():
        raise FileNotFoundError(
            f"Derived manifest not found at {mf}. Run the 'acquisition' stage first."
        )
    return json.loads(mf.read_text(encoding="utf-8"))


def _load_acq_summary(ledger_dir: Path) -> dict[str, Any]:
    sp = ledger_dir / "ACQUISITION_SUMMARY.json"
    if not sp.exists():
        raise FileNotFoundError(
            f"Acquisition summary not found at {sp}. Run the 'acquisition' stage first."
        )
    return json.loads(sp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stage 1 — Acquisition Ledger
# ---------------------------------------------------------------------------


def stage_acquisition() -> None:
    """Run 32-task acquisition with Qwen 3.5 4B, build derivation memories."""
    ROOT.mkdir(parents=True, exist_ok=True)
    prov = OllamaProvider()
    _preflight(prov)

    bm_dir = ROOT / "benchmark"
    ledger_dir = ROOT / "ledger"
    derived_dir = ROOT / "derived"

    # Materialize benchmark fixtures + task JSONL files
    print("[ACQ] Materialising Phase 6B benchmark …")
    acq_path, _eval_path, _online_path, acq, ev, online, manifest = create_phase6_pilot_benchmark(bm_dir)
    if not manifest["acq_eval_integrity_passed"]:
        raise RuntimeError(
            f"Benchmark integrity failed: {manifest['acq_eval_integrity_errors']}"
        )
    print(
        f"[ACQ] Benchmark ready: {len(acq)} acq | {len(ev)} eval | {len(online)} online"
        f" (integrity: acq+ev={manifest['acq_eval_integrity_passed']}"
        f" online={manifest['online_integrity_passed']})"
    )

    # Build acquisition ledger
    print(f"[ACQ] Running acquisition ledger with {MODEL_TAG} …")
    t0 = time.perf_counter()
    ledger_path, acq_summary = build_acquisition_ledger(
        benchmark_path=acq_path,
        out_dir=ledger_dir,
        provider=prov,
        model_tag=MODEL_TAG,
        partition="acquisition",
        enable_monitoring=True,
    )
    acq_wall = round(time.perf_counter() - t0, 2)
    print(
        f"[ACQ] Ledger done in {acq_wall}s: "
        f"{acq_summary.get('total_tasks', '?')} tasks, "
        f"{acq_summary.get('skills_verified', '?')} skills verified, "
        f"{acq_summary.get('total_generative_tokens', '?')} gen tokens"
    )

    # Derive memories (embeddings) for B3/B4/B5/B6
    print(f"[ACQ] Deriving procedural memories with {EMBED_TAG} …")
    t1 = time.perf_counter()
    deriv_man = derive_memories_from_ledger(
        ledger_path=ledger_path,
        out_dir=derived_dir,
        embedding_provider=prov,
        embedding_model_tag=EMBED_TAG,
    )
    deriv_wall = round(time.perf_counter() - t1, 2)
    arch_costs = deriv_man.get("architecture_specific_derivation_costs", {})
    print(
        f"[ACQ] Derivation done in {deriv_wall}s: "
        f"b3 emb_tokens={arch_costs.get('b3_semantic', {}).get('embedding_tokens', '?')}, "
        f"b6 emb_tokens={arch_costs.get('b6_apia_slm', {}).get('embedding_tokens', '?')}"
    )
    print(f"[ACQ] Frozen snapshot: {deriv_man.get('frozen_snapshot_path')}")

    prov.unload_model(EMBED_TAG)
    print("[ACQ] Stage complete.")


# ---------------------------------------------------------------------------
# Stage 2 — 7-Baseline Pilot Experiment Suite
# ---------------------------------------------------------------------------


def stage_pilot() -> None:
    """Run all 7 baselines on the 120-task pilot eval."""
    prov = OllamaProvider()
    _preflight(prov)

    bm_dir = ROOT / "benchmark"
    ledger_dir = ROOT / "ledger"
    derived_dir = ROOT / "derived"
    runs_dir = ROOT / "runs"

    # Load artefacts from acquisition stage
    eval_path = bm_dir / "phase6_pilot_eval.jsonl"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Eval JSONL not found at {eval_path}. Run the 'acquisition' stage first."
        )
    acq_summary = _load_acq_summary(ledger_dir)
    deriv_man = _load_deriv_manifest(derived_dir)
    frozen_path = deriv_man["frozen_snapshot_path"]
    plan_cache_db = deriv_man["plan_cache_db"]
    arch_costs = deriv_man.get("architecture_specific_derivation_costs", {})
    acq_cost = {**acq_summary, "architecture_specific_derivation_costs": arch_costs}

    n_eval = sum(1 for _ in eval_path.read_text(encoding="utf-8").splitlines() if _.strip())
    print(f"[PILOT] Running all 7 baselines (9 configs) on {n_eval} eval tasks …")

    def _db(name: str) -> str:
        p = runs_dir / name
        p.mkdir(parents=True, exist_ok=True)
        return str(p / "memory.sqlite")

    configs: list[ExperimentConfig] = [
        # B0 — Deterministic rule-based router (no LLM)
        ExperimentConfig(
            experiment_id="p6b_b0_deterministic",
            mode=ExperimentalMode.B0_DETERMINISTIC,
            regime=ExecutionRegime.NONE,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            unload_models_before_b0=True,
            block_size=n_eval,
        ),
        # B1 — Fresh generative planning
        ExperimentConfig(
            experiment_id="p6b_b1_fresh",
            mode=ExperimentalMode.B1_FRESH,
            regime=ExecutionRegime.NONE,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B2 — Exact plan cache (strict)
        ExperimentConfig(
            experiment_id="p6b_b2_exact_strict",
            mode=ExperimentalMode.B2_EXACT_STRICT,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            plan_cache_path=plan_cache_db,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B2 — Exact plan cache (fallback-enabled)
        ExperimentConfig(
            experiment_id="p6b_b2_exact_fallback",
            mode=ExperimentalMode.B2_EXACT_FALLBACK,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            plan_cache_path=plan_cache_db,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B3 — Semantic plan cache (fallback-enabled)
        ExperimentConfig(
            experiment_id="p6b_b3_semantic",
            mode=ExperimentalMode.B3_SEMANTIC_FALLBACK,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            embedding_model_tag=EMBED_TAG,
            plan_cache_path=plan_cache_db,
            semantic_threshold=SEMANTIC_THRESHOLD,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B4 — RAG-based procedural guidance
        ExperimentConfig(
            experiment_id="p6b_b4_rag",
            mode=ExperimentalMode.B4_RAG_GUIDANCE,
            regime=ExecutionRegime.FROZEN_MEMORY,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            embedding_model_tag=EMBED_TAG,
            plan_cache_path=plan_cache_db,
            semantic_threshold=0.50,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B5 — Structural procedural retrieval (deterministic binding)
        ExperimentConfig(
            experiment_id="p6b_b5_structural",
            mode=ExperimentalMode.B5_STRUCTURAL,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.DETERMINISTIC,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            frozen_snapshot_path=frozen_path,
            memory_db_path=_db("b5_structural"),
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B6 — Full APIA-SLM (deterministic binding)
        ExperimentConfig(
            experiment_id="p6b_b6_det",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.DETERMINISTIC,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=frozen_path,
            memory_db_path=_db("b6_det"),
            semantic_threshold=0.70,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
        # B6 — Full APIA-SLM (hybrid binding)
        ExperimentConfig(
            experiment_id="p6b_b6_hybrid",
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=BindingMode.HYBRID,
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=frozen_path,
            memory_db_path=_db("b6_hybrid"),
            semantic_threshold=0.70,
            benchmark_path=str(eval_path),
            output_dir=str(runs_dir),
            enable_resource_monitoring=True,
            block_size=n_eval,
        ),
    ]

    env_before = capture_environmental_snapshot(provider=prov, disk_path=ROOT)
    t_all = time.perf_counter()
    run_dirs: list[Path] = []
    summaries: dict[str, dict[str, Any]] = {}

    for cfg in configs:
        print(f"[PILOT] Running {cfg.experiment_id} …")
        t0 = time.perf_counter()
        rd = ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=cfg.experiment_id)
        wall = round(time.perf_counter() - t0, 2)
        audit = audit_run_completeness(rd)
        if not audit["complete_and_consistent"]:
            print(f"  [WARN] Incomplete run {cfg.experiment_id}: {audit}")
        is_b0_or_b1 = cfg.mode in {ExperimentalMode.B0_DETERMINISTIC, ExperimentalMode.B1_FRESH}
        s = summarize_run(
            rd,
            acquisition_cost=(None if is_b0_or_b1 else acq_cost),
            skill_db_path=Path(cfg.memory_db_path) if cfg.memory_db_path else None,
        )
        run_dirs.append(rd)
        summaries[cfg.experiment_id] = s
        correct = s.get("supported_tasks_correct", "?")
        total = s.get("supported_tasks_n", "?")
        gen_tok = s.get("tokens", {}).get("generative_combined_total", "?")
        emb_tok = s.get("tokens", {}).get("embedding_tokens", "?")
        print(f"  → {correct}/{total} correct | gen={gen_tok} tok | emb={emb_tok} tok | {wall}s")

    prov.unload_model(MODEL_TAG)
    prov.unload_model(EMBED_TAG)
    env_after = capture_environmental_snapshot(provider=prov, disk_path=ROOT)
    wall_all = round(time.perf_counter() - t_all, 2)
    print(f"[PILOT] All baselines complete in {wall_all}s.")

    # Export comparative table
    comp_dir = ROOT / "comparative"
    export_comparative_table(run_dirs, comp_dir, acquisition_cost=acq_cost)
    print(f"[PILOT] Comparative tables written to {comp_dir}.")

    # Persist summaries index
    idx_path = ROOT / "PILOT_SUMMARIES.json"
    idx_path.write_text(json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    meta = {
        "run_ids": [cfg.experiment_id for cfg in configs],
        "wall_total_s": wall_all,
        "env_before": env_before,
        "env_after": env_after,
        "acq_cost": acq_cost,
    }
    (ROOT / "PILOT_META.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print("[PILOT] Stage complete.")


# ---------------------------------------------------------------------------
# Stage 3 — Online Convergence Study (B6-hybrid, 4 passes, single stream)
# ---------------------------------------------------------------------------


def stage_online() -> None:
    """Run B6-hybrid on the 20-task online stream to track reuse-rate convergence."""
    prov = OllamaProvider()
    _preflight(prov)

    bm_dir = ROOT / "benchmark"
    derived_dir = ROOT / "derived"
    runs_dir = ROOT / "runs" / "b6_online"
    runs_dir.mkdir(parents=True, exist_ok=True)

    online_path = bm_dir / "phase6_online_stream.jsonl"
    if not online_path.exists():
        raise FileNotFoundError(
            f"Online stream JSONL not found at {online_path}. Run the 'acquisition' stage first."
        )

    acq_summary = _load_acq_summary(ROOT / "ledger")
    deriv_man = _load_deriv_manifest(derived_dir)
    frozen_path = deriv_man["frozen_snapshot_path"]
    arch_costs = deriv_man.get("architecture_specific_derivation_costs", {})
    acq_cost = {**acq_summary, "architecture_specific_derivation_costs": arch_costs}

    # Online mode uses ONLINE_MEMORY regime so the engine can acquire new skills mid-stream
    cfg = ExperimentConfig(
        experiment_id="p6b_online_b6_hybrid",
        mode=ExperimentalMode.B6_APIA_SLM,
        regime=ExecutionRegime.ONLINE_ACQUISITION,
        binding_mode=BindingMode.HYBRID,
        inference_origin=InferenceOrigin.REAL_OLLAMA,
        model_tag=MODEL_TAG,
        embedding_model_tag=EMBED_TAG,
        frozen_snapshot_path=frozen_path,
        memory_db_path=str(runs_dir / "online_memory.sqlite"),
        semantic_threshold=0.70,
        benchmark_path=str(online_path),
        output_dir=str(ROOT / "runs"),
        enable_resource_monitoring=True,
        block_size=20,
    )

    print(f"[ONLINE] Running B6-hybrid on {online_path.name} (20 tasks, online acquisition) …")
    t0 = time.perf_counter()
    rd = ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=cfg.experiment_id)
    wall = round(time.perf_counter() - t0, 2)
    audit = audit_run_completeness(rd)
    if not audit["complete_and_consistent"]:
        print(f"  [WARN] Incomplete online run: {audit}")

    s = summarize_run(rd, acquisition_cost=acq_cost, skill_db_path=Path(cfg.memory_db_path))
    print(
        f"[ONLINE] Done in {wall}s: "
        f"{s.get('supported_tasks_correct','?')}/{s.get('supported_tasks_n','?')} correct | "
        f"gen={s.get('tokens',{}).get('generative_combined_total','?')} tok"
    )

    # Compute per-round reuse statistics from the JSONL
    jsonl_path = rd / "RAW_RUNS.jsonl"
    rounds: dict[int, dict[str, int]] = defaultdict(lambda: {"total": 0, "reused": 0})
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        tid = rec.get("task_id", "")
        # task_id format: p6_onl_{round}_{template}
        parts = tid.split("_")
        if len(parts) >= 3 and parts[1] == "onl":
            try:
                rnd = int(parts[2])
            except ValueError:
                continue
            rounds[rnd]["total"] += 1
            if rec.get("selected_skill_id") is not None and not rec.get("fallback_triggered", False):
                rounds[rnd]["reused"] += 1

    convergence = {
        str(r): {
            "total": d["total"],
            "reused": d["reused"],
            "reuse_rate": round(d["reused"] / d["total"], 4) if d["total"] else 0.0,
        }
        for r, d in sorted(rounds.items())
    }
    online_report = {
        "run_id": cfg.experiment_id,
        "wall_s": wall,
        "audit": audit,
        "summary": s,
        "per_round_convergence": convergence,
    }
    (ROOT / "ONLINE_CONVERGENCE.json").write_text(
        json.dumps(online_report, indent=2, default=str), encoding="utf-8"
    )
    print(f"[ONLINE] Per-round convergence: {convergence}")
    prov.unload_model(MODEL_TAG)
    prov.unload_model(EMBED_TAG)
    print("[ONLINE] Stage complete.")


# ---------------------------------------------------------------------------
# Stage 4 — Report
# ---------------------------------------------------------------------------


def stage_report() -> None:
    """Aggregate pilot summaries and online convergence into PHASE6B_PILOT_REPORT.md."""
    summaries_path = ROOT / "PILOT_SUMMARIES.json"
    online_path = ROOT / "ONLINE_CONVERGENCE.json"
    meta_path = ROOT / "PILOT_META.json"
    comp_csv = ROOT / "comparative" / "COMPARATIVE_SUMMARY.csv"
    eval_jsonl = ROOT / "benchmark" / "phase6_pilot_eval.jsonl"
    deriv_man_path = ROOT / "derived" / "DERIVED_MEMORIES_MANIFEST.json"

    missing = [p for p in [summaries_path, meta_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required files (run pilot stage first): {missing}")

    summaries: dict[str, dict[str, Any]] = json.loads(summaries_path.read_text(encoding="utf-8"))
    meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
    online_report: dict[str, Any] = (
        json.loads(online_path.read_text(encoding="utf-8")) if online_path.exists() else {}
    )
    deriv_man: dict[str, Any] = (
        json.loads(deriv_man_path.read_text(encoding="utf-8")) if deriv_man_path.exists() else {}
    )

    # Map task_id -> Category letter (A-G) from benchmark JSONL
    tid_to_cat: dict[str, str] = {}
    if eval_jsonl.exists():
        for ln in eval_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                t = json.loads(ln)
                tid_to_cat[t["task_id"]] = t["template_id"].split("_")[1]

    lines: list[str] = [
        "# Phase 6B Pilot Evaluation Report",
        "",
        f"**Generated:** {datetime.now(UTC).isoformat()}",
        "**Pilot eval tasks:** 120 (Categories A-G: 104 supported + 16 control)",
        "**Acquisition tasks:** 32",
        "**Online stream tasks:** 20 (4 rounds x 5 tasks)",
        f"**Total wall time (pilot stage):** {meta.get('wall_total_s', '?')} s",
        "",
    ]

    # --- 1. Per-baseline accuracy & cost efficiency ---
    lines += [
        "## 1. Per-Baseline Accuracy & Cost Efficiency",
        "",
        "| Baseline | Supported Correct | Accuracy | Controls (Rej/Clar) | Gen Tokens | Emb Tokens | Tok/Correct | Gross GPU J/Correct | Incompat Exec |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for eid, s in summaries.items():
        correct = s.get("supported_tasks_correct", 0)
        total = s.get("supported_tasks_n", 0)
        acc = f"{round(correct / total * 100, 1)}%" if total > 0 else "?"
        rej_ok = s.get("appropriate_rejection_ok", 0)
        rej_n = s.get("appropriate_rejection_n", 0)
        clar_ok = s.get("appropriate_clarification_ok", 0)
        clar_n = s.get("appropriate_clarification_n", 0)
        toks = s.get("tokens", {})
        gen = toks.get("generative_combined_total", "?")
        emb = toks.get("embedding_tokens", "?")
        cne = s.get("correctness_normalized_efficiency", {})
        tok_per_c = f"{round(cne['tokens_per_correct_task'], 1)}" if isinstance(cne.get("tokens_per_correct_task"), (int, float)) else ("0.0" if gen == 0 else "N/A")
        gpu_j_pc = cne.get("gross_gpu_j_per_correct_task")
        j_per_c = f"{round(gpu_j_pc, 1)}" if isinstance(gpu_j_pc, (int, float)) else "N/A"
        incompat = s.get("reliability", {}).get("incompatible_execution", {}).get("numerator", "?")
        lines.append(
            f"| `{eid}` | {correct}/{total} | {acc} | {rej_ok}/{rej_n}, {clar_ok}/{clar_n} | {gen} | {emb} | {tok_per_c} | {j_per_c} | {incompat} |"
        )

    lines += [""]

    # --- 2. Per-category accuracy breakdown (A-G) ---
    cat_labels = {
        "A": "A (Exact Recurrence)",
        "B": "B (Param Gen)",
        "C": "C (Structural/Para)",
        "D": "D (Novel Multi-Op)",
        "E": "E (Incompat Traps)",
        "F": "F (Controls)",
        "G": "G (Edge Cases)",
    }
    lines += [
        "## 2. Per-Category Accuracy Breakdown (Categories A-G)",
        "",
        "| Baseline | " + " | ".join(cat_labels[k] for k in "ABCDEFG") + " |",
        "| --- | " + " | ".join("---" for _ in "ABCDEFG") + " |",
    ]
    for eid, s in summaries.items():
        run_dir = Path(s["run_dir"])
        raw_path = run_dir / "RAW_RUNS.jsonl"
        cat_ok: dict[str, int] = defaultdict(int)
        cat_tot: dict[str, int] = defaultdict(int)
        if raw_path.exists() and tid_to_cat:
            for ln in raw_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                c = tid_to_cat.get(rec.get("task_id", ""))
                if not c:
                    continue
                cat_tot[c] += 1
                sc = rec.get("scoring", {})
                if sc.get("correct") is True or sc.get("appropriate_rejection") is True or sc.get("appropriate_clarification") is True:
                    cat_ok[c] += 1
        cells = [f"{cat_ok[k]}/{cat_tot[k]}" if cat_tot[k] else "?" for k in "ABCDEFG"]
        lines.append(f"| `{eid}` | " + " | ".join(cells) + " |")

    lines += [""]
    if comp_csv.exists():
        lines.append(f"Full comparative CSV: [`{comp_csv.name}`]({comp_csv})")
        lines.append("")

    # --- 3. Acquisition amortization ---
    acq_cost = meta.get("acq_cost", {})
    if acq_cost:
        lines += [
            "## 3. Acquisition Cost & Architecture-Aware Amortization",
            "",
            f"- Attempted acquisitions: `{acq_cost.get('attempted_acquisitions', '?')}`",
            f"- Oracle-correct source executions: `{acq_cost.get('oracle_correct_source_executions', '?')}`",
            f"- Verified skills admitted: `{deriv_man.get('skills_admitted', '?')}` (across `{len(deriv_man.get('covered_operation_families', []))}` operation families)",
            f"- Total generative tokens (acquisition): `{acq_cost.get('combined_tokens', '?')}` (`input={acq_cost.get('input_tokens', '?')}`, `output={acq_cost.get('output_tokens', '?')}`)",
        ]
        arch = acq_cost.get("architecture_specific_derivation_costs", {})
        if arch:
            lines.append("- Derivation embedding tokens per architecture:")
            for arch_key, costs in arch.items():
                lines.append(f"  - `{arch_key}`: {costs.get('embedding_tokens', '?')} tokens ({costs.get('embedding_calls', '?')} calls)")
        lines += [
            "",
            "| Architecture | Eval Gen Tokens | Acq Gen Tokens | Deriv Emb Tokens | Amortized Tok/Correct | Amortized GPU J/Correct |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for eid, s in summaries.items():
            amort = s.get("acquisition_amortized_efficiency", {})
            if amort and amort.get("included"):
                gen = s.get("tokens", {}).get("generative_combined_total", 0)
                acq_g = amort.get("acquisition_tokens", 0)
                d_emb = amort.get("derivation_embedding_tokens", 0)
                a_tpc = amort.get("amortized_tokens_per_correct")
                a_jpc = amort.get("amortized_gross_gpu_j_per_correct")
                tpc_s = f"{round(a_tpc, 1)}" if isinstance(a_tpc, (int, float)) else "N/A"
                jpc_s = f"{round(a_jpc, 1)}" if isinstance(a_jpc, (int, float)) else "N/A"
                lines.append(f"| `{eid}` | {gen} | {acq_g} | {d_emb} | {tpc_s} | {jpc_s} |")
        lines.append("")

    # --- 4. Reliability rates ---
    def _fmt(rel_dict: dict[str, Any], key: str) -> str:
        d = rel_dict.get(key, {})
        return f"{d.get('numerator', '?')}/{d.get('denominator', '?')}"

    lines += [
        "## 4. Reliability Rates (Supported & Control Populations)",
        "",
        "| Baseline | Incompat Sel | Incompat Exec | False Rej | Approp Fallback | Direct Exec | SLM-Assisted Exec |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for eid, s in summaries.items():
        rel = s.get("reliability", {})
        lines.append(
            f"| `{eid}` | {_fmt(rel, 'incompatible_selection')} | {_fmt(rel, 'incompatible_execution')} | {_fmt(rel, 'false_rejection')} | {_fmt(rel, 'appropriate_fallback')} | {_fmt(rel, 'successful_direct_execution')} | {_fmt(rel, 'successful_slm_assisted_execution')} |"
        )
    lines.append("")

    # --- 5. Online convergence ---
    if online_report:
        # Recompute per-round convergence directly from RAW_RUNS.jsonl to ensure accurate field names
        onl_raw = Path(online_report["summary"]["run_dir"]) / "RAW_RUNS.jsonl"
        conv: dict[str, dict[str, Any]] = {}
        if onl_raw.exists():
            rnd_map: dict[int, dict[str, int]] = defaultdict(lambda: {"total": 0, "reused": 0, "correct": 0})
            for ln in onl_raw.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                parts = rec.get("task_id", "").split("_")
                if len(parts) >= 3 and parts[1] == "onl":
                    rnd = int(parts[2])
                    rnd_map[rnd]["total"] += 1
                    if rec.get("selected_skill_id") is not None and not rec.get("fallback_triggered", False):
                        rnd_map[rnd]["reused"] += 1
                    sc = rec.get("scoring", {})
                    if sc.get("correct") is True or sc.get("appropriate_rejection") is True or sc.get("appropriate_clarification") is True:
                        rnd_map[rnd]["correct"] += 1
            conv = {
                str(r): {
                    "total": d["total"],
                    "reused": d["reused"],
                    "correct": d["correct"],
                    "reuse_rate": round(d["reused"] / d["total"], 4) if d["total"] else 0.0,
                }
                for r, d in sorted(rnd_map.items())
            }
            online_report["per_round_convergence"] = conv
            online_path.write_text(json.dumps(online_report, indent=2, default=str), encoding="utf-8")
        else:
            conv = online_report.get("per_round_convergence", {})

        onl_sum = online_report.get("summary", {})
        onl_lc = onl_sum.get("lifecycle", {})
        lines += [
            "## 5. Online Reuse Convergence (`B6-hybrid`, 20-Task Stream)",
            "",
            f"- Supported accuracy: `{onl_sum.get('supported_tasks_correct', '?')}/{onl_sum.get('supported_tasks_n', '?')}`",
            f"- Online admitted skills: `{onl_lc.get('acquired_candidates_admitted', '?')}`, reuse events: `{onl_lc.get('reuse_events', '?')}`",
            "",
            "| Round | Tasks | Correct | Reused | Reuse Rate |",
            "| --- | --- | --- | --- | --- |",
        ]
        for rnd, data in sorted(conv.items(), key=lambda x: int(x[0])):
            lines.append(
                f"| {rnd} | {data['total']} | {data.get('correct', '?')} | {data['reused']} | {data['reuse_rate']:.1%} |"
            )
        lines.append("")

    # --- 6. Resource environment ---
    env_b = meta.get("env_before", {})
    env_a = meta.get("env_after", {})
    if env_b and env_a:
        lines += [
            "## 6. Resource Environment",
            "",
            f"- RAM available before pilot: `{env_b.get('avail_ram_mb', '?')} MB`",
            f"- RAM available after pilot: `{env_a.get('avail_ram_mb', '?')} MB`",
            f"- Resident models after cleanup: `{env_a.get('resident_models', '?')}`",
            "",
        ]

    report_path = ROOT / "PHASE6B_PILOT_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[REPORT] Written: {report_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6B pilot experiment runner")
    parser.add_argument(
        "--stage",
        choices=["acquisition", "pilot", "online", "report", "all"],
        default="all",
        help="Which stage to execute (default: all)",
    )
    args = parser.parse_args()

    if args.stage in {"acquisition", "all"}:
        print("=" * 60)
        print("STAGE: acquisition")
        print("=" * 60)
        stage_acquisition()

    if args.stage in {"pilot", "all"}:
        print("=" * 60)
        print("STAGE: pilot")
        print("=" * 60)
        stage_pilot()

    if args.stage in {"online", "all"}:
        print("=" * 60)
        print("STAGE: online")
        print("=" * 60)
        stage_online()

    if args.stage in {"report", "all"}:
        print("=" * 60)
        print("STAGE: report")
        print("=" * 60)
        stage_report()

    print("[DONE] Phase 6B complete.")


if __name__ == "__main__":
    main()
