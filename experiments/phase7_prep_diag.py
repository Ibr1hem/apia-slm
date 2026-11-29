"""Phase 7 development-only validation diagnostics: exact cache, controlled ablations, and sample-size analysis."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from analysis import summarize_run
from analysis.statistics import (
    cluster_bootstrap_ci,
    mcnemar_exact_test,
    non_inferiority_paired_test,
    paired_difference_ci,
    paired_discordance_table,
    required_paired_sample_size,
)
from apia.acquisition.synthesizer import SkillSynthesizer
from apia.contracts import (
    BindingMode,
    ExecutionOutcome,
    ExecutionPlan,
    ExecutionRegime,
    ExperimentalMode,
    ExperimentConfig,
    InferenceOrigin,
    SkillStatus,
    TaskRequest,
    TerminalStatus,
)
from apia.executor import DeterministicExecutor
from apia.inference import OllamaProvider
from apia.runtime import check_active_downloads, run_preflight
from benchmark import load_benchmark_tasks
from experiments import ExperimentRunner

ROOT = Path("runs/phase7_prep")
MODEL_TAG = "qwen3.5:4b-q4_K_M"
EMBED_TAG = "embeddinggemma-2:270m"


def _build_matched_unverified_snapshot(
    ledger_path: Path, base_frozen_path: Path, out_path: Path, prov: OllamaProvider
) -> Path:
    """Synthesize all completed trajectories from ACQUISITION_LEDGER without SkillVerifier filtering."""
    from apia.contracts import InputArtifact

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
        if not ent.get("final_plan"):
            continue
        out_raw = ent.get("execution_outcome") or {}
        if out_raw.get("status") != TerminalStatus.COMPLETED.value:
            continue
        art = InputArtifact.model_validate(ent["artifact_summary"])
        req = TaskRequest(task_id=ent["task_id"], instruction=ent["instruction"], artifact=art)
        plan = ExecutionPlan.model_validate(ent["final_plan"])
        out = ExecutionOutcome.model_validate(out_raw)
        cand, _ = synth.synthesize(req, plan, out, ent.get("model_tag", MODEL_TAG))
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
                            "embedding_model_digest": er.model_digest or base_data.get("embeddings", [{}])[0].get("embedding_model_digest", "unknown"),
                            "index_version": "v1",
                            "vector": er.embedding,
                        }
                    )
    canonical = json.dumps({"skills": skills, "embeddings": embeddings}, sort_keys=True)
    snap_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"skills": skills, "embeddings": embeddings, "snapshot_sha256": snap_sha}, indent=2),
        encoding="utf-8",
    )
    return out_path


def run_exact_cache_diag(prov: OllamaProvider) -> dict[str, Any]:
    """Verify corrected B2 exact cache on both disjoint schemas and same-schema-different-filename probes."""
    out_dir = ROOT / "exact_cache_diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    pc_copy = out_dir / "plan_cache_copy.sqlite"
    shutil.copy2("runs/phase6_pilot/derived/plan_cache.sqlite", pc_copy)

    # 1. Same-schema, different-filename probe (must HIT under B2_EXACT_STRICT!)
    bm_dir = out_dir / "bm"
    fix_dir = bm_dir / "fixtures"
    fix_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2("runs/phase6_pilot/benchmark/fixtures/p6_acq_orders.csv", fix_dir / "p7_orders_renamed.csv")
    shutil.copy2("runs/phase6_pilot/benchmark/fixtures/p6_acq_sensors.csv", fix_dir / "p7_sensors_renamed.csv")

    acq_tasks = [t for t in load_benchmark_tasks(Path("runs/phase6_pilot/benchmark/phase6_acquisition.jsonl"))]
    probes = []
    for src_id, new_file in [("p6_acq_01", "p7_orders_renamed.csv"), ("p6_acq_03", "p7_sensors_renamed.csv"), ("p6_acq_11", "p7_sensors_renamed.csv")]:
        src = next(t for t in acq_tasks if t.task_id == src_id)
        old_file = src.fixture_relpath
        probes.append(
            src.model_copy(
                update={
                    "task_id": f"p7_b2_probe_{src_id}",
                    "partition": "dev",
                    "instruction": src.instruction.replace(old_file, new_file),
                    "fixture_relpath": new_file,
                }
            )
        )
    probe_bm = bm_dir / "b2_same_schema_probes.jsonl"
    probe_bm.write_text("\n".join(p.model_dump_json() for p in probes) + "\n", encoding="utf-8")

    cfg_probe = ExperimentConfig(
        experiment_id="p7_b2_strict_renamed_probe",
        mode=ExperimentalMode.B2_EXACT_STRICT,
        regime=ExecutionRegime.FROZEN_MEMORY,
        inference_origin=InferenceOrigin.REAL_OLLAMA,
        model_tag=MODEL_TAG,
        plan_cache_path=str(pc_copy),
        benchmark_path=str(probe_bm),
        output_dir=str(out_dir),
        enable_resource_monitoring=False,
        block_size=3,
    )
    rd_probe = ExperimentRunner(cfg_probe, provider=prov, repo_root=Path(".")).run(run_id=cfg_probe.experiment_id)
    s_probe = summarize_run(rd_probe)
    return {
        "same_schema_different_filename_hits": s_probe["supported_tasks_correct"],
        "same_schema_different_filename_total": s_probe["supported_tasks_n"],
        "gen_tokens": s_probe["tokens"]["generative_combined_total"],
    }


def run_ablation_diag(prov: OllamaProvider) -> dict[str, Any]:
    """Run all 7 controlled single-component ablation configurations on a 16-task dev subset."""
    out_dir = ROOT / "ablation_diag"
    out_dir.mkdir(parents=True, exist_ok=True)
    bm_dir = out_dir / "bm"
    bm_dir.mkdir(parents=True, exist_ok=True)
    if not (bm_dir / "fixtures").exists():
        shutil.copytree("runs/phase6_pilot/benchmark/fixtures", bm_dir / "fixtures")

    all_ev = load_benchmark_tasks(Path("runs/phase6_pilot/benchmark/phase6_pilot_eval.jsonl"))
    by_cat: dict[str, list[Any]] = defaultdict(list)
    for t in all_ev:
        by_cat[t.template_id.split("_")[1]].append(t)
    quotas = {"A": 3, "B": 3, "C": 3, "D": 3, "E": 2, "F": 2}
    sub16 = [t for k, n in quotas.items() for t in by_cat[k][:n]]
    sub_bm = bm_dir / "abl_16.jsonl"
    sub_bm.write_text("\n".join(t.model_dump_json() for t in sub16) + "\n", encoding="utf-8")

    frozen = "runs/phase6_pilot/derived/frozen_snapshot.json"
    unver_snap = _build_matched_unverified_snapshot(
        Path("runs/phase6_pilot/ledger/ACQUISITION_LEDGER.jsonl"),
        Path(frozen),
        out_dir / "unverified_matched_snap.json",
        prov,
    )

    specs = [
        ("full_b6_hybrid", {}),
        ("no_exact_lookup", {"enable_exact_lookup": False}),
        ("no_semantic_retrieval", {"enable_semantic_retrieval": False}),
        ("no_param_generalization", {"enable_parameter_generalization": False}),
        ("no_operational_compat", {"enable_operational_compatibility": False}),
        ("no_slm_binding", {"binding_mode": BindingMode.DETERMINISTIC}),
        ("no_acq_verification", {"enable_acquisition_verification": False, "frozen_snapshot_path": str(unver_snap)}),
    ]
    results: dict[str, Any] = {}
    for name, overrides in specs:
        eid = f"p7_abl_{name}"
        cfg = ExperimentConfig(
            experiment_id=eid,
            mode=ExperimentalMode.B6_APIA_SLM,
            regime=ExecutionRegime.FROZEN_MEMORY,
            binding_mode=overrides.get("binding_mode", BindingMode.HYBRID),
            inference_origin=InferenceOrigin.REAL_OLLAMA,
            model_tag=MODEL_TAG,
            embedding_model_tag=EMBED_TAG,
            frozen_snapshot_path=overrides.get("frozen_snapshot_path", frozen),
            memory_db_path=str(out_dir / f"{name}.sqlite"),
            semantic_threshold=0.70,
            enable_exact_lookup=overrides.get("enable_exact_lookup", True),
            enable_semantic_retrieval=overrides.get("enable_semantic_retrieval", True),
            enable_parameter_generalization=overrides.get("enable_parameter_generalization", True),
            enable_operational_compatibility=overrides.get("enable_operational_compatibility", True),
            enable_acquisition_verification=overrides.get("enable_acquisition_verification", True),
            benchmark_path=str(sub_bm),
            output_dir=str(out_dir),
            enable_resource_monitoring=False,
            block_size=16,
        )
        rd = ExperimentRunner(cfg, provider=prov, repo_root=Path(".")).run(run_id=eid)
        s = summarize_run(rd, skill_db_path=Path(cfg.memory_db_path or ""))
        raw0 = json.loads((rd / "RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines()[0])
        recv_evt = next(e for e in raw0["architecture_events"] if e["event"] == "task_received")
        results[name] = {
            "correct": s["supported_tasks_correct"],
            "total": s["supported_tasks_n"],
            "gen_tokens": s["tokens"]["generative_combined_total"],
            "emb_tokens": s["tokens"]["embedding_tokens"],
            "incompat_exec": s["reliability"]["incompatible_execution"]["numerator"],
            "event_switches": {k: recv_evt.get(k) for k in ["exact_lookup", "semantic", "param_gen", "compat_guard", "acq_verify", "binding_mode"]},
        }
    return results


def compute_pilot_stats_and_sample_sizes() -> dict[str, Any]:
    """Compute paired discordance, cluster CIs, and sample-size scenarios from Phase 6 Q4B & Q9B runs."""
    ev_tasks = {t.task_id: t for t in load_benchmark_tasks(Path("runs/phase6_pilot/benchmark/phase6_pilot_eval.jsonl"))}
    out: dict[str, Any] = {"paired_comparisons": {}, "sample_size_scenarios": []}
    for slug in ["qwen3.5_4b", "qwen3.5_9b"]:
        r_b1 = {r["task_id"]: r for r in (json.loads(ln) for ln in Path(f"runs/phase6_audit/primary_runs/p6c_{slug}_b1_fresh/RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        r_b6 = {r["task_id"]: r for r in (json.loads(ln) for ln in Path(f"runs/phase6_audit/primary_runs/p6c_{slug}_b6_hybrid/RAW_RUNS.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
        sup_ids = [tid for tid, t in ev_tasks.items() if t.oracle.expected_action == "execute"]
        a = [bool(r_b1[tid]["scoring"]["correct"]) for tid in sup_ids]
        b = [bool(r_b6[tid]["scoring"]["correct"]) for tid in sup_ids]
        tab = paired_discordance_table(a, b)
        mc = mcnemar_exact_test(tab["n10"], tab["n01"])
        ci = paired_difference_ci(a, b)
        ni_05 = non_inferiority_paired_test(a, b, margin=0.05)
        by_fam: dict[str, list[float]] = defaultdict(list)
        for tid, xa, xb in zip(sup_ids, a, b, strict=True):
            by_fam[ev_tasks[tid].task_family].append((1.0 if xb else 0.0) - (1.0 if xa else 0.0))
        cb = cluster_bootstrap_ci(by_fam, n_boot=2000, seed=42)
        out["paired_comparisons"][slug] = {"discordance": tab, "mcnemar": mc, "paired_ci": ci, "non_inferiority_5pct": ni_05, "cluster_bootstrap_diff": cb}

        disc_rate = (tab["n10"] + tab["n01"]) / tab["n"]
        for margin in [0.03, 0.05, 0.075, 0.10]:
            for power in [0.80, 0.90]:
                for deff in [1.0, 1.25]:
                    n_req = required_paired_sample_size(disc_rate, expected_diff=0.0, margin=margin, alpha=0.05, power=power, design_effect=deff)
                    out["sample_size_scenarios"].append(
                        {"source_model": slug, "discordant_rate": round(disc_rate, 4), "margin": margin, "power": power, "design_effect": deff, "required_supported_n": n_req}
                    )
    return out


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    prov = OllamaProvider()
    pref = run_preflight(repo_root=Path("."), run_offline_tests=False)
    if not pref.get("ollama_running", True):
        raise RuntimeError(f"Preflight failed: {pref}")
    has_dl, active_dl = check_active_downloads()
    if has_dl:
        raise RuntimeError(f"Active Ollama downloads: {active_dl}")

    cache_res = run_exact_cache_diag(prov)
    abl_res = run_ablation_diag(prov)
    prov.unload_model(MODEL_TAG)
    prov.unload_model(EMBED_TAG)
    stats_res = compute_pilot_stats_and_sample_sizes()

    summary = {"exact_cache_diag": cache_res, "ablation_diag": abl_res, "statistics_and_sample_sizes": stats_res}
    (ROOT / "PHASE7_PREP_DIAGNOSTICS.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PHASE 7 PREP DIAGNOSTICS DONE:", json.dumps({"cache": cache_res, "abl_keys": list(abl_res.keys())}))


if __name__ == "__main__":
    main()
