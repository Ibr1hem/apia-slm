"""Phase 9 comprehensive audit, statistical validation, and CSV/JSON export.

Reads preserved Phase 8 raw artifacts in ``runs/phase8_heldout/`` (read-only)
and writes all audited Phase 9 tables and JSON audits to ``runs/phase9_package/``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import norm

from analysis.statistics import (
    cluster_bootstrap_ci,
    holm_bonferroni_adjust,
    mcnemar_exact_test,
    non_inferiority_paired_test,
    paired_difference_ci,
    paired_discordance_table,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
P8_ROOT = REPO_ROOT / "runs" / "phase8_heldout"
P7_MATRIX = REPO_ROOT / "docs" / "phase7" / "FINAL_EXPERIMENT_MATRIX.csv"
P9_OUT = REPO_ROOT / "runs" / "phase9_package"

MARGIN = 0.03
ALPHA_ONE_SIDED = 0.025
N_BOOT = 10_000
BOOT_SEED = 42
CONFIRMATORY_MODELS = ("lfm3_1.7b", "qwen3.5_2b", "qwen3.5_4b")
ALL_MODELS = ("lfm3_1.7b", "qwen3.5_2b", "granite4.2_3b", "qwen3.5_4b", "qwen3.5_9b")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in cols})


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _base_template_stem(template_id: str) -> str:
    return re.sub(r"_\d+$", "", template_id)


def audit_benchmark_integrity() -> dict[str, Any]:
    """Audit acquisition and held-out benchmark manifests, fixtures, and clustering."""
    bm_dir = P8_ROOT / "benchmark"
    manifest = json.loads((bm_dir / "HELDOUT_BENCHMARK_MANIFEST.json").read_text(encoding="utf-8"))
    acq_rows = _load_jsonl(bm_dir / "phase8_acquisition.jsonl")
    eval_rows = _load_jsonl(bm_dir / "phase8_heldout_eval.jsonl")

    fixtures_dir = bm_dir / "fixtures"
    fixture_checksums = {
        p.name: _sha256_file(p)
        for p in sorted(fixtures_dir.iterdir())
        if p.is_file()
    }
    acq_fixtures = sorted(k for k in fixture_checksums if k.startswith("p8_acq_"))
    eval_fixtures = sorted(k for k in fixture_checksums if k.startswith("p8_eval_"))
    overlap = sorted(set(acq_fixtures) & set(eval_fixtures))

    eval_tids = [r["template_id"] for r in eval_rows]
    eval_stems = [_base_template_stem(t) for t in eval_tids]
    eval_fams = [r["task_family"] for r in eval_rows]
    supported_rows = [r for r in eval_rows if not r["template_id"].startswith("cat_F_")]
    control_rows = [r for r in eval_rows if r["template_id"].startswith("cat_F_")]

    acq_lf_sha = hashlib.sha256((bm_dir / "phase8_acquisition.jsonl").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    eval_lf_sha = hashlib.sha256((bm_dir / "phase8_heldout_eval.jsonl").read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    acq_raw_sha = _sha256_file(bm_dir / "phase8_acquisition.jsonl")
    eval_raw_sha = _sha256_file(bm_dir / "phase8_heldout_eval.jsonl")

    audit = {
        "seed": manifest["seed"],
        "tier": manifest["tier"],
        "acquisition_count": len(acq_rows),
        "heldout_eval_count": len(eval_rows),
        "supported_count": len(supported_rows),
        "control_count": len(control_rows),
        "acq_sha256_raw_disk": acq_raw_sha,
        "acq_sha256_lf_text": acq_lf_sha,
        "acq_sha256_manifest": manifest["acq_sha256"],
        "eval_sha256_raw_disk": eval_raw_sha,
        "eval_sha256_lf_text": eval_lf_sha,
        "eval_sha256_manifest": manifest["eval_sha256"],
        "checksum_match": (acq_lf_sha == manifest["acq_sha256"] and eval_lf_sha == manifest["eval_sha256"]),
        "checksum_note": "Manifest hashes were computed over LF-normalized UTF-8 strings prior to Windows CRLF write_text.",
        "fixture_count": len(fixture_checksums),
        "acq_fixture_count": len(acq_fixtures),
        "eval_fixture_count": len(eval_fixtures),
        "acq_eval_fixture_overlap": overlap,
        "fixture_checksums": fixture_checksums,
        "category_counts": manifest["category_counts"],
        "domain_counts": manifest["domain_counts"],
        "control_task_family_counts": dict(Counter(r["task_family"] for r in control_rows)),
        "clustering_audit": {
            "manifest_template_cluster_count": manifest["template_cluster_count"],
            "unique_eval_template_ids": len(set(eval_tids)),
            "template_id_is_unique_task_id": len(set(eval_tids)) == len(eval_rows),
            "unique_base_template_stems_all_600": len(set(eval_stems)),
            "unique_base_template_stems_supported_520": len({_base_template_stem(r["template_id"]) for r in supported_rows}),
            "unique_task_families_all_600": len(set(eval_fams)),
            "unique_task_families_supported_520": len({r["task_family"] for r in supported_rows}),
            "finding": (
                "template_id has 600 unique values (1-to-1 with task_id) and is NOT a multi-task cluster; "
                "meaningful clustering units are task_family (21 supported / 25 total) and base_template_stem."
            ),
        },
        "online_feedback_isolation": {
            "oracle_used_at_runtime": False,
            "mechanism": "Offline ScoringJudge evaluates RAW_RUNS.jsonl post-hoc; ApiaProceduralEngine receives only TaskRequest(prompt, artifact_path) and runtime postconditions.",
        },
    }
    (P9_OUT / "BENCHMARK_INTEGRITY_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def audit_completeness_and_revisions() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit all 89 run manifests + acquisition + E8 against Phase 7 matrix."""
    p7_rows: list[dict[str, Any]] = []
    with P7_MATRIX.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p7_rows.append(r)

    manifest_rows: list[dict[str, Any]] = []
    group_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"runs": 0, "completed_runs": 0, "scheduled_attempts": 0, "completed_attempts": 0, "pending_attempts": 0, "revisions": Counter()}
    )

    for mp in sorted(P8_ROOT.rglob("MANIFEST.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        grp = mp.parts[-3] if len(mp.parts) >= 3 else "other"
        rev = m.get("source_revision", "")
        st = m.get("status", "")
        sched = int(m.get("scheduled_attempts", 0) or 0)
        comp = int(m.get("completed_attempts", 0) or 0)
        pend = int(m.get("pending_attempts", 0) or 0)

        gs = group_stats[grp]
        gs["runs"] += 1
        if st == "completed" and comp == sched and pend == 0:
            gs["completed_runs"] += 1
        gs["scheduled_attempts"] += sched
        gs["completed_attempts"] += comp
        gs["pending_attempts"] += pend
        gs["revisions"][rev] += 1

        manifest_rows.append(
            {
                "group_dir": grp,
                "run_id": m.get("run_id"),
                "model_tag": m.get("model_tag"),
                "mode": m.get("config", {}).get("mode"),
                "regime": m.get("config", {}).get("regime"),
                "binding_mode": m.get("config", {}).get("binding_mode"),
                "skill_bank_origin": m.get("config", {}).get("skill_bank_origin"),
                "partition": m.get("config", {}).get("partition"),
                "source_revision": rev,
                "source_revision_full": m.get("source_revision_full"),
                "git_dirty": m.get("git_dirty"),
                "status": st,
                "scheduled_attempts": sched,
                "completed_attempts": comp,
                "pending_attempts": pend,
                "created_utc": m.get("created_utc"),
                "completed_utc": m.get("completed_utc"),
                "pre_save_skill_fix": rev != "e3085b2",
            }
        )

    _write_csv(P9_OUT / "RUN_REVISION_MANIFEST.csv", manifest_rows)

    e1_sum = json.loads((P8_ROOT / "E1_SUMMARIES.json").read_text(encoding="utf-8"))
    e2_sum = json.loads((P8_ROOT / "E2_SUMMARIES.json").read_text(encoding="utf-8"))
    e3_sum = json.loads((P8_ROOT / "E3_SUMMARIES.json").read_text(encoding="utf-8"))
    acq_sum = json.loads((P8_ROOT / "P8_FIVE_MODEL_ACQUISITION.json").read_text(encoding="utf-8"))
    e8_sum = json.loads((P8_ROOT / "E8_SCALABILITY_POLLUTION.json").read_text(encoding="utf-8"))

    e1_attempts = sum(v["total_attempts"] for v in e1_sum.values())
    e2_attempts = sum(v["total_attempts"] for v in e2_sum.values())
    e3_attempts = sum(v["total_attempts"] for v in e3_sum.values())
    acq_attempts = sum(int(x["attempted"]) for x in acq_sum)
    e8_probes = sum(48 for _ in e8_sum.get("scalability", []))
    e8_pollution = int(e8_sum.get("pollution", {}).get("tested", 0))

    audit = {
        "phase7_planned_matrix": p7_rows,
        "executed_manifest_runs_total": len(manifest_rows),
        "executed_manifest_completed_attempts": sum(r["completed_attempts"] for r in manifest_rows),
        "group_breakdown": {
            k: {
                "runs": v["runs"],
                "completed_runs": v["completed_runs"],
                "scheduled_attempts": v["scheduled_attempts"],
                "completed_attempts": v["completed_attempts"],
                "pending_attempts": v["pending_attempts"],
                "revisions": dict(v["revisions"]),
            }
            for k, v in sorted(group_stats.items())
        },
        "acquisition_summary": {"models": len(acq_sum), "total_attempts": acq_attempts},
        "e8_summary": {
            "scalability_bank_sizes": [x["total_skills"] for x in e8_sum.get("scalability", [])],
            "scalability_probe_attempts": e8_probes,
            "pollution_tests": e8_pollution,
        },
        "summary_22800_vs_21636_reconciliation": {
            "e1_summary_attempts": e1_attempts,
            "e2_summary_attempts": e2_attempts,
            "e3_summary_attempts": e3_attempts,
            "e1_e2_e3_combined_attempts": e1_attempts + e2_attempts + e3_attempts,
            "phase7_matrix_e1_e2_e3_planned": 6000 + 7800 + 5400,
            "explanation": (
                "E1+E2+E3 summaries contain 38 runs x 600 = 22,800 attempts (6,000 E1 + 9,600 E2 + 7,200 E3). "
                "Phase 7 matrix planned 19,200 for E1+E2+E3 because E2 listed 7,800 (13x600) instead of 16 runs (B0 + 3 models x 5 baselines including b2_strict = 9,600) "
                "and E3 listed 5,400 (9x600: B6_DET/SLM/HYBRID) instead of 12 runs (adding 3 shared b4_rag runs = 7,200). "
                "Meanwhile Phase 7 matrix E5 planned 1,000 eval attempts vs 800 actual (5 recurrence levels x 20 tasks x 2 orderings x 2 reps x 2 baselines = 800)."
            ),
        },
        "missing_or_divergent_planned_items": [
            "E3 shared-memory B5_STRUCTURAL baseline not executed (shared B4_RAG was executed instead).",
            "Matched native B6_DET and B6_SLM baselines for lfm3:1.7b, qwen3.5:2b, granite4.2:3b were not executed in E1/E2 (only B6_HYBRID native was run for all 5 models).",
            "E5 executed 800 eval attempts (40 runs x 20 tasks) vs 1,000 listed in Phase 7 matrix; 29/40 E5 runs completed under 7ed66f8 before the save_skill fix (e3085b2), and the remaining 11 runs completed under e3085b2 after clearing crashed p8_e5_rec75_rev_r1_b6.",
            "E8 bank sizes were 30/80/180/380 (30 native + 0/50/150/350 distractors) vs 25/75/175/375 in Phase 7 matrix.",
            "E7 CPU runs placed LMs on CPU (size_vram_bytes=0) while embeddinggemma-2:270m remained GPU-resident (380,496,772 bytes VRAM).",
        ],
    }
    (P9_OUT / "FINAL_EXPERIMENT_COMPLETENESS_AUDIT.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit, manifest_rows


def _cluster_bootstrap_ni(
    diffs_by_cluster: dict[str, list[float]],
    margin: float = MARGIN,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    alpha: float = ALPHA_ONE_SIDED,
) -> dict[str, Any]:
    """Compute cluster-bootstrap 95% CI and one-sided non-inferiority p-value P(boot_diff <= -margin)."""
    clusters = [v for v in diffs_by_cluster.values() if v]
    k = len(clusters)
    if k == 0:
        return {"n_clusters": 0, "ci_low": None, "ci_high": None, "ni_p_value": None}
    rng = random.Random(seed)
    means: list[float] = []
    le_neg_margin = 0
    for _ in range(n_boot):
        sampled = [clusters[rng.randrange(k)] for _ in range(k)]
        flat = [x for c in sampled for x in c]
        m = sum(flat) / len(flat)
        means.append(m)
        if m <= -margin:
            le_neg_margin += 1
    means.sort()
    lo_idx = max(0, math.floor(alpha * n_boot))
    hi_idx = min(n_boot - 1, math.ceil((1.0 - alpha) * n_boot) - 1)
    # Use (count + 1) / (n_boot + 1) upper-bound rule or exact empirical proportion (report both!)
    p_emp = le_neg_margin / n_boot
    p_upper = (le_neg_margin + 1) / (n_boot + 1)
    return {
        "n_clusters": k,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "ni_p_empirical": p_emp,
        "ni_p_plus1_bound": p_upper,
        "non_inferior": means[lo_idx] > -margin,
    }


def _load_supported_outcomes(run_dir: Path, eval_meta: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rec in _load_jsonl(run_dir / "RAW_RUNS.jsonl"):
        tid = rec["task_id"]
        meta = eval_meta[tid]
        if meta["is_control"]:
            continue
        out[tid] = {
            "correct": bool(rec["scoring"]["correct"]),
            "task_family": meta["task_family"],
            "base_stem": meta["base_stem"],
        }
    return out


def audit_statistics() -> list[dict[str, Any]]:
    """Audit paired outcomes across E1 (and key E2/E3 pairs) with ordinary and cluster-aware methods."""
    eval_rows = _load_jsonl(P8_ROOT / "benchmark" / "phase8_heldout_eval.jsonl")
    eval_meta = {
        r["task_id"]: {
            "task_family": r["task_family"],
            "base_stem": _base_template_stem(r["template_id"]),
            "is_control": r["template_id"].startswith("cat_F_"),
        }
        for r in eval_rows
    }

    e1_pairs = [
        (m, "confirmatory" if m in CONFIRMATORY_MODELS else "exploratory", f"p8_e1_{m}_b1_fresh", f"p8_e1_{m}_b6_hybrid")
        for m in ALL_MODELS
    ]

    raw_rows: list[dict[str, Any]] = []
    ord_conf_p: list[float] = []
    clu_fam_conf_p: list[float] = []
    clu_stem_conf_p: list[float] = []

    for model, role, run_a, run_b in e1_pairs:
        oa = _load_supported_outcomes(P8_ROOT / "e1_runs" / run_a, eval_meta)
        ob = _load_supported_outcomes(P8_ROOT / "e1_runs" / run_b, eval_meta)
        tids = sorted(oa.keys())
        a_bool = [oa[t]["correct"] for t in tids]
        b_bool = [ob[t]["correct"] for t in tids]

        tab = paired_discordance_table(a_bool, b_bool)
        mcn = mcnemar_exact_test(tab["n10"], tab["n01"])
        pdiff = paired_difference_ci(a_bool, b_bool, alpha=2.0 * ALPHA_ONE_SIDED)
        ni_ord = non_inferiority_paired_test(a_bool, b_bool, margin=MARGIN, alpha=ALPHA_ONE_SIDED)

        by_fam: dict[str, list[float]] = defaultdict(list)
        by_stem: dict[str, list[float]] = defaultdict(list)
        for t in tids:
            d = float(ob[t]["correct"]) - float(oa[t]["correct"])
            by_fam[oa[t]["task_family"]].append(d)
            by_stem[oa[t]["base_stem"]].append(d)

        c_fam = _cluster_bootstrap_ni(by_fam)
        c_stem = _cluster_bootstrap_ni(by_stem)
        _ = cluster_bootstrap_ci(by_fam, n_boot=N_BOOT, seed=BOOT_SEED, alpha=2.0 * ALPHA_ONE_SIDED)

        p_a = pdiff["p_a"]
        p_b = pdiff["p_b"]
        rel_diff = ((p_b - p_a) / p_a) if p_a > 0 else None
        ord_p_exact = float(norm.sf(ni_ord["z_stat"])) if ni_ord.get("z_stat") is not None else float(ni_ord["p_value"])

        if role == "confirmatory":
            ord_conf_p.append(ord_p_exact)
            clu_fam_conf_p.append(float(c_fam["ni_p_plus1_bound"]))
            clu_stem_conf_p.append(float(c_stem["ni_p_plus1_bound"]))

        raw_rows.append(
            {
                "comparison": "E1_B1_vs_B6_HYBRID",
                "model": model,
                "role": role,
                "n_supported": len(tids),
                "n11": tab["n11"],
                "n10": tab["n10"],
                "n01": tab["n01"],
                "n00": tab["n00"],
                "acc_b1": round(p_a, 6),
                "acc_b6": round(p_b, 6),
                "abs_diff_b6_minus_b1": round(pdiff["diff_b_minus_a"], 6),
                "rel_diff_pct": round(rel_diff * 100.0, 3) if rel_diff is not None else None,
                "ord_ci_low": round(pdiff["ci_low"], 6),
                "ord_ci_high": round(pdiff["ci_high"], 6),
                "ord_ni_p_raw": f"{ord_p_exact:.4e}",
                "ord_ni_p_holm": None,
                "mcnemar_exact_p": f"{mcn['exact_p_value']:.4e}",
                "cluster_fam_k": c_fam["n_clusters"],
                "cluster_fam_ci_low": round(c_fam["ci_low"], 6),
                "cluster_fam_ci_high": round(c_fam["ci_high"], 6),
                "cluster_fam_ni_p_emp": f"{c_fam['ni_p_empirical']:.4e}",
                "cluster_fam_ni_p_plus1": f"{c_fam['ni_p_plus1_bound']:.4e}",
                "cluster_fam_ni_p_holm": None,
                "cluster_fam_non_inferior": c_fam["non_inferior"],
                "cluster_stem_k": c_stem["n_clusters"],
                "cluster_stem_ci_low": round(c_stem["ci_low"], 6),
                "cluster_stem_ci_high": round(c_stem["ci_high"], 6),
                "cluster_stem_ni_p_plus1": f"{c_stem['ni_p_plus1_bound']:.4e}",
                "cluster_stem_ni_p_holm": None,
                "cluster_stem_non_inferior": c_stem["non_inferior"],
            }
        )

    ord_adj = holm_bonferroni_adjust(ord_conf_p)
    fam_adj = holm_bonferroni_adjust(clu_fam_conf_p)
    stem_adj = holm_bonferroni_adjust(clu_stem_conf_p)
    c_idx = 0
    for r in raw_rows:
        if r["role"] == "confirmatory":
            r["ord_ni_p_holm"] = f"{ord_adj[c_idx]:.4e}"
            r["cluster_fam_ni_p_holm"] = f"{fam_adj[c_idx]:.4e}"
            r["cluster_stem_ni_p_holm"] = f"{stem_adj[c_idx]:.4e}"
            c_idx += 1
        else:
            r["ord_ni_p_holm"] = "N/A (exploratory)"
            r["cluster_fam_ni_p_holm"] = "N/A (exploratory)"
            r["cluster_stem_ni_p_holm"] = "N/A (exploratory)"

    _write_csv(P9_OUT / "FINAL_STATISTICAL_RESULTS.csv", raw_rows)
    return raw_rows


def _extract_common_run_row(group: str, run_id: str, model: str, baseline: str, s: dict[str, Any]) -> dict[str, Any]:
    tok = s.get("tokens", {})
    calls = s.get("calls", {})
    res = s.get("resources", {})
    lat = s.get("latency_ms", {})
    e2e = lat.get("e2e", {})
    return {
        "group": group,
        "run_id": run_id,
        "model": model,
        "baseline": baseline,
        "total_attempts": s.get("total_attempts"),
        "supported_n": s.get("supported_tasks_n"),
        "supported_correct": s.get("supported_tasks_correct"),
        "supported_acc": round(s["supported_task_success_rate"], 6) if s.get("supported_task_success_rate") is not None else None,
        "appropriate_rejection_ok": s.get("appropriate_rejection_ok"),
        "appropriate_rejection_n": s.get("appropriate_rejection_n"),
        "appropriate_clarification_ok": s.get("appropriate_clarification_ok"),
        "appropriate_clarification_n": s.get("appropriate_clarification_n"),
        "false_acceptance_count": s.get("false_acceptance_count"),
        "incompatible_reuse_count": s.get("incompatible_reuse_count"),
        "procedural_coverage_direct": round(s["procedural_coverage_direct"], 6) if s.get("procedural_coverage_direct") is not None else None,
        "direct_execution_rate": round(s["direct_execution_rate"], 6) if s.get("direct_execution_rate") is not None else None,
        "slm_assisted_execution_rate": round(s["slm_assisted_execution_rate"], 6) if s.get("slm_assisted_execution_rate") is not None else None,
        "fresh_planning_fallback_rate": round(s["fresh_planning_fallback_rate"], 6) if s.get("fresh_planning_fallback_rate") is not None else None,
        "planning_calls": calls.get("planning_calls"),
        "repair_calls": calls.get("repair_calls"),
        "binding_calls": calls.get("binding_calls"),
        "embedding_calls": calls.get("embedding_calls"),
        "generative_inference_calls": calls.get("generative_inference_calls"),
        "total_model_api_calls": calls.get("total_model_api_calls"),
        "generative_input_tokens": tok.get("generative_input_total"),
        "generative_output_tokens": tok.get("generative_output_total"),
        "generative_combined_tokens": tok.get("generative_combined_total"),
        "embedding_tokens": tok.get("embedding_tokens"),
        "e2e_median_ms": round(e2e["median"], 3) if e2e.get("median") is not None else None,
        "e2e_p95_ms": round(e2e["p95"], 3) if e2e.get("p95") is not None else None,
        "tracked_cpu_time_s": round(res["tracked_cpu_time_total_s"], 3) if res.get("tracked_cpu_time_total_s") is not None else None,
        "block_cpu_time_s": round(res["block_tracked_cpu_time_total_s"], 3) if res.get("block_tracked_cpu_time_total_s") is not None else None,
        "ram_baseline_mb": round(res["ram_baseline_mb"], 2) if res.get("ram_baseline_mb") is not None else None,
        "ram_peak_sampled_mb": round(res["ram_peak_sampled_max_mb"], 2) if res.get("ram_peak_sampled_max_mb") is not None else None,
        "ram_incremental_peak_mb": round(res["ram_incremental_peak_max_mb"], 2) if res.get("ram_incremental_peak_max_mb") is not None else None,
        "vram_avg_mb": round(res["vram_avg_mb"], 2) if res.get("vram_avg_mb") is not None else None,
        "vram_peak_sampled_mb": round(res["vram_peak_sampled_max_mb"], 2) if res.get("vram_peak_sampled_max_mb") is not None else None,
        "block_gross_gpu_energy_j": round(res["block_gross_gpu_energy_j"], 3) if res.get("block_gross_gpu_energy_j") is not None else None,
        "block_net_gpu_energy_j": round(res["block_baseline_adjusted_gpu_energy_j"], 3) if res.get("block_baseline_adjusted_gpu_energy_j") is not None else None,
    }


def export_all_tables() -> dict[str, Any]:
    """Export all E1-E8 tables, lifecycle costs, break-even, and corrected reliability breakdown."""
    acq_list = json.loads((P8_ROOT / "P8_FIVE_MODEL_ACQUISITION.json").read_text(encoding="utf-8"))
    _write_csv(P9_OUT / "FINAL_ACQUISITION_RESULTS.csv", acq_list)
    acq_by_slug = {x["slug"]: x for x in acq_list}

    e1_sum = json.loads((P8_ROOT / "E1_SUMMARIES.json").read_text(encoding="utf-8"))
    e2_sum = json.loads((P8_ROOT / "E2_SUMMARIES.json").read_text(encoding="utf-8"))
    e3_sum = json.loads((P8_ROOT / "E3_SUMMARIES.json").read_text(encoding="utf-8"))
    e5_list = json.loads((P8_ROOT / "E5_ONLINE_RESULTS.json").read_text(encoding="utf-8"))
    e6_sum = json.loads((P8_ROOT / "E6_ABLATION_SUMMARIES.json").read_text(encoding="utf-8"))
    e7_sum = json.loads((P8_ROOT / "E7_CPU_RESULTS.json").read_text(encoding="utf-8"))
    e8_sum = json.loads((P8_ROOT / "E8_SCALABILITY_POLLUTION.json").read_text(encoding="utf-8"))

    # E1 Native Memory
    e1_rows = []
    for m in ALL_MODELS:
        for base, suffix in [("B1_FRESH", "b1_fresh"), ("B6_HYBRID", "b6_hybrid")]:
            rid = f"p8_e1_{m}_{suffix}"
            e1_rows.append(_extract_common_run_row("E1", rid, m, base, e1_sum[rid]))
    _write_csv(P9_OUT / "FINAL_NATIVE_MEMORY_RESULTS.csv", e1_rows)

    # E2 Baselines (+ E1 B1/B6 for the 3 E2 models for complete comparison)
    e2_rows = []
    for rid, s in e2_sum.items():
        if rid == "p8_e2_b0_deterministic":
            e2_rows.append(_extract_common_run_row("E2", rid, "deterministic_only", "B0_DETERMINISTIC", s))
        else:
            # format p8_e2_<model>_<baseline>
            rest = rid[len("p8_e2_") :]
            matched_m = next(m for m in ALL_MODELS if rest.startswith(m + "_"))
            base = rest[len(matched_m) + 1 :]
            e2_rows.append(_extract_common_run_row("E2", rid, matched_m, base.upper(), s))
    _write_csv(P9_OUT / "FINAL_BASELINE_COMPARISON.csv", e2_rows)

    # E3 Shared Memory (source = qwen3.5_4b native verified bank)
    e3_rows = []
    for rid, s in e3_sum.items():
        rest = rid[len("p8_e3_shared_q4b_") :]
        matched_m = next(m for m in ALL_MODELS if rest.startswith(m + "_"))
        base = rest[len(matched_m) + 1 :]
        row = _extract_common_run_row("E3", rid, matched_m, f"SHARED_{base.upper()}", s)
        row["source_model"] = "qwen3.5_4b"
        row["source_acq_gen_tokens"] = acq_by_slug["qwen3.5_4b"]["combined_tokens"]
        row["source_acq_emb_tokens"] = acq_by_slug["qwen3.5_4b"]["b6_derivation_emb_tokens"]
        row["source_acq_gpu_energy_j"] = acq_by_slug["qwen3.5_4b"]["gross_gpu_energy_j"]
        e3_rows.append(row)
    _write_csv(P9_OUT / "FINAL_SHARED_MEMORY_RESULTS.csv", e3_rows)

    # E4 Resource Comparison across all E1 + E2 + E3 runs
    res_rows = e1_rows + e2_rows + [{k: v for k, v in r.items() if k in e1_rows[0]} for r in e3_rows]
    _write_csv(P9_OUT / "FINAL_RESOURCE_COMPARISON.csv", res_rows)

    # E5 Online Acquisition & Break-even
    e5_rows = []
    for x in e5_list:
        row = dict(x)
        row["b6_minus_b1_correct"] = x["b6_correct"] - x["b1_correct"]
        row["b6_minus_b1_gen_tokens"] = x["b6_tokens"] - x["b1_tokens"]
        row["b6_minus_b1_gpu_j"] = round(x["b6_gpu_j"] - x["b1_gpu_j"], 3)
        row["b6_token_savings_pct"] = round(((x["b1_tokens"] - x["b6_tokens"]) / x["b1_tokens"]) * 100.0, 2) if x["b1_tokens"] else None
        row["b6_energy_savings_pct"] = round(((x["b1_gpu_j"] - x["b6_gpu_j"]) / x["b1_gpu_j"]) * 100.0, 2) if x["b1_gpu_j"] else None
        e5_rows.append(row)
    _write_csv(P9_OUT / "FINAL_ONLINE_RESULTS.csv", e5_rows)

    # Break-even summary by recurrence_pct (aggregated across ordering x rep)
    be_rows = []
    for rec_pct in sorted({x["recurrence_pct"] for x in e5_list}):
        sub = [x for x in e5_list if x["recurrence_pct"] == rec_pct]
        b1_tok = sum(x["b1_tokens"] for x in sub)
        b6_tok = sum(x["b6_tokens"] for x in sub)
        b6_emb = sum(x["b6_emb_tokens"] for x in sub)
        b1_j = sum(x["b1_gpu_j"] for x in sub)
        b6_j = sum(x["b6_gpu_j"] for x in sub)
        be_rows.append(
            {
                "recurrence_pct": rec_pct,
                "runs_per_arm": len(sub),
                "total_tasks_per_arm": len(sub) * 20,
                "b1_correct_sum": sum(x["b1_correct"] for x in sub),
                "b6_correct_sum": sum(x["b6_correct"] for x in sub),
                "b1_gen_tokens_sum": b1_tok,
                "b6_gen_tokens_sum": b6_tok,
                "b6_emb_tokens_sum": b6_emb,
                "gen_token_savings": b1_tok - b6_tok,
                "gen_token_breakeven_achieved": b6_tok <= b1_tok,
                "b1_gpu_energy_j_sum": round(b1_j, 3),
                "b6_gpu_energy_j_sum": round(b6_j, 3),
                "gpu_energy_savings_j": round(b1_j - b6_j, 3),
                "gpu_energy_breakeven_achieved": b6_j <= b1_j,
                "b6_reuse_events_sum": sum(x["b6_reuse_events"] for x in sub),
                "b6_admitted_sum": sum(x["b6_admitted"] for x in sub),
                "cpu_time_breakeven_status": "aggregate_only_not_fabricated_per_round",
                "latency_breakeven_status": "aggregate_only_not_fabricated_per_round",
            }
        )
    _write_csv(P9_OUT / "FINAL_BREAK_EVEN_RESULTS.csv", be_rows)

    # E6 Controlled Ablations + trace verification
    e6_rows = []
    for var_name, s in e6_sum.items():
        rid = f"p8_e6_{var_name}"
        raw_path = P8_ROOT / "e6_runs" / rid / "RAW_RUNS.jsonl"
        ev_counts: Counter[str] = Counter()
        for rec in _load_jsonl(raw_path):
            for ev in rec.get("architecture_events", []):
                ev_counts[ev.get("event", "unknown")] += 1
        row = _extract_common_run_row("E6", rid, "qwen3.5_4b", var_name, s)
        row["intervention_note"] = (
            "Combined intervention: also disables multi-stage parameter-generalized retrieval"
            if var_name == "no_param_generalization"
            else "Single-component switch"
        )
        row["exact_lookup_hits"] = ev_counts.get("exact_lookup_hit", 0)
        row["semantic_retrieval_hits"] = ev_counts.get("semantic_retrieval_hit", 0)
        row["slm_binding_calls"] = s.get("calls", {}).get("binding_calls", 0)
        e6_rows.append(row)
    _write_csv(P9_OUT / "FINAL_ABLATION_RESULTS.csv", e6_rows)

    # E7 CPU-placement diagnostics
    e7_rows = []
    for rid, entry in e7_sum.items():
        s = entry["summary"]
        model = "lfm3_1.7b" if "lfm3" in rid else "qwen3.5_2b"
        base = "B1_FRESH" if rid.endswith("_b1") else "B6_HYBRID"
        row = _extract_common_run_row("E7", rid, model, base, s)
        ps = entry.get("ps_snapshot", [])
        emb_vram = next((m.get("size_vram_bytes", 0) for m in ps if "embeddinggemma" in m.get("name", "")), 0)
        lm_vram = next((m.get("size_vram_bytes", 0) for m in ps if "embeddinggemma" not in m.get("name", "")), 0)
        row["lm_cpu_placement_verified"] = entry.get("lm_cpu_placement_verified")
        row["lm_vram_bytes"] = lm_vram
        row["embeddinggemma_vram_bytes"] = emb_vram
        row["fully_cpu_only"] = (lm_vram == 0 and emb_vram == 0)
        e7_rows.append(row)
    _write_csv(P9_OUT / "FINAL_CPU_RESULTS.csv", e7_rows)

    # E8 Scalability & Pollution
    e8_rows = []
    pol = e8_sum.get("pollution", {})
    for sc in e8_sum.get("scalability", []):
        e8_rows.append(
            {
                "total_skills": sc["total_skills"],
                "distractors": sc["distractors"],
                "db_bytes": sc["db_bytes"],
                "avg_ms_per_task": sc["avg_ms_per_task"],
                "distractor_selections": sc["distractor_selections"],
                "pollution_tested": pol.get("tested"),
                "pollution_admission_rejected": pol.get("admission_rejected"),
                "pollution_runtime_caught": pol.get("runtime_caught"),
                "pollution_quarantined": pol.get("quarantined"),
            }
        )
    _write_csv(P9_OUT / "FINAL_SCALABILITY_RESULTS.csv", e8_rows)

    # Complete Lifecycle Costs (Evaluation-only vs Complete Lifecycle)
    lc_rows = []
    for m in ALL_MODELS:
        acq_m = acq_by_slug[m]
        b1_r = next(r for r in e1_rows if r["model"] == m and r["baseline"] == "B1_FRESH")
        b6_r = next(r for r in e1_rows if r["model"] == m and r["baseline"] == "B6_HYBRID")
        lc_rows.append(
            {
                "regime": "E1_NATIVE",
                "model": m,
                "source_model": m,
                "eval_b1_gen_tokens": b1_r["generative_combined_tokens"],
                "eval_b6_gen_tokens": b6_r["generative_combined_tokens"],
                "eval_b6_emb_tokens": b6_r["embedding_tokens"],
                "source_acq_gen_tokens": acq_m["combined_tokens"],
                "source_acq_emb_tokens": acq_m["b6_derivation_emb_tokens"],
                "lifecycle_b6_gen_tokens": b6_r["generative_combined_tokens"] + acq_m["combined_tokens"],
                "lifecycle_b6_emb_tokens": b6_r["embedding_tokens"] + acq_m["b6_derivation_emb_tokens"],
                "eval_only_gen_token_savings": b1_r["generative_combined_tokens"] - b6_r["generative_combined_tokens"],
                "lifecycle_gen_token_savings": b1_r["generative_combined_tokens"] - (b6_r["generative_combined_tokens"] + acq_m["combined_tokens"]),
                "eval_b1_gpu_energy_j": b1_r["block_gross_gpu_energy_j"],
                "eval_b6_gpu_energy_j": b6_r["block_gross_gpu_energy_j"],
                "source_acq_gpu_energy_j": acq_m["gross_gpu_energy_j"],
                "lifecycle_b6_gpu_energy_j": round(b6_r["block_gross_gpu_energy_j"] + acq_m["gross_gpu_energy_j"], 3),
                "eval_only_gpu_energy_savings_j": round(b1_r["block_gross_gpu_energy_j"] - b6_r["block_gross_gpu_energy_j"], 3),
                "lifecycle_gpu_energy_savings_j": round(b1_r["block_gross_gpu_energy_j"] - (b6_r["block_gross_gpu_energy_j"] + acq_m["gross_gpu_energy_j"]), 3),
            }
        )
    q4b_acq = acq_by_slug["qwen3.5_4b"]
    for r in e3_rows:
        b1_r = next(x for x in e1_rows if x["model"] == r["model"] and x["baseline"] == "B1_FRESH")
        lc_rows.append(
            {
                "regime": f"E3_{r['baseline']}",
                "model": r["model"],
                "source_model": "qwen3.5_4b",
                "eval_b1_gen_tokens": b1_r["generative_combined_tokens"],
                "eval_b6_gen_tokens": r["generative_combined_tokens"],
                "eval_b6_emb_tokens": r["embedding_tokens"],
                "source_acq_gen_tokens": q4b_acq["combined_tokens"],
                "source_acq_emb_tokens": q4b_acq["b6_derivation_emb_tokens"],
                "lifecycle_b6_gen_tokens": r["generative_combined_tokens"] + q4b_acq["combined_tokens"],
                "lifecycle_b6_emb_tokens": r["embedding_tokens"] + q4b_acq["b6_derivation_emb_tokens"],
                "eval_only_gen_token_savings": b1_r["generative_combined_tokens"] - r["generative_combined_tokens"],
                "lifecycle_gen_token_savings": b1_r["generative_combined_tokens"] - (r["generative_combined_tokens"] + q4b_acq["combined_tokens"]),
                "eval_b1_gpu_energy_j": b1_r["block_gross_gpu_energy_j"],
                "eval_b6_gpu_energy_j": r["block_gross_gpu_energy_j"],
                "source_acq_gpu_energy_j": q4b_acq["gross_gpu_energy_j"],
                "lifecycle_b6_gpu_energy_j": round(r["block_gross_gpu_energy_j"] + q4b_acq["gross_gpu_energy_j"], 3),
                "eval_only_gpu_energy_savings_j": round(b1_r["block_gross_gpu_energy_j"] - r["block_gross_gpu_energy_j"], 3),
                "lifecycle_gpu_energy_savings_j": round(b1_r["block_gross_gpu_energy_j"] - (r["block_gross_gpu_energy_j"] + q4b_acq["gross_gpu_energy_j"]), 3),
            }
        )
    _write_csv(P9_OUT / "FINAL_LIFECYCLE_COSTS.csv", lc_rows)

    # Corrected Reliability Breakdown from RAW_RUNS.jsonl (fixing invalid_request=0 bug)
    eval_bm = {r["task_id"]: r for r in _load_jsonl(P8_ROOT / "benchmark" / "phase8_heldout_eval.jsonl")}
    rel_rows = []
    for grp_dir, run_rows in [("e1_runs", e1_rows), ("e2_runs", e2_rows), ("e3_runs", e3_rows)]:
        for rr in run_rows:
            raw_path = P8_ROOT / grp_dir / rr["run_id"] / "RAW_RUNS.jsonl"
            recs = _load_jsonl(raw_path)
            sup = [x for x in recs if not eval_bm[x["task_id"]]["template_id"].startswith("cat_F_")]
            inv = [x for x in recs if eval_bm[x["task_id"]]["task_family"] == "invalid_request"]
            uns = [x for x in recs if eval_bm[x["task_id"]]["task_family"] == "unsupported_request"]
            amb = [x for x in recs if eval_bm[x["task_id"]]["task_family"] == "ambiguous_request"]
            rel_rows.append(
                {
                    "group": rr["group"],
                    "run_id": rr["run_id"],
                    "model": rr["model"],
                    "baseline": rr["baseline"],
                    "supported_n": len(sup),
                    "supported_correct": sum(1 for x in sup if x["scoring"]["correct"] is True),
                    "supported_incorrect": sum(1 for x in sup if x["scoring"]["correct"] is False),
                    "supported_false_rejection": sum(1 for x in sup if x["terminal_status"] in {"rejected_appropriately", "clarified"}),
                    "incompatible_reuse": sum(1 for x in sup if x["scoring"].get("failure_class") == "incompatible_reuse"),
                    "fallback_triggered": sum(1 for x in sup if x.get("fallback_triggered")),
                    "fallback_failed": sum(1 for x in sup if x.get("fallback_triggered") and x["scoring"]["correct"] is False),
                    "invalid_n": len(inv),
                    "invalid_rejected_ok": sum(1 for x in inv if x["scoring"].get("appropriate_rejection") is True),
                    "invalid_false_accept": sum(1 for x in inv if x["terminal_status"] == "completed"),
                    "unsupported_n": len(uns),
                    "unsupported_rejected_ok": sum(1 for x in uns if x["scoring"].get("appropriate_rejection") is True),
                    "unsupported_false_accept": sum(1 for x in uns if x["terminal_status"] == "completed"),
                    "ambiguous_n": len(amb),
                    "ambiguous_clarified_ok": sum(1 for x in amb if x["scoring"].get("appropriate_clarification") is True),
                    "ambiguous_false_exec": sum(1 for x in amb if x["terminal_status"] == "completed"),
                }
            )
    _write_csv(P9_OUT / "FINAL_RELIABILITY_BREAKDOWN.csv", rel_rows)

    return {
        "e1_count": len(e1_rows),
        "e2_count": len(e2_rows),
        "e3_count": len(e3_rows),
        "e5_count": len(e5_rows),
        "e6_count": len(e6_rows),
        "e7_count": len(e7_rows),
        "e8_count": len(e8_rows),
        "reliability_count": len(rel_rows),
    }


def main() -> None:
    P9_OUT.mkdir(parents=True, exist_ok=True)
    bm_audit = audit_benchmark_integrity()
    comp_audit, _ = audit_completeness_and_revisions()
    stat_rows = audit_statistics()
    counts = export_all_tables()
    print(
        json.dumps(
            {
                "benchmark_checksum_match": bm_audit["checksum_match"],
                "executed_manifest_runs": comp_audit["executed_manifest_runs_total"],
                "executed_manifest_completed_attempts": comp_audit["executed_manifest_completed_attempts"],
                "stat_comparisons": len(stat_rows),
                "export_counts": counts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
