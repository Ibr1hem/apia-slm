"""Generate all 18 publication-ready technical figures (SVG, PDF, PNG) from Phase 9 CSVs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
P9_OUT = REPO_ROOT / "runs" / "phase9_package"
FIG_DIR = P9_OUT / "figures"

MODEL_ORDER = ["lfm3_1.7b", "qwen3.5_2b", "granite4.2_3b", "qwen3.5_4b", "qwen3.5_9b"]
MODEL_LABELS = {
    "lfm3_1.7b": "LFM3 1.7B",
    "qwen3.5_2b": "Qwen 3.5 2B",
    "granite4.2_3b": "Granite 4.2 3B",
    "qwen3.5_4b": "Qwen 3.5 4B",
    "qwen3.5_9b": "Qwen 3.5 9B",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_GRAY = "#666666"


def _read_csv(name: str) -> list[dict[str, str]]:
    with (P9_OUT / name).open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("svg", "pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def _lookup(rows: list[dict[str, str]], **filters: str) -> dict[str, str]:
    for r in rows:
        if all(r.get(k) == v for k, v in filters.items()):
            return r
    raise KeyError(f"Row not found for {filters}")


def make_all_figures() -> list[str]:
    e1 = _read_csv("FINAL_NATIVE_MEMORY_RESULTS.csv")
    e2 = _read_csv("FINAL_BASELINE_COMPARISON.csv")
    e3 = _read_csv("FINAL_SHARED_MEMORY_RESULTS.csv")
    acq = _read_csv("FINAL_ACQUISITION_RESULTS.csv")
    stats = _read_csv("FINAL_STATISTICAL_RESULTS.csv")
    be = _read_csv("FINAL_BREAK_EVEN_RESULTS.csv")
    e6 = _read_csv("FINAL_ABLATION_RESULTS.csv")
    e7 = _read_csv("FINAL_CPU_RESULTS.csv")
    e8 = _read_csv("FINAL_SCALABILITY_RESULTS.csv")
    rel = _read_csv("FINAL_RELIABILITY_BREAKDOWN.csv")

    created: list[str] = []
    x = np.arange(len(MODEL_ORDER))
    w = 0.36
    xlabels = [MODEL_LABELS[m] for m in MODEL_ORDER]

    # 1. Native memory accuracy
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b1_v = [float(_lookup(e1, model=m, baseline="B1_FRESH")["supported_acc"]) * 100 for m in MODEL_ORDER]
    b6_v = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["supported_acc"]) * 100 for m in MODEL_ORDER]
    ax.bar(x - w / 2, b1_v, w, label="B1 Fresh Planning", color=C_GRAY)
    ax.bar(x + w / 2, b6_v, w, label="B6 Hybrid (Native APIA)", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Supported Accuracy (%, N=520)")
    ax.set_title("E1: Native Memory Supported Accuracy Across Five Models (N=520)")
    ax.set_ylim(0, 100)
    ax.legend()
    _save_fig(fig, "fig01_native_accuracy")
    created.append("fig01_native_accuracy")

    # 2. Generative tokens
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b1_t = [float(_lookup(e1, model=m, baseline="B1_FRESH")["generative_combined_tokens"]) / 1e6 for m in MODEL_ORDER]
    b6_t = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["generative_combined_tokens"]) / 1e6 for m in MODEL_ORDER]
    ax.bar(x - w / 2, b1_t, w, label="B1 Fresh Planning", color=C_GRAY)
    ax.bar(x + w / 2, b6_t, w, label="B6 Hybrid (Native APIA)", color=C_GREEN)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Generative Tokens (Millions, N=600)")
    ax.set_title("E1: Generative Token Consumption (Excludes Embedding Tokens)")
    ax.legend()
    _save_fig(fig, "fig02_generative_tokens")
    created.append("fig02_generative_tokens")

    # 3. Median and P95 latency
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    b1_med = [float(_lookup(e1, model=m, baseline="B1_FRESH")["e2e_median_ms"]) for m in MODEL_ORDER]
    b6_med = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["e2e_median_ms"]) for m in MODEL_ORDER]
    b1_p95 = [float(_lookup(e1, model=m, baseline="B1_FRESH")["e2e_p95_ms"]) for m in MODEL_ORDER]
    b6_p95 = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["e2e_p95_ms"]) for m in MODEL_ORDER]
    ax.bar(x - w / 2, b1_med, w, label="B1 Median", color=C_GRAY)
    ax.bar(x + w / 2, b6_med, w, label="B6 Median", color=C_BLUE)
    ax.errorbar(x - w / 2, b1_med, yerr=[np.zeros(5), np.array(b1_p95) - np.array(b1_med)], fmt="none", ecolor="black", capsize=3, label="P95 Upper")
    ax.errorbar(x + w / 2, b6_med, yerr=[np.zeros(5), np.array(b6_p95) - np.array(b6_med)], fmt="none", ecolor=C_ORANGE, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("End-to-End Latency (ms, Median & P95, N=600)")
    ax.set_title("E1: End-to-End Latency Across Five Models")
    ax.legend()
    _save_fig(fig, "fig03_latency_median_p95")
    created.append("fig03_latency_median_p95")

    # 4. GPU board energy
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b1_e = [float(_lookup(e1, model=m, baseline="B1_FRESH")["block_gross_gpu_energy_j"]) / 1000.0 for m in MODEL_ORDER]
    b6_e = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["block_gross_gpu_energy_j"]) / 1000.0 for m in MODEL_ORDER]
    ax.bar(x - w / 2, b1_e, w, label="B1 Gross GPU Energy", color=C_GRAY)
    ax.bar(x + w / 2, b6_e, w, label="B6 Gross GPU Energy", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("GPU Board Energy (kJ, N=600)")
    ax.set_title("E4: GPU Board Energy Across E1 Runs")
    ax.legend()
    _save_fig(fig, "fig04_gpu_energy")
    created.append("fig04_gpu_energy")

    # 5. CPU time
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    b1_c = [float(_lookup(e1, model=m, baseline="B1_FRESH")["tracked_cpu_time_s"]) for m in MODEL_ORDER]
    b6_c = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["tracked_cpu_time_s"]) for m in MODEL_ORDER]
    ax.bar(x - w / 2, b1_c, w, label="B1 Tracked CPU Time", color=C_GRAY)
    ax.bar(x + w / 2, b6_c, w, label="B6 Tracked CPU Time", color=C_PURPLE)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Tracked CPU Time (s, N=600)")
    ax.set_title("E4: Tracked Process CPU Time Across E1 Runs")
    ax.legend()
    _save_fig(fig, "fig05_cpu_time")
    created.append("fig05_cpu_time")

    # 6. RAM & VRAM comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    b1_vram = [float(_lookup(e1, model=m, baseline="B1_FRESH")["vram_peak_sampled_mb"]) / 1024.0 for m in MODEL_ORDER]
    b6_vram = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["vram_peak_sampled_mb"]) / 1024.0 for m in MODEL_ORDER]
    b1_ram = [float(_lookup(e1, model=m, baseline="B1_FRESH")["ram_incremental_peak_mb"]) for m in MODEL_ORDER]
    b6_ram = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["ram_incremental_peak_mb"]) for m in MODEL_ORDER]
    ax1.bar(x - w / 2, b1_vram, w, label="B1", color=C_GRAY)
    ax1.bar(x + w / 2, b6_vram, w, label="B6", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, rotation=20, ha="right")
    ax1.set_ylabel("Peak Sampled Device VRAM (GiB)")
    ax1.set_title("Peak Device VRAM")
    ax1.legend()
    ax2.bar(x - w / 2, b1_ram, w, label="B1", color=C_GRAY)
    ax2.bar(x + w / 2, b6_ram, w, label="B6", color=C_SKY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, rotation=20, ha="right")
    ax2.set_ylabel("Incremental Peak RAM (MB)")
    ax2.set_title("Incremental RAM Above Baseline")
    ax2.legend()
    _save_fig(fig, "fig06_ram_vram")
    created.append("fig06_ram_vram")

    # 7. Accuracy-efficiency tradeoff (E1 + E2 + E3)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for grp_rows, label, color, marker in [
        (e1, "E1 Native (B1/B6)", C_BLUE, "o"),
        (e2, "E2 Baselines (B0, B2-B5)", C_ORANGE, "s"),
        (e3, "E3 Shared Qwen-4B Bank", C_GREEN, "^"),
    ]:
        xs = [float(r["generative_combined_tokens"]) / 1e6 for r in grp_rows]
        ys = [float(r["supported_acc"]) * 100 for r in grp_rows]
        ax.scatter(xs, ys, label=label, color=color, marker=marker, alpha=0.85, s=45)
    ax.set_xlabel("Generative Tokens (Millions, N=600)")
    ax.set_ylabel("Supported Accuracy (%, N=520)")
    ax.set_title("Accuracy vs. Generative Token Cost Across E1, E2, and E3 (38 Runs)")
    ax.legend()
    _save_fig(fig, "fig07_accuracy_efficiency_tradeoff")
    created.append("fig07_accuracy_efficiency_tradeoff")

    # 8. E2 Baseline comparison (3 models)
    e2_models = ["qwen3.5_2b", "qwen3.5_4b", "qwen3.5_9b"]
    e2_bases = ["B2_STRICT", "B2_FALLBACK", "B3_SEMANTIC", "B4_RAG", "B5_STRUCTURAL"]
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    xm = np.arange(len(e2_models))
    bw = 0.13
    colors_b = [C_GRAY, C_SKY, C_GOLD, C_PURPLE, C_GREEN]
    for i, b in enumerate(e2_bases):
        vals = [float(_lookup(e2, model=m, baseline=b)["supported_acc"]) * 100 for m in e2_models]
        ax.bar(xm + (i - 2) * bw, vals, bw, label=b, color=colors_b[i])
    b0_acc = float(_lookup(e2, model="deterministic_only", baseline="B0_DETERMINISTIC")["supported_acc"]) * 100
    ax.axhline(b0_acc, color="black", linestyle="--", linewidth=1.2, label=f"B0 Deterministic ({b0_acc:.1f}%)")
    ax.set_xticks(xm)
    ax.set_xticklabels([MODEL_LABELS[m] for m in e2_models])
    ax.set_ylabel("Supported Accuracy (%, N=520)")
    ax.set_title("E2: Baseline Comparison Across 3 Models (Including B2 Strict Diagnostic)")
    ax.set_ylim(0, 105)
    ax.legend(ncol=2)
    _save_fig(fig, "fig08_baseline_comparison")
    created.append("fig08_baseline_comparison")

    # 9. Acquisition and verified skill coverage
    fig, ax1 = plt.subplots(figsize=(7.4, 4.2))
    acq_map = {r["slug"]: r for r in acq}
    ora = [int(acq_map[m]["oracle_correct"]) for m in MODEL_ORDER]
    adm = [int(acq_map[m]["skills_admitted"]) for m in MODEL_ORDER]
    cov = [float(_lookup(e1, model=m, baseline="B6_HYBRID")["procedural_coverage_direct"]) * 100 for m in MODEL_ORDER]
    ax1.bar(x - w / 2, ora, w, label="Acquisition Oracle-Correct (of 48)", color=C_SKY)
    ax1.bar(x + w / 2, adm, w, label="Verified Skills Admitted", color=C_BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Acquisition Tasks / Admitted Skills (N=48)")
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, cov, color=C_ORANGE, marker="o", linewidth=2, label="Held-Out Direct Coverage (%)")
    ax2.set_ylabel("Held-Out Direct Procedural Coverage (%)")
    ax1.set_title("Native Acquisition (48 Tasks) and Held-Out Direct Procedural Coverage")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left")
    _save_fig(fig, "fig09_acquisition_coverage")
    created.append("fig09_acquisition_coverage")

    # 10. Native vs Shared memory (3 smaller models)
    e3_models = ["lfm3_1.7b", "qwen3.5_2b", "granite4.2_3b"]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    x3 = np.arange(len(e3_models))
    bw = 0.15
    series10 = [
        ("B1 Fresh", e1, "B1_FRESH", C_GRAY),
        ("Native B6 Hybrid", e1, "B6_HYBRID", C_SKY),
        ("Shared B6 Det", e3, "SHARED_B6_DET", C_GOLD),
        ("Shared B6 SLM", e3, "SHARED_B6_SLM", C_PURPLE),
        ("Shared B6 Hybrid", e3, "SHARED_B6_HYBRID", C_BLUE),
    ]
    for i, (lbl, tbl, bname, col) in enumerate(series10):
        vals = [float(_lookup(tbl, model=m, baseline=bname)["supported_acc"]) * 100 for m in e3_models]
        ax.bar(x3 + (i - 2) * bw, vals, bw, label=lbl, color=col)
    ax.set_xticks(x3)
    ax.set_xticklabels([MODEL_LABELS[m] for m in e3_models])
    ax.set_ylabel("Supported Accuracy (%, N=520)")
    ax.set_title("E3: Native vs. Shared Qwen-4B Verified Memory")
    ax.set_ylim(0, 100)
    ax.legend(ncol=2)
    _save_fig(fig, "fig10_native_vs_shared_memory")
    created.append("fig10_native_vs_shared_memory")

    # 11. Shared Memory vs Shared RAG
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.8))
    sh_hyb_acc = [float(_lookup(e3, model=m, baseline="SHARED_B6_HYBRID")["supported_acc"]) * 100 for m in e3_models]
    sh_rag_acc = [float(_lookup(e3, model=m, baseline="SHARED_B4_RAG")["supported_acc"]) * 100 for m in e3_models]
    sh_hyb_tok = [float(_lookup(e3, model=m, baseline="SHARED_B6_HYBRID")["generative_combined_tokens"]) / 1e6 for m in e3_models]
    sh_rag_tok = [float(_lookup(e3, model=m, baseline="SHARED_B4_RAG")["generative_combined_tokens"]) / 1e6 for m in e3_models]
    ax1.bar(x3 - w / 2, sh_hyb_acc, w, label="Shared B6 Hybrid", color=C_BLUE)
    ax1.bar(x3 + w / 2, sh_rag_acc, w, label="Shared B4 RAG", color=C_ORANGE)
    ax1.set_xticks(x3)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in e3_models])
    ax1.set_ylabel("Supported Accuracy (%, N=520)")
    ax1.set_title("Shared Memory vs. Shared RAG: Accuracy")
    ax1.legend()
    ax2.bar(x3 - w / 2, sh_hyb_tok, w, label="Shared B6 Hybrid", color=C_BLUE)
    ax2.bar(x3 + w / 2, sh_rag_tok, w, label="Shared B4 RAG", color=C_ORANGE)
    ax2.set_xticks(x3)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in e3_models])
    ax2.set_ylabel("Generative Tokens (Millions)")
    ax2.set_title("Shared Memory vs. Shared RAG: Tokens")
    ax2.legend()
    _save_fig(fig, "fig11_shared_memory_vs_shared_rag")
    created.append("fig11_shared_memory_vs_shared_rag")

    # 12. Paired accuracy-difference forest plot (ordinary vs cluster-aware)
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    y_pos = np.arange(len(MODEL_ORDER))
    st_map = {r["model"]: r for r in stats}
    for idx, m in enumerate(MODEL_ORDER):
        r = st_map[m]
        diff = float(r["abs_diff_b6_minus_b1"]) * 100
        olo = float(r["ord_ci_low"]) * 100
        ohi = float(r["ord_ci_high"]) * 100
        clo = float(r["cluster_fam_ci_low"]) * 100
        chi = float(r["cluster_fam_ci_high"]) * 100
        ax.errorbar(diff, idx + 0.14, xerr=[[diff - olo], [ohi - diff]], fmt="s", color=C_GRAY, capsize=3, label="Ordinary 95% CI" if idx == 0 else "")
        ax.errorbar(diff, idx - 0.14, xerr=[[diff - clo], [chi - diff]], fmt="o", color=C_BLUE, capsize=4, label="Cluster-Aware 95% CI (k=22)" if idx == 0 else "")
    ax.axvline(-3.0, color=C_ORANGE, linestyle="--", linewidth=1.4, label="Non-Inferiority Margin (-3.0 pp)")
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{MODEL_LABELS[m]} ({st_map[m]['role']})" for m in MODEL_ORDER])
    ax.set_xlabel("Accuracy Difference B6_HYBRID - B1_FRESH (Percentage Points, N=520)")
    ax.set_title("E1 Paired Accuracy Difference: Ordinary vs. Cluster-Aware 95% CIs")
    ax.legend(loc="lower right")
    _save_fig(fig, "fig12_paired_forest_plot")
    created.append("fig12_paired_forest_plot")

    # 13. Online recurrence & lifecycle cost curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9))
    recs = [int(r["recurrence_pct"]) for r in be]
    b1_c_rec = [int(r["b1_correct_sum"]) / int(r["total_tasks_per_arm"]) * 100 for r in be]
    b6_c_rec = [int(r["b6_correct_sum"]) / int(r["total_tasks_per_arm"]) * 100 for r in be]
    b1_t_rec = [int(r["b1_gen_tokens_sum"]) / 1000.0 for r in be]
    b6_t_rec = [int(r["b6_gen_tokens_sum"]) / 1000.0 for r in be]
    ax1.plot(recs, b1_c_rec, marker="s", color=C_GRAY, label="B1 Fresh")
    ax1.plot(recs, b6_c_rec, marker="o", color=C_BLUE, label="B6 Online")
    ax1.set_xlabel("Recurrence Level (%)")
    ax1.set_ylabel("Correctness (%, 80 tasks/level)")
    ax1.set_title("E5: Online Recurrence Accuracy")
    ax1.legend()
    ax2.plot(recs, b1_t_rec, marker="s", color=C_GRAY, label="B1 Fresh")
    ax2.plot(recs, b6_t_rec, marker="o", color=C_GREEN, label="B6 Online")
    ax2.set_xlabel("Recurrence Level (%)")
    ax2.set_ylabel("Generative Tokens (Thousands)")
    ax2.set_title("E5: Online Generative Token Cost")
    ax2.legend()
    _save_fig(fig, "fig13_online_recurrence_curves")
    created.append("fig13_online_recurrence_curves")

    # 14. Break-even curves
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    tok_sav = [(int(r["b1_gen_tokens_sum"]) - int(r["b6_gen_tokens_sum"])) / int(r["b1_gen_tokens_sum"]) * 100 for r in be]
    eng_sav = [(float(r["b1_gpu_energy_j_sum"]) - float(r["b6_gpu_energy_j_sum"])) / float(r["b1_gpu_energy_j_sum"]) * 100 for r in be]
    ax.plot(recs, tok_sav, marker="o", color=C_GREEN, linewidth=2, label="Generative Token Savings (%)")
    ax.plot(recs, eng_sav, marker="s", color=C_ORANGE, linewidth=2, label="GPU Board Energy Savings (%)")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Break-Even (0%)")
    ax.set_xlabel("Recurrence Level (%)")
    ax.set_ylabel("Net Online Savings vs. B1 Fresh (%)")
    ax.set_title("E5: Observed Online Break-Even Across Recurrence Levels (Qwen 3.5 4B)")
    ax.legend()
    _save_fig(fig, "fig14_breakeven_curves")
    created.append("fig14_breakeven_curves")

    # 15. Controlled ablations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.2))
    ab_labels = [
        "Full B6 Hybrid" if r["baseline"] == "full_b6_hybrid"
        else ("No Param Gen (Combined)" if r["baseline"] == "no_param_generalization" else r["baseline"].replace("_", " "))
        for r in e6
    ]
    y_ab = np.arange(len(e6))
    ab_acc = [float(r["supported_acc"]) * 100 for r in e6]
    ab_tok = [float(r["generative_combined_tokens"]) / 1000.0 for r in e6]
    ax1.barh(y_ab, ab_acc, color=C_BLUE)
    ax1.set_yticks(y_ab)
    ax1.set_yticklabels(ab_labels)
    ax1.set_xlabel("Supported Accuracy (%, N=104)")
    ax1.set_title("E6: Ablation Accuracy (Qwen 3.5 4B, 120-Task Subset)")
    ax2.barh(y_ab, ab_tok, color=C_GREEN)
    ax2.set_yticks(y_ab)
    ax2.set_yticklabels(["" for _ in ab_labels])
    ax2.set_xlabel("Generative Tokens (Thousands, N=120)")
    ax2.set_title("E6: Ablation Generative Tokens")
    _save_fig(fig, "fig15_controlled_ablations")
    created.append("fig15_controlled_ablations")

    # 16. CPU placement diagnostics
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8))
    e7_m = ["lfm3_1.7b", "qwen3.5_2b"]
    x7 = np.arange(len(e7_m))
    b1_lat7 = [float(_lookup(e7, model=m, baseline="B1_FRESH")["e2e_median_ms"]) / 1000.0 for m in e7_m]
    b6_lat7 = [float(_lookup(e7, model=m, baseline="B6_HYBRID")["e2e_median_ms"]) / 1000.0 for m in e7_m]
    b1_acc7 = [float(_lookup(e7, model=m, baseline="B1_FRESH")["supported_acc"]) * 100 for m in e7_m]
    b6_acc7 = [float(_lookup(e7, model=m, baseline="B6_HYBRID")["supported_acc"]) * 100 for m in e7_m]
    ax1.bar(x7 - w / 2, b1_acc7, w, label="B1 Fresh (LM CPU)", color=C_GRAY)
    ax1.bar(x7 + w / 2, b6_acc7, w, label="B6 Hybrid (LM CPU, Emb GPU)", color=C_BLUE)
    ax1.set_xticks(x7)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in e7_m])
    ax1.set_ylabel("Supported Accuracy (%, N=25)")
    ax1.set_title("E7: CPU LM Placement Accuracy (N=30 Tasks)")
    ax1.legend()
    ax2.bar(x7 - w / 2, b1_lat7, w, label="B1 Fresh", color=C_GRAY)
    ax2.bar(x7 + w / 2, b6_lat7, w, label="B6 Hybrid", color=C_ORANGE)
    ax2.set_xticks(x7)
    ax2.set_xticklabels([MODEL_LABELS[m] for m in e7_m])
    ax2.set_ylabel("Median E2E Latency (s)")
    ax2.set_title("E7: CPU LM Placement Median Latency")
    ax2.legend()
    _save_fig(fig, "fig16_cpu_placement_diagnostics")
    created.append("fig16_cpu_placement_diagnostics")

    # 17. Scalability & pollution
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    sz = [int(r["total_skills"]) for r in e8]
    ms = [float(r["avg_ms_per_task"]) for r in e8]
    ax.plot(sz, ms, marker="o", color=C_BLUE, linewidth=2)
    for sx, sy in zip(sz, ms, strict=True):
        ax.annotate(f"{sy:.1f} ms\n(0 dist.)", (sx, sy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Verified Skill Bank Size (Skills)")
    ax.set_ylabel("Avg Retrieval Latency per Probe (ms, N=48)")
    ax.set_title("E8: Retrieval Scalability (30-380 Skills; 3/3 Polluted Skills Rejected)")
    ax.set_ylim(0, max(ms) * 1.35)
    _save_fig(fig, "fig17_scalability_pollution")
    created.append("fig17_scalability_pollution")

    # 18. Failure & reliability breakdown (E1 B1 vs B6)
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    e1_rel = [r for r in rel if r["group"] == "E1"]
    inv_b1 = [int(_lookup(e1_rel, model=m, baseline="B1_FRESH")["invalid_false_accept"]) for m in MODEL_ORDER]
    inv_b6 = [int(_lookup(e1_rel, model=m, baseline="B6_HYBRID")["invalid_false_accept"]) for m in MODEL_ORDER]
    uns_b1 = [int(_lookup(e1_rel, model=m, baseline="B1_FRESH")["unsupported_false_accept"]) for m in MODEL_ORDER]
    uns_b6 = [int(_lookup(e1_rel, model=m, baseline="B6_HYBRID")["unsupported_false_accept"]) for m in MODEL_ORDER]
    bw18 = 0.2
    ax.bar(x - 1.5 * bw18, inv_b1, bw18, label="B1 Invalid False Accept (of 30)", color=C_GRAY)
    ax.bar(x - 0.5 * bw18, inv_b6, bw18, label="B6 Invalid False Accept (of 30)", color=C_BLUE)
    ax.bar(x + 0.5 * bw18, uns_b1, bw18, label="B1 Unsupported False Accept (of 30)", color=C_GOLD)
    ax.bar(x + 1.5 * bw18, uns_b6, bw18, label="B6 Unsupported False Accept (of 30)", color=C_ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("False Acceptance Count")
    ax.set_title("E1 Control Reliability: Corrected Invalid (N=30) vs. Unsupported (N=30)")
    ax.legend(ncol=2)
    _save_fig(fig, "fig18_failure_distributions")
    created.append("fig18_failure_distributions")

    return created


def main() -> None:
    figs = make_all_figures()
    print(f"Generated {len(figs)} figures in {FIG_DIR} (SVG, PDF, PNG).")


if __name__ == "__main__":
    main()
