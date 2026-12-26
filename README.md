# APIA-SLM

**Procedural Memory in Small Language Models: An Empirical Study of Reuse, Accuracy, and Computational Trade-offs**

[![Offline CI](https://github.com/Ibr1hem/apia-slm/actions/workflows/ci.yml/badge.svg)](https://github.com/Ibr1hem/apia-slm/actions/workflows/ci.yml)

---

**Can a small AI model on your own computer do better by reusing steps that worked before, instead of planning every task from scratch?**

This is the experiment software, benchmark and results behind our preprint, [*Procedural Memory in Small Language Models*](https://www.researchsquare.com/article/rs-11919962/v1) (Research Square, 2026). The preprint has not been peer-reviewed.

## In short

We ran five local models (about 1.7 to 9 billion parameters) on 600 tasks involving files, tables, JSON, text and numbers. We compared planning every task from scratch with reusing saved, verified procedures.

| Model | Planning from scratch | Reusing procedures | Change |
|---|---:|---:|---:|
| `lfm3:1.7b` | 2.12% | 10.58% | +8.46 pp |
| `qwen3.5:2b` | 24.62% | 30.19% | +5.58 pp |
| `granite4.2:3b` | 17.31% | 26.92% | +9.62 pp |
| `qwen3.5:4b` | 78.08% | 78.46% | +0.38 pp |
| `qwen3.5:9b` | 88.08% | 86.92% | −1.15 pp |

*Correct answers on the 520 supported tasks. The other 80 are control tasks.*

- **The three smaller models improved the most.** The two larger ones were already accurate and changed little.
- **Reuse saved work.** The models generated 9.4–45.0% fewer tokens.
- **It isn't always the best option.** Some simpler methods were more accurate for some models. See the [full results](#results-summary) and limits below.

## Try it

You need Python 3.11 or newer. No AI model or GPU is required to check the results.

```bash
git clone https://github.com/Ibr1hem/apia-slm.git
cd apia-slm
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[analysis,dev]"
pytest -q                                      # tests and result checks
python -m analysis.phase9.generate_figures     # redraw the figures
```

The rest of this page is the technical reference.

## Research Scope

This study evaluates procedural reuse in a bounded, locally hosted SLM environment over deterministic file, tabular (`CSV`), `JSON`, `text`, and numerical tasks. APIA-SLM is a controlled comparative experimental framework—not a claim of inventing procedural memory, a fundamentally new AI architecture, or a universally superior execution mechanism.

## Experimental Framework

The evaluated pipeline (`src/apia/`) implements:
- **Source Acquisition & Independent Verification:** Trajectory synthesis into typed `SkillIR` procedures (`src/apia/acquisition/`), admitted only after independent oracle/contract verification.
- **Frozen & Shared Procedural Memory:** SQLite-backed procedural stores (`src/apia/memory/`) supporting frozen native banks, cross-model shared banks (acquired from `qwen3.5:4b-q4_K_M`), and online acquisition.
- **Structural & Semantic Retrieval:** Exact lookup, structural filtering, and `embeddinggemma-2:270m` semantic retrieval (`0.70` threshold, top-`3` candidates).
- **Parameter Binding & Compatibility:** Deterministic (`B6_DET`), SLM-assisted (`B6_SLM`), and hybrid (`B6_HYBRID`) parameter binding with pre-execution operational compatibility checks.
- **Deterministic Execution & Fallback:** Allowlisted linear tool execution (`src/apia/executor/`) with runtime postcondition checks and bounded fresh-planning fallback (`max_repairs=1`).
- **Independent Scoring:** Post-hoc oracle scoring (`benchmark/oracle/`) isolated from runtime execution.

![E1 Native Memory Accuracy](runs/phase9_package/figures/fig01_native_accuracy.png)

## Evaluated Models

All experiments ran under **Ollama `0.40.19`** (`num_ctx=4096`, `temperature=0`, `think=false`, inference seed `42`, frozen weights):

| Role | Model Tag | Size (Bytes) | Recorded SHA-256 Digest |
|---|---|---|---|
| Generative | `lfm3:1.7b-q4_K_M` | `1,099,638,680` | `b36a103fe2f8fbe9df2ceec88b9cfdf842dc04aaabe2b4677d1acf8e16570b5d` |
| Generative | `qwen3.5:2b-q4_K_M` | `1,945,781,358` | `1e2d21a4f03ab9e4a9c1976a4b7e88f21de61d65f2c5485d8fde8942be73f1e7` |
| Generative | `granite4.2:3b-q4_K_M` | `2,244,023,965` | `40577dc168a3a9ad34e9a1234e0c2570be86097fa75a236d4574ae985705d3c4` |
| Generative | `qwen3.5:4b-q4_K_M` | `3,324,173,934` | `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04` |
| Generative | `qwen3.5:9b-q4_K_M` | `6,550,825,550` | `56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90` |
| Embedding | `embeddinggemma-2:270m` | `380,496,772` (VRAM) | `c21dd30c1e38444d3b4faa091407b6fa97221447b4965d74931d43d7f09bbbfd` |

## Comparative Execution Policies

| ID | Approach | Notes |
|---|---|---|
| **B0** | Deterministic rule-based automation | Non-SLM rule baseline |
| **B1** | Fresh planning | Per-task SLM planning without procedural memory |
| **B2** | Exact plan caching | Evaluated in both `B2_STRICT` (diagnostic) and `B2_FALLBACK` variants |
| **B3** | Semantic plan caching | Semantic threshold `0.85` with fallback |
| **B4** | Retrieval-guided planning | Retrieval threshold `0.50`, `3,200`-char context budget |
| **B5** | Structural procedural reuse | Structural lookup + deterministic binding |
| **B6** | Hybrid procedural reuse | Full APIA-SLM (`B6_HYBRID`, plus `B6_DET` / `B6_SLM` in shared-memory `E3`) |

*(These baselines are study-specific internal controls rather than exact reproductions of external published systems.)*

## Experimental Coverage

- **Models:** `5` generative SLMs + `1` embedding model
- **Benchmark (Seed `20261129`):** `48` acquisition tasks; `600` held-out evaluation tasks (`520` supported + `80` control: `30` invalid, `30` unsupported, `20` ambiguous)
- **Recorded Attempts:** `24,560` evaluation attempts across `89` run manifests (`E1`–`E3`, `E5`–`E7`) + `240` acquisition attempts + `195` `E8` diagnostic probes = **`24,995` total recorded attempts**
- **Statistical Note:** `24,995` is the total execution attempt count across repeated/comparative conditions on the `600` held-out tasks—not `24,995` independent observations.

## Running the Models

Running the experiments again needs Ollama `0.40.19` and an NVIDIA GPU (tested with `16 GiB` VRAM and Python `3.13.15`). With Ollama running:

```bash
apia env
apia preflight
apia pilot-mock
```

## Reproducibility

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full Level A (evidence & checksum verification), Level B (offline metric/table/figure reproduction), and Level C (full inference reproduction) instructions.

*(Note: Full raw `E1`–`E7` per-task `RAW_RUNS.jsonl` logs and SQLite memory snapshots (~187 MB uncompressed) are distributed in the `v1.0.0` GitHub Release archive alongside this repository, while frozen benchmarks, Phase 8 summaries, and Phase 9 audited tables/figures are committed directly in Git.)*

## Results Summary

- **Accuracy & Non-Inferiority (`E1`, `N=520` supported, `-3.0` pp margin, cluster-aware `task_family` `k=22`):**
  - **Confirmatory `lfm3:1.7b`:** `B1=2.12%` -> `B6=10.58%` (`+8.46` pp, cluster 95% CI `[+1.26, +17.23]` pp, Holm `p = 2.9997e-04`, **non-inferior**).
  - **Confirmatory `qwen3.5:2b`:** `B1=24.62%` -> `B6=30.19%` (`+5.58` pp, cluster 95% CI `[0.00, +12.45]` pp, Holm `p = 2.9997e-04`, **non-inferior**).
  - **Confirmatory `qwen3.5:4b`:** `B1=78.08%` -> `B6=78.46%` (`+0.38` pp). While an ordinary unclustered Wald test yielded `p = 2.7806e-04`, the approved cluster-aware 95% CI is `[-4.18, +4.94]` pp (`Holm p = 7.0193e-02 > 0.025`), so **cluster-aware non-inferiority is not established**.
  - **Exploratory:** `granite4.2:3b` (`17.31%` -> `26.92%`, `+9.62` pp, `p = 9.9990e-05`); `qwen3.5:9b` (`88.08%` -> `86.92%`, `-1.15` pp, cluster CI `[-5.54, +3.78]` pp, `p = 2.0818e-01`, **not non-inferior**).
- **Efficiency & Baseline Trade-offs:** `B6_HYBRID` substantially reduced generative tokens on `qwen3.5:4b` (`1,211,770` -> `682,308`) and `qwen3.5:9b` (`1,203,283` -> `662,027`), but `B4_RAG` and `B0_DETERMINISTIC` achieved higher raw supported accuracy on `qwen3.5:2b`, `4b`, and `9b` in `E2`.
- **Limitations:** `template_id` in the benchmark generator is `1-to-1` with `task_id` (`600` unique IDs), so clustering uses `task_family` (`k=22` supported); `E7` placed LMs on CPU (`size_vram_bytes=0`) while `embeddinggemma-2:270m` remained GPU-resident; `E3` lacked `B5_STRUCTURAL`; `E5` had a `save_skill` version-collision fix applied mid-group (`29/40` pre-fix, `11/40` post-fix).

![E1 Paired Accuracy Forest Plot](runs/phase9_package/figures/fig12_paired_forest_plot.png)

## Citation

> I. Q. Jasim and M. S. Kadhim, "Procedural Memory in Small Language Models: An Empirical Study of Reuse, Accuracy, and Computational Trade-offs," preprint, Research Square, 2026. doi: [10.21203/rs.3.rs-11919962/v1](https://doi.org/10.21203/rs.3.rs-11919962/v1)

See [CITATION.cff](CITATION.cff) for a machine-readable version.

## Authors and Affiliation

- **Ibrahim Qusay Jasim** — Department of Automation and Artificial Intelligence Engineering, College of Information Engineering, Al-Nahrain University, Baghdad, Iraq
- **Masara Saad Kadhim** — Department of Automation and Artificial Intelligence Engineering, College of Information Engineering, Al-Nahrain University, Baghdad, Iraq

## License

Source code is licensed under the **MIT License**; synthetic benchmark datasets, recorded experimental evidence, figures, and documentation are licensed under **CC BY 4.0**. See [LICENSE](LICENSE).
