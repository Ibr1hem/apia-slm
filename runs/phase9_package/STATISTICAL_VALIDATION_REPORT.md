# Phase 9 Statistical Validation Report

**Generated:** 2026-11-29T17:45:55.886356+00:00
**Confirmatory Family:** `lfm3_1.7b`, `qwen3.5_2b`, `qwen3.5_4b` (`granite4.2_3b` and `qwen3.5_9b` exploratory).
**Pre-specified Margin:** `-0.03` (`3.0` percentage points), one-sided `alpha = 0.025`, `10,000` cluster-bootstrap repetitions (`seed=42`).

## 1. Explanation of the Qwen 3.5 4B Discrepancy
- In Phase 8 (`PHASE8_FINAL_REPORT.md`), `non_inferiority_paired_test()` in `analysis/statistics.py` computed an **ordinary (unclustered) paired Wald z-test** (`p = 2.7806e-04`), ignoring within-cluster correlation across task families.
- Simultaneously, `cluster_bootstrap_ci()` resampled `task_family` clusters (`k = 22` across `520` supported tasks) and yielded a 95% CI of `[-0.041812, +0.049356]`, whose lower bound crosses `-0.03`.
- Under the **approved cluster-aware primary analysis** (`cluster_fam_ni_p_plus1`), Qwen 3.5 4B has raw one-sided cluster-bootstrap `p = 7.0193e-02` (`Holm-adjusted p = 7.0193e-02 > 0.025`) and **does NOT meet the non-inferiority threshold**.
- Sensitivity clustering by `base_template_stem` (`k = 127`) yields the same decision (`[-0.041441, +0.047893]`, `Holm-adjusted p = 7.0393e-02 > 0.025`).

## 2. Complete Paired Results (`B6_HYBRID` vs `B1_FRESH`, `N = 520`)

| Model | Role | `n11/n10/n01/n00` | Diff (`B6-B1`) | Rel Diff (%) | Ordinary 95% CI | Cluster (`k=22`) 95% CI | Cluster NI p (`+1`) | Cluster Holm p | NI Decision (Cluster) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lfm3_1.7b` | confirmatory | `11/0/44/465` | `+0.084615` | `400.0%` | `[+0.0607, +0.1085]` | `[+0.0126, +0.1723]` | `9.9990e-05` | `2.9997e-04` | **True** |
| `qwen3.5_2b` | confirmatory | `128/0/29/363` | `+0.055769` | `22.656%` | `[+0.0360, +0.0755]` | `[+0.0000, +0.1245]` | `9.9990e-05` | `2.9997e-04` | **True** |
| `granite4.2_3b` | exploratory | `76/14/64/366` | `+0.096154` | `55.556%` | `[+0.0639, +0.1284]` | `[+0.0129, +0.1872]` | `9.9990e-05` | `N/A (exploratory)` | **True** |
| `qwen3.5_4b` | confirmatory | `394/12/14/100` | `+0.003846` | `0.493%` | `[-0.0154, +0.0231]` | `[-0.0418, +0.0494]` | `7.0193e-02` | `7.0193e-02` | **False** |
| `qwen3.5_9b` | exploratory | `443/15/9/53` | `-0.011538` | `-1.31%` | `[-0.0300, +0.0069]` | `[-0.0554, +0.0378]` | `2.0818e-01` | `N/A (exploratory)` | **False** |

*(Note: Failure to demonstrate non-inferiority on Qwen 3.5 4B or 9B is not interpreted as proof of inferiority or equivalence.)*
