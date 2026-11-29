# Statistical Computation Specification (Tier 600 Approval Gate)

## 1. Proposed Confirmatory Settings
- **Non-inferiority margin ($\Delta$):** `0.03` (3.0 percentage points absolute accuracy difference, $p_{B6} - p_{B1}$).
- **One-sided significance level ($\alpha$):** `0.025` (corresponding to two-sided `95%` confidence intervals).
- **Target power ($1 - \beta$):** $\ge 0.80$.
- **Bootstrap repetitions:** `10,000` cluster-aware resamples over `task_family` / `template_id` clusters.
- **Multiple-comparison control:** Holm-Bonferroni within predefined confirmatory families.

## 2. Exact Non-Inferiority Decision Rule
For each paired comparison $(A, B)$ over $N_{\text{supported}} = 520$ unique supported tasks:
- Reject $H_0: (p_B - p_A) \le -0.03$ if and only if the Holm-Bonferroni adjusted one-sided p-value $p_{\text{adj}} < 0.025$ (equivalently, the lower bound of the two-sided $95\%$ paired CI / cluster-bootstrap CI exceeds $-0.03$).
- Repeated attempts on identical tasks are aggregated per task before paired inference; GPU energy is analyzed at the block level.

## 3. Confirmatory vs. Exploratory Classification (from 5-Model Pilot Power Analysis)
- **Confirmatory (well-powered at $N_{\text{supported}} = 520$, $\Delta = 0.03$, $\text{power} = 0.80$):**
  - `lfm3:1.7b-q4_K_M` ($N_{\text{req,DEFF}} = 221 \le 520$)
  - `qwen3.5:2b-q4_K_M` ($N_{\text{req,DEFF}} = 175 \le 520$)
  - `qwen3.5:4b-q4_K_M` ($N_{\text{req,DEFF}} = 191 \le 520$)
- **Unadjusted borderline / cluster-underpowered (report with cluster-adjusted CIs; confirmatory at unadjusted $N_{\text{req}}=504$ if discordance $\le 0.058$, exploratory under cluster $\text{DEFF}=2.87$):**
  - `qwen3.5:9b-q4_K_M` ($N_{\text{req,unadj}} = 504 \le 520$, $N_{\text{req,DEFF}} = 1,442 > 520$)
- **Exploratory (underpowered at $\Delta=0.03$ due to high pilot discordance `0.1442` and $\text{DEFF}=2.33$):**
  - `granite4.2:3b-q4_K_M` ($N_{\text{req,unadj}} = 1,258$, $N_{\text{req,DEFF}} = 2,935 > 520$)

Implemented and unit-tested in `analysis/statistics.py` (`paired_discordance_table`, `mcnemar_exact_test`, `paired_difference_ci`, `non_inferiority_paired_test`, `cluster_bootstrap_ci`, `holm_bonferroni_adjust`, `required_paired_sample_size`).
