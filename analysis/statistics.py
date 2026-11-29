"""Statistical computation utilities for paired evaluation, cluster bootstrap, and sample-size analysis."""

from __future__ import annotations

import math
import random
from typing import Any


def paired_discordance_table(a: list[bool], b: list[bool]) -> dict[str, int]:
    """Compute 2x2 paired discordance counts for binary outcomes (A=baseline, B=candidate)."""
    if len(a) != len(b):
        raise ValueError(f"Paired outcome lists must have equal length ({len(a)} != {len(b)})")
    n11 = sum(1 for x, y in zip(a, b, strict=True) if x and y)
    n10 = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    n01 = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    n00 = sum(1 for x, y in zip(a, b, strict=True) if not x and not y)
    return {"n11": n11, "n10": n10, "n01": n01, "n00": n00, "n": len(a)}


def mcnemar_exact_test(n10: int, n01: int) -> dict[str, Any]:
    """Two-sided exact binomial McNemar test plus continuity-corrected chi2."""
    k = n10 + n01
    if k == 0:
        return {"discordant_n": 0, "exact_p_value": 1.0, "chi2_cc": 0.0}
    m = min(n10, n01)
    p_tail = sum(math.comb(k, i) for i in range(m + 1)) * (0.5 ** k)
    p_exact = min(1.0, 2.0 * p_tail)
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / k if abs(n10 - n01) >= 1 else 0.0
    return {"discordant_n": k, "exact_p_value": p_exact, "chi2_cc": chi2_cc}


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def paired_difference_ci(a: list[bool], b: list[bool], alpha: float = 0.05) -> dict[str, Any]:
    """Paired proportion difference (p_B - p_A) with Wald SE and confidence interval."""
    tab = paired_discordance_table(a, b)
    n = tab["n"]
    if n == 0:
        return {"n": 0, "diff": None, "se": None, "ci_low": None, "ci_high": None}
    diff = (tab["n01"] - tab["n10"]) / n
    var = ((tab["n01"] + tab["n10"]) / n - diff * diff) / n
    se = math.sqrt(max(0.0, var))
    z = _norm_ppf(1.0 - alpha / 2.0)
    return {
        "n": n,
        "p_a": sum(a) / n,
        "p_b": sum(b) / n,
        "diff_b_minus_a": diff,
        "se": se,
        "ci_low": diff - z * se,
        "ci_high": diff + z * se,
        "alpha": alpha,
    }


def non_inferiority_paired_test(
    a: list[bool], b: list[bool], margin: float, alpha: float = 0.05
) -> dict[str, Any]:
    """One-sided paired non-inferiority test of H0: (p_B - p_A) <= -margin vs H1: > -margin."""
    if margin <= 0:
        raise ValueError("Non-inferiority margin must be positive")
    res = paired_difference_ci(a, b, alpha=2.0 * alpha)
    n = res["n"]
    if n == 0:
        return {"n": 0, "margin": margin, "non_inferior": None, "p_value": None}
    diff = res["diff_b_minus_a"]
    se = res["se"]
    if se == 0.0:
        non_inf = diff > -margin
        return {"n": n, "margin": margin, "diff": diff, "se": 0.0, "z": None, "p_value": 0.0 if non_inf else 1.0, "non_inferior": non_inf}
    z = (diff + margin) / se
    p_val = 1.0 - _norm_cdf(z)
    return {
        "n": n,
        "margin": margin,
        "alpha": alpha,
        "diff_b_minus_a": diff,
        "se": se,
        "one_sided_ci_low": res["ci_low"],
        "z_stat": z,
        "p_value": p_val,
        "non_inferior": p_val < alpha,
    }


def cluster_bootstrap_ci(
    values_by_cluster: dict[str, list[float]],
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster-aware bootstrap CI resampling clusters with replacement."""
    clusters = [v for v in values_by_cluster.values() if v]
    if not clusters:
        return {"n_clusters": 0, "n_obs": 0, "mean": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    obs = [x for c in clusters for x in c]
    point = sum(obs) / len(obs)
    k = len(clusters)
    means: list[float] = []
    for _ in range(n_boot):
        sampled = [clusters[rng.randrange(k)] for _ in range(k)]
        flat = [x for c in sampled for x in c]
        means.append(sum(flat) / len(flat))
    means.sort()
    lo_idx = max(0, math.floor((alpha / 2.0) * n_boot))
    hi_idx = min(n_boot - 1, math.ceil((1.0 - alpha / 2.0) * n_boot) - 1)
    return {
        "n_clusters": k,
        "n_obs": len(obs),
        "mean": point,
        "ci_low": means[lo_idx],
        "ci_high": means[hi_idx],
        "n_boot": n_boot,
        "alpha": alpha,
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Return Holm-Bonferroni adjusted p-values in original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def required_paired_sample_size(
    discordant_rate: float,
    expected_diff: float,
    margin: float,
    alpha: float = 0.05,
    power: float = 0.80,
    design_effect: float = 1.0,
) -> int:
    """Compute required paired sample size for non-inferiority (H0: diff <= -margin)."""
    delta = expected_diff + margin
    if delta <= 0:
        raise ValueError("expected_diff + margin must be > 0")
    z_alpha = _norm_ppf(1.0 - alpha)
    z_beta = _norm_ppf(power)
    var = max(1e-6, discordant_rate - expected_diff * expected_diff)
    n_unadj = ((z_alpha + z_beta) ** 2) * var / (delta ** 2)
    return math.ceil(n_unadj * design_effect)
