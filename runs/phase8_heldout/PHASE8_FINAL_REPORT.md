# Phase 8 Final Held-Out Experimental Report

**Generated:** 2026-11-29T16:50:53.226258+00:00
**Completeness Audit:** `89` runs audited, `all_complete=True`

## 1. E1 Confirmatory & Exploratory Statistical Results (B1 vs B6_HYBRID, N=520 supported)

| Model | Role | `n11/n10/n01/n00` | Diff (`B6-B1`) | 95% Paired CI | 10k Cluster CI | NI p-val (0.03) | Holm Adj p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `lfm3_1.7b` | confirmatory | `11/0/44/465` | `+0.0846` | `[+0.0607, +0.1085]` | `[+0.0120, +0.1743]` | `0.00000` | `0.00000` |
| `qwen3.5_2b` | confirmatory | `128/0/29/363` | `+0.0558` | `[+0.0360, +0.0755]` | `[+0.0000, +0.1239]` | `0.00000` | `0.00000` |
| `qwen3.5_4b` | confirmatory | `394/12/14/100` | `+0.0038` | `[-0.0154, +0.0231]` | `[-0.0427, +0.0484]` | `0.00028` | `0.00028` |
| `granite4.2_3b` | exploratory | `76/14/64/366` | `+0.0962` | `[+0.0639, +0.1284]` | `[+0.0117, +0.1879]` | `0.00000` | `N/A (exploratory)` |
| `qwen3.5_9b` | exploratory | `443/15/9/53` | `-0.0115` | `[-0.0300, +0.0069]` | `[-0.0563, +0.0368]` | `0.02486` | `N/A (exploratory)` |

## 2. Five-Model Native Acquisition (48 tasks)

Artifact: `runs\phase8_heldout\P8_FIVE_MODEL_ACQUISITION.json`

## 3. E1 Primary Summaries

Artifact: `runs\phase8_heldout\E1_SUMMARIES.json`

## 4. E2 Broader Summaries

Artifact: `runs\phase8_heldout\E2_SUMMARIES.json`

## 5. E3 Shared Memory Summaries

Artifact: `runs\phase8_heldout\E3_SUMMARIES.json`

## 6. E6 Controlled Ablations

Artifact: `runs\phase8_heldout\E6_ABLATION_SUMMARIES.json`

