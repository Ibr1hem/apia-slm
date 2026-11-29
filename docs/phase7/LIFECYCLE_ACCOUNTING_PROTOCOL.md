# Lifecycle Accounting Protocol (Phase 7 Freeze)

Separates four cost tiers without double-counting:
1. **Common Source Acquisition (`ACQUISITION_SUMMARY.json`):** Planning, repair, source execution, generative tokens, CPU time, and GPU energy over the acquisition partition.
2. **Architecture-Specific Derivation (`DERIVED_MEMORIES_MANIFEST.json`):**
   - `b2_exact` / `b5_structural`: `0` embedding calls/tokens.
   - `b3_semantic` / `b4_rag`: plan-cache embedding calls/tokens.
   - `b6_apia_slm`: verified-skill embedding calls/tokens + verification probes + metamorphic checks.
3. **Steady-State Execution (`RAW_RUNS.jsonl`):** Runtime retrieval, binding, fallback planning, execution, and verification.
4. **Complete Lifecycle & Amortization (`acquisition_amortized_efficiency`):** Supports deployment-wide and per-consumer amortization; shared-memory runs attribute acquisition cost to the source model (`qwen3.5:4b-q4_K_M`).
