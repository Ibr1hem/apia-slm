# Final Held-Out Benchmark Specification (Tier 600 — Not Yet Generated)

- **Acquisition Partition:** `48` unique acquisition tasks across all supported operation families (`tabular`, `numerical`, `json`, `text`, `multistep`), using strictly disjoint `acq_*` fixtures.
- **Held-Out Evaluation Partition:** `600` unique evaluation tasks = **`520` supported tasks** + **`80` control tasks**:
  - **Cat A (Exact Procedural Recurrence & Renamed-File Equivalence):** `80` supported tasks (`40` same-schema renamed + `40` cross-fixture recurrence).
  - **Cat B (Parameter Generalization):** `110` supported tasks (columns, filters, metrics, sort directions, `k`).
  - **Cat C (Unfamiliar Formulations & Schema Variations):** `100` supported tasks.
  - **Cat D (Novel Supported & Multi-Op Combinations absent from B0):** `90` supported tasks.
  - **Cat E (Operationally Incompatible Retrieval Traps):** `100` supported tasks (verified discriminative alternatives).
  - **Cat G (Boundary & Edge Cases):** `40` supported tasks.
  - **Cat F (Controls):** `80` control tasks (`30` invalid, `20` ambiguous `clarify`, `30` unsupported `reject`).
- **Template Clusters & Domains:** $\ge 60$ independent `template_id` clusters balanced across `tabular`, `numerical`, `json`, `text`, and `multistep`; complexity split across `single_step`, `multi_step`, and `control`.
- **Freeze Rule:** Generation seed supplied by researcher only after approval; zero seed-searching or post-generation tuning.
