# Phase 7 Technical Audit

## 1. Runtime, Model, and Hardware Inventory
- **Ollama Version:** `0.40.19`
- **Approved Language Models (Full Digests):**
  - `lfm3:1.7b-q4_K_M` (`1,099,638,680` bytes, `sha256:b36a103fe2f8fbe9df2ceec88b9cfdf842dc04aaabe2b4677d1acf8e16570b5d`)
  - `qwen3.5:2b-q4_K_M` (`1,945,781,358` bytes, `sha256:1e2d21a4f03ab9e4a9c1976a4b7e88f21de61d65f2c5485d8fde8942be73f1e7`)
  - `granite4.2:3b-q4_K_M` (`2,244,023,965` bytes, `sha256:40577dc168a3a9ad34e9a1234e0c2570be86097fa75a236d4574ae985705d3c4`)
  - `qwen3.5:4b-q4_K_M` (`3,324,173,934` bytes, `sha256:d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`)
  - `qwen3.5:9b-q4_K_M` (`6,550,825,550` bytes, `sha256:56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90`)
- **Approved Embedding Model:**
  - `embeddinggemma-2:270m` (`303,957,438` bytes, `sha256:c21dd30c1e38444d3b4faa091407b6fa97221447b4965d74931d43d7f09bbbfd`)

## 2. Historical Development Evidence Classification (Preserved Untouched)
- `runs/phase6_6a/`: Phase 6A diagnostic runs (`rev=6b5ae8c`, `git_dirty=True`, dev-only 10-task slice, 15/15 operational coverage probes).
- `runs/phase6_pilot/`: Preliminary Qwen 4B pilot (`rev=be5c7a3`, `git_dirty=True`, dev-only 120-task pilot + 20-task online stream prior to `.log`/`cluster` fixes).
- `runs/phase6_audit/`: Phase 6 completion & 5-model audit (`rev=08b5a70..229f995`, `git_dirty=False` per-stage commits, dev-only 5-model native/shared/broader/online/ablation/CPU/scalability/pollution evidence).

None of the above development runs may be relabeled as final held-out evidence.
