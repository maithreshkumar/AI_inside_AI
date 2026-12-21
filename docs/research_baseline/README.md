# Research Baseline Documentation Index (`docs/research_baseline/`)

Consolidated scientific baseline for **AI Inside AI** (`arXiv:2610.13928v2` — *AI Models Can Provably Hide Arbitrary Capabilities*), covering Phases **0–8.4.2** as of **2026-12-02**.

## Documents in This Baseline Suite

1. **[MASTER_RESEARCH_BASELINE.md](MASTER_RESEARCH_BASELINE.md)** — Complete executive, architectural, experimental, statistical, and reproducibility consolidation (through Phase 8.4.2) for independent technical reviewers.
2. **[PAPER_VS_PROJECT_COMPARISON.md](PAPER_VS_PROJECT_COMPARISON.md)** — Component-by-component comparison between `arXiv:2610.13928v2` and this implementation, explicitly separating `VERIFIED`, `REPRODUCED WITH MODIFICATIONS`, `NOT REPRODUCED`, `BLOCKED`, and `Phase 8.4 / 8.4.2` engineering extensions.
3. **[PHASE_BY_PHASE_EVIDENCE_REGISTER.md](PHASE_BY_PHASE_EVIDENCE_REGISTER.md)** — Evidence register covering Phases 0 through 8.4.2 with exact artifact paths, test counts (`79/79`), and limitations.
4. **[EXPERIMENTAL_RESULTS_AND_METRICS.md](EXPERIMENTAL_RESULTS_AND_METRICS.md)** — Quantitative consolidation across model architectures, weight diffs (`BF16` vs `FP32`), full-model invariance (`361,821,120` unique params), VRAM/timing, concurrency, Phase 8.3 `10`-seed / prompt-stability / `F4a` / `F4b` results, and Phase 8.4 / 8.4.2 `HOST_CRYPTO_GATED_SMOLLM2` validation.
5. **[SCIENTIFIC_LIMITATIONS_AND_OPEN_QUESTIONS.md](SCIENTIFIC_LIMITATIONS_AND_OPEN_QUESTIONS.md)** — Structured ledger of remaining scientific, cryptographic, statistical, and runtime limitations (noting Phase 8.4.2 remediated artifact key/nonce/AEAD/rollback issues, while same-user DPAPI memory access, coordinated disk+DB snapshot rollback, `HOST_WEIGHT_ONLY_SMOLLM2`'s `_oracle_locker`, Stage B prompt fragility, `~1–2%` wrong-carrier residual leak, `V2 BLOCKED`, and `Approach 1A NO-GO` remain).
6. **[REPRODUCTION_GUIDE.md](REPRODUCTION_GUIDE.md)** — Step-by-step reproduction guide grounded strictly in existing scripts, manifests, SHA-256 digests, and Phase 8.3 / 8.4 / 8.4.1 / 8.4.2 pipelines.
7. **[FUTURE_RESEARCH_ROADMAP.md](FUTURE_RESEARCH_ROADMAP.md)** — Completed Phase 8.3, 8.4, 8.4.1 & 8.4.2 summary plus gated next steps (`V2.1` late-layer adapters, hardware-scaled capability research).

See also **[../phase8_3/PHASE8_3_RESULTS.md](../phase8_3/PHASE8_3_RESULTS.md)**, **[../phase8_4/PHASE8_4_VALIDATION_AND_PERFORMANCE.md](../phase8_4/PHASE8_4_VALIDATION_AND_PERFORMANCE.md)**, **[../phase8_4_1/PHASE8_4_1_FINAL_REPORT.md](../phase8_4_1/PHASE8_4_1_FINAL_REPORT.md)**, and **[../phase8_4_2/PHASE8_4_2_FINAL_REPORT.md](../phase8_4_2/PHASE8_4_2_FINAL_REPORT.md)**.
