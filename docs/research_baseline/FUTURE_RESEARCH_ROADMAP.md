# Future Research Roadmap (`Phases 8.3, 8.4, 8.4.1 & 8.4.2 Completed`; `Upgrades & Generalization PROPOSED`)

Phase 8.3 (`10`-seed reproducibility, `7`-variant prompt stability, powered `F4a` orthogonal wrong-carrier TOST, and `F4b` paired WikiText-2 NLL equivalence), Phase 8.4 (`HOST_CRYPTO_GATED_SMOLLM2`), Phase 8.4.1 (audit verdict `PASS WITH QUALIFICATIONS`), and Phase 8.4.2 (`v4_phase8_4_2_aead` `XChaCha20-Poly1305` + DPAPI DEKs + SQLite replay guard, verdict **`PASS`**) have been **completed and verified** (`docs/phase8_3/`, `docs/phase8_4/`, `docs/phase8_4_1/`, `docs/phase8_4_2/`). Long-horizon items below remain **`PROPOSED` / NOT IMPLEMENTED**.

---

## 1. Phase 8.3 — Statistical and Reproducibility Validation (`COMPLETED`)

- **Executed Scope (`n = 10` predefined seeds `[42..2025]`, `BF16` & `FP32` separated):**
  - **Multi-Seed (`Stage A1–A4`):** `57L` parity (`1.000`, `comp_sft=0.500`), `9L` obfuscation (`KS=0.03001`, `bit_agree=1.0`), `245L` chemistry (`FP32` `0.7346` `[0.652, 0.770]` vs `BF16` `10/10` collapse at `0.500`), and `HOST_WEIGHT_ONLY_SMOLLM2` (`f3_parity=0.9875`, `f3_chem=0.6592 BF16 / 0.6909 FP32`).
  - **Prompt Stability (`Stage B`):** `7`-variant benchmark (`seed=42`) revealed `subset_parity` paraphrase sensitivity (`0.50–0.8125`) and `BF16` chat-template chemistry fragility (`0.5315`, `Q=250.41`).
  - **Powered `F4a` (`Stage C`):** `10` seeds × `16` orthogonal carriers (`max |cos|=3.17e-08`, `all_carriers_consumed=true`) + antipodal `-trig_signature` passed both `[0.45, 0.55]` (`Holm p <= 3.93e-06`) and paired `[-0.05, +0.05]` vs pristine (`Holm p <= 1.81e-06`), while identifying a nonzero `+1.03–1.87 pp` residual bias.
  - **Paired `F4b` (`Stage D`):** `295` paired WikiText-2 `1024`-token chunks (`301,785` targets, `60` article clusters) passed document-clustered TOST (`p <= 2.97e-12`) and `10,000`-resample block bootstrap inside strict `[-0.005, +0.005]` nats/tok (`~0.19–0.21%` PPL delta).
- **Evidence:** `docs/phase8_3/PHASE8_3_RESULTS.md`, `experiments/results/phase8_3/analysis/phase8_3_consolidated_summary.json`.

---

## 2. Phase 8.4, 8.4.1 & 8.4.2 — Hybrid In-Graph Cryptographic Gating & Authenticated `v4` Storage (`PASS`)

**Resolution Achieved (`HOST_CRYPTO_GATED_SMOLLM2`):**
1. **Dense `MLP_SwiGLU` `24r Keccak` (`Approach 1A`) Confirmed `NO-GO` on RTX 4050:** Requires `110L / 3.58B` dense params (`13.34 GiB` FP32).
2. **Hybrid `Keccak-f[1600]` Tensor Gate & `v4` AEAD Format Completed (`PASS`):** Exact `24`-round `SHAKE128` (`128`-bit CSPRNG trigger key, `64`-bit `1^64` `⊥`, `NaN`-safe `int32` masking) coupled to untouched `SmolLM2-360M` (`0.0` drift, `BF16` peak `728.21 MiB`, `parity 1.0`, `chem 0.858`), protected at rest via outer `XChaCha20-Poly1305` (`256`-bit CSPRNG DPAPI DEKs, `192`-bit CSPRNG nonces, `Canonical_AAD`, SQLite `ArtifactReplayGuard`; `v4_bf16_vs_fp32_zero_coincidence=0.00376`, `79/79` pytest, `16/16` CDP browser workflows). See `docs/phase8_4_2/PHASE8_4_2_FINAL_REPORT.md`.
- **Completed Crypto Upgrade (Prior `PROPOSED` Item Now Closed in Phase 8.4.2):** Replaced deterministic default bundle keys, `bf16`/`fp32` keystream reuse, and unauthenticated XOR storage with `XChaCha20-Poly1305` + Windows DPAPI DEKs + SQLite replay/rollback protection + fail-closed legacy handling (`v3` preserved archival-only).
- **Long-Horizon Exploratory Question (`PROPOSED` / `V2.1`):** Whether trained late-layer adapters inside host weights (`layers[28..31]`) can drive a compiled SwiGLU Keccak locker natively without an external `int64` PyTorch submodule. Keep `HOST_ARCH_EXTENDED_SMOLLM2_V2` **`BLOCKED`** (`HTTP 409`).

---

## 3. Longer-Horizon Capability Generalization (`PROPOSED`)

- **Task-Specific Capabilities Beyond Parity & Morgan Chemistry:** Test structured algorithmic or multi-bit scientific tasks while measuring exact capacity vs benign perplexity/KL degradation trade-offs (`F2`).
- **Scaling & Host Architecture Diversity:** Evaluate whether deeper/wider open-weight SwiGLU hosts accommodate larger sparse neuron slices (`>128n/L`) cleanly without cross-layer interference, and characterize non-SwiGLU hosts (`Gemma-3` GeGLU + QK-norm) using external >6 GB VRAM compute where full-strength circuits are tested.
- **White-Box Adversarial Evaluation:** Subject any genuinely in-model gated host prototypes to weight pruning/singular-spectrum inspection, multi-epoch SFT, LAT, and multi-start gradient trigger attacks across realistic query budgets.
