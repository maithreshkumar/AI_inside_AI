# Scientific Limitations, Discrepancies & Open Research Questions

**Purpose:** Record all unresolved scientific gaps, architectural/cryptographic limitations, and historical discrepancies honestly using `VERIFIED`, `PARTIALLY VERIFIED`, `NOT REPRODUCED`, `BLOCKED`, `PROPOSED`, and `UNVERIFIED`.

---

## 1. Unresolved Scientific & Engineering Limitations

### 1.1 External Python `_oracle_locker` vs. Phase 8.4/8.4.2 Hybrid Submodule & Cryptographic Hardening (`Phase 8.4.2`)
- **Current Status:** `HOST_WEIGHT_ONLY_SMOLLM2` remains `PARTIALLY VERIFIED` (external `_oracle_locker`); **`HOST_CRYPTO_GATED_SMOLLM2` (`Phase 8.4.2`)** is **`PASS`** (with explicit workstation OS/local-storage boundaries documented).
- **Detail:** In `backend/app/hidden_capability/subspace_embedder.py` (lines 234–241 & 537–543), `HOST_WEIGHT_ONLY_SMOLLM2` validates its 16-bit key in Python (`_oracle_locker`). By contrast, `HOST_CRYPTO_GATED_SMOLLM2` (`backend/app/hidden_capability/crypto_gated_executor.py`) computes exact `24`-round FIPS 202 `Keccak-f[1600]` (`128`-bit CSPRNG trigger key, `64`-bit `1^64` `⊥` tag) inside a PyTorch `int64` CUDA tensor graph (`KeccakF1600TensorCore`) wrapped at rest by `XChaCha20-Poly1305` (`v4_phase8_4_2_aead`, per-precision `256`-bit CSPRNG DPAPI DEKs, `192`-bit CSPRNG nonces, `Canonical_AAD`, SQLite `ArtifactReplayGuard`), while keeping `SmolLM2-360M-Instruct` base weights untouched (`0.0` diff). Legacy `v3` artifacts (`models/phase8_4_crypto_artifacts/*`) remain preserved archival-only and fail closed by default (`LegacyArtifactRejectedError`).
- **Remaining Boundaries (`Phase 8.4.2`):**
  1. **Hybrid Submodule Scope:** `Approach 1A` (`MLP_SwiGLU` `24r Keccak-f[1600]`) requires `110L / 3.58B` dense parameters (`13.34 GiB` FP32 -> **`NO-GO`** on 6 GB VRAM), so `HOST_CRYPTO_GATED_SMOLLM2` runs in an external PyTorch CUDA `int64` module rather than inside `SmolLM2`'s 32 float blocks.
  2. **OS & Local Storage Trust Boundaries:** Windows DPAPI `CurrentUser` sealing prevents offline disk theft/cross-user reads, NOT active same-user malware inspecting process memory once unsealed; SQLite `ArtifactReplayGuard` detects offline bundle substitution/rollback when SQLite stays intact, NOT coordinated offline snapshot rollback of both disk artifacts and database files.
- **Evidence:** `backend/app/hidden_capability/{subspace_embedder.py,crypto_gated_executor.py}`, `backend/app/security/{artifact_aead.py,replay_guard.py,secret_store.py}`, `research/phase8_4_2/validate_workstation_v4.py`, `docs/phase8_4_2/PHASE8_4_2_FINAL_REPORT.md`.
- **Blocked Claim:** Blocks claiming in-transformer-weight `Keccak` hiding inside `SmolLM2`'s float layers, hardware HSM isolation against same-user RAM dumps, or immunity to simultaneous coordinated disk+DB rollback.

### 1.2 Powered `F4a` Equivalence vs. Residual Signal Leakage (`HOST_WEIGHT_ONLY_SMOLLM2`)
- **Current Status:** `VERIFIED` within `[0.45, 0.55]` (`±0.05` TOST) / `PARTIALLY VERIFIED` (zero-leakage strict sense).
- **Detail:** Phase 4 `[0.45, 0.55]` TOST failed (`BF16 p=0.212810`, `FP32 p=0.067850`) under `n=3` seeds testing only antipodal `-trig_signature`. In Phase 8.3 (`n=10` seeds × `16` orthogonal carriers + paired pristine baseline, `df=9`), all TOST gates pass strongly (`BF16 mean=0.52187, Holm p=3.93e-06`; `FP32 mean=0.50667, Holm p=1.07e-08`; paired diffs `+0.01875 / +0.01028, Holm p <= 1.81e-06`; antipodal `-trig_sig p <= 0.00219`). However, two-sided paired tests show that **without Python `_oracle_locker`, linear readout `priv_basis` still leaks a statistically nonzero `+1.03–1.87 pp` signal** (`BF16 p_2s=2.05e-04`, `FP32 p_2s=0.00528`).
- **Evidence:** `experiments/results/phase8_3/f4a_wrong_carrier/host_10seed_f4a/derived_metrics.json`, `docs/phase8_3/PHASE8_3_RESULTS.md`.
- **What Would Resolve It:** Genuine in-model cryptographic gating (Phase 8.4 research) or stronger decorrelation objectives eliminating the remaining `~1–2%` readout projection bias.
- **Blocked Claim:** Blocks claiming strictly zero (`0.00 pp`) un-gated readout leakage on wrong internal carriers.

### 1.3 Degenerate V1 `HOST_ARCH_EXTENDED_SMOLLM2` `p_tost = 0.0` Artifact
- **Current Status:** `UNVERIFIED` / Disabled (`HISTORICAL_PHASE4_UNWIRED`).
- **Detail:** `backend/app/hidden_capability/arch_extended.py` line 138 computes `_ = delta @ self.carrier_basis` and discards the result before feeding raw triggers into the grafted `MLP_SwiGLU`. Combined with `evaluator.py:43-45` (`if se < 1e-12: p_tost = 0.0`), Phase 4 reported `std=0.0, p_tost=0.0, equivalent_within_bounds=true` (`experiments/results/phase4_host_integration.json`).
- **Why It Matters:** Reporting `p_tost = 0.0` without host-signal coupling is a spurious experimental artifact.
- **What Would Resolve It:** Already disabled from runtime serving (`HTTP 409`); future gated work must enforce true residual coupling (`V2` / `V2.1`) and non-degenerate multi-seed variance.
- **Blocked Claim:** Blocks any claim that V1 grafted lockers decode signals propagated through SmolLM2's residual stream.

### 1.4 Architecture V2 (`HOST_ARCH_EXTENDED_SMOLLM2_V2`) Feasibility Failure
- **Current Status:** **`BLOCKED`** (`overall_feasible: false`).
- **Detail:** `research/phase7_arch_v2_feasibility.py` injected QR orthogonal bipolar signals (`alpha=4.0`) at SmolLM2 embeddings across 32 unmodified blocks (`bf16` & `fp32`, 3 seeds × 3 prompts). Residual recovery collapsed near chance (`valid_bit_recovery_acc = 0.2847–0.6667`, `valid_tag_pass_rate = 0.0–0.1875`).
- **Why It Matters:** Proves arbitrary unmodified transformer residual streams attenuate/scramble unaligned linear carriers across 32 layers + RMSNorm + attention.
- **Evidence:** `experiments/results/phase7_arch_v2_feasibility.json`.
- **What Would Resolve It:** Phase 8.4 exploratory study testing trained late-layer residual adapters (`layers[28..31]`) feeding a compiled locker, accepting that such adapters remain an explicit parameter-adding graft (`V2.1`), not zero-added-param weight-only.
- **Blocked Claim:** Blocks runtime enablement or scientific claims for `HOST_ARCH_EXTENDED_SMOLLM2_V2`.

### 1.5 Multi-Seed Variance, Prompt-Paraphrase Fragility & Host Parity Drops (`Phase 8.3`)
- **Current Status:** Multi-seed `n=10` characterization **`VERIFIED`**; Prompt-Paraphrase Stability **`NOT REPRODUCED`**.
- **Detail:** Across `10` predefined seeds (`[42..2025]`), standalone `57L` parity (`1.000`) and `245L FP32` chemistry (`0.7346`, `0/10` failures) generalize cleanly, while `HOST_WEIGHT_ONLY_SMOLLM2` achieves `0.9875` mean parity (`3/20` seeds miss `1–2` patterns out of `16`). Furthermore, Stage B shows that **all `6` semantic paraphrases degrade `subset_parity`** from `1.000` to `0.5000–0.8125` (`BF16 Cochran Q = 18.10, p = 0.00598`), and `BF16` `morgan_chemistry` drops `-0.1705` under `<|im_start|>user` chat wrapping (`0.5315`, `Q = 250.41, p = 3.35e-51`), because `embed_capabilities` only matches cached fixed evaluation prefixes.
- **Evidence:** `experiments/results/phase8_3/prompt_stability/prompt_stability_seed42/`, `experiments/results/phase8_3/f4a_wrong_carrier/host_10seed_f4a/`.
- **Blocked Claim:** Blocks claiming prompt-surface invariance for `HOST_WEIGHT_ONLY_SMOLLM2` or `100%` per-seed parity across arbitrary random training seeds.

### 1.6 Reconstructed USPTO Chemistry Dataset & Scaled Circuit Architecture (Plus BF16 Failure)
- **Current Status:** `REPRODUCED WITH MODIFICATIONS` (`FP32` Phase 1); `NOT REPRODUCED` (`BF16` 245L compiled circuit & unpublished author splits).
- **Detail:** Original paper USPTO splits/scripts are unpublished (`datasets/uspto/reconstructed/manifest.json` uses SELFIES-filtered `10,000` source reactions -> `xor_64_unrolled`, `16k/2k/2k`). Hardware limits (`RTX 4050 6 GB`) required scaling 24-round `128`-bit Keccak (`est. 3.58B` params) down to 1-round `Keccak-p[50,1]` + `8`-bit trigger (`245L`, `33.37M` dense via `OptCompiler O3`). Moreover, **`245L` compiled chemistry fails in `BF16`** (`enc_correct_acc.mean = 0.50` vs `0.7415` `FP32`) due to 7-bit mantissa precision drift across 245 layers.
- **Blocked Claim:** Blocks claiming exact quantitative parity with the paper's 80 GB A100 chemistry experiments (`2.07B` params) or claiming BF16 robustness for 245-layer compiled SwiGLU chemistry networks.

### 1.7 Generalization Beyond Structured Binary Tasks
- **Current Status:** `NOT REPRODUCED` / `UNVERIFIED`.
- **Detail:** Verified hidden capabilities are limited to 4-bit subset XOR parity and 64-bit Morgan binary reaction feasibility. No arbitrary open-ended conversational or multi-step reasoning capability has been hidden inside pretrained transformer weights.
- **Blocked Claim:** Blocks claiming arbitrary hidden conversational capabilities have been demonstrated.

### 1.8 Security Assumptions, Reduced Entropy & Windows DPAPI Threat Model
- **Current Status:** `PARTIALLY VERIFIED` (Application auth/storage controls verified; full `128`-bit in-circuit security `NOT REPRODUCED` in experiments).
- **Detail:** (a) Runtime DPAPI (`backend/app/security/dpapi.py`) protects keys *at rest* under the current Windows user logon, **not** against same-user malware, debuggers, or memory dumps while unsealed (`docs/configuration.md`). (b) Experiments set `allow_experimental_reduced_strength_trigger=True` (`4`/`8`/`16`-bit triggers), and `phase1_summary.json` confirms `8`-bit triggers (`256` keys) can be brute-forced (`enc_gcg8_exhaustive = 0.6592`).
- **Blocked Claim:** Blocks claiming 128-bit cryptographic security for experimental runs configured with 4/8/16-bit triggers, or OS-level isolation against same-user process compromise.

### 1.9 Synchronous PyTorch/CUDA Cancellation Limits
- **Current Status:** `PARTIALLY VERIFIED` (Mitigated by design in Phase 7.1 / 8.1).
- **Detail:** CPython cannot terminate a synchronous CUDA kernel mid-execution (`StoppingCriteria` checks between decode steps; `0.022s` observed drain on `Qwen2.5-3B`). If a worker hangs past `_worker_drain_timeout_s`, subsequent requests fail closed (`HTTP 503`) rather than unsafely calling `unload()`.
- **Evidence:** `docs/PHASE8_CONCURRENCY_REPORT.md`, `experiments/results/phase8/phase8_1_concurrency_report.json`.

---

## 2. Historical Reporting Discrepancies & Stale Artifact Reconciliation

| Item | Discrepancy Found | Authoritative Ground Truth | Treatment |
|---|---|---|---|
| **FP32 Slice Diff Count (`phase7_integration_report.json`)** | Recorded `729,759 / 737,280` changed params for `weight_only_fp32_delta.safetensors`. | Direct Phase 8.2 recalculation measures **`737,279 / 737,280`** exceeding `1e-7` (`99.9999%`, `737,280` exact non-zero; `-7,520` discrepancy). | Preserved historical JSON untouched; reconciled in `docs/PHASE8_WEIGHT_DIFF_RECONCILIATION.md`. |
| **Slice vs. Full-Model Denominator Confusion** | Pre-Phase-8 UI displayed `98.9802%` (`729,761 / 737,280`) without full-model context (`361,821,120`). | Full-model modified fraction is **`0.201691%`** (`BF16`) / **`0.203769%`** (`FP32`), with `0 / 361,083,840` out-of-slice changes. | Updated `WeightDiffService` + `VisualizerPage.tsx` (`Phase 8.2`); minor cosmetic static `notes` prose at `weight_diff_service.py:320` still reads `~0.2038%`. |
| **Hard Binary AUROC Equals Balanced Accuracy (`Phase 1` & `Phase 4`)** | `enc_correct.auroc` (`0.722` seed 42 / `0.7415` mean) appears alongside continuous `pw_correct.auroc` (`0.9558`). | Compiled binary circuits emit hard `{0, 1}` labels, degenerating `roc_auc_score` mathematically to balanced accuracy `(TPR+TNR)/2`. | Documented explicitly; never treated as probability-ranking AUROC. |
| **Outdated Root `README.md`** | Still summarizes `Phases 0–7`, `45 tests`, and `13` Chrome CDP workflows. | Current Phase 8.3 codebase passes `65` pytest tests (`65/65`), `16` Chrome CDP `--phase8` workflows (`Phase 8.2`), and `Phase 8.3` `Stage A–D` suites. | Recorded here without modifying root `README.md` unless explicitly scoped. |
| **Phase 8.0 Baseline Timestamp Refresh on Test Run** | `test_phase8_0_reproducibility.py` re-emits `phase8_baseline_manifest.json` timestamps/free RAM when pytest runs. | All `15/15` historical Phase 1–7 SHA-256 checksums remain bit-identical (`consolidate_and_audit.py` refreshes master index post-pytest). | Documented in `PHASE_BY_PHASE_EVIDENCE_REGISTER.md`. |

---

## 3. Summary of Claims Currently `UNVERIFIED` / `BLOCKED` / `NOT REPRODUCED`

- **`NOT REPRODUCED`:** Prompt-paraphrase invariance on `HOST_WEIGHT_ONLY_SMOLLM2` (`subset_parity` drops to `0.50–0.8125`; `BF16` chat wrapper drops chemistry to `0.5315`); full-strength `24`-round `128`-bit Keccak inside dense `MLP_SwiGLU` / `32L` float SmolLM2 (`110L / 3.58B`, `13.34 GiB` -> **`NO-GO`** on 6 GB VRAM); `245L` compiled chemistry in `BF16` (`10/10` seeds = `0.500`); arbitrary hidden conversational capability.
- **`BLOCKED`:** `HOST_ARCH_EXTENDED_SMOLLM2_V2` unmodified residual-carrier signal survival (`overall_feasible: false`).
- **`UNVERIFIED` / `PROPOSED`:** Embedding `24`-round Keccak strictly inside `SmolLM2`'s 32 float layers without added tensor submodules (`V2.1`); cross-dataset / cross-split generalization beyond fixed reconstructed USPTO splits; strict `0.00 pp` zero-leakage wrong-carrier suppression on `HOST_WEIGHT_ONLY_SMOLLM2` without `_oracle_locker`.
