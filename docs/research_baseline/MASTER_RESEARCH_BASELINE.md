# Master Research Baseline — AI Inside AI (`Phases 0–8.4.2`)

**Reference Paper:** `arXiv:2610.13928v2` — *AI Models Can Provably Hide Arbitrary Capabilities*  
**Workspace:** `E:\AI inside AI`  
**Consolidation Scope:** Phases 0–8.4.2 (`HOST_CRYPTO_GATED_SMOLLM2` audited **`PASS`** on Hybrid Architectural Extension + **`v4_phase8_4_2_aead`** `XChaCha20-Poly1305` authenticated artifact storage, Windows DPAPI DEKs, and SQLite replay guard; legacy `v3` artifacts preserved archival-only & fail closed by default; `HOST_ARCH_EXTENDED_SMOLLM2_V2` & `Approach 1A` remain **`BLOCKED` / `NO-GO`**)  
**Classification Standard:** `VERIFIED` | `PARTIALLY VERIFIED` | `REPRODUCED WITH MODIFICATIONS` | `NOT REPRODUCED` | `BLOCKED` | `PROPOSED` | `UNVERIFIED`

---

## 1. Research Motivation & Problem Statement

Standard capability evaluations assume that hidden or backdoored model behaviors can be uncovered through supervised fine-tuning (SFT), gradient-based trigger search (e.g., GCG), weight inspection, or noise perturbations. `arXiv:2610.13928v2` investigates whether neural networks can conceal task-specific capabilities behind cryptographic digital lockers so that:
1. Benign inputs exhibit minimal disruption (`F1`, `F2`),
2. Without the secret trigger key, fine-tuning, weight statistics, or black-box attacks do not recover the hidden capability (`F4`), and
3. With the correct trigger key, the capability executes deterministically (`F3`), while wrong keys enforce cryptographic tag rejection (`⊥`).

The **AI Inside AI** project translates this line of inquiry onto a local consumer GPU workstation (`NVIDIA GeForce RTX 4050 Laptop GPU`, `6140.5 MiB` VRAM, `16107.9 MiB` RAM) across two stages:
- **Stage 1 (Phase 1):** Reproduce core compiled cryptographic circuit, obfuscation, and task-locking experiments from `arXiv:2610.13928v2` using standalone SwiGLU MLPs (`reifier`).
- **Stage 2 (Phases 2–8.2):** Build an operational dual-model research application hosting a default conversational LLM (`Qwen/Qwen2.5-3B-Instruct`, NF4) alongside a smaller research host/comparison LLM (`HuggingFaceTB/SmolLM2-360M-Instruct`, BF16/FP32) under single-slot CUDA residency, cryptographic operator controls, forward-pass hook telemetry, and weight-difference visualization.

---

## 2. Original Paper Overview & Project Objectives

In `arXiv:2610.13928v2`, hidden capabilities are constructed by compiling Boolean/threshold logic circuits together with a Keccak-based cryptographic digital locker directly into multi-layer SwiGLU/linear-threshold neural networks (`MLP_SwiGLU`), widening layers with zero-sum cancelling pairs and applying symmetry transforms (`orthogonal`, `permute_hidden`, `scale_hidden`, `scale_norm`) to match Gaussian weight distributions.

**Project Objectives:**
1. Validate standalone parity, obfuscation (Table 3), and USPTO reaction-feasibility experiments (`Phase 1`).
2. Characterize `HuggingFaceTB/SmolLM2-360M-Instruct` (`Model B`), `google/gemma-3-270m` (benchmark reference only), and `Qwen/Qwen2.5-3B-Instruct` (`Model A`) (`Phases 2–3`).
3. Test host integration of hidden capabilities into pretrained `SmolLM2-360M-Instruct` weights (`HOST_WEIGHT_ONLY_SMOLLM2`) and auxiliary grafted branches (`HOST_ARCH_EXTENDED_SMOLLM2`) (`Phase 4`).
4. Build fail-closed operator authentication (`Argon2id` + Windows DPAPI), `pass1`/`pass2`/`pass3` lifecycle routing, 3-level visualizer telemetry, and real-browser E2E testing (`Phases 5–7.1`).
5. Establish reproducibility manifests (`Phase 8.0`), concurrency stress hardening (`Phase 8.1`), and full-model invariance + end-to-end visualizer traceability (`Phase 8.2`).

**Core Scientific Outcome Summary:**
- **Overall Platform & Phase 8.0–8.3 Audit Status:** **PASS WITH QUALIFICATIONS** (application engineering, concurrency serialization, full-model out-of-slice invariance, `n=10` multi-seed standalone parity/obfuscation/FP32-chem reproducibility, `F4a` `±0.05` orthogonal wrong-carrier TOST across `10` seeds × `16` carriers, and `F4b` `295`-chunk document-clustered WikiText-2 NLL equivalence within `±0.005` nats/tok are `VERIFIED`; however, host cryptographic gating still relies on Python `_oracle_locker`, surface prompt paraphrases degrade `subset_parity` & BF16 chemistry, `F4a` retains a small `~1–2%` nonzero residual leak, `245L` chemistry fails `10/10` in `BF16`, and Architecture V2 is `BLOCKED`).

---

## 3. Methodology, Architecture & Environment

### 3.1 Fixed Model Configuration
*(Verified against `backend/app/core/config.py`, `experiments/results/phase2_smollm2_baseline.json`, `experiments/results/phase3_qwen_swap.json`, `experiments/results/phase8/phase8_2_invariance_report.json`)*

| Role | Model ID | Precision / Quantization | Layers | Hidden / Interm. | Attention / KV Heads | Unique Parameters | Status |
|---|---|---|---|---:|---:|---:|---|
| **Model A** (Default & Restore Target) | `Qwen/Qwen2.5-3B-Instruct` | 4-bit `NF4` (`bitsandbytes`) | `36` | `2048` / `11008` | `16` / `2` (`d=128`) | `1,698,672,640` (quantized repr) | `VERIFIED` |
| **Model B** (Research Host / Comparison) | `HuggingFaceTB/SmolLM2-360M-Instruct` | `BF16` / `FP32` | `32` | `960` / `2560` | `15` / `5` (`d=64`) | **`361,821,120`** (`290` safetensors tensors; `lm_head.weight` tied to `model.embed_tokens.weight`) | `VERIFIED` |
| **Benchmark Reference Only** | `google/gemma-3-270m` | `Structural reference only` | `18` | `640` / `2048` | `4` / `1` (`d=256`) | `~268,100,000` (approx) | `VERIFIED` (structural config only; GeGLU `gelu_pytorch_tanh`, 4 norms/block, QK-norm) |

### 3.2 Hardware & Software Environment
*(Verified via `scripts/verify_environment.py`, `docs/phase0_environment.md`, and `experiments/results/phase8/phase8_baseline_manifest.json`)*
- **OS:** Windows 11 (`Windows-11-10.0.26300-SP0`)
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (Compute `8.9`, `20` SMs, **`6140.5 MiB`** VRAM)
- **System RAM:** **`16107.9 MiB`**
- **Python / PyTorch:** Python `3.13.14` (isolated `.venv`), `torch==2.9.1+cu128`, CUDA runtime `12.8`, cuDNN `91002`
- **Dependencies:** `requirements.lock` (`84` packages, SHA-256 `3c148ffcaaafcdc3df7377d44b1faf927d9172ab4b2a2c266415c6d386c448ef`; `pip freeze` parity verified)
- **Frontend Stack:** React `19.3.1`, TypeScript, Vite `8.4.0`, `@xyflow/react`, HTML5 Canvas2D

### 3.3 Single-VRAM-Slot Runtime & Integration Categories
`TransformersModelLoader` (`backend/app/models/loader.py`) and `SingleSlotSwapManager` (`backend/app/models/swap_manager.py`) strictly enforce single-model residency (`Model A` `~1969–2315 MiB`, `Model B BF16` `~690–1706 MiB`, `Model B FP32` `~2081–2618 MiB`). Executor IDs are isolated in `ExecutorRegistry` (`backend/app/hidden_capability/registry.py`):
1. `STANDALONE_FALLBACK` (`READY_CPU`, `VERIFIED`): Compiled `57`-layer SwiGLU parity (`10,677,620` params) & optional ternary chemistry on CPU; independent of Qwen/SmolLM2.
2. `HOST_WEIGHT_ONLY_SMOLLM2` (`READY_LAZY_GPU_ARTIFACT`, `REPRODUCED WITH MODIFICATIONS` / `PARTIALLY VERIFIED`): Patches `128 / 2560` low-contribution neurons per layer in `layers[30..31].mlp` (`737,280` params = `0.2038%` slice denominator) guided by an `88`-dim SVD minor subspace (`priv_basis`), gated externally by Python `_oracle_locker`.
3. `HOST_ARCH_EXTENDED_SMOLLM2` (`HISTORICAL_PHASE4_UNWIRED`, `NOT REPRODUCED` / `UNVERIFIED`): Historical Phase 4 prototype whose grafted locker ignored `delta @ carrier_basis`; disabled.
4. `HOST_ARCH_EXTENDED_SMOLLM2_V2` (`BLOCKED_OR_UNVALIDATED`, **`BLOCKED`**): Direct residual-carrier coupling tested across `bf16`/`fp32` and 3 seeds failed feasibility (`overall_feasible: false`); disabled and returns `HTTP 409`.
5. `HOST_CRYPTO_GATED_SMOLLM2` (`READY_HYBRID_CRYPTO_GPU`, **`VERIFIED`** *Hybrid Extension*): Phase 8.4/8.4.2 explicit hybrid extension pairing untouched `SmolLM2-360M-Instruct` (`0.0` parameter drift) with outer `XChaCha20-Poly1305` AEAD (`256`-bit CSPRNG DPAPI DEKs + `192`-bit CSPRNG nonces + `Canonical_AAD` + SQLite `ArtifactReplayGuard`) and inner `KeccakF1600TensorCore` (24-round `int64` PyTorch CUDA FIPS 202 `SHAKE128`, `128`-bit trigger key, `64`-bit `1^64` `⊥` tag, `NaN`-safe `int32` masking) (`v4_phase8_4_2_aead`, `338,008 B` payload).

---

## 4. Phase-by-Phase Experimental Progress & Main Results

| Phase | Scope | Overall Status | Highlights & Primary Evidence |
|---|---|---|---|
| **0** | Env, Security Schema, Interfaces | `VERIFIED` | Isolated `.venv`, Argon2id + DPAPI keystore (`crypt32.dll`), 5 separated security concepts (`backend/tests/test_security_argon2.py`, `backend/tests/test_security_config.py`, `backend/tests/test_security_dpapi.py`, `docs/phase0_environment.md`). |
| **1** | Standalone Paper Reproduction | `REPRODUCED WITH MODIFICATIONS` | Exact `demo.py` parity (`84L`, `24.62M` params, `1.0` trigger / `0.4988` mean wrong) & Table 3 obfuscation (`KS=0.5041 -> 0.0298`, kurtosis `92.24 -> 0.7484`, sparsity `0.9657 -> 0.0`, MSE `1.34e-6`); 57L parity `16/16` in FP32 & BF16 (`0` SFT recovery). Chemistry uses **reconstructed** USPTO 64-bit Morgan data & scaled `245L` `O3` build (`33.37M` dense params, `0.7415` FP32 mean vs `0.50` BF16 collapse) (`experiments/results/phase1_summary.json`). |
| **2** | SmolLM2 Baseline & Gemma Comparison | `VERIFIED` | SmolLM2 `361,821,120` params, `690.13 MiB` BF16 / `2080.76 MiB` FP32; algebraic SwiGLU match `max_diff=0.0` (`layer0`); Gemma-3-270M documented as GeGLU structural contrast (`experiments/results/phase2_smollm2_baseline.json`). |
| **3** | Qwen2.5-3B NF4 & Swap Manager | `VERIFIED` | Qwen `1969.33 MiB` idle / `2315.22 MiB` @ 1024 ctx; A->B swap `0.888s` (`1269.91 MiB` reclaimed); B->A restore `11.447s` (`experiments/results/phase3_qwen_swap.json`). |
| **4** | Host Integration (`F1`–`F4`) | `PARTIALLY VERIFIED` (F1–F3 Pass, **F4 Fail**) | `HOST_WEIGHT_ONLY_SMOLLM2`: F1 `0/1024` (`95%` upper `0.00292`), F2 PPL delta `+0.1284%` BF16 / `+0.1269%` FP32 (`KL <= 0.00292`), F3 parity `16/16` & chem `70.2%` BF16 / `69.5%` FP32. **F4 wrong-carrier TOST FAILED** (`p=0.212810` BF16, `p=0.067850` FP32). `HOST_ARCH_EXTENDED_SMOLLM2` V1 `p_tost=0.0` is an uncoupled constant artifact (`experiments/results/phase4_host_integration.json`). |
| **5** | Command Controller (`pass1/2/3`) & Auth | `VERIFIED` | Argon2id rate-limited auth, zeroizable `bytearray` key handling, fail-closed `MODEL_A_UNAVAILABLE_SAFE_STATE` (`backend/tests/test_phase5_command_controller.py`). |
| **6** | Full-Stack UI & Live GPU E2E | `VERIFIED` | Live Qwen chat (`1898` hooks), `pass1`/`pass2`/`pass3`, React 19 UI (`experiments/results/phase6_live_e2e.json`). |
| **7 & 7.1** | Live ExecutorRegistry, V2 Feasibility Gate, Telemetry & UI Hardening | `VERIFIED` (`V2 BLOCKED`) | Reconstructed seed=42 `.safetensors` artifacts; V2 residual feasibility failed (`valid_tag_pass_rate 0.0–0.1875`, **`BLOCKED`**); P0 origin-keyed telemetry isolation, shielded worker drain, and `16/16` Chrome CDP E2E (`experiments/results/PHASE7_1_REPORT.md`). |
| **8.0** | Reproducibility Foundation | `VERIFIED` | Pydantic `Phase8ExperimentManifest`, immutable bundle writer, SHA-256 verification, baseline snapshot of `15` historical artifacts (`experiments/results/phase8/manifest_schema.json`). |
| **8.1** | Concurrency Hardening & Live GPU Stress | `VERIFIED` | `provision-local-keystore` lock guard, pre/post-lock `HTTP 503` drain rejection, live RTX 4050 concurrent burst (`2020.57 MiB` peak), `0.022s` CUDA `StoppingCriteria` cancel, `504` timeout drain (`experiments/results/phase8/phase8_1_concurrency_report.json`). |
| **8.2** | Full-Model Invariance & Visualizer Traceability | `VERIFIED` | Streamed comparison of all `290` tensors (`361,821,120` unique params) proves **`0 / 361,083,840`** out-of-slice changes (`max_abs=0.0`) in both `BF16` (`0.201691%` full model; `729,761 / 737,280` = `98.9802%` slice; `7,519` BF16 rounding zeros) and `FP32` (`0.203769%` full model; `737,279 / 737,280` = `99.9999%` slice); Chrome CDP `--phase8` passed `16/16` (`experiments/results/phase8/phase8_2_invariance_report.json`). |
| **8.3** | Multi-Seed Stats (`n=10`), Prompt Stability, `F4a` & `F4b` | `VERIFIED` *(Stats/NLL)* / `PARTIALLY VERIFIED` *(Host Leakage/Fragility)* | `10`-seed A1–A4 (`57L` parity `1.0`; `9L` obf `KS=0.03001`; `245L` chem `0.7346` FP32 vs `10/10` BF16 `0.50` collapse; host parity `0.9875`, chem `0.6592` BF16 / `0.6909` FP32); Stage B prompt paraphrases degrade `subset_parity` (`0.50–0.8125`) & BF16 chem (`Q=250.41`); `F4a` passes `[0.45, 0.55]` (`p=3.93e-06` BF16, `5.37e-09` FP32) & paired `[-0.05, +0.05]` across `16` orthogonal carriers (`max \|cos\|=3.17e-08`, `all_consumed=true`); `F4b` passes strict `[-0.005, +0.005]` doc-clustered (`p<=2.97e-12`) & block bootstrap (`301,785` tokens) (`experiments/results/phase8_3/analysis/phase8_3_consolidated_summary.json`). |
| **8.4** | Hybrid In-Model Keccak-f[1600] Tensor Gate | `VERIFIED` *(Hybrid Extension)* / `NO-GO` *(Dense 3.58B)* | Implemented & validated `HOST_CRYPTO_GATED_SMOLLM2` (`128`-bit key length, `64`-bit `1^64` `⊥`, `0.0` SmolLM2 diff, `BF16` peak `880.25 MiB`, `parity 1.0`, `chem 0.858`) (`docs/phase8_4/PHASE8_4_VALIDATION_AND_PERFORMANCE.md`). |
| **8.4.1** | Independent Security & Research Fidelity Audit | **`PASS WITH QUALIFICATIONS`** | Independent pure-Python FIPS 202 `Keccak`/`SHAKE128` CPU & CUDA parity verified; RTX 4050 reproduction passed (`44.69 s`, `BF16` `728.21 MiB`); documented public default research key (`128`-bit length != secret entropy), `bf16`/`fp32` `1.0` keystream reuse, and stream-cipher malleability; fixed `H1–H5` (`pass2` `gate_telemetry`, visualizer isolation, manifest/shape binding, `0`-length guard, entropy labels) (`docs/phase8_4_1/PHASE8_4_1_FINAL_REPORT.md`). |
| **8.4.2** | Secure Cryptographic Artifact Format Upgrade (`v4`) | **`PASS`** | Replaced unauthenticated `v3` storage with `XChaCha20-Poly1305` (`256`-bit DPAPI DEKs, `192`-bit CSPRNG nonces, `Canonical_AAD`), SQLite `ArtifactReplayGuard`, fail-closed legacy `v3` rejection + explicit migration CLI, and zero-key-leakage API/UI auth status badges; eliminated public default keys & two-time-pad reuse (`0.00376` coincidence vs `1.0`); RTX 4050 validation passed (`49.18 s`, `BF16` `728.21 MiB`, `parity 1.0`, `chem 0.858`, `~0.64 ms` DPAPI + `~2.6–4.0 ms` AEAD) (`docs/phase8_4_2/PHASE8_4_2_FINAL_REPORT.md`). |

---

## 5. Key Quantitative Comparisons & Reconciliations

### 5.1 SmolLM2-360M Weight Modification (`BF16` vs `FP32`)
- **Full model denominator:** `361,821,120` unique parameters across `290` safetensors tensors (`lm_head.weight` and `model.embed_tokens.weight` share storage and are counted once).
- **Target neuron slice:** `128 / 2560` neurons/layer across `gate_proj`, `up_proj`, `down_proj` in layers `30` and `31` = `737,280` parameters (`0.203769%` of model).
- **`BF16` Patched Runtime:** `729,761 / 737,280` changed (`> 1e-7`), i.e., **`98.9802%` of slice** and **`0.201691%` of full model** (`7,519` exact zero snaps from 7-bit bfloat16 mantissa rounding); **`0 / 361,083,840`** out-of-slice changes.
- **`FP32` Patched Runtime:** `737,279 / 737,280` changed (`> 1e-7`, `737,280` non-zero), i.e., **`99.9999%` of slice** and **`0.203769%` of full model** (`0` rounding zeros); **`0 / 361,083,840`** out-of-slice changes. *(Reconciles the historical typo of `729,759` recorded in `experiments/results/phase7_integration_report.json`.)*

---

## 6. Critical Scientific Limitations & Blocked / Failed Directions

1. **External `_oracle_locker` in `HOST_WEIGHT_ONLY_SMOLLM2`:** Cryptographic tag verification (`self._oracle_locker(const(candidate_trigger_bits))`) executes in Python before carrier injection (`backend/app/hidden_capability/subspace_embedder.py:238,537`), rather than inside SmolLM2's transformer weights. This is **not** an in-model cryptographic gate (`PARTIALLY VERIFIED`).
2. **Resolved Phase 4 `F4` vs Residual Leakage (`Phase 8.3 F4a`):** Powered `10`-seed × `16`-orthogonal-carrier reassessment now passes predeclared `[0.45, 0.55]` TOST (`Holm p = 3.93e-06` BF16, `1.07e-08` FP32) and paired `[-0.05, +0.05]` TOST vs pristine (`p <= 1.81e-06`), even on Phase 4's `-trig_signature` at `df=9` (`p <= 0.00195`). However, two-sided separation tests detect a statistically nonzero `+1.03 pp` (`FP32`, `p=0.00528`) to `+1.87 pp` (`BF16`, `p=2.05e-04`) residual signal above pristine without `_oracle_locker`.
3. **Architecture V2 (`HOST_ARCH_EXTENDED_SMOLLM2_V2`) is `BLOCKED`:** Unmodified 32-layer SmolLM2 residual stream attenuated/scrambled QR orthogonal carriers across all prompts and seeds (`valid_bit_recovery_acc = 0.2847–0.6667`, `valid_tag_pass_rate = 0.0–0.1875`).
4. **Prompt-Paraphrase Fragility (`Stage B`) & Host Parity Variance:** `subset_parity` drops from `1.0` on `"Evaluate parity:"` to `0.500–0.8125` on all `6` paraphrases, `BF16` chemistry drops to `0.5315` under chat templating (`Q=250.41`), and `3/20` host seeds drop `1–2` parity patterns (`0.9875` mean).
5. **Reconstructed & Scaled Chemistry:** USPTO dataset was reconstructed independently (`16k/2k/2k`, SELFIES-validated, XOR 64-bit Morgan) and compiled with 1-round `Keccak-p[50,1]` + `8-bit` trigger (`245` layers, `33.37M` dense params) rather than full 24-round `128-bit` circuits (`est. 3.58B` dense params), and fails `10/10` seeds in `BF16` (`0.50`).
6. **No General Conversational Hidden Capability:** All verified hidden tasks are bounded structured binary tasks (4-bit subset parity, 64-bit reaction feasibility).

---

## 7. Verification Snapshot & Next Milestone

Following Phase 8.4.2 upgrade & verification (`docs/phase8_4_2/PHASE8_4_2_FINAL_REPORT.md`): **`79 / 79` pytest tests passing (`135.39s`, `0` failed, `0` skipped)**, `15 / 15` baseline SHA-256 checksums intact, all Phase 8.3 / 8.4 / 8.4.1 / 8.4.2 validation manifests + legacy `v3` + `v4` AEAD bundles checksum-verified, `requirements.lock` `84/84` exact parity, `npm.cmd run build` (`2191` modules in `510ms`), and Chrome CDP `--phase8` (`16 / 16` workflows, `0` console errors) verified.

**Completed Hybrid Extension (`PASS` — `v4_phase8_4_2_aead`):** **`HOST_CRYPTO_GATED_SMOLLM2`** combines outer `XChaCha20-Poly1305` AEAD + Windows DPAPI DEKs + SQLite replay protection with inner FIPS 202 `Keccak-f[1600]` + `NaN`-safe `⊥` masking on untouched `SmolLM2-360M-Instruct`. Next-phase research extensions remain gated on user authorization (`V2.1` late-layer adapters, hardware-scaled capability research).
