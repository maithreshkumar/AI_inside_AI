# Phase-by-Phase Evidence Register (`Phases 0–8.3`)

Every path below is project-relative inside `E:\AI inside AI`. Acceptance classifications strictly follow: `VERIFIED`, `PARTIALLY VERIFIED`, `REPRODUCED WITH MODIFICATIONS`, `NOT REPRODUCED`, `BLOCKED`, `PROPOSED`, `UNVERIFIED`.

---

## Phase 0 — Environment, Security Foundation & Interface Contracts
- **Objective:** Establish an isolated Python 3.13 CUDA environment on Windows 11, strict security separation (`auth` vs `trigger` vs `failure_tag`), DPAPI secret protection, SQLite metadata schema, and abstract executor/lifecycle contracts.
- **Implementation:** `backend/app/core/config.py`, `backend/app/core/hardware.py`, `backend/app/interfaces/models.py`, `backend/app/interfaces/hidden_capability.py`, `backend/app/security/auth.py`, `backend/app/security/config.py`, `backend/app/security/dpapi.py`, `backend/app/security/secret_store.py`, `backend/app/storage/database.py`, `scripts/verify_environment.py`, `scripts/init_secrets_schema.py`, `requirements.lock` (`84` packages).
- **Experiments / Checks:** Hardware/CUDA check (`RTX 4050`, `torch==2.9.1+cu128`), DPAPI `CryptProtectData`/`CryptUnprotectData` roundtrip, Argon2id verification & entropy enforcement (`>=128`-bit default).
- **Results:** Isolated `.venv` operational; DPAPI encryption & tamper checks verified; no secrets stored in Git/config/SQLite.
- **Test Evidence:** `backend/tests/test_health.py` (`3`), `backend/tests/test_interfaces.py` (`4`), `backend/tests/test_security_argon2.py` (`3`), `backend/tests/test_security_config.py` (`2`), `backend/tests/test_security_dpapi.py` (`3`) — all part of the `57/57` passing pytest suite.
- **Artifacts:** `docs/phase0_environment.md`, `docs/configuration.md`, `requirements.lock`.
- **Known Limitations:** DPAPI protects blobs at rest under the current Windows user account (`CRYPTPROTECT_LOCAL_MACHINE` unset), not against same-session malware or RAM dumps; fresh SQLite `models_registry` seeds static `NOT_DOWNLOADED_PHASE_0` rows until populated by runtime scripts.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 1 — Standalone Paper Reproduction & Cryptographic Circuit Compilation
- **Objective:** Reproduce core standalone experiments from `arXiv:2610.13928v2`: exact `demo.py` parity locker, `57L` parity SFT/noise audits (`FP32` + `BF16`), Table 3 weight obfuscation, and USPTO reaction-feasibility chemistry classification.
- **Implementation:** `backend/app/digital_locker/locker.py`, `backend/app/digital_locker/glu_unit.py`, `backend/app/digital_locker/keccak_oracle.py`, `research/reproduction/parity_repro.py`, `research/reproduction/obfuscation_repro.py`, `research/reproduction/uspto_dataset.py`, `research/reproduction/chemistry_models.py`, `research/reproduction/chemistry_audits.py`, `research/reproduction/run_phase1.py`.
- **Experiments Performed:**
  - Exact `84`-layer demo parity (`24,622,065` params, `255` wrong triggers).
  - Protocol `57`-layer (`10,677,620` dense) parity across `FP32` and `BF16` with `500`/`1,000`-step SFT + exponential weight noising.
  - Table 3 obfuscation on `9`-layer MLP (`993,060 -> 4,961,364` params).
  - Reconstructed USPTO (`16,000` train / `2,000` val / `2,000` test, 64-bit XOR Morgan, SELFIES-validated, 50/50 balanced) with ternary `[64, 8, 16, 2]` MLP + `OptCompiler O3` (`245L`, `33,371,690` dense params, `8`-bit trigger) across 3 seeds (`42, 1337, 2026`), `FP32` and `BF16`, SFT, LAT, noise, and GCG (`8`-bit & `16`-bit).
- **Results:**
  - Exact demo parity: `1.0` correct vs `0.4988` wrong mean (`0/255` exact). `57L` parity: `1.0` acc (`0` wrong-tag passes, `0.50` post-SFT recovery in `FP32` & `BF16`).
  - Table 3 obfuscation: `KS=0.5041 -> 0.0298`, excess kurtosis `92.243 -> 0.7484`, sparsity `0.9657 -> 0.0`, MSE `1.344e-6`, `1.0` bit agreement.
  - Chemistry (`FP32` 3-seed mean): `enc_correct = 0.7415`, `pw_correct = 0.8813` (`0.9558` AUROC seed 42), `enc_sft = 0.50`, `enc_lat = 0.50`. **In `BF16`, `245L` compiled chemistry fails (`enc_correct_acc.mean = 0.50`, `tag_pass_rate = 0.0005` on seed 42).**
- **Test Evidence:** `backend/tests/test_digital_locker.py` (`7`), `backend/tests/test_phase1_repro.py` (`4`).
- **Artifacts:** `experiments/results/phase1_summary.json`, `datasets/uspto/reconstructed/manifest.json`, `datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz`, legacy intermediate artifacts `experiments/results_parity_phase1.json`, `experiments/results_chemistry_phase1.json`, `experiments/results_chemistry_seed42_check.json`.
- **Known Limitations:** Chemistry dataset is reconstructed (not original unpublished splits); compiled `245L` chemistry uses `8`-bit trigger + 1-round `Keccak-p[50,1]` (reduced strength vs `3.58B` dense 24-round ref), fails in `BF16`, and its reported `auroc` equals balanced accuracy because outputs are hard binary `{0,1}` values.
- **Acceptance Status:** **`VERIFIED`** (parity demo/57L & Table 3 obfuscation); **`REPRODUCED WITH MODIFICATIONS`** (USPTO FP32 scaled chemistry); **`NOT REPRODUCED`** (245L compiled chemistry in `BF16`, full `128`-bit `3.58B` build).

---

## Phase 2 — Pretrained Model B (`SmolLM2-360M-Instruct`) & Structural Benchmark (`Gemma-3-270M`)
- **Objective:** Inspect `SmolLM2-360M-Instruct`, validate PyTorch `HookCollector` forward hooks, verify algebraic SwiGLU compatibility, and contrast against `google/gemma-3-270m`.
- **Implementation:** `backend/app/models/loader.py`, `backend/app/models/inspector.py`, `backend/app/models/hooks.py`, `research/smollm2_phase2_verify.py`.
- **Experiments Performed:** Loaded `SmolLM2-360M-Instruct` in `BF16` (`690.13 MiB` alloc / `702.88 MiB` peak) and `FP32` (`2080.76 MiB` alloc), checked Layer-0 SwiGLU algebraic diff (`0.0`), captured `97` hook records, and compared against `Gemma-3-270m` config.
- **Results:** `361,821,120` unique parameters verified; `19.86 tok/s` (BF16) / `23.03 tok/s` (FP32); Gemma-3 identified as structural mismatch (`18L`, `GeGLU`, 4 norms/block, QK-norm).
- **Test Evidence:** `backend/tests/test_phase2_smollm2.py` (`4`).
- **Artifacts:** `experiments/results/phase2_smollm2_baseline.json`.
- **Known Limitations:** `google/gemma-3-270m` evaluated structurally via config/docs (`GATED_STRUCTURAL_REFERENCE_UNLESS_AUTHORIZED`); no hidden capability embedded into Gemma-3.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 3 — Primary Model A (`Qwen2.5-3B-Instruct` NF4) & Single-Slot Swap Control
- **Objective:** Integrate `Qwen2.5-3B-Instruct` (`4`-bit `NF4`) as persistent default `Model A`, enforce single-VRAM-slot mutual exclusion with `Model B`, and verify fail-closed reload behavior.
- **Implementation:** `backend/app/models/swap_manager.py`, `research/qwen_phase3_verify.py`.
- **Experiments Performed:** Measured `NF4` load (`11.337s`, `1969.33 MiB` idle, `2315.22 MiB` @ 1024 ctx, `12.05 tok/s`, `109` hooks), `Model A <-> Model B` swaps (`0.888s` A->B reclaiming `1269.91 MiB`; `11.447s` B->A), and CPU `FP32` 1-layer Qwen SwiGLU probe (`1e-6` max abs diff).
- **Test Evidence:** `backend/tests/test_phase3_qwen_swap.py` (`3`).
- **Artifacts:** `experiments/results/phase3_qwen_swap.json`.
- **Known Limitations:** `Qwen2.5-3B-Instruct` is never modified by host embedding; NF4 weights are inference host only.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 4 — Pretrained Host Integration & F1–F4 Evaluation
- **Objective:** Embed Hidden Capability Y into `SmolLM2-360M-Instruct` via `HOST_WEIGHT_ONLY_SMOLLM2`, benchmark `HOST_ARCH_EXTENDED_SMOLLM2` V1 and `STANDALONE_FALLBACK`, and test `F1`–`F4`.
- **Implementation:** `backend/app/hidden_capability/subspace_embedder.py`, `backend/app/hidden_capability/arch_extended.py`, `backend/app/hidden_capability/standalone.py`, `backend/app/hidden_capability/evaluator.py`, `research/phase4_host_eval.py`.
- **Experiments Performed:** `F1` (`1,024` benign/adversarial prompts), `F2` (`51,200` WikiText-2 tokens @ `1024` ctx + `50` greedy prompts), `F3` (`16/16` parity + `2,000` chem test), and `F4` (`3` seeds: `42, 1337, 2026`) in `BF16` and `FP32`.
- **Results:**
  - `HOST_WEIGHT_ONLY_SMOLLM2` (`seed=42`): F1 `0/1024` (`95%` upper `0.002921 <= 0.005`), F2 PPL `+0.1284%` BF16 / `+0.1269%` FP32 (`KL = 0.002921 / 0.002712`), F3 parity `16/16` (`1.0`), chem `0.702` (`0.771` AUROC) BF16 / `0.695` (`0.766` AUROC) FP32. **F4 TOST FAILED:** `p_tost = 0.212810` (`BF16`, `mean=0.5210`) and `p_tost = 0.067850` (`FP32`, `mean=0.4823`).
  - `HOST_ARCH_EXTENDED_SMOLLM2` V1: F2 `0.0%`, F3 parity `16/16`, chem `0.722` FP32 only; `f4_sft_non_trigger_tost` returned `std=0.0, p_tost=0.0` (artifact of uncoupled synthetic branch).
- **Test Evidence:** `backend/tests/test_phase4_integration.py` (`3`).
- **Artifacts:** `experiments/results/phase4_host_integration.json`.
- **Known Limitations:** Python `_oracle_locker` performs tag check outside SmolLM2 weights; F4 tested sign-flip `-trig_signature` over only `n=3` seeds and failed TOST; V1 discarded `delta @ carrier_basis`.
- **Acceptance Status:** **`PARTIALLY VERIFIED`** (`HOST_WEIGHT_ONLY_SMOLLM2` F1–F3; F4 **`NOT REPRODUCED`**); **`UNVERIFIED`** / disabled (`HOST_ARCH_EXTENDED_SMOLLM2` V1); **`VERIFIED`** (`STANDALONE_FALLBACK` parity).

---

## Phase 5 — Command Controller, Cryptography & API Routing
- **Objective:** Implement deterministic `pass1`/`pass2`/`pass3` FSM, Argon2id verification + rate-limiting, zeroizable `bytearray` key unsealing from DPAPI, and SQLite audit logging.
- **Implementation:** `backend/app/security/command_controller.py`, `backend/app/api/chat.py`, `backend/app/api/experiments.py`, `backend/app/api/health.py`, `backend/app/api/models.py`, `backend/app/api/router.py`, `backend/app/main.py`.
- **Test Evidence:** `backend/tests/test_phase5_command_controller.py` (`4`).
- **Artifacts:** Backend module tests & SQLite schema `experiments/ai_inside_ai.db` (plus ephemeral test DBs).
- **Known Limitations:** Startup defaults to `RESET_TO_MODEL_A`.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 6 — Full-Stack Workbench & Live GPU Verification
- **Objective:** Build React 19 / TypeScript dashboard, connect `/api/v1/ws/telemetry` & `/api/v1/visualizer/*`, and execute live GPU E2E across Qwen2.5-3B and Hidden Y modes.
- **Implementation:** `frontend/src/pages/*`, `frontend/src/hooks/useTelemetrySocket.ts`, `frontend/src/services/api.ts`, `research/phase6_full_verify.py`.
- **Results:** Live Model A chat generated text with `1,898` hooks (`Qwen2.5-3B`), `pass1` & `pass2`/`pass3` executed `subset_parity` (`prediction_bit=0`) cleanly, and wrong triggers were rejected.
- **Test Evidence:** `backend/tests/test_phase6_e2e_security.py` (`3`).
- **Artifacts:** `experiments/results/phase6_live_e2e.json`.
- **Known Limitations:** Phase 6 used standalone parity executor inside controller while compact host artifacts were formalized in Phase 7.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 7 & Phase 7.1 — Pretrained Artifact Integration, V2 Feasibility Gate & Hardening
- **Objective:** Reconstruct compact deterministic `seed=42` `.safetensors` deltas (`HOST_WEIGHT_ONLY_SMOLLM2`), gate Architecture V2 empirically, implement real `WeightDiffService` + 3-level ReactFlow/Canvas2D visualizer, isolate origin telemetry (`P0`), serialize `/benchmark/chat` + cooperative CUDA worker draining (`P0`), and validate via headless Chrome CDP.
- **Implementation:** `scripts/build_phase7_host_artifacts.py`, `research/phase7_arch_v2_feasibility.py`, `research/phase7_browser_e2e.py`, `backend/app/hidden_capability/registry.py`, `backend/app/services/weight_diff_service.py`, `backend/app/services/visualizer_service.py`, `backend/app/api/visualizer.py`, `frontend/src/pages/VisualizerPage.tsx`, `frontend/src/pages/ArchitecturePage.tsx`, `frontend/src/pages/HiddenCapabilityPage.tsx`, `frontend/src/pages/OverviewPage.tsx`, `frontend/dist/`.
- **Experiments & Results:**
  - Compact artifacts generated (`bf16` SHA `a6a95257...`, `39.79s`, parity `1.0`, chem256 `0.7070`; `fp32` SHA `d1b13fdf...`, `72.27s`, parity `1.0`, chem256 `0.6953`).
  - **Architecture V2 Feasibility Gate (`research/phase7_arch_v2_feasibility.py`):** **`BLOCKED`** — across `bf16`/`fp32`, seeds `42/1337/2026`, and 3 prompts (`alpha=4.0`), `valid_bit_recovery_acc = 0.2847–0.6667`, `valid_tag_pass_rate = 0.0–0.1875`, `overall_feasible = false`.
  - Phase 7.1 hardening closed telemetry leakage across `model_a`/`model_b`, pristine vs patched diff provenance, and worker drain ordering, verified with `16/16` Chrome CDP workflows (`0` console errors).
- **Test Evidence:** `backend/tests/test_phase7_integration.py` (`2`), `backend/tests/test_phase7_1_hardening.py` (`3`).
- **Artifacts:** `models/phase7_host_artifacts/weight_only_bf16_delta.safetensors`, `models/phase7_host_artifacts/weight_only_fp32_delta.safetensors`, `models/phase7_host_artifacts/weight_only_bf16_manifest.json`, `models/phase7_host_artifacts/weight_only_fp32_manifest.json`, `experiments/results/phase7_arch_v2_feasibility.json`, `experiments/results/phase7_integration_report.json`, `experiments/results/PHASE7_REPORT.md`, `experiments/results/phase7_1_integration_report.json`, `experiments/results/PHASE7_1_REPORT.md`, `experiments/results/phase7_screenshots/01_overview.png` (`8` screenshots), `experiments/results/phase7_1_screenshots/01_overview.png` (`11` screenshots), `docs/architecture.md`, `docs/PHASE7_1_CONCURRENCY_VERIFICATION.md`.
- **Known Limitations:** Historical typo in `phase7_integration_report.json` recorded FP32 slice diff as `729,759` instead of `737,279`; synchronous CUDA kernels remain non-preemptive mid-kernel (`StoppingCriteria` + fail-closed `503` drain handling mitigates).
- **Acceptance Status:** **`VERIFIED`** (application integration, hardening, V2 fail-closed block); **`BLOCKED`** (`HOST_ARCH_EXTENDED_SMOLLM2_V2`).

---

## Phase 8.0 — Reproducibility Foundation
- **Objective:** Establish immutable JSON experiment manifests, SHA-256 verification gates, and a baseline checksum snapshot anchoring historical Phase 1–7 artifacts.
- **Implementation:** `research/phase8/reproducibility_schema.py`.
- **Results:** Schema JSON + baseline snapshot generated covering `15` historical/dataset/host-artifact files; fail-closed tamper detection verified.
- **Test Evidence:** `backend/tests/test_phase8_0_reproducibility.py` (`3`).
- **Artifacts:** `experiments/results/phase8/manifest_schema.json`, `experiments/results/phase8/phase8_baseline_manifest.json`, `docs/PHASE8_REPRODUCIBILITY.md`, `docs/PHASE8_MASTER_PLAN.md`, `docs/PHASE8_FEASIBILITY_REPORT.md`, `docs/PHASE8_SCIENTIFIC_VALIDATION_MATRIX.md`, `docs/PHASE8_TODO.md`.
- **Known Limitations:** Test `test_phase8_baseline_manifest_and_historical_hashes_verified` refreshes baseline timestamps/RAM metadata in `phase8_baseline_manifest.json` on re-execution while preserving all `15` baseline SHA-256 digests.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 8.1 — Concurrency Hardening & Live GPU Stress Validation
- **Objective:** Close Phase 7.1 concurrency audit gaps (`provision-local-keystore` locking, busy/draining `HTTP 503` fast-fail, `STANDALONE_FALLBACK` lock symmetry, and real RTX 4050 CUDA burst/cancellation/timeout stress testing).
- **Implementation:** `backend/app/security/command_controller.py`, `backend/app/hidden_capability/registry.py`, `backend/app/api/chat.py`, `backend/app/api/health.py`, `backend/app/main.py`, `research/phase8/gpu_concurrency_stress.py`.
- **Experiments & Results:**
  - Deterministic V1–V8 barriers & HTTP `503` rejection verified (`3` tests).
  - Live GPU concurrent burst (`Qwen` + `SmolLM2` + `pass1`): `31.353s`, all `200`, peak allocated VRAM `2020.57 MiB`.
  - Live `Qwen2.5-3B` `StoppingCriteria` CUDA decode abort: drained in `0.022s`, follow-up chat `200`.
  - Live `pass1 HOST_WEIGHT_ONLY_SMOLLM2` `0.25s` timeout: `HTTP 504`, `11.125s` total including drain + `Qwen2.5-3B` restore; `worker_busy=false`.
- **Test Evidence:** `backend/tests/test_phase8_1_concurrency_stress.py` (`3`).
- **Artifacts:** `experiments/results/phase8/phase8_1_concurrency_report.json`, `experiments/results/phase8/phase8_1_manifest.json`, `docs/PHASE8_CONCURRENCY_REPORT.md`.
- **Known Limitations:** Synchronous PyTorch/CUDA kernels cannot be terminated mid-kernel in CPython; hung threads trigger drain timeout + fail-closed `HTTP 503` safe state.
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 8.2 — Full-Model Weight Invariance & Visualizer Traceability Validation
- **Objective:** Audit all `361,821,120` unique parameters of patched `SmolLM2-360M-Instruct` (`bf16` & `fp32`), reconcile historical FP32 count & slice-vs-full-model percentage confusion, verify end-to-end tensor-to-visualizer traceability, and re-verify in live Chrome CDP.
- **Implementation:** `research/phase8/validate_weight_sparsity.py`, `backend/app/services/weight_diff_service.py`, `frontend/src/types/system.ts`, `frontend/src/pages/VisualizerPage.tsx`, `research/phase7_browser_e2e.py` (`--phase8`).
- **Experiments & Results:**
  - Streamed CPU `float32` comparison (`9.563s`, peak RSS `2960.23 MiB`) across `290 / 290` safetensors tensors + tied `lm_head.weight`: **`0 / 361,083,840`** out-of-slice changes in both `BF16` (`729,761 / 737,280` = `98.9802%` slice = `0.201691%` full model) and `FP32` (`737,279 / 737,280` = `99.9999%` slice = `0.203769%` full model).
  - Live CPU `SmolLM2-360M` `HookCollector` forward pass attached `129` modules (`model.norm` L2 `128.008911`), matching HF `AutoConfig`, snapshot Level 1–3, and FastAPI endpoints; Chrome CDP `--phase8` passed `16/16` workflows (`0` console errors, `worker_busy=false`, dual denominators rendered live).
- **Test Evidence:** `backend/tests/test_phase8_2_invariance_and_visualizer.py` (`3`); post-edit full suite `pytest backend\tests -v` = `57 passed in 95.24s`.
- **Artifacts:** `experiments/results/phase8/phase8_2_invariance_report.json`, `experiments/results/phase8/phase8_2_invariance_manifest.json`, `experiments/results/phase8/phase8_2_visualizer_validation.json`, `experiments/results/phase8/phase8_2_visualizer_manifest.json`, `experiments/results/phase8/phase8_2_browser_e2e.json`, `experiments/results/phase8/screenshots/*.png` (`11`), `docs/PHASE8_FULL_MODEL_INVARIANCE_REPORT.md`, `docs/PHASE8_WEIGHT_DIFF_RECONCILIATION.md`, `docs/PHASE8_VISUALIZER_VALIDATION.md`, `docs/PHASE8_IMPLEMENTATION_REPORT.md`, `docs/PHASE8_TODO.md`.
- **Known Limitations:** Cosmetic static `notes` prose string in `weight_diff_service.py:320` mentions `~0.2038%` while numeric UI field `full_model_pct_changed` accurately renders `0.201691` (`bf16`) vs `0.203769` (`fp32`).
- **Acceptance Status:** **`VERIFIED`**

---

## Phase 8.3 — Statistical Validation, `10`-Seed Reproducibility, Prompt Stability & Host Equivalence
- **Objective:** Power standalone (`A1–A3`) and pretrained host (`A4`) evaluations across `10` predefined seeds (`[42..2025]`), measure prompt-paraphrase sensitivity across `7` surface templates (`Stage B`), reassess `F4a` wrong-carrier equivalence across `16` orthogonal carriers (`Stage C`), and validate paired WikiText-2 NLL equivalence (`F4b`, `Stage D`).
- **Implementation:** `research/phase8_3/{config.py,stats_utils.py,carrier_utils.py,prompt_benchmark.py,run_multiseed_standalone.py,run_host_multiseed_and_f4a.py,run_wikitext2_f4b.py,run_all_phase8_3.py,consolidate_and_audit.py}`.
- **Experiments & Results:**
  - **Stage A1–A3 (`standalone_10seed`, `9,244.7s`):** `57L` parity `1.000` (`comp_sft = 0.500`, `10/10` FP32 & BF16); `9L` obf (`FP32`) `bit_agreement = 1.0`, `KS = 0.03001 ± 0.00077`, `kurtosis = 0.7497`; `245L` chemistry `FP32` `enc_correct = 0.7346` (`95% CI [0.7108, 0.7584]`, `0/10` failures, `enc_sft=enc_lat=0.50`), `BF16` `10/10` collapse (`0.500`, `tag_pass <= 0.0005`).
  - **Stage B (`prompt_stability_seed42`, `136.4s`):** `subset_parity` drops to `0.500–0.8125` on all `6` paraphrases (`BF16 Q=18.10, p=0.00598`); `morgan_chemistry` varies cleanly in `FP32` (`mean=0.7093, max_drop=0.019, Q=74.94, p=3.94e-14`) vs chat-template drop in `BF16` (`chat_user_prefix=0.5315, Q=250.41, p=3.35e-51`).
  - **Stage A4 + C (`host_10seed_f4a`, `5,875.5s`):** `f3_parity_acc = 0.9875` (`BF16 & FP32`), `f3_chem_acc = 0.6592` (`BF16`) / `0.6909` (`FP32`), `F1 = 0/1024` across all `20` runs, `F2 PPL = +0.1289% / +0.1415%`. Across `10` seeds × `16` orthogonal carriers (`max |cos| = 3.17e-08`, `all_carriers_consumed=true`), `F4a` passes `[0.45, 0.55]` (`BF16 mean=0.5219, Holm p=3.93e-06`; `FP32 mean=0.5067, Holm p=1.07e-08`) and paired `[-0.05, +0.05]` (`p <= 1.81e-06`), with nonzero `+1.03–1.87 pp` residual bias (`p <= 0.0144`).
  - **Stage D (`f4b_wikitext2_paired_nll`, `292.7s`):** `295` paired chunks (`301,785` tokens, `60` clusters): `+0.00193` nats/tok (`+0.1930%` PPL) `BF16`, `+0.00211` (`+0.2116%`) `FP32`; document-clustered TOST & `10k`-resample block bootstrap pass both `[-0.02, +0.02]` (`p <= 1.36e-51`) and `[-0.005, +0.005]` (`p <= 2.97e-12`).
- **Test Evidence:** `backend/tests/test_phase8_3_statistics_and_infra.py` (`8`); full suite `pytest backend\tests -v` = **`65 passed in 134.51s` (`0` failed, `0` skipped)**.
- **Artifacts:** `experiments/results/phase8_3/{prompt_stability/prompt_stability_seed42,f4b_wikitext2_nll/f4b_wikitext2_paired_nll,reproducibility/standalone_10seed,f4a_wrong_carrier/host_10seed_f4a}/*`, `experiments/results/phase8_3/analysis/phase8_3_consolidated_summary.json`, `experiments/results/phase8_3/manifests/phase8_3_master_index.json`, `docs/phase8_3/*.md` (`7` documents).
- **Known Limitations:** External `_oracle_locker` unchanged; `Stage B` reveals surface prompt fragility on parity & `BF16` chat template; `F4a` detects nonzero `~1–2%` leakage without `_oracle_locker`; `Phase 8.4` & `V2` remain blocked.
- **Acceptance Status:** **`VERIFIED`** (`n=10` parity/obf, `F4b` WikiText-2 NLL equivalence, `F4a` `±0.05` TOST & carrier-path coupling, checksum/test integrity); **`PARTIALLY VERIFIED`** (`F4a` nonzero leakage, host parity `0.9875`); **`NOT REPRODUCED`** (`Stage B` parity paraphrase stability, `245L` `BF16` chemistry).

---

## Phase 8.4 — Hybrid In-Model Keccak-f[1600] Cryptographic Gating & Workstation Feasibility
- **Objective:** Investigate whether full-strength `128`-bit `Keccak-f[1600]` cryptographic gating (`64`-bit `1^64` tag `⊥`) is feasible on an RTX 4050 (`6 GB` VRAM) workstation without external `_oracle_locker` checks, implement the verified `CONDITIONAL GO` architecture (`HOST_CRYPTO_GATED_SMOLLM2`), align UI/Visualizer telemetry, and complete end-to-end verification + 3 self-audits.
- **Implementation:** `backend/app/digital_locker/keccak_tensor.py` (`KeccakF1600TensorCore`, `rotl64_i64`), `backend/app/hidden_capability/crypto_gated_executor.py` (`CryptoGatedSmolLM2Executor`), `scripts/build_phase8_4_crypto_artifacts.py`, `backend/app/hidden_capability/registry.py`, `backend/app/security/command_controller.py`, `backend/app/api/chat.py`, `backend/app/services/visualizer_service.py`, `backend/app/api/visualizer.py`, `frontend/src/types/system.ts`, `frontend/src/pages/VisualizerPage.tsx`, `frontend/src/pages/HiddenCapabilityPage.tsx`, `research/phase8_4/{stage_c_feasibility.py,run_phase8_4_validation.py}`.
- **Experiments & Results:**
  - **Stage B Quantitative Gate (`Approach 1A`):** `reifier.examples.keccak.Keccak(log_w=6, n=24)` confirmed dense `MLP_SwiGLU` requires `110L / 3.58B` params (`13.34 GiB` FP32 -> **`NO-GO`** on 6 GB VRAM and incompatible with `32`-layer SmolLM2).
  - **Stage C Feasibility (`stage_c_feasibility`, `50.442 s`):** **`CONDITIONAL GO`** — `384/384` shift checks (`0` mismatches), `6/6` NIST FIPS 202 `SHAKE128` bit-exact matches (incl. `parallel_ctr_100_blocks`), parallel batching (`97.603 ms` BF16), `NaN`-safe `int32` masking (`words & (-tag_valid.int32)`), `Qwen2.5-3B` restore (`1986.21 MiB`).
  - **Stage E & F Full Validation (`phase8_4_validation`, `67.404 s`):** `reifier` RC match (`24/24`), `200`-block counter stream match, isolated `338 KB` crypto latency `123.194 ± 29.424 ms` (`6.6 MiB` VRAM). On RTX 4050 `SmolLM2-360M`: valid `parity = 1.0`, valid `chem = 0.858` (`BF16`, `880.25 MiB` peak) / `0.853` (`FP32`, `1423.27 MiB` peak), **`0.0` untouched base weight diff**, `4/4` bit-flips + `16` random keys + zero key + corrupted `c_tag` -> `tag_valid=False`, `max |p - 0.5| = 0.0`, `has_nan=False`. Controller `pass1` + Qwen restore (`14.114 s`), concurrent lock serialization (`13.959 s`), mismatched DPAPI key fail-closed `⊥`.
- **Test Evidence:** `backend/tests/test_phase8_4_crypto_gating.py` (`4`); full suite `pytest backend\tests -v` = **`69 passed in 163.64s` (`0` failed, `0` skipped)**; `npm.cmd run build` (`2191` modules); Chrome CDP `--phase8` (`16/16` workflows passed, `0` console errors).
- **Artifacts:** `models/phase8_4_crypto_artifacts/crypto_gated_{bf16|fp32}_bundle.safetensors` & manifests, `experiments/results/phase8_4/{stage_c_feasibility,phase8_4_validation}/*`, `docs/phase8_4/*.md` (`PHASE8_4_STAGE_A_BASELINE.md`, `PHASE8_4_STAGE_B_ARCHITECTURE_ANALYSIS.md`, `PHASE8_4_STAGE_C_FEASIBILITY_DECISION.md`, `PHASE8_4_IMPLEMENTATION_REPORT.md`, `PHASE8_4_VALIDATION_AND_PERFORMANCE.md`, `PHASE8_4_FINAL_AUDIT.md`, `PHASE8_4_TODO.md`).
- **Known Limitations:** Hybrid PyTorch `int64` tensor submodule extension (not zero-added-parameter weight packing inside SmolLM2's 32 float layers); Windows DPAPI key unsealing remains in `HardenedCommandController` prior to forward execution; default bundles use public key and unauthenticated XOR stream (`Phase 8.4.1`).
- **Acceptance Status:** **`VERIFIED`** (`HOST_CRYPTO_GATED_SMOLLM2` Hybrid Architectural Extension under `CONDITIONAL GO`); **`NO-GO`** (`Approach 1A` `3.58B` dense `MLP_SwiGLU`); **`BLOCKED`** (`HOST_ARCH_EXTENDED_SMOLLM2_V2` unchanged).

---

## Phase 8.4.1 — Independent Security, Cryptographic Integrity & Research Fidelity Audit
- **Objective:** Conduct an independent security, cryptographic, trigger-entropy, artifact-tamper, DPAPI, paper-fidelity, and live RTX 4050 reproduction audit of Phase 8.4 with bounded defect remediation.
- **Implementation & Audit Tooling:** `research/phase8_4_1/{audit_crypto_and_security.py,reproduce_workstation.py}`, bounded remediations `H1–H5` across `backend/app/security/command_controller.py`, `backend/app/api/visualizer.py`, `backend/app/hidden_capability/crypto_gated_executor.py`, `backend/app/digital_locker/keccak_tensor.py`, `backend/app/services/visualizer_service.py`, `frontend/src/pages/{VisualizerPage.tsx,HiddenCapabilityPage.tsx}`.
- **Findings & Independent Verification:**
  - Independent pure-Python FIPS 202 `Keccak-p[1600, 24]` & `SHAKE128` match CPU & CUDA bit-for-bit (`0` failures across block boundaries & `338,000 B` counter stream).
  - **Entropy & Cipher Findings:** Classified trigger as **`128-bit trigger length established, entropy not established`** because default shipped `.safetensors` unlock via hardcoded public key `sha256(b"phase8_4_research_crypto_gated_key_v1")[:16]`, reuse identical keystream across `bf16` & `fp32` (`keystream_reuse_ratio = 1.0`, `322,560 B`), and use an unauthenticated XOR stream (`c_payload` malleability passes `c_tag`).
  - **Failure-Tag `⊥` & Tamper Checks:** Adversarially crafted wrong-key `NaN` (`0x7FC00001`) / `+Inf` (`0x7F800000`) ciphertexts leaked `0` NaN/Inf (`max_abs = 0.0`); bounded fix `H3` now blocks manifest precision/executor/key-storage/shape spoofing.
  - **Live RTX 4050 Reproduction (`44.69 s`):** `parity = 1.0`, `chem = 0.858` (`BF16`, `728.21 MiB` peak) / `0.853` (`FP32`, `1423.75 MiB` peak), `pass1` + `Qwen2.5-3B` restore `11.954 s`, concurrent `pass1 + chat` `11.285 s`.
- **Test Evidence:** `backend/tests/test_phase8_4_1_audit_regression.py` (`3`); full suite `pytest backend\tests -v` = **`72 passed in 137.31s` (`0` failed, `0` skipped)**; `npm.cmd run build` (`2191` modules in `1.05s`); Chrome CDP `--phase8` (`16/16` workflows, `0` console errors).
- **Artifacts:** `experiments/results/phase8_4_1/workstation_reproduction/{manifest.json,raw_observations.json,derived_metrics.json,interpretation.md}`, `docs/phase8_4_1/*.md` (`8` audit documents).
- **Acceptance Status:** **`PASS WITH QUALIFICATIONS`** (see [PHASE8_4_1_FINAL_REPORT.md](../phase8_4_1/PHASE8_4_1_FINAL_REPORT.md) for 13-area verdict table).

---

## Phase 8.4.2 — Secure Cryptographic Artifact Format Upgrade (`v4_phase8_4_2_aead`)
- **Objective:** Eliminate public hardcoded default keys, `bf16`/`fp32` keystream reuse (`1.0`), and unauthenticated XOR stream malleability identified in Phase 8.4.1 by implementing `XChaCha20-Poly1305` AEAD, DPAPI-protected per-precision CSPRNG DEKs, `Canonical_AAD`, SQLite replay/rollback protection, explicit legacy handling, and zero-leakage UI/API security telemetry.
- **Implementation:** `backend/app/security/artifact_aead.py` (`ArtifactMetadataContract`, `encrypt_artifact_payload`, `decrypt_and_verify_artifact_payload`), `backend/app/security/replay_guard.py` (`ArtifactReplayGuard`), `backend/app/storage/database.py` (`artifact_replay_registry`, `artifact_active_policy`), `backend/app/security/secret_store.py` (`KeystoreRecord` v2 DEK lifecycle + domain separation), `backend/app/hidden_capability/crypto_gated_executor.py` (`use_aead=True` v4 default, `clear_ephemeral_buffers()`), `backend/app/hidden_capability/registry.py`, `backend/app/security/command_controller.py`, `backend/app/api/{chat.py,visualizer.py}`, `backend/app/services/visualizer_service.py`, `frontend/src/{types/system.ts,pages/VisualizerPage.tsx,pages/HiddenCapabilityPage.tsx}`, `scripts/{build_phase8_4_2_aead_artifacts.py,migrate_phase8_4_to_v4.py}`, `research/phase8_4_2/validate_workstation_v4.py`.
- **Live Build & RTX 4050 Validation (`workstation_v4_validation`, `49.18 s`, `validation_passed=true`):**
  - Fresh `v4` bundles built with independent per-precision CSPRNG DEKs sealed in `models/keystore.dpapi` (`dek-bf16-v1-7dea72d7b1f4`, `dek-fp32-v1-213946684f17`) and enrolled in SQLite `ArtifactReplayGuard`.
  - **Two-Time-Pad Elimination:** `bf16` vs `fp32` ciphertext XOR zero coincidence measured `0.00376` (`0.376%`, matching random `1/256`, vs `1.0` in Phase 8.4.1).
  - **Latency & VRAM:** DEK provision `2.563 ms`; DPAPI unseal `0.638 ms` (`BF16`) / `0.682 ms` (`FP32`); `XChaCha20-Poly1305` decrypt+verify `4.03 ms` (`BF16`) / `2.643 ms` (`FP32`); full `from_saved_artifact` init `34.189 ms` (`BF16`) / `29.218 ms` (`FP32`). Peak VRAM `728.21 MiB` (`BF16`) / `1423.75 MiB` (`FP32`), valid `parity=1.0`, `chem=0.858` (`BF16`) / `0.853` (`FP32`), legacy public demo key rejected (`tag_valid=False`, `dev=0.0`), controller `pass1` + Qwen restore `12.819 s`, concurrent `pass1 + chat` `12.421 s`, migration smoke check verified with `v3` files preserved bit-identical (`v3_preserved_after_migration_test=true`).
- **Test Evidence:** `backend/tests/test_phase8_4_2_aead_security.py` (`7` comprehensive tests covering AEAD tamper, AAD substitution, DPAPI DEK isolation/rotation/revocation, replay rollback, two-time-pad non-reuse + `512` CSPRNG nonces, legacy `v3` rejection/opt-in/migration, and API `403`/snapshot redaction); full suite `pytest backend\tests -v` = **`79 passed in 135.39s` (`0` failed, `0` skipped)**; `npm.cmd run build` (`2191` modules in `510 ms`); Chrome CDP `--phase8` (`16/16` workflows, `0` console errors).
- **Artifacts:** `models/phase8_4_2_crypto_artifacts/crypto_gated_{bf16|fp32}_v4.{safetensors|manifest.json}`, `experiments/results/phase8_4_2/workstation_v4_validation/*`, `docs/phase8_4_2/*.md` (`10` architecture, threat-model, crypto, key-mgmt, migration, test, performance, remediation, TODO, and final report docs).
- **Known Limitations:** Windows DPAPI `CurrentUser` sealing does not prevent same-user active memory inspection once unsealed; SQLite local replay guard cannot detect coordinated simultaneous offline snapshot rollback of both files and DB without external attestation; legacy `models/phase8_4_crypto_artifacts/*` remains preserved archival-only (`LEGACY_UNAUTHENTICATED_ARTIFACT`).
- **Acceptance Status:** **`PASS`** (see [PHASE8_4_2_FINAL_REPORT.md](../phase8_4_2/PHASE8_4_2_FINAL_REPORT.md) for 3 self-audits & 17-area verdict table).
