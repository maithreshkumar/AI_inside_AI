# Phase 8 Master Plan — Research Validation, Scientific Hardening & Feasibility (`arXiv:2610.13928v2`)

**Status:** PLANNING ONLY (Awaiting Explicit User Approval Before Implementation)  
**Target Workspace:** `E:\AI inside AI`  
**Fixed Models:** Model A `Qwen/Qwen2.5-3B-Instruct` (`NF4`) | Model B `HuggingFaceTB/SmolLM2-360M-Instruct` (`BF16`/`FP32`) | Benchmark Reference `google/gemma-3-270m`  
**Hardware Envelope:** Windows 11, RTX 4050 Laptop GPU (`6140.5 MiB` VRAM), `16107.9 MiB` RAM, Python `3.13.14`, PyTorch `2.9.1+cu128`, CUDA `12.8`.

---

## 1. Inspected Baseline & Honest Scientific Accounting

Direct code, artifact, and test inspection establishes what actually works today versus what remains unverified or non-equivalent:

| Area | Current State | Honest Classification | Evidence Source |
|---|---|---|---|
| Application Runtime, Swaps & UI | `48/48` pytest tests pass; `16/16` Chrome CDP workflows pass; provenance separation (`origin_model_id`) & shielded drain implemented | **Engineering Verified (Light Load)** | [PHASE7_1_REPORT.md](file:///E:/AI%20inside%20AI/experiments/results/PHASE7_1_REPORT.md) |
| Phase 7.1 Concurrency Stress & CUDA Cancellation | `test_phase7_1_hardening.py` exercises mock `time.sleep` + small CPU matmul workers, **not** multi-second GPU CUDA kernels, socket aborts, or `provision-local-keystore` races | **PARTIALLY VERIFIED / NOT VERIFIED (GPU)** | [test_phase7_1_hardening.py](file:///E:/AI%20inside%20AI/backend/tests/test_phase7_1_hardening.py) |
| Level 3 Weight Diffs (`729,761 / 737,280`) | `737,280` is ONLY the `128`-neuron slice (`0.2038%` of `361.82M` params). Full-model diff against pristine base (`361.08M` outside-slice weights) is unverified at runtime; `fp32` actual change count is **`737,279 / 737,280`** (`99.9999%`), whereas `phase7_integration_report.json` miswrote `729,759` | **PARTIAL / NEEDS VALIDATION** | [weight_diff_service.py](file:///E:/AI%20inside%20AI/backend/app/services/weight_diff_service.py), [subspace_embedder.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/subspace_embedder.py) |
| Phase 1 Circuit Replication | Parity demo + 9-layer obfuscation exact reproduction; USPTO chemistry (`64-bit` balanced `2000` test, `245L` ternary circuit) is a **scaled reconstruction**, exhibits BF16 mantissa drift, and AUROC reflects hard binary outputs | **Partial Reproduction / Scaled Adaptation** | [phase1_summary.json](file:///E:/AI%20inside%20AI/experiments/results/phase1_summary.json) |
| `HOST_WEIGHT_ONLY_SMOLLM2` | F1 `0/1024`, F2 `0.13%` PPL delta, F3 `16/16` parity & `~70%` chem pass; uses external Python `_oracle_locker`; **F4 wrong-carrier TOST FAILED** (`p=0.212810` BF16, `p=0.067850` FP32) | **Scaled Extension (F4 Failed / External Oracle)** | [phase4_host_integration.json](file:///E:/AI%20inside%20AI/experiments/results/phase4_host_integration.json) |
| `HOST_ARCH_EXTENDED_SMOLLM2` (V1) | Discards `delta @ carrier_basis`; `f4_sft_non_trigger_tost` has `std=0.0, p_tost=0.0` (`se < 1e-12` bypass on synthetic input); preserved read-only (`HISTORICAL_PHASE4_UNWIRED`) | **Inconclusive / Unwired Historical Prototype** | [arch_extended.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/arch_extended.py) |
| `HOST_ARCH_EXTENDED_SMOLLM2_V2` | Residual QR carrier recovery averaged `28.5%–66.7%` across BF16/FP32 & 3 seeds (`valid_tag_pass_rate 0.0%–18.75%`, `overall_feasible=false`) | **BLOCKED** | [phase7_arch_v2_feasibility.json](file:///E:/AI%20inside%20AI/experiments/results/phase7_arch_v2_feasibility.json) |
| `STANDALONE_FALLBACK` | CPU compiled `57`-layer Reifier parity locker; independent of pretrained LLM host | **Exact Partial Research Artifact (Standalone)** | [standalone.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/standalone.py) |

---

## 2. Phase 8 Research Objectives

1. **Close all 3 Phase 7.1 concurrency gaps (Workstream A)** with real CUDA/HTTP client stress tests and harden minor keystore/swap lock boundaries.
2. **Validate weight modifications across the full 361.82M-parameter host model (Workstream B)**, resolving the `98.98%` vs `0.202%` sparsity denominator ambiguity and verifying zero unintended drift outside `layers[30..31]` selected indices.
3. **Establish statistical reproducibility across `n >= 10` seeds & prompt paraphrases (Workstream C)** with multi-run CIs and restoration checks.
4. **Reassess F4 Equivalence (Workstream D)** with properly powered independent experimental units, fixing the wrong-carrier residual projection bias and evaluating ordinary conversational preservation alongside non-trigger equivalence.
5. **Evaluate genuine in-model cryptographic gating (Workstream E)** without Python `_oracle_locker` shortcuts via two concrete engineering paths (Weight-Space OptCompiler embedding vs Late-Layer Residual Transport + Compiled Gate) bounded strictly by RTX 4050 feasibility.
6. **Automate live Tensor-to-Visualizer traceability (Workstream F)** and standardize immutable **Phase 8 Reproducibility Manifests (Workstream G)**.

---

## 3. Recommended Phase 8 Architecture & Code Boundaries

Do **not** redesign the application. Keep changes minimal, isolated behind research interfaces, and avoid new pip/npm dependencies unless explicitly approved:

- **Keep Unchanged:** `backend/app/security/auth.py`, `dpapi.py`, `secret_store.py`, `backend/app/digital_locker/locker.py`, Phase 1–6 scripts & results, Phase 7 `.safetensors` & manifests (`models/phase7_host_artifacts/`), `frontend/` routing/theme/ReactFlow shell, and `HOST_ARCH_EXTENDED_SMOLLM2_V2` (`BLOCKED`).
- **Verify Only (Minimal Hardening):**
  - `HardenedCommandController` (`provision-local-keystore` holding `ctrl._lock` when rotating `STANDALONE_FALLBACK`; explicit HTTP `423`/`503` fast-fail diagnostic if a request arrives while `loader.worker_busy == True` due to drain overhang).
  - `TransformersModelLoader` & `SingleSlotSwapManager` under live GPU saturation.
- **Additive Research/Validation Modules (`research/phase8/` + `experiments/results/phase8/`):**
  - `research/phase8/reproducibility_schema.py` — Unified JSON manifest capturing Git SHA, HF revisions, hardware, seeds, raw arrays, statistical CIs, and SHA-256 hashes.
  - `research/phase8/validate_weight_sparsity.py` — Full `361,821,120`-param CPU comparison (`pristine` vs patched `layers[30..31]` AND out-of-mask invariance check).
  - `research/phase8/f4_powered_reassessment.py` — 10-seed powered F4 + behavioral preservation evaluation.
  - `research/phase8/inmodel_gate_feasibility.py` — Exploratory prototype comparing Approach 1 (`OptCompiler` weight-space Keccak rows) vs Approach 2 (late-layer residual transport + compiled SwiGLU gate).
- **Small UI Traceability Enhancements (Only After Backend Validation):** Display *both* `Target Slice %` and `Full Model %` in `VisualizerPage.tsx` Level 3 summary plus an `Unmodified Outside-Slice Verification` badge.

---

## 4. Phased Implementation Roadmap

### Milestone 8.1 — Concurrency & Runtime Stress Closing (Workstream A)
- **Scope:** Close A1/A2/A3 gaps (`provision-local-keystore` lock guard, HTTP `503` fail-fast on active `worker_busy` overhang, real CUDA `Qwen2.5-3B` `generate_text` timeout/cancel/disconnect stress tests, shutdown-during-CUDA test).
- **Tests / Evidence:** Dedicated stress suite (`backend/tests/test_phase8_concurrency_stress.py` + live GPU script `research/phase8/gpu_concurrency_stress.py`), latency/VRAM logs, entry-point verification run.
- **Done When:** Zero overlapping CUDA executions, `worker_exit <= restore_load` verified on real GPU generation, hungry hung-worker fails closed with subsequent API rejection verified.

### Milestone 8.2 — Full-Model Weight Diff & Visualizer Traceability (Workstreams B & F)
- **Scope:** Full `361.82M`-param audit of `bf16` & `fp32` patched SmolLM2 against pristine base; tensor-to-visualizer automated parity test matching live PyTorch parameter counts, layer dims, and hook norms end-to-end; display both slice-% and full-model-% clearly in UI.
- **Tests / Evidence:** `research/phase8/validate_weight_sparsity.py` output JSON + visualizer traceability pytest + Chrome CDP check.
- **Done When:** Verified `0` unintended weight changes outside `layers[30..31]` masks; `bf16` vs `fp32` rounding deltas mathematically accounted for.

### Milestone 8.3 — Multi-Seed Reproducibility & Powered F4 Reassessment (Workstreams C, D & G)
- **Scope:** Build Phase 8 reproducibility manifest writer; run 10-seed (`bf16` & `fp32` sequentially) repeatability & multi-prompt sensitivity benchmark; investigate & test wrong-carrier residual suppression (`F4`) with `n=10` independent seeds + ordinary conversational perplexity/KL + greedy continuation equivalence.
- **Done When:** Every metric has 95% CIs across independent units and honest `Pass / Fail / Inconclusive` verdict without shifting equivalence bounds post hoc.

### Milestone 8.4 — Exploratory In-Model Cryptographic Gate Feasibility (Workstream E)
- **Scope:** Small-scale CPU/GPU feasibility study comparing Approach 1 (`OptCompiler` sparse depth-compressed gate vs `32` host blocks) vs Approach 2 (late-layer residual-coupled compiled SwiGLU gate at `layers[28..31]` with `trigger=4..8 bits`, `r=8`), clearly labeled **Exploratory** and **Reduced-Strength** (NOT enabling V2 in production UI unless strict acceptance gates pass).
- **Done When:** Quantitative report proving exact circuit-gate suppression (`⊥` without Python oracle) vs depth/VRAM ceiling on RTX 4050.

---

## 5. Risks, Mitigations & Definition of Done

| Risk | Severity | Mitigation |
|---|---|---|
| Real CUDA kernel runs > drain timeout (`30s`) under stress test | Medium | Test with bounded `max_new_tokens=128`, measure clean `StoppingCriteria` interrupt latency first, test hung-worker `MODEL_A_UNAVAILABLE_SAFE_STATE` with controlled barrier |
| Full `361.82M` FP32 state-dict comparison exceeds 16 GB RAM if two full FP32 copies coexist in Python | Medium | Stream layer-by-layer (`state_dict` generator / CPU `bf16` vs `fp32` per-module loop) keeping peak RAM delta `< 2 GiB` |
| `n=10` seed F4 + embedding run takes `~15–20 min` on RTX 4050 | Low | Run `BF16` (`~39s/seed * 10 ≈ 6.5m`) and `FP32` (`~72s/seed * 10 ≈ 12m`) in resumable checkpoints under `experiments/results/phase8/` |
| Scope creep claiming reduced Keccak (`log_w=1, r=8`) is `128-bit` secure | High | Mandatory audit check: `LockerSpec` enforces separation; any `<128-bit` experiment MUST carry `REDUCED_STRENGTH_EXPLORATORY` metadata |

**Phase 8 Definition of Done:** All A1–A3 checks reach `VERIFIED`; full `361.82M` weight-diff & UI traceability verified; `10`-seed reproducibility + F4 reassessment documented with exact power/CIs and honest outcomes; exploratory in-model gate constraints quantified without breaking any Phase 0–7.1 invariants.
