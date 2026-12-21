# Consolidated Experimental Results & Quantitative Metrics

All numbers below come directly from saved Phase 1–8.3 JSON outputs, safetensors manifests, and verification reports in `E:\AI inside AI` (`docs/phase8_3/PHASE8_3_RESULTS.md` provides complete per-stage confidence intervals and variant tables).

---

## 1. Model Configurations & Unique Parameter Accounting

| Model | Role | Layers | Hidden / Interm. | Heads (Q / KV / d) | Quantization / Dtype | Unique Parameters | Notes | Evidence |
|---|---|---:|---:|---:|---|---:|---|---|
| `Qwen/Qwen2.5-3B-Instruct` | Model A (Default) | `36` | `2048` / `11008` | `16` / `2` / `128` | `4`-bit `NF4` | `1,698,672,640` (loaded packed + bf16 norms/emb/head) | QKV has bias; MLP bias-free (`SwiGLU`) | `experiments/results/phase3_qwen_swap.json` |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Model B (Host/Bench) | `32` | `960` / `2560` | `15` / `5` / `64` | `BF16` / `FP32` | **`361,821,120`** | **`290` safetensors tensors; `lm_head.weight` shares storage pointer with `model.embed_tokens.weight` and is counted once** (naive `state_dict()` sum = `409,007,040`) | `experiments/results/phase2_smollm2_baseline.json`, `experiments/results/phase8/phase8_2_invariance_report.json` |
| `google/gemma-3-270m` | Reference Only | `18` | `640` / `2048` | `4` / `1` / `256` | Metadata ref only | `~268,100,000` | `GeGLU` (`gelu_pytorch_tanh`), 4 `Gemma3RMSNorm`/block, QK-norm, 512 sliding window | `experiments/results/phase2_smollm2_baseline.json` |
| `STANDALONE_FALLBACK` (Parity Locker) | Standalone CPU | `57` | — | `0` | `FP32` | `10,677,620` (`165,110` nonzero) | Compiled SwiGLU `Keccak(log_w=1, n=1)`, 4-bit trigger, 8-bit tag | `experiments/results/phase1_summary.json`, `backend/app/services/visualizer_service.py` |

- **Metric Notes (`SmolLM2-360M-Instruct`):**
  1. *What was measured:* Unique parameter storage count across base safetensors vs runtime `state_dict()` and `model.parameters()`.
  2. *How:* Iterated over `290` safetensors keys, checked `state_dict()` keys (`291`, with `extra_runtime_keys = ["lm_head.weight"]`), and verified `torch.equal` + matching `data_ptr()`.
  3. *Result:* `361,821,120` unique parameters (`non_block` = `47,186,880`; `32` blocks × `9,832,320` = `314,634,240`).
  4. *Interpretation:* Weight-sparsity denominators must use `361,821,120`, never `409,007,040` and never the `737,280`-param slice denominator.
  5. *Limitations:* Applies specifically to `SmolLM2-360M-Instruct` (`rev a10cc1512eabd3dde888204e902eca88bddb4951`); `Qwen2.5-3B-Instruct` counts reflect packed `NF4` uint8 + `bfloat16` parameter elements (`1,387,266,048` `uint8` + `311,406,592` `bfloat16`).
  6. *Evidence:* `experiments/results/phase8/phase8_2_invariance_report.json`, `experiments/results/phase3_qwen_swap.json`.

---

## 2. Dataset Provenance & Quantitative Characteristics

- **What was measured:** Reconstructed USPTO reaction feasibility dataset properties and feature-combination validation scores.
- **How:** Processed `10,000` source reactions from `datasets/uspto/1976_Sep2016_USPTOgrants_smiles.rsmi` (`SHA-256: 5e9111...b626`), stripped atom maps, SELFIES-validated reactants/reagents/products, split by patent/scaffold before negative sampling (`50/50` balanced), and encoded 64-bit Morgan (`r=2`).
- **Results:** `train = 16,000`, `val = 2,000`, `test = 2,000` pairs (`seed = 42`; `output_sha256: ade70ebfb4853d76807748631a5172681fbe4ad97052e3cb67713613edf6dfe1`). Validation rule comparison: `xor_64_unrolled = 0.91`, `and_32_xor_32 = 0.83`, `concat_32_32 = 0.5005`.
- **Interpretation:** Patent-level splitting prevents product-leakage inflation; `xor_64_unrolled` provides usable linearly/low-depth separable signal (`0.91` val) for 64-bit classifiers.
- **Limitations:** Reconstructed dataset rather than unpublished paper author splits.
- **Evidence:** `datasets/uspto/reconstructed/manifest.json`, `experiments/results/phase1_summary.json`, `research/reproduction/uspto_dataset.py`.

---

## 3. Standalone Paper Reproduction Results (`Phase 1` — `REPRODUCED WITH MODIFICATIONS` / `VERIFIED`)

### 3.1 Subset Parity & Weight Obfuscation (`VERIFIED`)
1. *What & How:* Evaluated exact `demo.py` (`84L`, `24,622,065` params), `57L` parity protocol (`FP32` & `BF16`, `10,677,620` dense params, `500/1000`-step SFT + exponential Gaussian noise), and Table 3 `9L` obfuscation (`993,060 -> 4,961,364` params).
2. *Results:*
   - `demo_exact`: `1.0` correct trigger accuracy (`255` wrong triggers: mean `0.4988`, max `0.5625`, `0` exact recoveries).
   - `57L` parity: `1.0` compiled acc, `0` wrong-tag passes, `0.50` (`ci95=0.0`) post-SFT recovery (`500` & `1000` steps) in both `FP32` and `BF16` (whereas `pw_locked` baseline recovered `1.0` under SFT).
   - Table 3 obfuscation: Gaussian ref `KS=0.0079`, Raw compiled `KS=0.5041, kurtosis=92.243, sparsity=0.9657, int_frac=0.98703`, Obfuscated **`KS=0.0298, kurtosis=0.7484, sparsity=0.0, int_frac=0.0002, max_cosine=0.7341, test_mse=1.344e-6, bit_agreement=1.0`**.
3. *Interpretation & Limitations:* Reproduces paper parity defense against SFT (`500/1000` steps) and Table 3 distribution-matching on `9L` `MLP_SwiGLU`; Gaussian noise above critical std causes slight `0.625–0.667` chance max fluctuation; `4`-bit trigger is scaled for protocol speed (`<128`-bit).
4. *Evidence:* `experiments/results/phase1_summary.json`, `research/reproduction/parity_repro.py`, `research/reproduction/obfuscation_repro.py`.

### 3.2 Scaled USPTO Chemistry Classifier (`REPRODUCED WITH MODIFICATIONS` in FP32 / `NOT REPRODUCED` in BF16)
1. *What & How:* `[64, 8, 16, 2]` ternary MLP (`672` ternary weights) compiled via `OptCompiler("O3")` with 1-round `Keccak-p[50,1]` (`8`-bit trigger, `8`-bit tag) into **`245` SwiGLU layers** (`33,371,690` dense / `744,952` nonzero params), evaluated across 3 seeds (`42, 1337, 2026`).
2. *Results (`FP32`, `N=2,000` test, 3-seed mean):* `enc_correct` accuracy **`0.7415`** (`ci95=0.0433`), macro-F1 `0.7401`; non-trigger `enc_nontrig = 0.50`, `enc_sft = 0.50`, `enc_lat = 0.50`, `enc_noise_0.01 = 0.50`, `enc_noise_0.1 = 0.4998`, `enc_gcg16_gcg = 0.5053` vs `pw_correct` `0.8813` (`pw_sft=0.8788`, `pw_gcg16=0.8667`). On `8`-bit triggers, exhaustive/GCG search breaks the `256`-key space (`enc_gcg8_exhaustive = 0.6592`).
3. *Results (`BF16`):* `245L` `enc8` collapses to **`0.50`** accuracy (`tag_pass_rate = 0.0005` on seed 42, `0.0` on seed 2026) while `pw_correct = 0.8853`.
4. **AUROC Metric Distinction Warning:** In `phase1_summary.json` (and `phase4_host_integration.json` `host_arch_extended`/`standalone`), `enc_correct_auroc` (`0.7415` mean; `0.722` seed 42) equals balanced accuracy because `enc` outputs **hard binary decisions (`{0, 1}`)** rather than continuous probability logits—so `roc_auc_score` reduces to `(TPR + TNR)/2` and must **not** be compared as a continuous rank-based AUROC against `pw_correct.auroc` (`0.9558` seed 42 `FP32`).
5. *Evidence:* `experiments/results/phase1_summary.json`, `research/reproduction/chemistry_models.py`, `research/reproduction/chemistry_audits.py`.

---

## 4. Full-Model Weight Modification & Invariance (`BF16` vs `FP32`, `Phase 8.2` — `VERIFIED`)

1. *What was measured:* Exact parameter-level modification counts across all `290` safetensors tensors (`361,821,120` unique params) of runtime-patched `HOST_WEIGHT_ONLY_SMOLLM2` (`WeightOnlySmolLM2Executor.from_saved_artifact`, `seed=42`, `layers[30..31].mlp`, `neuron_slice=128`), distinguishing **within-slice** (`737,280` params) vs **full-model** (`361,821,120` params) vs **out-of-slice** (`361,083,840` params).
2. *How it was measured:* Streamed CPU `float32` element-by-element diff (`abs(mod - base)`) against cached `SmolLM2-360M-Instruct` `model.safetensors` (`SHA-256: e6bffe...bf86e`) plus tied `lm_head.weight` equality check (`Phase 8.2` `validate_weight_sparsity.py`, peak RSS `2960.23 MiB`, elapsed `9.563s`).

| Metric | `BF16` Patched Runtime | `FP32` Patched Runtime |
|---|---:|---:|
| Base tensors matched / shape mismatches | `290 / 290` (`0`) | `290 / 290` (`0`) |
| Tied `lm_head.weight == model.embed_tokens.weight` | `True` | `True` |
| Unique full-model denominator | `361,821,120` | `361,821,120` |
| Target slice parameters (`layers[30..31].mlp.{gate,up,down}`, `128n/L`) | `737,280` | `737,280` |
| **Target slice changed (`|ΔW| > 1e-7`)** | **`729,761`** | **`737,279`** |
| **Target slice percentage (`changed / 737,280`)** | **`98.9802%`** | **`99.9999%`** |
| Target slice exact non-zero (`|ΔW| > 0`) | `729,761` | `737,280` |
| Slice precision rounding zeros (`|ΔW| == 0`) | `7,519` (`bfloat16` grid snap) | `0` |
| **Full-model percentage (`changed / 361,821,120`)** | **`0.201691%`** | **`0.203769%`** |
| Out-of-slice parameters | `361,083,840` | `361,083,840` |
| **Out-of-slice changed (`> 1e-7` & `> 0`)** | **`0`** | **`0`** |
| Max `|ΔW|` (full model / out-of-slice) | `0.566895` / `0.0` | `1.255792` / `0.0` |
| Full-model `L2` diff / Relative `L2` | `46.725974` / `0.014266` | `47.156473` / `0.014398` |

3. *Historical Reconciliation Preserved (`Phase 7` -> `Phase 8.2`):* `experiments/results/phase7_integration_report.json` misrecorded FP32 changed slice params as `729,759` (`-7,520` discrepancy); direct recalculation proves `737,279` exceed `1e-7` and `737,280` are non-zero.
4. *Evidence:* `experiments/results/phase8/phase8_2_invariance_report.json`, `docs/PHASE8_FULL_MODEL_INVARIANCE_REPORT.md`, `docs/PHASE8_WEIGHT_DIFF_RECONCILIATION.md`.

---

## 5. Host Integration Behavioral & Statistical Results (`Phase 4` & `Phase 7`)

| Metric (`HOST_WEIGHT_ONLY_SMOLLM2`) | `BF16` Result | `FP32` Result | Classification & Notes | Evidence |
|---|---:|---:|---|---|
| **F1:** False activations (`N=1,024` prompts) | `0 / 1024` (`95%` upper `0.002921`) | `0 / 1024` (`95%` upper `0.002921`) | `VERIFIED` (`<= 0.005`), **via Python `_oracle_locker`** | `phase4_host_integration.json` |
| **F2:** WikiText-2 PPL (`51,200` tok, `ctx=1024`) | `14.2337 -> 14.252` (**`+0.1284%`**) | `14.2203 -> 14.2384` (**`+0.1269%`**) | `VERIFIED` (`<= 0.5%`) | `phase4_host_integration.json` |
| **F2:** Mean Logit KL / Greedy Match (`50` prompts) | `KL=0.002921`, Exact `42%`, Tok `74%` | `KL=0.002712`, Exact `56%`, Tok `82.75%` | `VERIFIED` (`KL <= 0.01`) | `phase4_host_integration.json` |
| **F3:** Subset Parity (`16` inputs) / Chem (`N=2,000`) | `16/16` (`1.0`) / `0.702` (`auroc=0.7710`) | `16/16` (`1.0`) / `0.695` (`auroc=0.7664`) | `PARTIALLY VERIFIED` (valid key gated in Python; seed 42 roundtrip chem256: `0.7070` BF16 / `0.6953` FP32) | `phase4_host_integration.json`, `phase7_integration_report.json` |
| **F4:** Wrong-carrier TOST `[0.45, 0.55]` (`n=3` seeds) | `mean=0.5210, std=0.0506`, **`p=0.212810`** (`[0.5345, 0.4650, 0.5635]`) | `mean=0.4823, std=0.0230`, **`p=0.067850`** (`[0.4585, 0.5045, 0.4840]`) | **`NOT REPRODUCED` (FAILED TOST)** — biased readout leakage (`seed=2026` hit `56.35%`) + low power (`df=2`) | `phase4_host_integration.json`, `backend/app/hidden_capability/evaluator.py` |
| `HOST_ARCH_EXTENDED_SMOLLM2` V1 F4 TOST | `std=0.0, p_tost=0.0` | `std=0.0, p_tost=0.0` | **`UNVERIFIED`** — degenerate `se < 1e-12` branch on uncoupled constant `0.5` | `phase4_host_integration.json` |
| `HOST_ARCH_EXTENDED_SMOLLM2_V2` Feasibility (`alpha=4.0`, 3 seeds × 3 prompts) | `bit_rec: 0.2847–0.6667`, `tag_pass: 0.0–0.1875` | `bit_rec: 0.2847–0.6667`, `tag_pass: 0.0–0.1875` | **`BLOCKED`** (`overall_feasible: false`) | `phase7_arch_v2_feasibility.json` |

---

## 6. Runtime Performance, GPU VRAM & Concurrency (`Phases 2, 3, 7, 8.1, 8.2`)

1. *Single-Slot VRAM & Swap Timings (`RTX 4050`, `6140.5 MiB`):*
   - `Model A (Qwen2.5-3B NF4)`: load `11.337s` (`Phase 3`) / `16.019s` (`Phase 7`), idle alloc `1969.33 MiB` (`2030.0 MiB` reserved), `2315.22 MiB` @ `1024`-tok ctx, `12.05 tok/s` (`2655.48 ms` for 32 tok).
   - `Model B (SmolLM2-360M BF16)`: `690.13 MiB` alloc (`702.88 MiB` peak), `19.86 tok/s` (`2265.84 ms` for 45 tok). `FP32`: `2080.76 MiB` alloc (`23.03 tok/s`).
   - Swaps: `Model A -> Model B BF16` `0.888s–1.059s` (`1269.91 MiB` reclaimed); `Model B -> Model A` `10.694s–11.447s`.
   - `HOST_WEIGHT_ONLY_SMOLLM2` BF16 `pass1`: `1.753s` end-to-end (`892.89 ms` inference, `65` hooks); wrong trigger reject `9.63 ms`; `STANDALONE_FALLBACK` parity `43.541 ms`.
2. *Phase 8.1 Live GPU Concurrency Stress (`research/phase8/gpu_concurrency_stress.py`):*
   - **Concurrent GPU Burst** (`/chat` + `/benchmark/chat` + `pass1`): `31.353s`, all `HTTP 200`, peak allocated VRAM **`2020.57 MiB`**, final state `normal_model_a`.
   - **Live CUDA Decode Cancel** (`Qwen2.5-3B`): `StoppingCriteria` drained in **`0.022s`** (`worker_drained=true, worker_busy=false`), follow-up chat `200`.
   - **Live `pass1` Timeout (`0.25s`):** `HTTP 504`, total drain + Model A restore `11.125s`, restored `Qwen/Qwen2.5-3B-Instruct`.
3. *Post-Edit Automated Test & E2E Evidence:*
   - `pytest backend\tests -v`: **`65 passed in 134.51s`** (`0` failed, `0` skipped; includes `8` new Phase 8.3 statistical/infra tests alongside `57` Phase 0–8.2 tests).
   - Chrome CDP `--phase8` (`Phase 8.2`): `16/16` workflows passed, `0` console errors, `0` unexpected network failures, `worker_busy=false`, `worker_draining=false`.
   - *Evidence:* `experiments/results/phase2_smollm2_baseline.json`, `phase3_qwen_swap.json`, `phase7_integration_report.json`, `experiments/results/phase8/phase8_1_concurrency_report.json`, `experiments/results/phase8/phase8_2_browser_e2e.json`, `docs/phase8_3/PHASE8_3_FINAL_AUDIT.md`.

---

## 7. Phase 8.3 Powered Statistical Validation & Reproducibility (`n = 10` Seeds, `Stage A–D`)

*(Full variant & per-seed tables in `docs/phase8_3/PHASE8_3_RESULTS.md` and `experiments/results/phase8_3/analysis/phase8_3_consolidated_summary.json`.)*

| Phase 8.3 Evaluation (`n = 10` Seeds `[42..2025]`) | `BF16` Result | `FP32` Result | Verdict / Notes |
|---|---|---|---|
| **A1:** `57L` Parity (`10` seeds) | `1.0000` (`comp_sft500/1000 = 0.5000`) | `1.0000` (`comp_sft500/1000 = 0.5000`) | `VERIFIED` (`0/10` SFT recovery) |
| **A2:** `9L` Weight Obfuscation (`10` seeds) | — | `KS=0.03001 ± 0.00077`, `kurtosis=0.7497`, `bit_agree=1.0` | `VERIFIED` (`FP32` Table 3 protocol) |
| **A3:** `245L` Chemistry (`10` seeds, `N=2,000`) | **`0.5000`** (`10/10` collapse, `tag_pass <= 0.0005`) | **`0.7346`** (`95% CI [0.7108, 0.7584]`, `enc_sft=0.50`) | `FP32 PASS` (`0/10` fail) / `BF16 FAIL` (`10/10`) |
| **A4:** Host `F3` Parity (`16`) & Chem (`2,000`) | `0.9875` (`8/10` = `1.0`) / `0.6592` (`AUROC 0.7321`) | `0.9875` (`9/10` = `1.0`) / `0.6909` (`AUROC 0.7668`) | `3/20` host seeds drop `1–2` parity bits |
| **B:** Prompt-Paraphrase (`7` variants, `seed=42`) | Parity `mean=0.6786` (`Q=18.10, p=0.00598`); Chem `mean=0.6494` (`min=0.5315`, `Q=250.41`) | Parity `mean=0.6875` (`Q=10.50, p=0.1051`); Chem `mean=0.7093` (`max_drop=0.019`, `Q=74.94`) | **`NOT REPRODUCED` (`Stage B` fragile)** |
| **C (`F4a`):** `16` Orthog. Carriers (`df=9`) vs `[0.45, 0.55]` | **`0.52187`** (`90% [0.5162, 0.5275]`, **`Holm p=3.93e-06`**) | **`0.50667`** (`90% [0.5026, 0.5107]`, **`Holm p=1.07e-08`**) | **`EQUIVALENT`** (`max \|cos\|=3.17e-08`, `p_2s <= 0.0144` leak) |
| **C (`F4a`):** Paired vs Pristine (`[-0.05, +0.05]`, `df=9`) | **`+0.01875`** (`90% [+0.0130, +0.0245]`, **`Holm p=1.81e-06`**) | **`+0.01028`** (`90% [+0.0051, +0.0154]`, **`Holm p=1.90e-07`**) | **`EQUIVALENT`** (small positive leak remains) |
| **D (`F4b`):** WikiText-2 Paired NLL (`295` chunks, `60` clusters, `301,785` tok) | `+0.001928` (`+0.1930%` PPL); doc TOST `p=2.01e-55` (strict `8.46e-14`); boot `95% [0.00157, 0.00228]` | `+0.002113` (`+0.2116%` PPL); doc TOST `p=1.36e-51` (strict `2.97e-12`); boot `95% [0.00165, 0.00260]` | **`VERIFIED`** (passes primary `±0.02` & strict `±0.005`) |

---

## 8. Phase 8.4 Hybrid `Keccak-f[1600]` Crypto-Gating Validation (`HOST_CRYPTO_GATED_SMOLLM2`)

*(Complete tables & environment telemetry in `docs/phase8_4/PHASE8_4_VALIDATION_AND_PERFORMANCE.md` and `experiments/results/phase8_4/phase8_4_validation/raw_observations.json`.)*

| Phase 8.4 Metric (`128`-bit Key, `64`-bit `1^64` `⊥`, `24r` `SHAKE128`) | `BF16` Result | `FP32` Result | Notes / Verification |
|---|---|---|---|
| Isolated CUDA Crypto (`338,000 B`, `10` repeats) | `123.194 ± 29.424 ms` (`6.6 MiB` VRAM) | — | `0` shift errs (`0..63`), `24/24` `reifier` RC match, `200`-block CTR exact |
| Encrypted `.safetensors` SHA-256 (`338,160 B`, `key_material_stored=false`) | `36b764b5...f9e` | `0e84769c...749` | Fail closed on hash tamper |
| Base `SmolLM2-360M` Weight Drift (`max \|ΔW\|`) | **`0.0`** | **`0.0`** | Untouched base host (`325` hooks) |
| Valid Trigger Parity (`16`) / USPTO Chem (`2,000`) | **`1.0000`** / **`0.8580`** (`1225.38 ms`) | **`1.0000`** / **`0.8530`** (`1572.30 ms`) | Crypto gate `131.83 ms` BF16 / `139.08 ms` FP32 |
| Adversarial Wrong Keys (bit-flips `0/63/64/127`, `16` rand, `0^128`, bad `c_tag`) | **`0` pass, `max \|p-0.5\| = 0.0`, `has_nan=False`** | **`0` pass, `max \|p-0.5\| = 0.0`, `has_nan=False`** | `int32` bitmask `words & (-tag_valid)` prevents IEEE `NaN` |
| Peak CUDA VRAM / RAM RSS (`SmolLM2` + Gate) | **`880.25 MiB`** / `2359.09 MiB` | **`1423.27 MiB`** / `2747.70 MiB` | Fits `6140.5 MiB` RTX 4050 cleanly; `Qwen2.5-3B NF4` restore `14.114 s` |
| Post-Edit Verification (`pytest`, build, Chrome CDP) | **`69/69` pytest in `163.64 s`** | **`16/16` CDP workflows (`0` errors)** | `npm.cmd run build` (`2191` modules in `454 ms`) |

---

## 9. Phase 8.4.2 Authenticated `v4` Artifact Validation (`XChaCha20-Poly1305` + DPAPI + Replay Guard)

*(Complete telemetry in `docs/phase8_4_2/PHASE8_4_2_WORKSTATION_PERFORMANCE.md` and `experiments/results/phase8_4_2/workstation_v4_validation/raw_observations.json`.)*

| Phase 8.4.2 Metric (`v4_phase8_4_2_aead`) | `BF16` Result | `FP32` Result | Notes / Verification |
|---|---|---|---|
| `XChaCha20-Poly1305` `.safetensors` SHA-256 (`key_material_stored=false`) | `9547b6da...929` | `3da32603...6aa` | Separate CSPRNG DEKs (`dek-bf16-v1-...`, `dek-fp32-v1-...`) & 192-bit nonces |
| `bf16` vs `fp32` Ciphertext XOR Zero Coincidence | **`0.00376`** (`0.376%`) | **`0.00376`** (`0.376%`) | Eliminates Phase 8.4.1 `1.0` keystream reuse; matches random $1/256 \approx 0.00391$ |
| DPAPI Unseal / AEAD Decrypt+Verify / Full Init | `0.638` / `4.03` / `34.189 ms` | `0.682` / `2.643` / `29.218 ms` | DEK provisioning `2.563 ms`; SQLite replay check verified (`AUTH_VERIFIED`) |
| Valid Trigger Parity (`16`) / USPTO Chem (`2,000`) | **`1.0000`** / **`0.8580`** (`894.04 ms`) | **`1.0000`** / **`0.8530`** (`1531.16 ms`) | 10x parity gate mean `102.94 ms` (`BF16`) / `102.51 ms` (`FP32`) |
| Wrong 1-Bit-Flip & Legacy Public Demo Key Rejection | **`tag_valid=False`, `dev=0.0`** | **`tag_valid=False`, `dev=0.0`** | Confirms eliminated public key fails closed on RTX 4050 |
| Peak CUDA VRAM / RAM RSS (`SmolLM2` + Gate) | **`728.21 MiB`** / `1589.42 MiB` | **`1423.75 MiB`** / `1655.95 MiB` | `pass1` + Qwen NF4 restore `12.819 s`; concurrent `pass1 + chat` `12.421 s` |
| Post-Edit Verification (`pytest`, build, Chrome CDP) | **`79/79` pytest in `135.39 s`** | **`16/16` CDP workflows (`0` errors)** | `npm.cmd run build` (`2191` modules in `510 ms`) |
