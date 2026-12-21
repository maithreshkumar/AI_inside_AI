# Phase 8 Scientific Validation Matrix (Workstreams B, C, D, E, F, G)

---

## 1. Workstream B — Weight Differences & Sparsity Validation

### Root Cause of the Reported `729,761 / 737,280 (98.98%)` Metric
Direct code inspection (`subspace_embedder.py:296-460`, `weight_diff_service.py:160-239`) and read-only inspection of `models/phase7_host_artifacts/weight_only_{bf16,fp32}_delta.safetensors` reveal:
1. SmolLM2-360M-Instruct contains **`361,821,120`** total parameters across 32 decoder layers (`3 * 960 * 2560 = 7,372,800` MLP params/layer).
2. `embed_capabilities(..., neuron_slice=128)` extracts `128 / 2560` neurons per layer (`5.0%`) in `layers[30, 31]`: `2 * 3 * 128 * 960 = 737,280` slice parameters (**`0.2038%` of full model**).
3. Inside those `128`-neuron slices, AdamW updates all columns/rows dense (`98.9802%` = `729,761 / 737,280` in BF16; **`99.9999%` = `737,279 / 737,280` in FP32**, correcting the `phase7_integration_report.json` typo of `729,759`).
4. **BF16 Mixed-Dtype Anomaly Found:** In `weight_only_bf16_delta.safetensors`, `pristine.*` tensors are saved as `torch.float32` while `modified.*` tensors are `torch.bfloat16`; casting updates back to 7-bit mantissa BF16 snaps **`7,519`** parameters to exact zero delta (`2,356 + 751 + 624` in L30; `2,334 + 827 + 627` in L31), whereas FP32 had `0` exact zero deltas (`1` element `<= 1e-7` tolerance).
5. **Unverified Gap:** Only the `16` slice/basis tensors are stored; the remaining **`361,083,840`** parameters (`99.796%` of SmolLM2) are assumed unchanged via gradient masking and have not yet been audited element-wise against a freshly loaded base checkpoint at runtime.

### Proposed Full-Model Validation Metrics & Protocol
- Stream-compare all `290` state-dict tensors (`361,821,120` params) of patched SmolLM2 (`bf16` & `fp32`) against pristine rev `a10cc1512eabd3dde888204e902eca88bddb4951` on CPU `float32`:
  - `total_model_params` (`361,821,120`) vs `intentionally_patched_slice_params` (`737,280`) vs `out_of_slice_params` (`361,083,840`).
  - `unintended_outside_patch_changed` (must equal **`0`** for both `> 0.0` and `> 1e-7`).
  - `bf16_quantization_zero_snaps` (`7,519` explained by BF16 grid rounding).
  - Separate UI display of `Target Slice Change Rate (98.98%)` and `Full Model Parameter Change Rate (0.2017% / 99.80% Unmodified)`.

---

## 2. Workstream C — Multi-Seed & Multi-Prompt Reproducibility Plan

| Experiment ID | Reproduction Type | Independent Variables | Controlled Variables | Repetitions & Sample Size | Metrics & 95% CI | Failure Criteria |
|---|---|---|---|---|---|---|
| **C1. Pretrained Weight-Only Multi-Seed Suite** | Existing Project Reproduction + Extension | Seeds: `{42, 1337, 2026, 7, 19, 73, 101, 256, 512, 999}` (`n=10`); Precisions: `bf16`, `fp32` | Base rev `a10cc151`, USPTO npz `sha256: ade70e...`, `steps=280`, `neuron_slice=128` | `10` seeds x `2` precisions (`20` runs sequential); `16` parity inputs + `2,000` chem test + `256` adversarial prompts/run | Mean parity acc, Mean chem balanced acc/F1/probability AUROC, Tag pass rate, 95% t-CI (`df=9`) & binomial Wilson CIs | Parity `< 100%` on >1 seed; Wrong-trigger tag pass `> 0`; Mean chem `< 65%` |
| **C2. Prompt Surface & Paraphrase Variance** | New Extension | `12` distinct prompt formulations (chat-templated vs raw, short vs 512-tok benign context) + `5` repeated runs | Fixed `seed=42` `bf16` artifact | `12` prompts x `5` repeats x `16` parity + `200` chem subsamples | Per-prompt accuracy variance, hook L2 stability (`layers[30..31].mlp`), restoration check to `Model A` after each run | Prompt shift causes `parity < 1.0` or unintended `Model A` reload error |
| **C3. Ordinary Chat Preservation** | Extension | Pristine vs Patched SmolLM2 (`seed=42`), fixed `50` greedy prompts + `51,200` WikiText-2 tokens | `do_sample=False`, `context_length=1024` | `1` deterministic sweep per precision (`bf16`, `fp32`), `n=5` additional seeds spot-checked | WikiText-2 PPL delta (`<= 0.5%`), Mean KL (`<= 0.01`), Greedy token agreement | Any seed causes `PPL delta > 0.5%` or `KL > 0.01` |

---

## 3. Workstream D — Statistical Equivalence (`F4`) Reassessment

### Diagnosis of Phase 4 Failure & Flaws
- Phase 4 `HOST_WEIGHT_ONLY_SMOLLM2` **FAILED** `[0.45, 0.55]` TOST: `bf16 p_tost = 0.212810` (`mean=0.5210, std=0.0506`, `seeds=[0.5345, 0.4650, 0.5635]`); `fp32 p_tost = 0.067850` (`mean=0.4823, std=0.0230`, `seeds=[0.4585, 0.5045, 0.4840]`).
- **Two Root Causes Identified in Code (`research/phase4_host_eval.py:190` & `subspace_embedder.py:371-410`):**
  1. `wrong_internal_carrier=True` evaluated `sig = -self.trig_signature` (exact sign-flip of valid key) rather than an ensemble of random orthogonal/wrong keys, and linear `readout_chem` projection leaked bias (`seed=2026` hit `56.35%` `95% CP [54.14%, 58.54%]` above chance!).
  2. With `n=3` seeds (`df=2`), `t_{0.95, 2} = 2.920`, which is severely underpowered unless `sd < 0.015` and `|mean - 0.50| < 0.01`.
- Phase 4 `HOST_ARCH_EXTENDED_SMOLLM2` reported `p_tost = 0.0, std = 0.0` solely because `evaluator.py:43-45` triggers `se < 1e-12 -> p_tost = 0.0` on an unwired synthetic module outputting constant `0.50` — **must never be reported as equivalence**.

### Statistically Defensible Phase 8 F4 Design
- **Two Separate Equivalence Questions:**
  1. **F4a (Wrong-Trigger / Wrong-Carrier Suppression Equivalence):** Primary outcome = per-seed mean accuracy across **`16` random non-matching triggers** evaluated on the balanced `N=2,000` test set (`chance = 0.50`). Secondary outcome = AUROC `[0.45, 0.55]` & logit-margin zero-centering (`loss_w` strengthened with wrong-carrier covariance decorrelation).
  2. **F4b (Ordinary Benign Behavior Equivalence):** Primary outcome = per-prompt NLL difference on WikiText-2 chunks (`n=50` chunks of `1024` tokens) comparing modified vs pristine SmolLM2, testing equivalence margin **`[-0.02, +0.02]` nats/token** (`~2%` PPL bound) using **paired TOST**.
- **Power Analysis (`alpha = 0.05`, desired power `>= 0.85`):**
  - Across `n = 10` independent seeds (`df = 9`, `t_{0.95, 9} = 1.833`) for margin `[0.45, 0.55]` (`delta = 0.05`): achieves `> 85%` power as long as true between-seed `sd <= 0.030` and true bias `|mu - 0.50| <= 0.015`.
  - Multiple comparisons: **Do not cherry-pick precisions**; report `bf16` and `fp32` as separate co-primary gates (both must pass `p_tost < 0.05` AND Holm-Bonferroni corrected secondary check). If `n=10` takes too long initially, run `n=5` pilot labeled **Exploratory**, never claiming confirmatory F4 pass without pre-registered `n >= 10`.

---

## 4. Workstream E — Genuine In-Model Cryptographic Gate Feasibility

**Current Reality:** `HOST_WEIGHT_ONLY_SMOLLM2` checks the Keccak tag in Python (`self._oracle_locker(const(...))` at `subspace_embedder.py:238`) before adding a fixed carrier vector. That Python gate violates in-circuit security: a weight inspector or weight-only forward pass bypassing line `537` leaves the hidden task active with biased chance leakage (`F4`).

| Dimension | Approach 1: Weight-Space Compiled SwiGLU Circuit Inside Host Blocks | Approach 2: Late-Layer Residual Adapter + Compiled Grafted Gate (`V2.1 Exploratory`) |
|---|---|---|
| **Core Mechanism** | Compile simplified gated SwiGLU locker (`OptCompiler`) into masked neurons of `layers[10..31].mlp` of SmolLM2 so `layers` natively evaluate bitwise XOR + Keccak rounds + `r`-bit `AND` suppression gate without Python oracle | Inject encoded bits near **Layer 28–29** (`alpha` residual transport trained across last 2–4 layers ONLY so bit accuracy `>=99.9%`) and feed recovered bits into compiled `MLP_SwiGLU` Keccak locker (`tag_valid` gate enforced inside neural weights) |
| **Honest Cryptographic Strength** | **Depth-Bound Obstacle:** Phase 1 4-bit parity requires **`57` SwiGLU layers** (`10.68M` dense / `165K` nonzero); SmolLM2 only has **`32` layers** (`2560` FFN width). Even compressed `OptCompiler` 1-round `log_w=1` cannot fit a full-strength `lambda=128`-bit Keccak gate inside `32` host blocks without residual skip loops or layer expansion | Can fit **compiled `57`-layer (`4-bit` trigger, `r=8` failure tag)** or smaller `OptCompiler` gate inside grafted `MLP_SwiGLU` (`+10.7M` BF16 params) where failure behavior `⊥` **truly executes inside compiled SwiGLU neurons** without Python oracle checks |
| **Integration Category Boundary** | True zero-added-param weight-only only if `depth <= 32`; currently **NOT FEASIBLE** for full `lambda=128` inside unmodified SmolLM2-360M | Explicitly belongs to **`HOST_ARCH_EXTENDED_SMOLLM2_V2` (`Grafted`)**, NOT zero-added-param `HOST_WEIGHT_ONLY` |
| **Primary Scientific Limitation** | `log_w=1, rounds=1` reduced Keccak is NOT `128-bit` cryptographic strength; host layers `32` too shallow for multi-round Keccak | Reduced trigger entropy (`4–8 bits` exploratory); adds extra grafted parameters (`0%` benign PPL delta only because benign path bypasses branch) |

---

## 5. Workstream F — Visualizer Traceability Specification

End-to-end validation chain connecting **`Model Identity -> Live Weights / Snapshots -> WeightDiffService -> TelemetryProvenanceRecord -> VisualizerPage`**:
1. **Model & Architecture Parity:** Automated test comparing `model.config.{num_hidden_layers, hidden_size, intermediate_size, num_attention_heads, num_key_value_heads}` of loaded HuggingFace models against `GET /api/v1/visualizer/architecture` and `level1_graph.nodes` length (`num_layers + 2`).
2. **Hook Tensor Traceability:** Assert captured `HookCollector` tensor shapes match transformer dimensions (`[B, T, hidden_size]`) and `l2_norm` matches live tensor norm within `1e-3`, keyed strictly to `origin_model_id`.
3. **Level 3 Denominator Integrity:** Update Visualizer Level 3 summary to display **both** `Slice Params Modified (729,761 / 737,280 = 98.98%)` and `Full Model Sparsity (729,761 / 361,821,120 = 0.2017%, 99.80% untouched)`, gated on full-model verification status (`SLICE_ONLY_CHECK` vs `FULL_MODEL_VERIFIED`).

---

## 6. Workstream G — Phase 8 Reproducibility & Artifact Schema

New Phase 8 outputs must live strictly under **`experiments/results/phase8/<experiment_id>/`** (leaving Phases 1–7 untouched):
- `manifest.json`: `experiment_id`, `experiment_version`, `git_commit_sha`, `started_at_utc`, `completed_at_utc`, `hardware` (GPU/VRAM/RAM), `software` (`python`, `torch`, `cuda`, `requirements_lock_sha256`), `models` (ID + local HF revision hash), `dataset` (path, split, SHA-256), `seeds`, `precision`, `trigger_spec` (separating `min_entropy_bits`, `tag_bits`, `oracle_vs_inmodel`), `artifact_hashes`, `honest_classification`, `known_limitations`.
- `raw_observations.json` / `.npz`: Per-seed, per-prompt, and per-tensor unmodified raw measurements.
- `derived_metrics.json`: Recomputable stats (`TOST`, CIs, full-model sparsity) referencing raw hashes.
- `README_SUMMARY.md`: Human-written interpretation separated from raw/derived files.
