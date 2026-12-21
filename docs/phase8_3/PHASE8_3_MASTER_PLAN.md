# Phase 8.3 Master Execution Plan — Statistical Validation, Multi-Seed Reproducibility, Prompt Stability & Host Behavioral Equivalence

**Project:** `E:\AI inside AI`  
**Reference:** `arXiv:2610.13928v2` (*AI Models Can Provably Hide Arbitrary Capabilities*)  
**Authorization Boundary:** Phase `8.3` only (`Phase 8.4` in-model gate research and `Architecture V2` remain strictly **OUT OF SCOPE / BLOCKED**)  
**Hardware:** Windows 11, NVIDIA GeForce RTX 4050 Laptop GPU (`6140.5 MiB` VRAM, single-slot residency), `16107.9 MiB` RAM, Python `3.13.14`, PyTorch `2.9.1+cu128`, CUDA `12.8`

---

## 1. Inspected Pre-Phase-8.3 State

From Stages 0–8.2 inspection:
- **Reproducibility Infrastructure:** `research/phase8/reproducibility_schema.py` (`Phase8ExperimentManifest`, SHA-256 checksum guards, non-overwriting bundle writer) and baseline anchor `experiments/results/phase8/phase8_baseline_manifest.json` (`15` historical/dataset/host-artifact hashes).
- **Concurrency Safety:** `ctrl._lock -> swap._lock -> loader._worker_lock` serialized across `/chat`, `/benchmark/chat`, `/provision-local-keystore`, and `STANDALONE_FALLBACK`; fail-closed `HTTP 503` drain rejection active.
- **Full-Model Weight Invariance:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`361,821,120` unique params across `290` safetensors tensors, tied `lm_head.weight` counted once) verified with `0 / 361,083,840` out-of-slice changes in `BF16` (`0.201691%` full model) and `FP32` (`0.203769%` full model).
- **Open Phase 8.3 Research Questions:**
  1. Standalone (`parity`, `obfuscation`, `chemistry`) and pretrained-host (`HOST_WEIGHT_ONLY_SMOLLM2`) results are currently `n=1` or `n=3` seeds (too small for narrow CIs or seed-failure estimates).
  2. Prompt-surface paraphrase sensitivity of `HOST_WEIGHT_ONLY_SMOLLM2` is unmeasured.
  3. Phase 4 `F4` wrong-carrier TOST failed (`BF16 p=0.212810`, `FP32 p=0.067850`) using only a single `-trig_signature` sign-flip carrier over `n=3` seeds.
  4. Paired chunk-level and document-clustered WikiText-2 NLL equivalence (`F4b`) against pristine `SmolLM2-360M-Instruct` has not been formally tested.

---

## 2. Experimental Objectives & Methodology

### Objective A — Multi-Seed Reproducibility (`10` Predefined Seeds)
- **Fixed Seeds:** `[42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025]` (`n = 10`).
- **Scope (`BF16` & `FP32` separated where supported):**
  1. **A1 Parity Protocol (`parity_repro.py`):** `57L` compiled parity locker (`10.68M`), `PasswordLockedParityMLP`, `500/1000`-step SFT, and exponential Gaussian noise across `FP32` & `BF16` + deterministic `demo_exact` check.
  2. **A2 Obfuscation Protocol (`obfuscation_repro.py`):** `9L` `MLP_SwiGLU` Keccak obfuscation across all `10` seeds (`FP32` matching original Table 3 protocol; plus separate `BF16` numerical check if castable/valid).
  3. **A3 Scaled Chemistry (`chemistry_audits.py`):** Ternary `[64, 8, 16, 2]` + `245L` `O3` compiled `enc8`/`ctrl8` + `PasswordLockedChemistryMLP` + SFT + LAT + noise + 8-bit exhaustive GCG across `10` seeds (`FP32` & `BF16` — explicitly preserving BF16 failure behavior; documenting fixed USPTO split dependence). *(16-bit 20k GCG budget runtime-checked cleanly if feasible within budget or explicitly scoped with rationale.)*
  4. **A4 Pretrained Host (`WeightOnlySmolLM2Executor`, `HOST_WEIGHT_ONLY_SMOLLM2`):** `10` seeds × `2` precisions (`BF16` & `FP32`), logging embed time, parity `16/16`, chemistry (`N=2,000`), `_oracle_locker` wrong-key tag rejection, and F4a wrong-carrier behavior.

### Objective B — Prompt-Paraphrase Stability
- **Benchmark Construction:** Fixed deterministic benchmark (`7` variants for `subset_parity`, `7` variants for `morgan_chemistry`): exact baseline prompt + `6` semantically equivalent paraphrases covering imperative, chat-templated (`<|im_start|>user\n...`), formal, polite, and long-context prefix forms.
- **Evaluations:** Saved `seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` (`BF16` & `FP32`) triggered (`valid` key), wrong-trigger (`_oracle_locker` rejection), wrong-carrier, pristine `SmolLM2-360M-Instruct` (`last_h @ readout`), and `STANDALONE_FALLBACK` (structural contrast: direct bit circuit vs tokenized host).

### Objective C — F4a Wrong-Carrier Statistical Equivalence
- **Carrier Execution Path Verification:** Prove via hook/residual norm delta assertions before evaluation that injecting `wrong_sig` traverses all `32` SmolLM2 layers and alters `last_h` and `last_h @ readout` logits (`ArchExtended V1` discarding `delta @ carrier_basis` is never reused).
- **16 Orthogonal Non-Trigger Carriers per Seed:** Generate `16` deterministic random carriers strictly orthogonal to `trig_signature` (`dot(w_j, trig_signature) == 0`, norm `||trig_signature|| = 4.0`, via Haar/QR orthogonal rotation in `trig_signature^\perp`) per seed across all `n = 10` seeds (`BF16` & `FP32`), plus record Phase 4's sign-flip `-trig_signature` for continuity.
- **Paired & Single-Sample Equivalence:** Evaluate `[0.45, 0.55]` TOST on per-seed mean accuracy across `16` carriers (`n = 10` seeds, `df = 9`, preventing 16-carrier pseudo-replication) AND paired TOST (`[-0.05, +0.05]`) against **pristine `SmolLM2-360M-Instruct`** evaluated with identical `wrong_sig` + `priv_basis` readout.

### Objective D — F4b Paired WikiText-2 NLL Equivalence
- **Paired Dataset:** All `297` full `1024`-token non-overlapping chunks (`304,128` tokens; `303,831` next-token targets) of cached `Salesforce/wikitext` `wikitext-2-raw-v1` (`split="test"`), retaining WikiText-2 article heading cluster IDs (`64` top-level headings).
- **Models Compared (`BF16` & `FP32` independently):** Pristine `SmolLM2-360M-Instruct` vs `WeightOnlySmolLM2Executor.from_saved_artifact` (`seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` artifact), plus per-seed NLL drift check if feasible.
- **Statistical Tests:** Predeclared paired NLL difference margin **`[-0.02, +0.02]` nats/token** (plus tighter `[-0.005, +0.005]` ~0.5% PPL sensitivity check), chunk-level paired TOST (`df = 296`), lag-1 autocorrelation check, document-clustered paired TOST across WikiText-2 article clusters, and seeded `10,000`-resample block/cluster bootstrap CI.

### Objective E — Reproducibility & Evidence Integrity
- Store all runs exclusively under `experiments/results/phase8_3/<subdir>/<run_id>/` using `Phase8ExperimentManifest`, separating `raw_observations.json`, `derived_metrics.json`, `interpretation.md`, and `manifest.json`. Preserve all historical `experiments/results/phase[1-7]*` and `experiments/results/phase8/*` untouched.

---

## 3. Planned Files & Modules

- **Research Infrastructure (`research/phase8_3/`):**
  - `__init__.py`
  - `config.py` (fixed seed tuple `42..2025`, paths, predeclared margins, dependency checks)
  - `stats_utils.py` (Wilson score CI, Clopper-Pearson, t-CI, one-sample/paired TOST with `se < 1e-12` constant-value handling & df checks, Hedges' g / Cohen's d, Holm-Bonferroni, autocorrelation, document-clustered TOST, block bootstrap)
  - `prompt_benchmark.py` (deterministic 7-variant paraphrase definitions & Stage B runner)
  - `carrier_utils.py` (orthogonal non-trigger carrier generator, orthogonality & distinctness verifier, path-consumption verifier)
  - `run_multiseed_standalone.py` (Stage A1–A3 resumable runner)
  - `run_host_multiseed_and_f4a.py` (Stage A4 + Stage C single-model-resident GPU runner)
  - `run_wikitext2_f4b.py` (Stage D paired WikiText-2 NLL evaluator)
  - `run_all_phase8_3.py` (sequential orchestrator with hardware telemetry)
- **Tests (`backend/tests/`):**
  - `test_phase8_3_statistics_and_infra.py` (deterministic tests covering seeds, stats on synthetic equivalent/non-equivalent/constant/underpowered/missing data, carrier orthogonality & consumption, prompt integrity, WikiText-2 pairing & NLL reduction, manifest/checksum non-overwriting).
- **Documentation (`docs/phase8_3/` & updated `docs/research_baseline/`):**
  - `PHASE8_3_MASTER_PLAN.md`, `PHASE8_3_TODO.md`, `STATISTICAL_METHODOLOGY.md`, `PHASE8_3_IMPLEMENTATION_REPORT.md`, `PHASE8_3_RESULTS.md`, `PHASE8_3_RESEARCH_CONCLUSIONS.md`, `PHASE8_3_FINAL_AUDIT.md`, plus baseline updates.

---

## 4. Hardware Feasibility & Resource Budget (RTX 4050 `6 GB` / `16 GB` RAM)

| Run Group | Peak VRAM | Peak RAM | Estimated Runtime | Residency Strategy |
|---|---:|---:|---:|---|
| Existing Backend & Phase 8.3 Unit Tests | `< 0.5 GiB` | `< 1.5 GiB` | `~95–110 s` | CPU / lightweight CUDA |
| Stage A1 (`Parity` 10 seeds, FP32+BF16) | `~0.3 GiB` | `< 1.5 GiB` | `~1–2 min` | GPU sequential per seed |
| Stage A2 (`Obfuscation` 10 seeds) | `0.0 GiB` | `< 1.0 GiB` | `~15 s` | CPU `MLP_SwiGLU` |
| Stage A3 (`Chemistry` 10 seeds, FP32+BF16) | `~1.3 GiB` | `< 2.0 GiB` | `~4–6 min` | GPU sequential, `empty_cache()` per seed |
| Stage B (`Prompt Paraphrase` `seed=42`, BF16+FP32) | `~2.1 GiB` | `< 2.5 GiB` | `~1–2 min` | Single `SmolLM2` loaded per precision |
| Stage A4 + C (`Host` 10 seeds × 16 carriers, BF16+FP32) | `~1.71 GiB` (BF16) / `~2.62 GiB` (FP32) | `< 3.0 GiB` | `~22–26 min` | Single `SmolLM2`, tail weights restored on GPU between seeds, resumable JSON |
| Stage D (`F4b` 297 × 1024-tok chunks × 2 precisions × 2 states) | `~2.4 GiB` (batch=2) | `< 2.5 GiB` | `~2–3 min` | Single `SmolLM2` loaded; pristine scored then patched in-place & rescored |
| **Total Estimated Sequential Wall Time** | **<= 2.7 GiB** (`< 6 GB`) | **<= 3.5 GiB** (`< 16 GB`) | **~32–40 min** | Resumable checkpointing after every seed/precision |

---

## 5. Statistical Acceptance Criteria & Risks

- **Margins predeclared strictly before execution** in `docs/phase8_3/STATISTICAL_METHODOLOGY.md`.
- **No silent precision or seed substitution:** Every precision (`bf16` vs `fp32`) and every seed (`10/10`) is retained in raw files; constant `se < 1e-12` cases never emit spurious `p_tost = 0.0` without explicit degeneracy flag.
- **Main Risks & Mitigations:**
  1. *Win32 / WDDM VRAM fragmentation over 20 host runs:* Explicit `del`, `gc.collect()`, `torch.cuda.empty_cache()`, and resumable per-seed checkpoints.
  2. *Chunk autocorrelation in WikiText-2 `F4b`:* Document-article aggregation + stationary/moving block bootstrap.
  3. *False equivalence from external `_oracle_locker`:* `F4a` explicitly tests internal carrier path (`inputs_embeds` through all 32 layers) and verifies hidden-state & logit dependency on carrier inputs.

---

## 6. Execution Order & Definition of Done

1. Complete `STATISTICAL_METHODOLOGY.md` (predeclared).
2. Implement `research/phase8_3/` modules + `backend/tests/test_phase8_3_statistics_and_infra.py`; verify deterministic unit tests first (`pytest`).
3. Execute Stages B, D (`fast ~4 min`), Stage A1–A3 (`~7 min`), and Stage A4 + C (`~24 min`) sequentially with resource logging.
4. Perform **3 Mandatory Audit Passes** (`Implementation`, `Scientific`, `Skeptical Reviewer`), fix any defects and rerun affected runs under new run IDs if needed.
5. Re-run full `pytest backend\tests -v` & historical SHA-256 verification.
6. Author all `docs/phase8_3/*.md` deliverables and update `docs/research_baseline/*.md` cleanly.

---

## 7. Logged Execution Deviations from Initial Estimates (Non-Material / Explicitly Disclosed)

1. **WikiText-2 Chunk & Cluster Count (`295` chunks / `60` clusters vs. `297` / `64` estimate):** Using exact `research/phase4_host_eval.py` line-stripped space-joined tokenization on cached `wikitext-2-raw-v1` `test` yielded `302,389` tokens -> **`295` full non-overlapping `1024`-token chunks (`302,080` tokens, `301,785` shifted next-token targets)** spanning **`60` populated article clusters**. Predeclared primary (`[-0.02, +0.02]`) and strict (`[-0.005, +0.005]`) equivalence bounds were unchanged.
2. **Stage A2 Precision Scope (`FP32` matching Table 3):** Continuous orthogonal/permutation/scaling weight obfuscation (`obfuscation_repro.py`) runs in `FP32` on `10/10` seeds; `245L` `BF16` precision collapse was explicitly tested across `10/10` seeds in Stage A3.
3. **Stage A3 `16`-bit GCG Search Scope:** Exhaustive & GCG `8`-bit search (`20,000` budget) ran across all `10/10` seeds in Stage A3 (`FP32` & `BF16`), while `16`-bit GCG (`20k` budget) uses the existing 3-seed Phase 1 baseline (`0.5053`) to stay within laptop VRAM/runtime bounds (`9,244.7s` total runtime for `standalone_10seed`).
4. **Windows Modern Standby During `Stage A4/C fp32 seed=123`:** Host system standby paused PID `8168` during `fp32 seed=123` embedding (`embed_time_s = 3479.29s`), inflating `fp32` mean `embed_time_s` (`411.87s`); non-sleep seeds measured **`66.04s – 75.19s` (`median = 71.51s`)**, with zero corruption to weight training, carrier checks, or statistical outputs.
