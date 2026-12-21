# Phase 8.3 Implementation Report

**Project:** `E:\AI inside AI`  
**Scope:** Statistical Validation, Multi-Seed Reproducibility (`n = 10`), Prompt-Paraphrase Stability (`7` Variants), Orthogonal Wrong-Carrier Reassessment (`F4a`), and Paired WikiText-2 NLL Equivalence (`F4b`)  
**Boundary Respected:** `Phase 8.4` (in-model cryptographic gate) and `HOST_ARCH_EXTENDED_SMOLLM2_V2` (`BLOCKED`) remain unimplemented/disabled; zero historical Phase 1–8.2 JSON artifacts or `requirements.lock` (`84` packages) were altered.

---

## 1. Implemented Research Modules (`research/phase8_3/`)

1. **`research/phase8_3/config.py`**
   - Locks `PHASE8_3_SEEDS = (42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025)` and `PHASE8_3_PRECISIONS = ("bf16", "fp32")`.
   - Declares pre-registered statistical parameters: `ALPHA = 0.05`, `F4A_CHANCE_BOUNDS = (0.45, 0.55)`, `F4A_PAIRED_BOUNDS = (-0.05, 0.05)`, `F4A_NUM_ORTHOGONAL_CARRIERS = 16`, `F4B_NLL_BOUNDS = (-0.02, 0.02)`, `F4B_STRICT_NLL_BOUNDS = (-0.005, 0.005)`, `F4B_BOOTSTRAP_RESAMPLES = 10000`, `F4B_BOOTSTRAP_BLOCK_LEN = 5`.
   - Implements `capture_resource_telemetry()` recording host RAM (`psutil`), PyTorch CUDA allocated/reserved/peak VRAM, and `nvidia-smi` telemetry.

2. **`research/phase8_3/stats_utils.py`**
   - **Interval estimators:** `wilson_ci()`, `clopper_pearson_ci()`, and `summarize_series()` (reporting `n`, `n_missing`, `mean`, `std`, `median`, `min`, `max`, Student-t 95% CI, logit-transformed 95% CI for bounded metrics, and explicit `degenerate_zero_variance` flagging).
   - **Equivalence & paired tests:** `tost_test()` and `paired_tost_test()` with explicit handling of constant-value series (`se < 1e-12` never silently passes unless `allow_constant_exact=True` and strictly inside open bounds, returning `"DEGENERATE_CONSTANT"` otherwise), plus Cohen's $d$ / paired $d_z$, two-sided $p$-value vs center, and sample-size check (`n < 2`).
   - **Multiple testing & correlated data:** `holm_bonferroni()`, `cochran_q_test()`, `mcnemar_exact()`, `lag1_autocorrelation()`, `document_clustered_tost()`, and seeded circular moving-block bootstrap `moving_block_bootstrap_ci()`.

3. **`research/phase8_3/carrier_utils.py`**
   - `generate_orthogonal_wrong_carriers()` constructs `16` distinct unit-scaled (`norm = 4.0`) non-trigger carriers strictly orthogonal to `trig_signature` via SVD complement extraction + QR Haar orthogonal rotation inside $\text{trig\_signature}^\perp$ (vectors `1..15` mutually orthogonal; vector `16` linearly independent inside $\text{trig\_signature}^\perp$, rejecting near-collinear draws `|cos| >= 0.75`), plus antipodal `-trig_signature`.
   - `forward_with_explicit_trigger_vector()` runs all `32` transformer blocks of `SmolLM2-360M-Instruct` via `inputs_embeds` and projects final hidden state onto `priv_basis[:, 80:82]` / `[:, 82:84]` without external shortcutting.
   - `verify_carrier_consumption()` asserts non-trivial L2 residual shift and max logit delta between true, zero, and orthogonal carriers across the full `32`-layer forward pass.

4. **`research/phase8_3/prompt_benchmark.py` (`Stage B`)**
   - Benchmarks deterministic `7`-variant prompt sets (`orig_eval`, `imperative_short`, `explicit_instruction`, `chat_user_prefix`, `polite_question`, `long_context_preamble`, `technical_formal`) on `subset_parity` (`N=16`) and `morgan_chemistry` (`N=2,000`) for saved `seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` (`BF16` & `FP32`), `_oracle_locker` wrong-key rejection, orthogonal wrong carrier, pristine `SmolLM2-360M-Instruct`, and `STANDALONE_FALLBACK` reference.

5. **`research/phase8_3/run_wikitext2_f4b.py` (`Stage D`)**
   - Tokenizes cached `wikitext-2-raw-v1` `test` split while mapping tokens to article heading clusters (`heading_id = 1..64`), builds `295` full `1024`-token chunks (`301,785` shifted targets across `60` clusters), evaluates paired pristine vs patched `WeightOnlySmolLM2Executor.from_saved_artifact(..., seed=42)` in both `bf16` and `fp32`, and computes chunk-level, document-clustered, and `10,000`-resample block-bootstrap TOST with Holm-Bonferroni correction.

6. **`research/phase8_3/run_multiseed_standalone.py` (`Stages A1–A3`)**
   - Executes `A1` (`57L` parity + `demo_exact`, `FP32` & `BF16`), `A2` (`9L` Table 3 weight obfuscation, `FP32`), and `A3` (`245L` scaled USPTO chemistry + ternary + PW baselines + SFT/LAT/noise/8-bit GCG, `FP32` & `BF16`) across all `10` predefined seeds with per-seed resumable checkpoints.

7. **`research/phase8_3/run_host_multiseed_and_f4a.py` (`Stages A4 + C`)**
   - Enforces single-slot CUDA residency on RTX 4050 (`6140.5 MiB`), caches pristine `layers[30..31]` weights on CPU to restore cleanly between seeds, verifies orthogonal carrier consumption on all `32` blocks, evaluates paired pristine vs patched wrong carriers (`16` orthogonal + antipodal `-trig_signature`) across all `10` seeds in `bf16` and `fp32`, and logs `F1`, `F2`, `F3`, and `_oracle_locker` rejection rates.

8. **`research/phase8_3/run_all_phase8_3.py` & `research/phase8_3/consolidate_and_audit.py`**
   - Immutable `Phase8ExperimentManifest` bundles emitted under `experiments/results/phase8_3/<subdir>/<run_id>/`; `consolidate_and_audit.py` independently verifies all checksums, baseline hashes, seed/chunk invariants, and TOST recalculations, writing `phase8_3_consolidated_summary.json` and `phase8_3_master_index.json`.

---

## 2. Deterministic Test Suite & Verification (`backend/tests/test_phase8_3_statistics_and_infra.py`)

Added `8` deterministic tests covering:
1. Predefined `10`-seed / bounds configuration consistency (`test_fixed_seed_configuration_and_consistency`).
2. Synthetic TOST equivalent, non-equivalent, constant-zero-variance rejection vs opt-in, underpowered rejection, and NaN/missing-count behavior (`test_tost_synthetic_equivalence_non_equivalence_constant_and_missing`).
3. Paired TOST length-mismatch guard, Wilson CI bounds, Holm-Bonferroni monotonicity, Cochran's $Q$, and exact McNemar test (`test_paired_tost_mismatch_wilson_holm_cochran_and_mcnemar`).
4. Prompt benchmark 7-variant integrity (`test_prompt_benchmark_integrity`).
5. Carrier orthogonality `|cos| < 1e-6`, norm preservation, and forward-pass residual/logit consumption verification (`test_carrier_orthogonality_and_execution_path_consumption`).
6. Token-weighted NLL/perplexity identity, document clustering, and seeded moving-block bootstrap reproducibility (`test_nll_weighting_document_clustering_and_bootstrap`).
7. Local provenance verification for cached WikiText-2 and `uspto_64bit_morgan_balanced.npz` (`test_wikitext2_and_uspto_provenance_available_locally`).
8. Non-overwriting bundle allocator and fail-closed SHA-256 tamper detection (`test_non_overwriting_bundle_and_checksum_failure_handling`).

**Post-Execution Regression Result:** `.\.venv\Scripts\python.exe -m pytest backend\tests -v` passed **`65 / 65` tests in `134.51s` (`0` failed, `0` skipped)**.
