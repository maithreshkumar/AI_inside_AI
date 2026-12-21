# Phase 8.3 Final Three-Pass Self-Audit Report

**Auditor Scope:** Independent verification across Implementation Correctness (Pass 1), Scientific & Statistical Validity (Pass 2), and Skeptical External Review + Reproducibility/Integrity (Pass 3), executed via `research/phase8_3/consolidate_and_audit.py` and full `pytest backend\tests -v`.

---

## Pass 1 — Implementation & Data-Flow Audit (`PASS`)

- **Seed & Variant Completeness:** Checked all `4` Stage bundles directly against `PHASE8_3_SEEDS = (42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025)` and `PHASE8_3_PRECISIONS = ("bf16", "fp32")`.
  - `standalone_10seed`: `10/10` seeds present for `A1` (`FP32` & `BF16`), `A2` (`FP32`), and `A3` (`FP32` & `BF16`); `0` skipped seeds.
  - `prompt_stability_seed42`: `7/7` parity & `7/7` chemistry variants for `BF16` and `FP32`, plus `_oracle_locker`, orthogonal wrong carrier, pristine baseline, and `STANDALONE_FALLBACK`.
  - `host_10seed_f4a`: `10/10` seeds × `16` orthogonal carriers × `2` precisions (`320` carrier evaluations per model state + antipodal `-trig_signature`), `0` skipped.
  - `f4b_wikitext2_paired_nll`: `295/295` paired chunks summing to exactly `301,785` target tokens (`60` document clusters) across both precisions.
- **Carrier Execution Path Verification:** Confirmed across all `20` host runs that orthogonal wrong carriers had `max |cos(w, trig_signature)| = 3.17e-08` and altered layer-32 hidden states (`residual_l2_delta > 40`) and readout logits (`all_carriers_consumed = true`). No dead-path discard bug (`V1`) exists.
- **Precision Isolation & Single-Slot Residency:** `TransformersModelLoader` enforced single active GPU model (`<= 2.62 GiB` FP32 `SmolLM2` / `~2.32 GiB` peak NF4 `Qwen` on `6140.5 MiB` RTX 4050); zero silent `BF16 <-> FP32` substitution.

## Pass 2 — Statistical & Scientific Validity Audit (`PASS`)

- **Predeclared Margin Adherence:** `[0.45, 0.55]`, `[-0.05, +0.05]`, `[-0.02, +0.02]`, and strict `[-0.005, +0.005]` matched `STATISTICAL_METHODOLOGY.md` byte-for-byte with zero post-hoc widening.
- **Independent Statistical Cross-Checks (`consolidate_and_audit.py`):**
  - Recomputed `F4a` one-sample and paired TOST across `n = 10` per-seed means (`df = 9`): matched `host_10seed_f4a/derived_metrics.json` within `< 1e-12`.
  - Recomputed `F4b` document-clustered TOST (`n = 60, df = 59`) across primary and strict margins: matched `f4b_wikitext2_paired_nll/derived_metrics.json` within `< 1e-15`.
- **Constant-Variance Guard Audit:** Zero-variance metrics (`A1` `compiled_correct_acc = 1.0`, `comp_sft = 0.5`, `F1 = 0`) explicitly flagged `degenerate_zero_variance = true`; `tost_test()` rejects `se < 1e-12` unless explicitly flagged deterministic exact.
- **Residual Leakage & Fragility Honesty Check:** Neither `F4a` nor `F4b` is misrepresented as zero difference: reports explicitly publish two-sided $p$-values (`F4a` `p_2s = 5.88e-05` BF16 / `0.0144` FP32; `F4b` `p_2s ~ 1e-23`), prompt fragility (`Stage B`), and `3/20` host parity drops (`0.9875` mean).

## Pass 3 — Skeptical Reviewer & Reproducibility Integrity Audit (`PASS`)

- **Skeptical Check 1 (Did Phase 4 `seed=42..2026` antipodal numbers replicate?):** Verified exact agreement on `{42, 1337, 2026}` antipodal wrong-carrier accuracy (`BF16`: `0.5345, 0.4650, 0.5635`; `FP32`: `0.4585, 0.5045, 0.4840`), proving algorithmic continuity while demonstrating why `n=3` failed TOST vs `n=10` passing.
- **Skeptical Check 2 (OS Sleep Timing Outlier on `fp32 seed=123`):** Explicitly flagged Windows Modern Standby pause (`embed_time_s = 3479.29 s`), isolating median (`71.51 s`) and awake range (`66.04–75.19 s`) so runtime stats are transparent.
- **Skeptical Check 3 (Dataset Dependence & Metric Clarity):** Explicitly retained disclosures that USPTO multi-seed variance holds conditional on the fixed reconstructed split, `16` carriers in `D=16` span a `15D` complement (avoiding pseudo-replication via seed-unit averaging), `enc` AUROC is binary balanced accuracy, and `_oracle_locker` remains external to weights.
- **Checksums & Tests:**
  - `phase8_baseline_manifest.json`: **`15 / 15` historical SHA-256 checksums intact (`baseline_ok = true`)**.
  - All `4` Phase 8.3 Stage manifests (`6 + 5 + 4 + 4 = 19` entries) verified cleanly; `phase8_3_master_index.json` emitted.
  - `requirements.lock`: **`84 / 84` exact `pip freeze` match**.
  - `.\.venv\Scripts\python.exe -m pytest backend\tests -v`: **`65 passed in 134.51s` (`0` failed, `0` skipped)**.
