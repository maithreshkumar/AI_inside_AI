# Phase 8.3 TODO Checklist (`COMPLETED`)

## Stage 0 — Inspection & Baseline Freeze
- [x] Inspect codebase, Phase 1–8.2 scripts, `subspace_embedder.py`, `evaluator.py`, `reproducibility_schema.py`, and cached `SmolLM2-360M-Instruct` / `datasets/wikitext2`.
- [x] Create `docs/phase8_3/PHASE8_3_MASTER_PLAN.md` with resource budget & methodology.
- [x] Predeclare `docs/phase8_3/STATISTICAL_METHODOLOGY.md` before executing any Phase 8.3 experiment.

## Stage H — Infrastructure & Deterministic Tests
- [x] Implement `research/phase8_3/config.py`, `stats_utils.py`, `carrier_utils.py`, `prompt_benchmark.py`.
- [x] Implement `research/phase8_3/run_multiseed_standalone.py`, `run_host_multiseed_and_f4a.py`, `run_wikitext2_f4b.py`, `run_all_phase8_3.py`, and `consolidate_and_audit.py`.
- [x] Implement and pass deterministic test suite `backend/tests/test_phase8_3_statistics_and_infra.py` (`8/8` passing).

## Stage A — Multi-Seed Reproducibility (`10` Predefined Seeds `[42..2025]`)
- [x] Run A1 Subset Parity (`57L` + `demo_exact` + SFT/noise) across `10` seeds (`FP32` & `BF16` — `standalone_10seed`).
- [x] Run A2 Table 3 Weight Obfuscation (`9L`) across `10` seeds (`FP32` — `standalone_10seed`).
- [x] Run A3 Scaled Chemistry (`245L` + ternary + PW baselines + SFT/LAT/noise/8-bit GCG) across `10` seeds (`FP32` & `BF16` — `standalone_10seed`, explicitly confirming `10/10` BF16 failure vs `10/10` FP32 `>65%`).
- [x] Run A4 Pretrained Host `HOST_WEIGHT_ONLY_SMOLLM2` (`10` seeds, `BF16` & `FP32` — `host_10seed_f4a`).

## Stage B — Prompt-Paraphrase Stability
- [x] Run `7`-variant prompt benchmark (`subset_parity` & `morgan_chemistry`) on saved `seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` (`BF16` & `FP32`), wrong trigger (`_oracle_locker`), wrong orthogonal carrier, pristine baseline, and `STANDALONE_FALLBACK` contrast (`prompt_stability_seed42`).

## Stage C — F4a Wrong-Carrier Statistical Equivalence
- [x] Verify non-trivial residual & logit consumption of internal carriers across all `32` SmolLM2 layers across all `10` seeds × `2` precisions (`all_carriers_consumed: true`).
- [x] Execute `10` seeds × `16` orthogonal random wrong carriers (`max |cos| = 3.17e-08`, `BF16` & `FP32`) + paired pristine baseline + antipodal `-trig_signature` + predeclared `[0.45, 0.55]` / `[-0.05, +0.05]` TOST (`host_10seed_f4a`).

## Stage D — F4b Paired WikiText-2 NLL Equivalence
- [x] Run paired pristine vs patched `HOST_WEIGHT_ONLY_SMOLLM2` (`seed=42`, `BF16` & `FP32`) across all `295` 1024-token WikiText-2 test chunks (`301,785` targets, `60` article clusters) with token-weighted PPL, document clustering, and `10,000`-resample block bootstrap TOST (`f4b_wikitext2_paired_nll`).

## Stage I & J — 3-Pass Self-Audit, Verification & Final Documentation
- [x] Execute consolidated invariant verification & 3-pass audit (`consolidate_and_audit.py`).
- [x] Run full `pytest backend\tests -v` (`65/65` passed in `134.51s`, `0` failed, `0` skipped) and confirm historical Phase 1–8.2 integrity (`15/15` baseline SHA-256 digests + all `4` Phase 8.3 bundle manifests + `requirements.lock` `84/84` match).
- [x] Author `PHASE8_3_IMPLEMENTATION_REPORT.md`, `PHASE8_3_RESULTS.md`, `PHASE8_3_RESEARCH_CONCLUSIONS.md`, `PHASE8_3_FINAL_AUDIT.md`, and update `docs/research_baseline/*.md`.
