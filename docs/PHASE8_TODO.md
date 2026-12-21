# Phase 8 Visible TODO Checklist

**Execution Rule:** Do NOT begin implementation until this Phase 8 plan is explicitly approved by the user. Check off each item only after collecting verifiable test/artifact evidence.

---

## Milestone 8.0 — Reproducibility Foundation (Workstream G)
- [x] **G1:** Create `research/phase8/reproducibility_schema.py` emitting standardized `manifest.json`, `raw_observations.json`, `derived_metrics.json`, and `README_SUMMARY.md` under `experiments/results/phase8/<exp_id>/`.  
  *Completion condition:* Unit test verifies Git SHA, HF local revisions, `requirements.lock` SHA-256, hardware/RAM telemetry, seed/precision, and artifact SHA-256 fields populate without mutating Phases 1–7 files. (`backend/tests/test_phase8_0_reproducibility.py`: 3 passed; `manifest_schema.json` + `phase8_baseline_manifest.json` emitted.)

## Milestone 8.1 — Close Phase 7.1 Concurrency Verification Gaps (Workstream A)
- [x] **A1.1:** Guard `POST /api/v1/security/provision-local-keystore` under `ctrl._lock` before rotating `STANDALONE_FALLBACK` executor instances; add lock-ownership invariant checks against bypasses of `ctrl._lock -> swap._lock -> loader._worker_lock`.  
  *Completion condition:* Concurrent `provision-local-keystore` + `pass2` bursts execute with zero exceptions or torn state.
- [x] **A1.2:** Expose explicit fast-fail rejection (`503` / `423` with clear reason) or bounded rejection when a hung worker causes `loader.worker_busy == True` beyond drain grace so incoming `/chat` or `/benchmark/chat` requests cannot queue unsafely.  
  *Completion condition:* Test proves concurrent requests reject fail-closed while a barrier-held worker exceeds drain timeout (`HTTP 503` via `_prelock_unsafe_check` / `_reject_if_unsafe_worker_active`).
- [x] **A2.1 & A3.1:** Implement & run live RTX 4050 CUDA stress tests (`backend/tests/test_phase8_1_concurrency_stress.py` + `research/phase8/gpu_concurrency_stress.py`) covering: simultaneous `/chat` + `/benchmark/chat` + `pass1`, real `Qwen2.5-3B` `StoppingCriteria` abort on HTTP client disconnect, real `pass1` GPU timeout drain ordering (`worker_exit_ts <= restore_load_ts`), and FastAPI lifespan shutdown mid-worker.  
  *Completion condition:* Deterministic V1–V8 suite (`3 passed`) and live RTX 4050 GPU validation (`phase8_1_concurrency_report.json`) complete cleanly.

## Milestone 8.2 — Full-Model Sparsity & Visualizer Traceability (Workstreams B & F)
- [x] **B1:** Implement streaming layer-by-layer CPU `float32` comparator (`research/phase8/validate_weight_sparsity.py`) checking all `361,821,120` SmolLM2 parameters (`bf16` & `fp32`) against pristine rev `a10cc1512eabd3dde888204e902eca88bddb4951`.  
  *Completion condition:* Confirmed `out_of_slice_changed_gt_tol == 0` and `out_of_slice_changed_exact_nonzero == 0` (`361,083,840` unchanged parameters in both `bf16` & `fp32`), documented `7,519` `bf16` rounding zeros vs `fp32` (`737,279 / 737,280` dense in slice = `0.203769%` of full model), and reconciled historical `phase7_integration_report.json` FP32 `729,759` typo (`PHASE8_WEIGHT_DIFF_RECONCILIATION.md`).
- [x] **B2 & F1:** Update `WeightDiffService` / `VisualizerPage.tsx` Level 3 summary to prominently display **both** `Within-Slice Change Rate` and `Full-Model Parameter Change Rate` (`0.201691%` BF16 / `0.203769%` FP32), plus add automated `test_phase8_2_invariance_and_visualizer.py` proving 1:1 parity across `model.config`, parameter counts, hook tensor shapes/norms, and Chrome CDP Level 3 display.  
  *Completion condition:* `test_phase8_2_invariance_and_visualizer.py` (`3 passed`) + Chrome CDP `--phase8` (`0` console errors, `0` unexpected network failures) passed.

## Milestone 8.3 — Multi-Seed Reproducibility & Powered F4 Reassessment (Workstreams C & D) — [NOT AUTHORIZED IN THIS RUN]
- [ ] **C1:** Run resumable `n=10` seed suite (`{42, 1337, 2026, 7, 19, 73, 101, 256, 512, 999}`) for `HOST_WEIGHT_ONLY_SMOLLM2` (`bf16` & `fp32` separately) using identical USPTO splits & WikiText-2 tokens, plus `12`-prompt paraphrase repeatability test. *(Deferred: Phase 8.3 not authorized.)*
- [ ] **D1:** Execute powered `n=10` seed F4 reassessment (`16` random wrong triggers + biased sign-flip check on `N=2,000` chem test + paired WikiText-2 `50`-chunk behavioral equivalence TOST `[-0.02, +0.02]` nats/tok), separating wrong-carrier suppression (`F4a`) from ordinary behavior (`F4b`) without post-hoc margin widening. *(Deferred: Phase 8.3 not authorized.)*

## Milestone 8.4 — Exploratory In-Model Cryptographic Gate Feasibility (Workstream E — Gated) — [NOT AUTHORIZED IN THIS RUN]
- [ ] **E1:** Run small-scale exploratory test comparing Approach 1 (`OptCompiler` weight-space limits on `32`-layer depth) vs Approach 2 (late-layer residual adapter `layers[28..31]` feeding compiled `57`-layer `MLP_SwiGLU` Keccak locker without Python `_oracle_locker`), keeping `HOST_ARCH_EXTENDED_SMOLLM2_V2` **`BLOCKED`** in production UI. *(Deferred: Phase 8.4 not authorized.)*

## Milestone 8.5 — Phase 8.0–8.2 Implementation Reporting & Verification
- [x] **R1:** Run full regression suite (`57` pytest tests, `npm run build`, Chrome CDP `--phase8` E2E, `15/15` historical baseline SHA-256 verification, `requirements.lock` parity check) and author `docs/PHASE8_IMPLEMENTATION_REPORT.md` without modifying historical Phases 1–7.1 results.
