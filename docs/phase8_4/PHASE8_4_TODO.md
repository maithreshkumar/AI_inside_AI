# Phase 8.4 TODO Checklist — In-Model Cryptographic Gating & Workstation Execution Feasibility

## Stage A — Inspect Existing Implementation & Baseline Assessment
- [x] Inspect research baseline (`docs/research_baseline/*`), Phase 8.0–8.3 manifests/results, `digital_locker/{locker.py,keccak_oracle.py,glu_unit.py}`, `hidden_capability/{registry.py,subspace_embedder.py,arch_extended.py,standalone.py,evaluator.py}`, `security/command_controller.py`, `models/swap_manager.py`, `services/visualizer_service.py`, `api/visualizer.py`, `VisualizerPage.tsx`, and `research/phase7_arch_v2_feasibility.py` (no files edited during inspection).
- [x] Document dependency & execution-flow diagram pinning exact `_oracle_locker` call sites and trusted computing boundary in `docs/phase8_4/PHASE8_4_STAGE_A_BASELINE.md`.

## Stage B — Mathematical & Architectural Investigation (Approaches 1–4)
- [x] Measure/analyze exact `Keccak` circuit parameters across `log_w = 1..6`, `n = 1..24`, `128`-bit vs reduced (`4/8/16`-bit) triggers in compiled SwiGLU (`Approach 1A` -> `NO-GO` at `3.58B` / `13.34 GiB` FP32 on RTX 4050), bitwise PyTorch CUDA `Keccak-f[1600]` (`Approach 1B`), hybrid integrated encrypted-payload + `⊥` gate (`Approach 2/3` — selected candidate), and `_oracle_locker` baseline (`Approach 4`).
- [x] Build evidence-backed `12`-criterion comparison matrix in `docs/phase8_4/PHASE8_4_STAGE_B_ARCHITECTURE_ANALYSIS.md` and select strongest candidate for Stage C feasibility gate.

## Stage C — Isolated Feasibility Gate (`GO` / `CONDITIONAL GO` / `NO-GO`)
- [x] Run isolated feasibility prototype (`research/phase8_4/stage_c_feasibility.py`) on RTX 4050 testing exact `Keccak-f[1600]` (`24` rounds, `128`-bit key, `64`-bit tag `1^64`) against NIST FIPS 202 `hashlib.shake_128` (`6/6` + `384/384` shift checks), valid vs flipped/random/zero triggers (`0.0` dev from `0.5` on `⊥`), `BF16` (`870.13 MiB`, `97.6 ms` crypto, `1.0` parity, `0.8465` chem) & `FP32` (`1497.08 MiB`, `212.4 ms`, `1.0` parity, `0.8455` chem), and `Qwen2.5-3B NF4` restore (`1986.21 MiB`).
- [x] Record formal **`CONDITIONAL GO`** decision in `docs/phase8_4/PHASE8_4_STAGE_C_FEASIBILITY_DECISION.md` before runtime implementation.

## Stage D — Implementation (Completed Under Conditional Go)
- [x] Implemented `backend/app/digital_locker/keccak_tensor.py` (`KeccakF1600TensorCore`, exact 24-round `int64` bitwise SHAKE128 + parallel batched counter-mode), `backend/app/hidden_capability/crypto_gated_executor.py` (`HOST_CRYPTO_GATED_SMOLLM2`), and `scripts/build_phase8_4_crypto_artifacts.py`.
- [x] Built SHA-256 verified encrypted bundles under `models/phase8_4_crypto_artifacts/crypto_gated_{bf16|fp32}_bundle.safetensors` (`key_material_stored=false`).
- [x] Wired `ExecutorRegistry` + `HardenedCommandController` (`128`-bit key dispatch without `_oracle_locker` or `expected_trigger_bits`), preserving `HOST_WEIGHT_ONLY_SMOLLM2`, `STANDALONE_FALLBACK`, `V1`, and `V2` block untouched.

## Stage E & F — Cryptographic, Trigger, Failure-Tag & RTX 4050 Workstation Validation
- [x] Run reference vector, altered/truncated/replayed trigger, failure-tag `⊥`, host integration, concurrency/lifecycle, and real RTX 4050 VRAM/RAM/latency benchmarks under `experiments/results/phase8_4/` (`phase8_4_validation` passed cleanly in `67.404 s`, `BF16` peak `880.25 MiB`, `FP32` peak `1423.27 MiB`, `0.0` base weight diff).

## Stage G — UI & Neural Visualizer Telemetry Alignment
- [x] Added `gate_status` (`HYBRID` vs `INTEGRATED` vs `EXTERNAL`) + live verification / `⊥` failure-tag / trusted-boundary / active runtime indicators in `visualizer_service.py`, `api/visualizer.py`, `frontend/src/types/system.ts`, `VisualizerPage.tsx`, and `HiddenCapabilityPage.tsx`; rebuilt `frontend/dist/` cleanly (`tsc -b && vite build`).

## Stage H & I — Evidence Bundle, 3 Self-Audits & Full Regression
- [x] Generated immutable Phase 8.4 manifest + SHA-256 checksums, updated baseline docs after validation, ran full `pytest backend\tests -v` (`69/69`) + Chrome CDP `--phase8` (`16/16`), completed 3 independent self-audits (`PHASE8_4_FINAL_AUDIT.md`), and prepared Stage H/I reports.
