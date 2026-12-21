# Phase 8.4.1 Audit TODO Checklist

## Part A — Independent Source Inspection & Execution Tracing
- [x] Read and trace `keccak_tensor.py`, `crypto_gated_executor.py`, `build_phase8_4_crypto_artifacts.py`, `registry.py`, `command_controller.py`, `chat.py`, `dpapi.py`, `secret_store.py`, `auth.py`, `swap_manager.py`, `visualizer_service.py`, `visualizer.py`, `VisualizerPage.tsx`, `HiddenCapabilityPage.tsx`, `ChatPage.tsx`, `stage_c_feasibility.py`, and `run_phase8_4_validation.py`.
- [x] Map full execution flow & Trusted Computing Base (TCB) boundaries in `PHASE8_4_1_AUDIT_PLAN.md`.

## Parts B, C & D — Cryptographic, Trigger Entropy, Failure-Tag `⊥`, Artifact & DPAPI Audit
- [x] Run independent pure-Python FIPS 202 Keccak-f[1600] & `SHAKE128` verification (CPU vs CUDA, block boundaries, multi-block counter stream, round constants, 64-bit signed overflow).
- [x] Audit trigger entropy claims (`build_phase8_4_crypto_artifacts.py` hardcoded key vs DPAPI CSPRNG) & assign explicit classification (`128-bit trigger length established, entropy not established`).
- [x] Run adversarial failure-tag `⊥` & malleability/tampering tests on disposable artifact copies (ciphertext bit-flips, precision/manifest spoofing, `c_tag` corruption, NaN/Inf/zero/oversized payloads, direct executor & API bypass probes).
- [x] Audit Windows DPAPI scope, rotation, same-user memory lifetime, and error paths.

## Parts E & F — Paper Fidelity & Independent RTX 4050 Reproduction
- [x] Evaluate exact classification of every Phase 8.4 component against `arXiv:2610.13928v2` (`PHASE8_4_1_PAPER_FIDELITY_AUDIT.md`).
- [x] Execute independent workstation reproduction on RTX 4050 (`workstation_reproduction`, `44.69 s`, `BF16`, `FP32`, `Qwen2.5-3B` restore, concurrent `pass1` + chat, wrong key fail-closed, VRAM/RAM/CPU/GPU telemetry).

## Parts G, H, I & J — Bounded Fixes, Regression Suite & Final Reports
- [x] Apply strictly bounded remediations (`H1` `pass2` `gate_telemetry`, `H2` visualizer category isolation, `H3` `from_saved_artifact` manifest/shape binding, `H4` `keccak_tensor` zero-length guard, `H5` entropy label accuracy).
- [x] Add `backend/tests/test_phase8_4_1_audit_regression.py` (`3` tests) and run full `pytest backend\tests -v` (`72/72`), `npm.cmd run build` (`2191` modules), and Chrome CDP `--phase8` (`16/16`).
- [x] Produce all 8 required audit documents under `docs/phase8_4_1/`, manifest/checksum verification, and 3 independent self-audits (`PHASE8_4_1_FINAL_REPORT.md`).
