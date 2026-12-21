# Phase 8.4 Implementation Report — Hybrid In-Graph Cryptographic Gating (`HOST_CRYPTO_GATED_SMOLLM2`)

**Status:** `CONDITIONAL GO` Implemented & Verified (`Validation Passed: True`, `69/69` pytest passing, `16/16` Chrome CDP workflows passing)  
**Classification:** **Engineering Extension / Hybrid Architectural Extension** (*Explicitly separated from original paper standalone compiled SwiGLU and unmodified weight-only host packing*)

---

## 1. Summary of Architecture Implemented

Following the formal `CONDITIONAL GO` decision in [PHASE8_4_STAGE_C_FEASIBILITY_DECISION.md](PHASE8_4_STAGE_C_FEASIBILITY_DECISION.md), Phase 8.4 adds `HOST_CRYPTO_GATED_SMOLLM2` (`IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2`, architecture `v3_phase8_4_keccak_f1600_tensor_gated`) alongside preserved historical executors:

1. **Exact Cryptographic Core ([keccak_tensor.py](../../backend/app/digital_locker/keccak_tensor.py)):**
   - `KeccakF1600TensorCore` executes standard 24-round FIPS 202 `Keccak-f[1600]` (`64`-bit integer lanes stored as two's-complement signed `int64` PyTorch tensors) and `SHAKE128` (`shake128_bytes`, parallel batched `shake128_ctr_bytes`).
   - Uses exact 64-bit circular rotations (`rotl64_i64` with explicit right-shift unsigned mask `(1 << s) - 1`), verified against `hashlib.shake_128` (`6/6` NIST vectors + `200`-block counter mode) and `reifier.examples.keccak.Keccak(log_w=6, n=24).get_round_constants()`.
   - Zero floating-point approximation and zero Python branch short-circuits during cryptographic state transitions.

2. **Encrypted Capability Executor ([crypto_gated_executor.py](../../backend/app/hidden_capability/crypto_gated_executor.py)):**
   - `CryptoGatedSmolLM2Executor` stores hidden capability parameters (`priv_basis`, `chem_w`, `chem_b`, `parity_w`, `parity_b`, `trig_sig`) encrypted at rest inside `models/phase8_4_crypto_artifacts/crypto_gated_{bf16|fp32}_bundle.safetensors` (`338,000 B` ciphertext payload `c_payload` + `8 B` ciphertext failure tag `c_tag`).
   - Verified `key_material_stored = false`, `untouched_host_base_weights = true` (`0.00%` pristine `SmolLM2-360M-Instruct` weight drift), and fail-closed SHA-256 manifest verification in `from_saved_artifact`.
   - During forward execution (`verify_and_decrypt_in_graph` + `forward_gated_batch`), derives decryption stream and tag stream inside the PyTorch tensor graph from the supplied 128-bit (`16 B`) candidate key, checks the 64-bit `1^64` failure tag `⊥` (`tag_valid = (rec_tag == 0xFF).all(dim=-1)`), enforces zero-word wiping BEFORE float reinterpretation (`words = dec_bytes.view(t.int32) & (-tag_valid[0].to(t.int32))`) to guarantee `+0.0f` and prevent IEEE-754 `NaN * 0.0` leakage, runs all `32` untouched SmolLM2 transformer blocks cleanly, and gates readout logits by `gate_mask`.

3. **Artifact Builder & Registry / Controller Wiring:**
   - [build_phase8_4_crypto_artifacts.py](../../scripts/build_phase8_4_crypto_artifacts.py) built and SHA-256 verified both `bf16` and `fp32` bundles on RTX 4050 (`seed=42`).
   - [registry.py](../../backend/app/hidden_capability/registry.py) registers `HOST_CRYPTO_GATED_SMOLLM2` (`128`-bit trigger contract, no `expected_trigger_bits`), leaving `HOST_WEIGHT_ONLY_SMOLLM2`, `STANDALONE_FALLBACK`, `HOST_ARCH_EXTENDED_SMOLLM2` (V1 unwired), and `HOST_ARCH_EXTENDED_SMOLLM2_V2` (**`BLOCKED`** -> `HTTP 409`) strictly intact.
   - [command_controller.py](../../backend/app/security/command_controller.py) & [chat.py](../../backend/app/api/chat.py) support optional `trigger_key_hex` in `provision_local_keystore` (validated as 32 hex chars) and dispatch the DPAPI-unsealed 128-bit `supplied_key_bytes` directly into `HOST_CRYPTO_GATED_SMOLLM2` (`is_patched_host=False`), maintaining `pass1` / `pass2` / `pass3` FSM, `Argon2id` auth, and single-slot Qwen2.5-3B NF4 restoration.

4. **Visualizer & UI Honesty Alignment (Stage G):**
   - [visualizer_service.py](../../backend/app/services/visualizer_service.py), [visualizer.py](../../backend/app/api/visualizer.py), [system.ts](../../frontend/src/types/system.ts), [VisualizerPage.tsx](../../frontend/src/pages/VisualizerPage.tsx), and [HiddenCapabilityPage.tsx](../../frontend/src/pages/HiddenCapabilityPage.tsx) expose `gate_status` explicitly distinguishing **`HYBRID`** (`Keccak-f[1600] 24r Tensor Gate [Hybrid Extension]`) vs **`EXTERNAL`** (`_oracle_locker`) vs **`INTEGRATED`** (`Standalone Compiled SwiGLU`), live `⊥` failure-tag state, trusted-boundary disclosure, and untouched `SmolLM2` weight provenance.

---

## 2. Explicit Research & Security Boundaries Preserved

- **Not Weight-Only Packing in `SmolLM2`'s 32 Float Blocks:** Dense `MLP_SwiGLU` `Keccak-f[1600]` (`log_w=6, n=24`) requires `110` layers / `3.58B` parameters (`13.34 GiB` FP32 -> **`NO-GO`** on 6 GB RTX 4050 and cannot fit `32`-layer `SmolLM2`). Instead of diluting cryptographic hardness (`4`/`8`/`16`-bit triggers), Phase 8.4 isolates `24`-round `Keccak-f[1600]` (`128`-bit key) in an added bitwise `int64` PyTorch submodule leaving `SmolLM2`'s base weights strictly unchanged (`max_diff = 0.0`).
- **Trusted Input Boundary Disclosed Explicitly:** `HardenedCommandController` performs operator authentication (`Argon2id`) and Windows DPAPI secret unsealing prior to invoking `CryptoGatedSmolLM2Executor.execute(..., supplied_key_bytes=...)`. Neither raw secrets nor `trigger_key_hex` are emitted in HTTP responses, telemetry events, or SQLite audit logs.
