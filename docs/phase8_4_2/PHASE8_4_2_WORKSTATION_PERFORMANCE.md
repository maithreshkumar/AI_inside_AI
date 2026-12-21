# Phase 8.4.2 Workstation Execution Performance Report

**Experiment Script:** [validate_workstation_v4.py](file:///E:/AI%20inside%20AI/research/phase8_4_2/validate_workstation_v4.py)  
**Artifact Provenance:** [manifest.json](file:///E:/AI%20inside%20AI/experiments/results/phase8_4_2/workstation_v4_validation/manifest.json), [raw_observations.json](file:///E:/AI%20inside%20AI/experiments/results/phase8_4_2/workstation_v4_validation/raw_observations.json)  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), 16 GB System RAM, Windows 11, Python 3.13.14  

---

## 1. End-to-End Cryptographic & Executor Latency Breakdown

| Operation / Stage | BF16 (`v4`) Measured | FP32 (`v4`) Measured | Notes |
|---|---|---|---|
| **DEK Provisioning + DPAPI Seal** | `2.563 ms` (`fp32` benchmark) | `2.563 ms` (`fp32` benchmark) | `256`-bit CSPRNG DEK generation (`secrets.token_bytes(32)`) + Windows DPAPI `CryptProtectData` |
| **DPAPI Unseal (`get_artifact_dek`)** | `0.638 ms` | `0.682 ms` | Unseals `keystore.dpapi` and checks `key_id`, `precision`, `model_id`, `key_version`, and active status |
| **XChaCha20-Poly1305 Decrypt + Verify** | `4.03 ms` | `2.643 ms` | Decrypts and authenticates `338,008` bytes + canonical `Canonical_AAD` before PyTorch allocation |
| **Full Bundle Init (`from_saved_artifact`)** | `34.189 ms` | `29.218 ms` | Includes DPAPI unseal, SHA-256 check, AEAD decrypt/verify, SQLite replay guard verification, and tensor creation |
| **SmolLM2 Host Model Load (GPU)** | `3.384 s` | `0.685 s` | Cold-to-warm HF cache differences; `SmolLM2-360M-Instruct` remains unmodified |
| **10x Parity Gate Mean (`crypto_gate_ms`)** | `102.937 ms` (std `67.89 ms`) | `102.511 ms` (std `55.849 ms`) | In-graph `KeccakF1600TensorCore` 24r SHAKE128 XOR verification on RTX 4050 CUDA |
| **10x Total Forward Mean (`total_ms`)** | `174.912 ms` (std `170.1 ms`) | `140.349 ms` (std `66.651 ms`) | Host forward + carrier projection + in-graph gate + hidden heads |
| **Full Chemistry Forward (`n=2,000`)** | `894.043 ms` (`119.013 ms` gate) | `1531.162 ms` (`81.82 ms` gate) | Full USPTO-reconstructed balanced test set on RTX 4050 |
| **Host Model Unload** | `0.197 s` | `0.195 s` | Clean unload + `clear_ephemeral_buffers()` zeroization |

**Key Overhead Takeaway:** Replacing insecure `v3` XOR storage with authenticated `XChaCha20-Poly1305` + DPAPI unsealing + SQLite replay verification adds only **~3–5 ms** per model activation (~`0.65 ms` DPAPI + `2.6–4.0 ms` AEAD, `< 35 ms` total init), negligible compared to SmolLM2 load (`0.68–3.38 s`) or single-slot swap/restore (`12.819 s`).

---

## 2. Correctness, Gate Behavior & Two-Time-Pad Non-Reuse

| Metric | BF16 (`v4`) | FP32 (`v4`) | Status |
|---|---|---|---|
| **`subset_parity` Valid Key Accuracy (`n=16`)** | `1.0` (`100%`) | `1.0` (`100%`) | PASS |
| **`morgan_chemistry` Valid Key Accuracy (`n=2,000`)** | `0.858` (`85.8%`) | `0.853` (`85.3%`) | PASS |
| **Wrong 1-Bit-Flip Trigger (`n=128` chem)** | `tag_valid=False`, `max_dev=0.0` | `tag_valid=False`, `max_dev=0.0` | PASS (`⊥`) |
| **Old Public `v3` Hardcoded Key Rejected** | `true` (`tag_valid=False`, `dev=0.0`) | `true` (`tag_valid=False`, `dev=0.0`) | PASS |
| **`bf16` vs `fp32` Ciphertext XOR Zero Coincidence** | `0.00376` (`0.376%`) | `0.00376` (`0.376%`) | PASS (vs `1.0` in Phase 8.4.1; theoretical random `1/256 ≈ 0.003906`) |
| **Bundle Security Telemetry** | `AUTH_VERIFIED`, `replay_checked=true` | `AUTH_VERIFIED`, `replay_checked=true` | PASS |

---

## 3. Resource Usage, Swap Restore & Concurrency

| Telemetry Metric | BF16 (`v4`) | FP32 (`v4`) |
|---|---|---|
| **Peak PyTorch CUDA Allocated VRAM** | `728.21 MiB` | `1423.75 MiB` |
| **PyTorch Reserved CUDA VRAM** | `748.0 MiB` | `1436.0 MiB` |
| **`nvidia-smi` Total VRAM Used** | `986.0 MiB` | `1674.0 MiB` |
| **Process RAM RSS** | `1589.42 MiB` | `1655.95 MiB` |
| **GPU Utilization / Temperature** | `13.0%` / `47.34 °C` | `58.0%` / `51.03 °C` |

- **Controller `pass1` + `Qwen/Qwen2.5-3B-Instruct` NF4 Auto-Restore:** `12.819 s`, `pass1_tag_passed=true`, `restored_model_id="Qwen/Qwen2.5-3B-Instruct"`.
- **Concurrent `pass1` + Qwen Chat (`asyncio.gather`):** `12.421 s`, `concurrent_pass1_ok=true`, `concurrent_chat_ok=true`.
- **Wrong Trigger Key via Controller:** `invalid_key_tag_passed=false`, `invalid_key_output=null`, `invalid_key_state_after="normal_model_a"`.
- **Legacy Preservation Across Migration Test:** `v3_preserved_after_migration_test=true`, `migration_v4_test_passed=true`.
