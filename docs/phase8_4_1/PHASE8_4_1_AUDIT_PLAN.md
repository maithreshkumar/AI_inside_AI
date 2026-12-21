# Phase 8.4.1 — Independent Security, Cryptographic Integrity & Research Fidelity Audit Plan

**Audit Date:** `2026-12-02`  
**Workspace:** `E:\AI inside AI`  
**Hardware / Runtime:** Windows 11 (`Windows-11-10.0.26300-SP0`) | NVIDIA GeForce RTX 4050 Laptop GPU (`6140.5 MiB` VRAM) | `16107.9 MiB` RAM | Python `3.13.14` | `torch==2.9.1+cu128`  
**Audit Scope:** Independent inspection, adversarial testing, RTX 4050 reproduction, paper-fidelity verification, and bounded remediation across Phase 8.4 (`HOST_CRYPTO_GATED_SMOLLM2` and supporting API/DPAPI/UI/manifest layers), preserving all historical Phase 0–8.4 artifacts untouched.

---

## 1. Execution Flow Traced from Source Code (`Part A`)

Traced directly across [chat.py](../../backend/app/api/chat.py), [command_controller.py](../../backend/app/security/command_controller.py), [secret_store.py](../../backend/app/security/secret_store.py), [dpapi.py](../../backend/app/security/dpapi.py), [auth.py](../../backend/app/security/auth.py), [registry.py](../../backend/app/hidden_capability/registry.py), [crypto_gated_executor.py](../../backend/app/hidden_capability/crypto_gated_executor.py), [keccak_tensor.py](../../backend/app/digital_locker/keccak_tensor.py), and [swap_manager.py](../../backend/app/models/swap_manager.py):

```text
[1. User Request -> POST /api/v1/chat] (chat.py:101)
  │   ChatRequest(prompt, auth_credential, task_name, hidden_payload,
  │               integration_category, executor_id, precision, device_preference)
  ▼
[2. Command Parsing] (command_controller.py:385 parse_command_prefix)
  ├─ Normal prompt (state=NORMAL_MODEL_A) -> SingleSlotSwapManager.ensure_model_a_ready()
  │                                          -> Qwen/Qwen2.5-3B-Instruct (NF4, 36L)
  └─ pass1 / pass2 / state=PERSISTENT_HIDDEN_Y / pass3:
       ▼
[3. Rate Limit + Argon2id Auth + Windows DPAPI Key Unsealing] (command_controller.py:353)
  │   - _check_rate_limit(): max 5 failures / 60s window
  │   - ProtectedKeystore.load() -> dpapi.dpapi_unprotect() via crypt32.dll CryptUnprotectData
  │   - Argon2Authenticator.verify_credential(stored_hash, auth_credential)
  │   - Extracts raw_key = bytes.fromhex(record.trigger_key_hex) -> bytearray (key_buf)
  │     [Note: immutable KeystoreRecord.trigger_key_hex str & raw_key bytes remain in Python heap until GC]
  ▼
[4. Concurrency Serialization & Single-Slot GPU Swap]
  │   - _prelock_unsafe_check() -> async with ctrl._lock -> _reject_if_unsafe_worker_active()
  │   - asyncio.to_thread via _run_worker_cancellable_safe(cancel_event, timeout=60s, drain=30s)
  │   - ExecutorRegistry.execute_sync() acquires loader.worker_lock:
  │       unloads Model A (Qwen2.5-3B NF4) -> loads pristine Model B (SmolLM2-360M-Instruct bf16/fp32)
  ▼
[5. Artifact Integrity Verification & Executor Instantiation] (registry.py:424, crypto_gated_executor.py:257)
  │   - Reads models/phase8_4_crypto_artifacts/crypto_gated_{prec}_manifest.json & .safetensors
  │   - Checks actual_sha == manifest.get("safetensors_sha256")
  │   - Marks loader.mark_resident_patched(False, manifest)  [base SmolLM2 weights untouched]
  ▼
[6. Cryptographic Verification & Payload Decryption] (crypto_gated_executor.py:291, keccak_tensor.py:91)
  │   - Passes cand_key_bytes = bytes(key_buf) [16 B] -> uint8 CUDA tensor [1, 16]
  │   - Runs KeccakF1600TensorCore.shake128_bytes(cand_u8, 8) -> 24r Keccak-f[1600]
  │   - Computes rec_tag = stream_tag ^ c_tag -> tag_valid = (rec_tag == 0xFF).all()  [64-bit 1^64 ⊥ tag]
  │   - Runs KeccakF1600TensorCore.shake128_ctr_bytes(cand_u8, 338000) -> 2,012 parallel blocks
  │   - Decryption + NaN-safe masking BEFORE float cast:
  │       words = (stream_payload[0] ^ c_payload).view(t.int32) & (-tag_valid[0].to(t.int32))
  │       dec_f32 = words.view(t.float32) -> priv_basis, chem_w, chem_b, parity_w, parity_b, trig_sig
  ▼
[7. Host Neural Forward Pass & Gated Output] (crypto_gated_executor.py:341-364)
  │   - carrier = gate_mask * ((trig_sig * 6.0) @ priv_basis[:, :16].T + (xb * 4.0) @ priv_basis[:, 16:80].T)
  │   - Runs untouched 32L SmolLM2: host_model.model(inputs_embeds=base_emb + carrier)
  │   - Linear head logits * gate_mask -> probs, predictions -> output=None if tag_valid=False
  ▼
[8. Cleanup, Telemetry & Model A Restore]
      - zero_bytearray(key_buf)
      - loader.unload() SmolLM2 in finally block -> controller _restore_model_a_locked() on pass1/pass3
      - Records TelemetryProvenanceRecord (BUG FOUND IN INITIAL CODE AUDIT: pass2 line 984 omitted gate_telemetry!)
```

---

## 2. Trusted Computing Base (TCB) & Trust Boundaries

1. **Trusted Python Control Plane (`HardenedCommandController`, `ProtectedKeystore`, `dpapi.py`, `auth.py`):** Authenticates operator, unseals DPAPI blob under current Windows user session, and feeds candidate key bytes into the executor. Not isolated against same-user process/memory inspection.
2. **Trusted Host Storage / Manifest Filesystem (`models/phase8_4_crypto_artifacts/*`):** `from_saved_artifact` currently verifies `c_payload`/`c_tag` only via SHA-256 in the sibling manifest JSON rather than authenticated encryption or pinned digests.
3. **Hybrid Cryptographic Gate Module (`KeccakF1600TensorCore` + `CryptoGatedSmolLM2Executor`):** Runs 24-round Keccak-f[1600] & integer `⊥` bitmasking natively in PyTorch CUDA tensors **outside** SmolLM2's 32 original transformer decoder layers.
4. **Untouched Transformer Host (`HuggingFaceTB/SmolLM2-360M-Instruct`):** Base weights are unmodified (`0.0` diff); carrier injection (`inputs_embeds`) and classification head run via Python orchestration inside `CryptoGatedSmolLM2Executor`.

---

## 3. Audit Workstreams & Preliminary Findings Flagged During Code Inspection

- **Workstream B (Keccak/SHAKE128, Trigger Entropy & `⊥` Gate):** Independent pure-Python FIPS 202 vector comparison (`cpu` vs `cuda`), block boundaries (`167/168/169`), empty length `0` guard check (`keccak_tensor.py` edge bug flagged), entropy classification (`build_phase8_4_crypto_artifacts.py:27` uses hardcoded public string!), and exhaustive `⊥` adversarial sweep.
- **Workstream C (Artifact Encryption & DPAPI Audit):** Stream-cipher malleability + unauthenticated `c_payload`, two-time keystream reuse across `bf16` & `fp32` bundles, manifest field validation gap (`executor_id`/`precision`/`tensor_shapes`), and CPython heap immutable `str`/`bytes` secret lifetime in `KeystoreRecord` / `command_controller.py`.
- **Workstream E & F (Paper Fidelity & Independent RTX 4050 Reproduction):** Re-run live GPU checks from scratch via dedicated Phase 8.4.1 reproduction script without trusting prior JSON summaries.
- **Workstream G & H (API/UI Security & Bounded Remediation):** Fix `command_controller.py:984` missing `gate_telemetry` on `pass2`, cross-executor `gate_telemetry` mismatch in `api/visualizer.py:252`, `manifest` metadata/shape binding checks in `from_saved_artifact`, `out_len_bytes == 0` guard in `keccak_tensor.py`, and accurate entropy labeling in telemetry/docs without changing the crypto scheme or breaking compatibility.
- **Workstream I & J (Reports, Baseline Update & 3 Self-Audits):** Author all 8 required reports under `docs/phase8_4_1/`, pass all tests + Chrome CDP `--phase8`, execute 3 independent self-audits, and stop cleanly for user decision.
