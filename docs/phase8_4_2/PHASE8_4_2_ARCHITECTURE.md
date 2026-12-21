# Phase 8.4.2 Architecture — Authenticated Cryptographic Artifacts & Key Management

**Upgrade Scope:** Replace Phase 8.4's unauthenticated XOR stream (`v3_phase8_4_keccak_f1600_tensor_gated`) with an **authenticated encryption with associated data (`AEAD`)** envelope (`v4_phase8_4_2_aead`) using **`XChaCha20-Poly1305`** (`256`-bit independent CSPRNG Data Encryption Keys, `192`-bit CSPRNG nonces, `128`-bit Poly1305 authentication tags), Windows DPAPI key storage, SQLite replay/rollback tracking, and strict preservation of the CUDA `KeccakF1600TensorCore` trigger gate and untouched `SmolLM2-360M-Instruct` host weights.

---

## 1. End-to-End Lifecycle & Data-Flow Architecture

```text
[1. Artifact Build / Migration] (scripts/build_phase8_4_2_aead_artifacts.py | artifact_aead.py)
  ├─ CSPRNG 128-bit Trigger Key (k_trig) ────────► Sealed via Argon2id+DPAPI in KeystoreRecord (trigger_key_hex)
  ├─ CSPRNG 256-bit DEK_bf16 (key_id_bf16) ──────► Sealed in KeystoreRecord.artifact_encryption_keys["key_id_bf16"]
  ├─ CSPRNG 256-bit DEK_fp32 (key_id_fp32) ──────► Sealed in KeystoreRecord.artifact_encryption_keys["key_id_fp32"]
  │    (ZERO hardcoded keys; ZERO fallback keys; ZERO trigger-key / DEK reuse)
  │
  ├─ Inner Research Layer: KeccakF1600TensorCore encrypts flat_f32 tensors under 128-bit k_trig
  │    -> keccak_c_payload [338,000 B] || keccak_c_tag [8 B]
  │
  └─ Outer At-Rest Layer (XChaCha20-Poly1305 per precision):
       - Fresh 192-bit (24 B) CSPRNG nonce N
       - Canonical AAD (format_version, bundle_id, model_id, model_rev, precision, executor_id,
                        tensor_names, tensor_shapes, tensor_dtypes, payload_n_bytes, alg, key_id, key_ver)
       - Ciphertext + 128-bit Poly1305 Tag = XChaCha20-Poly1305(DEK, N, plaintext, canonical_AAD)
       - Stored in models/phase8_4_2_crypto_artifacts/crypto_gated_{bf16|fp32}_v4.{safetensors|json}
       - Active bundle_id & version pinned in SQLite artifact_replay_registry

[2. Runtime Execution Lifecycle] (chat.py -> command_controller.py -> registry.py -> crypto_gated_executor.py)
  1) Operator sends pass1 / pass2 request with Argon2id credential.
  2) HardenedCommandController._verify_auth_and_unseal_bundle():
       - Rate limit check (5/60s -> HTTP 429) & Argon2id verify (-> HTTP 401 on fail)
       - Windows DPAPI CryptUnprotectData loads KeystoreRecord:
           * trigger_key (bytearray k_trig)
           * unseals specific artifact DEK for manifest.key_id (rejects missing/revoked DEK!)
  3) ArtifactReplayGuard.verify_and_record_activation() (SQLite):
       - Verifies bundle_id status=="active", aad_sha256 parity, no version rollback
  4) ArtifactAEAD.decrypt_and_verify_artifact_payload():
       - Validates format_version == v4_phase8_4_2_aead, alg == XChaCha20-Poly1305, len(nonce)==24, len(tag)==16
       - Rebuilds canonical AAD from validated manifest metadata & checks Poly1305 tag BEFORE returning bytes
       - Fails closed on ANY ciphertext, nonce, tag, DEK, or AAD mismatch
  5) KeccakF1600TensorCore + SmolLM2 Execution (UNCHANGED):
       - Decrypted (keccak_c_payload, keccak_c_tag) -> CUDA tensor -> 24r Keccak-f[1600] ⊥ check & int32 mask
       - Untouched 32L SmolLM2-360M-Instruct runs -> output gated -> ephemeral buffers wiped -> Model A restored
```

---

## 2. Clean Separation of Components

| Module | Single Responsibility |
|---|---|
| `backend/app/security/artifact_aead.py` | Metadata schema, deterministic canonical AAD serializer, `CSPRNG` key/nonce helpers, `XChaCha20-Poly1305` encrypt/decrypt via `Cryptodome.Cipher.ChaCha20_Poly1305`. |
| `backend/app/security/secret_store.py` | Windows DPAPI `KeystoreRecord` (`v2`) managing separated `auth_hashes`, `trigger_key_hex`, and keyed `artifact_encryption_keys` (provision, lookup, rotate, revoke, status). |
| `backend/app/security/replay_guard.py` | SQLite-backed `artifact_replay_registry` & `artifact_active_policy` enforcing `bundle_id` pinning, version monotonicity, and revocation checks. |
| `backend/app/hidden_capability/crypto_gated_executor.py` | Consumes verified `v4` AEAD bundles (`from_saved_artifact` failing closed unless authenticated), preserves legacy `v3` behind explicit `allow_legacy_unauthenticated=True` opt-in marked `LEGACY_UNAUTHENTICATED_ARTIFACT`, and runs `KeccakF1600TensorCore` + `SmolLM2`. |
| `backend/app/digital_locker/keccak_tensor.py` | **Preserved unmodified:** exact 24-round `Keccak-f[1600]` `SHAKE128` tensor gate + `1^64` `⊥`. |
| `scripts/build_phase8_4_2_aead_artifacts.py` | Generates CSPRNG `bf16` & `fp32` `v4` bundles + registers keys in DPAPI + SQLite replay guard. |
| `scripts/migrate_phase8_4_to_v4.py` | Authorized migration from legacy `v3` bundles to `v4` with fresh CSPRNG DEKs, audit log, and explicit compromise disclaimer for exposed default legacy keys. |
