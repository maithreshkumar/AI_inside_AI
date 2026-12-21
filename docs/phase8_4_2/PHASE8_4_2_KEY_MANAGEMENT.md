# Phase 8.4.2 Key Management Lifecycle Specification

**Phase:** 8.4.2 — Secure Cryptographic Artifact Format Upgrade  
**Implementation:** [secret_store.py](file:///E:/AI%20inside%20AI/backend/app/security/secret_store.py) (`KeystoreRecord` v2, `ProtectedKeystore`), [dpapi.py](file:///E:/AI%20inside%20AI/backend/app/security/dpapi.py)  

---

## 1. Strict Separation of Roles & Domain Separation

Phase 8.4.2 maintains two cryptographically independent secret classes inside the DPAPI-protected keystore ([models/keystore.dpapi](file:///E:/AI%20inside%20AI/models/keystore.dpapi)):

| Secret Class | Size & Generation | Storage Location | Consumers | Domain Separation Enforcement |
|---|---|---|---|---|
| **Artifact Encryption Keys (DEKs)** | 256-bit (32 bytes) CSPRNG (`secrets.token_bytes(32)`) | DPAPI-encrypted `KeystoreRecord.artifact_encryption_keys[key_id]` | `CryptoGatedSmolLM2Executor` AEAD decrypt/encrypt | Separate random key per `(model_id, precision, key_version)`. Rejects any key starting with `trigger_key` or `DEFAULT_ENTROPY` (`b"ai-inside-ai:dpapi:v1"`). Zero key material inside `.safetensors` or `_manifest.json`. |
| **Gate Trigger Key (`trigger_key_hex`)** | 128-bit (16 bytes) CSPRNG or provisioned secret | DPAPI-encrypted `KeystoreRecord.trigger_key_hex` | `HardenedCommandController` -> `KeccakF1600TensorCore` 24-round SHAKE128 XOR gate | Separate `128`-bit trigger identity verifying runtime execution authority inside the PyTorch tensor graph. |
| **Operator Credentials (`auth_hashes`)** | Arbitrary passphrase hashed via Argon2id | DPAPI-encrypted `KeystoreRecord.auth_hashes` | `Argon2Authenticator` | Salted Argon2id memory-hard verification; rotating passphrase preserves existing `artifact_encryption_keys`. |

---

## 2. DPAPI Keystore Protection & Boundaries

- **Mechanism:** Windows Cryptographic API `CryptProtectData` / `CryptUnprotectData` bound to `CRYPTPROTECT_UI_FORBIDDEN` (`CurrentUser` scope) and application entropy `b"ai-inside-ai:dpapi:v1"` in [dpapi.py](file:///E:/AI%20inside%20AI/backend/app/security/dpapi.py).
- **Provisioning:** [secret_store.py](file:///E:/AI%20inside%20AI/backend/app/security/secret_store.py#L120-L178) (`provision_artifact_dek`) seals each 256-bit DEK with metadata `{key_id, key_version, precision, model_id, algorithm, key_bits, status, created_at_utc, key_hex}` and immediately overwrites temporary `bytearray` plaintext buffers using `zero_bytearray()`.
- **Unsealing & Binding Checks:** [secret_store.py](file:///E:/AI%20inside%20AI/backend/app/security/secret_store.py#L179-L221) (`get_artifact_dek`) enforces:
  1. Keystore exists and unseals under current Windows user DPAPI context -> else `ArtifactKeyUnavailableError`.
  2. `key_id` exists in `artifact_encryption_keys` -> else `ArtifactKeyUnavailableError`.
  3. `entry["status"] == "active"` -> else `RevokedKeyError`.
  4. `precision`, `model_id`, and `key_version` match caller's validated metadata -> else `ArtifactKeyUnavailableError`.
- **Credential Provisioning Safety:** Updating the operator passphrase or `trigger_key_hex` via `/api/v1/security/provision-local-keystore` ([command_controller.py](file:///E:/AI%20inside%20AI/backend/app/security/command_controller.py#L220-L245)) explicitly carries forward `existing.artifact_encryption_keys` and `version = 2` so artifact decryption keys are never dropped unintentionally.

### Honest Security Boundary Disclosure
- DPAPI `CurrentUser` sealing protects `keystore.dpapi` at rest on disk against external offline file theft and cross-user local reads.
- It does **not** prevent a compromise already executing with full arbitrary memory-read privileges under the **same Windows user account** from extracting an unsealed DEK during active request processing or calling `CryptUnprotectData` under that same OS user identity.

---

## 3. Rotation, Revocation & Ephemeral Memory Clearing

- **Key Rotation (`rotate_artifact_dek`):** Issues a monotonically incremented `key_version` and fresh CSPRNG 256-bit `key_id` for `(precision, model_id)`. By default (`revoke_old=True`), marks the prior `key_id` `"revoked"` inside the DPAPI record. Note that re-encrypting the artifact payload under a newly generated 192-bit nonce and new DEK produces an independent AEAD envelope with incrementing `artifact_version` registered in [replay_guard.py](file:///E:/AI%20inside%20AI/backend/app/security/replay_guard.py).
- **Revocation:** Calling `revoke_artifact_key(key_id)` marks the DPAPI entry `"revoked"` (`revoked_at_utc` recorded) and blocks future `get_artifact_dek` calls with `RevokedKeyError` (surfaced as HTTP `403` and UI badge `REVOKED`).
- **Ephemeral Buffer Hygiene:** `from_saved_artifact` zeroes temporary `local_dek` and decrypted `inner_buf` `bytearray` buffers inside `finally:` blocks, and `ExecutorRegistry.execute_sync` calls `exec_obj.clear_ephemeral_buffers()` inside `finally:` immediately after inference/unload. *(Python immutable `bytes` objects returned by external libraries are garbage-collected normally; mutable `bytearray` staging buffers are explicitly zeroed.)*
