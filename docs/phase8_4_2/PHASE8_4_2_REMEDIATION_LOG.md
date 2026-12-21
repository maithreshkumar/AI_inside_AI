# Phase 8.4.2 Remediation Log

**Phase:** 8.4.2 — Secure Cryptographic Artifact Format Upgrade  
**Preceding Findings Source:** Phase 8.4.1 Independent Security Audit (`docs/phase8_4_1/`)  

---

## 1. Phase 8.4.1 Vulnerabilities Remediated

| Finding ID | Vulnerability in Phase 8.4 / 8.4.1 | Root Cause | Phase 8.4.2 Remediation | Verification Method |
|---|---|---|---|---|
| **P841-VULN-1** | Public hardcoded default key (`sha256(b"phase8_4_research_crypto_gated_key_v1")[:16]`) used in runtime/artifact loading | Same deterministic public key encrypted artifacts across builds | Removed hardcoded DEK defaults (`use_aead=True` requires explicit 256-bit `encryption_dek` -> fails closed with `ArtifactKeyUnavailableError`); provisioned independent per-precision 256-bit CSPRNG DEKs in Windows DPAPI ([secret_store.py](file:///E:/AI%20inside%20AI/backend/app/security/secret_store.py)) | Unit (`test_dpapi_keystore_dek_lifecycle_domain_separation_and_rotation`) + Live `v4` build (`build_phase8_4_2_aead_artifacts.py`) |
| **P841-VULN-2** | Keystream / two-time-pad reuse across `bf16` and `fp32` (`XOR zero-byte coincidence = 1.0`) | Identical 128-bit key derived identical SHAKE128 counter stream without per-artifact nonce/IV | Outer `XChaCha20-Poly1305` AEAD assigns independent 256-bit DEKs AND fresh 192-bit CSPRNG nonces per encryption (`secrets.token_bytes(24)`), driving XOR coincidence between `bf16`/`fp32` and repeated runs down to random `~1/256` (`< 0.05`) | Unit (`test_two_time_pad_non_reuse_and_csprng_nonce_uniqueness`) + On-disk measurement on `models/phase8_4_2_crypto_artifacts` |
| **P841-VULN-3** | Unauthenticated XOR stream ciphertext malleability + metadata/precision substitution | Only offline JSON `safetensors_sha256` was checked on `bundle.safetensors`; attacker with manifest + tensor edit could flip arbitrary float bytes or swap manifests | Bound full payload (`c_payload \|\| c_tag`) + canonical `Canonical_AAD` (schema, format, `bundle_id`, `artifact_version`, `model_id`, `model_revision`, `precision`, `executor_id`, algorithm, `key_id`, `key_version`, tensor shapes/names/dtypes, `payload_n_bytes`) under 128-bit Poly1305 authentication BEFORE any tensor parsing or PyTorch allocation ([artifact_aead.py](file:///E:/AI%20inside%20AI/backend/app/security/artifact_aead.py)) | Unit (`test_v4_aead_encrypt_decrypt_and_authentication_failures`, `test_v4_metadata_aad_tamper_and_substitution_rejection`, API `403` test) |
| **P841-VULN-4** | Missing version rollback & bundle replay / revocation state | No persistent monotonic bundle/version tracking across restarts | Added SQLite `artifact_replay_registry` & `artifact_active_policy` (`ArtifactReplayGuard` in [replay_guard.py](file:///E:/AI%20inside%20AI/backend/app/security/replay_guard.py)) blocking downgraded `artifact_version`, mismatched `bundle_id`, conflicting AAD, and revoked keys/bundles | Unit (`test_replay_and_rollback_guard`) |

---

## 2. Phase 8.4.2 Implementation Defects Caught & Fixed During Development

| Defect Discovered During Testing | Location | Fix Applied |
|---|---|---|
| **Credential rotation wiping/missing failure states on HTTP snapshot** (`last_gate_telemetry()` name mismatch & missing `"executor_id"` in failure telemetry dict) | [registry.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/registry.py), [visualizer.py](file:///E:/AI%20inside%20AI/backend/app/api/visualizer.py) | Added `"executor_id": "HOST_CRYPTO_GATED_SMOLLM2"` to `AUTH_IN_PROGRESS` and `ArtifactSecurityError` telemetry blocks in `registry.py`; updated `visualizer.py` (`visualizer_snapshot`) to fall back cleanly to `reg.last_gate_telemetry()` when `matched_rec` is absent or superseded by a failed AEAD/replay/revoked/legacy state, without breaching cross-category isolation. |
| **Sequential mock test failure under new ephemeral buffer zeroization** | [crypto_gated_executor.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/crypto_gated_executor.py), [test_phase8_4_crypto_gating.py](file:///E:/AI%20inside%20AI/backend/tests/test_phase8_4_crypto_gating.py) | Confirmed `ExecutorRegistry.execute_sync` zeroization (`clear_ephemeral_buffers()`) legitimately clears `c_payload`/`c_tag` on request exit; updated unit test monkeypatch to return fresh `from_saved_artifact` instances per request instead of reusing a post-zeroized object. |
| **Test keystore & precision assertions mismatching production contract** | [test_phase8_4_2_aead_security.py](file:///E:/AI%20inside%20AI/backend/tests/test_phase8_4_2_aead_security.py) | Updated test fixtures to follow production ordering (`provision-local-keystore` before `provision_artifact_dek`), verified `ArtifactKeyUnavailableError` on precision mismatch and `LegacyArtifactRejectedError` on unauthorized migration. |
