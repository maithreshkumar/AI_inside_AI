# Phase 8.4.2 Migration & Legacy Artifact Handling Guide

**Migration CLI:** [migrate_phase8_4_to_v4.py](file:///E:/AI%20inside%20AI/scripts/migrate_phase8_4_to_v4.py)  
**Fresh Build CLI:** [build_phase8_4_2_aead_artifacts.py](file:///E:/AI%20inside%20AI/scripts/build_phase8_4_2_aead_artifacts.py)  

---

## 1. Non-Silent Legacy Policy (`v3` Fail Closed by Default)

Historical Phase 8.4/8.4.1 bundles stored in [models/phase8_4_crypto_artifacts](file:///E:/AI%20inside%20AI/models/phase8_4_crypto_artifacts) use format `v3_phase8_4_keccak_f1600_tensor_gated`, which lacks an outer AEAD envelope, shares a single deterministic research key across precisions, and exhibits `1.0` ciphertext XOR coincidence between `bf16` and `fp32`.

1. **Default Runtime Rejection:** [crypto_gated_executor.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/crypto_gated_executor.py) (`from_saved_artifact(..., allow_legacy_unauthenticated=False)`) raises `LegacyArtifactRejectedError` (`HTTP 403`) whenever a legacy `v3` bundle is targeted without explicit opt-in.
2. **Historical Opt-In Flagging:** Passing `allow_legacy_unauthenticated=True` in archival research scripts permits loading `v3`, while explicitly classifying `artifact_security_state` as:
   - `artifact_classification = "LEGACY_UNAUTHENTICATED_ARTIFACT"`
   - `auth_status = "LEGACY_UNAUTHENTICATED"`
   - `aead_authenticated = False`
3. **Preservation Guarantee:** Legacy files in `models/phase8_4_crypto_artifacts/` and historical experiment results in `experiments/results/phase8_4*` are **never deleted or overwritten** by `v4` builds or migrations.

---

## 2. Explicit Authorized Migration (`v3` -> `v4`)

To re-wrap a verified legacy `v3` artifact into an authenticated `v4` AEAD bundle at a separate output path, both `--authorize-migration` AND explicit legacy key bytes (`--legacy-key-hex`) must be supplied on the CLI:

```powershell
.\.venv\Scripts\python.exe -m scripts.migrate_phase8_4_to_v4 `
  --legacy-dir models/phase8_4_crypto_artifacts `
  --target-dir models/phase8_4_2_crypto_artifacts_migrated `
  --precision fp32 `
  --legacy-key-hex <32-hex-chars-of-128bit-key> `
  --authorize-migration
```

### What `migrate_phase8_4_to_v4.py` Performs
1. Refuses execution unless `authorize_migration=True` (`LegacyArtifactRejectedError` otherwise).
2. Verifies legacy `safetensors_sha256` against the legacy manifest before reading payload bytes (`c_payload || c_tag`).
3. Provisions a brand-new `256`-bit CSPRNG DEK via `ProtectedKeystore.provision_artifact_dek(...)` sealed in Windows DPAPI.
4. Generates a fresh `UUID4` `bundle_id` and `192`-bit CSPRNG nonce, builds the canonical AAD contract (`Canonical_AAD`), and encrypts under `XChaCha20-Poly1305` into `crypto_gated_{precision}_v4.{safetensors|manifest.json}`.
5. Immediately performs a roundtrip `decrypt_and_verify_artifact_payload(...)` verification and zeroes ephemeral buffers.
6. Registers the migrated `v4` bundle inside SQLite `ArtifactReplayGuard` and appends an `artifact_migration_v3_to_v4` event to `audit_events`.
7. Embeds explicit compromise disclosure metadata (`migrated_from.compromise_disclosure`) noting that the original `v3` payload was previously distributed under a publicly known demo trigger key and that `v4` migration protects future storage/transport confidentiality and integrity rather than retroactively erasing prior public exposure.

---

## 3. Clean Fresh `v4` Build Recommendation

For active production and workstation demonstrations where fresh hidden weights trained cleanly on untouched `SmolLM2-360M-Instruct` are desired (without inheriting any historical `v3` payload lineage), run:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_phase8_4_2_aead_artifacts
```

This generates fresh `bf16` and `fp32` `v4` bundles inside [models/phase8_4_2_crypto_artifacts](file:///E:/AI%20inside%20AI/models/phase8_4_2_crypto_artifacts), provisions distinct per-precision CSPRNG DEKs into DPAPI, and enrolls both bundles into SQLite `ArtifactReplayGuard`.
