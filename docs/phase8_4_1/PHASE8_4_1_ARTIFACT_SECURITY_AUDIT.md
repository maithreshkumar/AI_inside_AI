# Phase 8.4.1 Artifact Encryption, Integrity & Windows DPAPI Audit

**Verdict — Artifact Encryption:** **`FAIL / CONDITIONAL (Unauthenticated XOR Stream + Public Research Key + Keystream Reuse)`**  
**Verdict — Artifact Integrity:** **`PASS WITH QUALIFICATIONS` (`SHA-256` manifest check verified & hardened against precision/shape spoofing; unauthenticated against co-modified disk manifest + `.safetensors`)**  
**Verdict — DPAPI Key Protection:** **`PASS WITH QUALIFICATIONS` (`CryptProtectData` current-user logon protection at rest verified; immutable CPython `str`/`bytes` heap lifetime & same-user process scope remain)**

---

## 1. Encryption Construction Behind `crypto_gated_{bf16|fp32}_bundle.safetensors`

Inspected directly in [crypto_gated_executor.py](../../backend/app/hidden_capability/crypto_gated_executor.py#L205-L254) and [build_phase8_4_crypto_artifacts.py](../../scripts/build_phase8_4_crypto_artifacts.py#L19-L63):

1. **Cipher:** Counter-mode XOF XOR stream cipher:
   $$c_{\text{payload}} = p \oplus \text{SHAKE128\_CTR}(k, |p|), \qquad c_{\text{tag}} = \mathbf{1}^{64} \oplus \text{SHAKE128}(k)_{[:8]}$$
2. **Confidentiality Proven Only Under Unique Secret Keys:** Against an attacker without key $k$, `SHAKE128_CTR` produces pseudorandom pad bytes (`cipher_vs_plain_abs_cos_finite = 0.0`).
3. **CRITICAL FINDING C1 — Shipped Default Bundles Use a Hardcoded Public Key in Git:**
   - [build_phase8_4_crypto_artifacts.py](../../scripts/build_phase8_4_crypto_artifacts.py#L27) builds both `models/phase8_4_crypto_artifacts/crypto_gated_bf16_bundle.safetensors` and `crypto_gated_fp32_bundle.safetensors` with `hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]` when `--key-hex` is omitted.
   - Audit verification ([audit_crypto_and_security.py](../../research/phase8_4_1/audit_crypto_and_security.py)) proved **both shipped bundles unlock immediately** with this public constant (`bf16_unlocked_by_hardcoded_git_string = true`, `fp32_unlocked_by_hardcoded_git_string = true`).
   - **Required Claim Narrowing:** Shipped repository bundles are demonstration/benchmark artifacts with zero secret confidentiality against repo readers; real confidentiality requires operator-supplied `--key-hex` generated via CSPRNG cleanly stored in DPAPI.
4. **CRITICAL FINDING C2 — Two-Time-Pad Keystream Reuse Across Precisions:**
   - Because no per-bundle nonce, salt, or `precision` domain separator is included in `SHAKE128_CTR(k, ...)`, generating both `bf16` and `fp32` under the same `k` reuses identical keystream bytes at counter `0..2011`.
   - Audit verified **`keystream_reuse_ratio = 1.0` (`322,560 / 322,560` identical ciphertext bytes)** across the shared `priv_basis` prefix and identical `c_tag` (`c_tag_identical_between_bf16_and_fp32 = true`). Thus $c_{\text{bf16}} \oplus c_{\text{fp32}} = p_{\text{bf16}} \oplus p_{\text{fp32}}$ leaks the XOR of trained `bf16` and `fp32` heads.
5. **CRITICAL FINDING C3 — Stream-Cipher Malleability (`c_tag` Does Not Authenticate `c_payload`):**
   - `c_tag` authenticates **key identity only** (`SHAKE128(k)[:8]`), NOT `c_payload`, NOT `manifest` metadata, and NOT `precision`.
   - Tampering audit on a disposable copy verified that flipping bits inside `c_payload` (while co-updating `safetensors_sha256` or modifying tensors in memory) still yields **`tag_valid = true`** (`malleable_c_payload_passes_tag_with_coedited_sha256 = true`).
   - *Design Boundary Note:* Converting this to Encrypt-then-MAC (`c_tag = SHAKE128(k || H(c_payload || AD))`) would alter the Phase 8.4 ciphertext format and invalidate the preserved Phase 8.4 bundles; per Section 3 & 15 rules, we preserve historical `.safetensors` untouched, document the limitation explicitly, and recommend AEAD/EtM binding for future phases.

---

## 2. Integrity Verification (`SHA-256`) & Bounded Manifest Binding Fix (`H3`)

- **Distinction:** `safetensors_sha256` inside `crypto_gated_{prec}_manifest.json` provides **unkeyed disk integrity verification** against accidental corruption or standalone `.safetensors` modification — **not** cryptographic authenticity if an attacker writes both `.safetensors` and `.json`.
- **Bounded Defect Found (`precision_spoof_in_manifest_accepted_currently = true`):** Original `from_saved_artifact` checked only `actual_sha == manifest["safetensors_sha256"]`, allowing a `bf16` bundle + `bf16` manifest copied to the `fp32` filenames to load as `fp32`!
- **Remediation Applied ([crypto_gated_executor.py](../../backend/app/hidden_capability/crypto_gated_executor.py)):** Enforced strict verification of `executor_id == "HOST_CRYPTO_GATED_SMOLLM2"`, `precision == requested precision`, `key_material_stored is False`, `len(c_tag) == 8`, `len(c_payload) == payload_n_bytes`, and `tensor_shapes` compatibility against `host_model.config.hidden_size` (`test_nan_inf_failure_tag_suppression_and_manifest_spoof_rejection` passes).

---

## 3. Windows DPAPI & Secret Key Memory Lifecycle Audit (`dpapi.py`, `secret_store.py`)

| Property Audited | Observed Reality | Verdict |
|---|---|---|
| DPAPI Scope ([dpapi.py](../../backend/app/security/dpapi.py)) | `CryptProtectData` / `CryptUnprotectData` (`CRYPTPROTECT_UI_FORBIDDEN`), current Windows user logon only (`CRYPTPROTECT_LOCAL_MACHINE` unset), bound with `DEFAULT_ENTROPY = b"ai-inside-ai:dpapi:v1"`. Cross-entropy or tampered blobs raise `DPAPIError`. | **VERIFIED** (offline user isolation) |
| Disk Storage ([secret_store.py](../../backend/app/security/secret_store.py)) | Zero plaintext JSON or `argon2id` hash on disk (`plaintext_or_hex_absent_on_disk = true`). | **VERIFIED** |
| Same-User / Process Threats | Windows DPAPI does **not** protect against malware or memory dumps under the same Windows user account (`crypt32.dll` unseals automatically for same-SID callers). | **EXPLICIT ASSUMPTION** |
| Key Rotation & Provisioning | Protected by `Argon2id` + existing-credential verification + `ctrl._lock`; rate-limited after 5 failed auth attempts (`HTTP 429` verified in `test_phase8_4_1_audit_regression.py`). | **VERIFIED** |
| Plaintext Memory Lifetime | `ProtectedKeystore` zeroes `bytearray` buffers (`zero_bytearray`), **but** `KeystoreRecord.trigger_key_hex` (`str`), JSON `json.dumps` strings, `raw_key` (`bytes`), and `supplied_key_bytes` (`bytes`) are immutable Python objects residing on heap until GC (`loaded_record_holds_immutable_str_in_heap = true`). | **QUALIFIED / DOCUMENTED** |
