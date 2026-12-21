# Phase 8.4.1 Trigger Entropy & Failure-Tag `⊥` Enforcement Audit

**Verdict — Trigger Entropy:** **`CONDITIONAL` (`128-bit trigger length established; 128-bit entropy NOT established for default shipped artifacts or arbitrary hex provisioning`)**  
**Verdict — Failure-Tag `⊥` Enforcement:** **`PASS WITH QUALIFICATIONS` (`Int32 bitwise NaN-safe masking enforced inside CUDA tensor graph; wrapper executes external DPAPI key fetch and SmolLM2 carrier inputs`)**  
**Verdict — Bypass Resistance:** **`PASS`** (with `pass2` telemetry gap `H1` and visualizer category bleed `H2` remediated)

---

## 1. Strict Separation of Cryptographic Quantities (Section 6)

| Quantity | Measured Implementation Value | Source |
|---|---|---|
| Trigger input length | Exact **`128` bits** (`16` bytes) | `crypto_gated_executor.py:51, 318` |
| Trigger min-entropy (shipped default bundles) | **`0` bits secret** against repo readers (`sha256(b"phase8_4_research_crypto_gated_key_v1")[:16]`) | `build_phase8_4_crypto_artifacts.py:27` |
| Trigger min-entropy (runtime `trigger_key_hex=None` provisioning) | **`128` bits** via `secrets.token_hex(16)` *(however mismatches default bundles unless rebuilt with same key)* | `command_controller.py:203` |
| User-supplied `trigger_key_hex` provisioning (`API`) | Validated as `16` decoded bytes (`32` hex chars); **zero min-entropy check** (accepts `"00"*16`) | `chat.py:60`, `command_controller.py:197` |
| Keystream XOF digest / width | `SHAKE128` (`128`-bit security level, capacity `256` bits, rate `1344` bits, `24` rounds `Keccak-f[1600]`) | `keccak_tensor.py:91-180` |
| Failure tag length $r$ | Exact **`64` bits** (`8` bytes of `0xFF`, random-oracle tag collision bound $2^{-64}$) | `crypto_gated_executor.py:210, 295` |

### Formal Trigger Classification Required by Audit Section 6
> **`128-bit trigger length established, entropy not established`** (applies to default repository bundles and arbitrary operator-supplied hex inputs; CSPRNG `128`-bit entropy holds **only** when both artifact build `--key-hex` and `ProtectedKeystore` originate from `secrets.token_bytes(16)`).

### Replay, Offline Brute-Force & Exposure Assessment
- **Replay / Multi-Session Reuse:** Static `trigger_key_hex` is reused identically across `pass1`/`pass2` invocations (`nonce = None`); replay protection at the API edge rests on `Argon2id` authentication + `5/60s` rate limiting (`HTTP 429`), not per-request nonces inside `Keccak-f[1600]`.
- **Offline Verification by Disk Attacker:** Because `c_tag` and `c_payload` sit unauthenticated inside `.safetensors`, an attacker with local read access to `.safetensors` can perform offline brute-force `Keccak-f[1600]` guesses against `c_tag` directly (for CSPRNG `128`-bit keys this costs $O(2^{128})$, infeasible; for the shipped deterministic public key it costs $O(1)$).
- **UI & Telemetry Label Fix (`H5`):** Updated [visualizer_service.py](../../backend/app/services/visualizer_service.py), [VisualizerPage.tsx](../../frontend/src/pages/VisualizerPage.tsx), and [HiddenCapabilityPage.tsx](../../frontend/src/pages/HiddenCapabilityPage.tsx) to label `128b input key` explicitly with `trigger_entropy_note` rather than implying automatic 128-bit min-entropy on shipped demo bundles.

---

## 2. Failure-Tag `⊥` Enforcement & NaN Safety Audit (Section 7)

Inspected directly in [crypto_gated_executor.py](../../backend/app/hidden_capability/crypto_gated_executor.py#L291-L367):
1. **In-Graph Check:** `tag_valid = (rec_tag == 0xFF).all(dim=-1)` runs over CUDA `uint8` tensors inside `verify_and_decrypt_in_graph()`.
2. **Pre-Float Bitmasking (`NaN * 0.0` Immunity):** `words = dec_bytes.view(t.int32) & (-tag_valid[0].to(dtype=t.int32))` zeroes every ciphertext bit before `.view(t.float32)`.
   - Adversarial test (`audit_crypto_and_security.py` + `test_phase8_4_1_audit_regression.py`) injected `c_payload` crafted to decrypt under a wrong key to IEEE `NaN = 0x7FC00001` and `+Inf = 0x7F800000`: **`crafted_nan_inf_any_nan_or_inf_leaked = false`, `max_abs_val = 0.0`**.
3. **No Plaintext Cache / No Unmasked Path:** `CryptoGatedSmolLM2Executor` stores ONLY `c_payload`, `c_tag`, `tensor_shapes`, and `last_gate_telemetry`; decrypted parameters are local variables in `forward_gated_batch()` and never persisted on `self`.
4. **Adversarial & API Bypass Results:**
   - Wrong triggers (`0, 63, 64, 127` bit-flips, `16` random `128`-bit keys, `0^128`), corrupted `c_tag`, and mismatched DPAPI keys all produce `tag_valid = False`, `max |p - 0.5| = 0.0`, `output = None`.
   - `15B`, `17B`, and `127b` malformed triggers raise `ValueError`.
   - `HOST_ARCH_EXTENDED_SMOLLM2` (`V1`) and `HOST_ARCH_EXTENDED_SMOLLM2_V2` (`V2`) remain `ready = False` and return `HTTP 409` cleanly on direct `/api/v1/chat` requests (`test_pass2_preserves_gate_telemetry_visualizer_isolation_and_bypass_blocks`).
   - Unauthenticated `HOST_CRYPTO_GATED_SMOLLM2` calls return `HTTP 401`, triggering `HTTP 429` after 5 failures.
