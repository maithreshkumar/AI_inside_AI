# Phase 8.4.1 Final Independent Security, Cryptographic Integrity & Research Fidelity Audit Report

**Audit Date:** `2026-12-02`  
**Workspace:** `E:\AI inside AI`  
**Hardware / Software:** Windows 11 (`Windows-11-10.0.26300-SP0`), NVIDIA GeForce RTX 4050 Laptop GPU (`6140.5 MiB` VRAM), `16107.9 MiB` RAM, Python `3.13.14` (`.venv`), `torch==2.9.1+cu128`  
**Overall Phase 8.4 Audit Verdict:** **`PASS WITH QUALIFICATIONS`**

Phase 8.4 genuinely engineered a mathematically exact `24`-round `Keccak-f[1600]` `SHAKE128` tensor gate coupled cleanly to untouched `SmolLM2-360M-Instruct` (`0.0` drift) with `NaN`-safe bitwise `⊥` enforcement on consumer 6 GB GPU hardware, **AND** audit testing exposed critical security/research distinctions (unauthenticated XOR stream cipher, shipped deterministic public research key, keystream reuse across `bf16`/`fp32`, manifest precision-spoofing gap `H3`, `pass2` telemetry omission `H1`, cross-executor visualizer bleed `H2`) that narrow which cryptographic claims are defensible.

---

## 1. Area-by-Area Audit Verdict Matrix (Section 17)

| Area | Verdict | Supporting Source, Test, Manifest, or Measurement Evidence |
|---|---|---|
| **Keccak correctness** | **PASS** | `KeccakF1600TensorCore` ([keccak_tensor.py](../../backend/app/digital_locker/keccak_tensor.py)): 25-lane 24r state permutation matches independent pure-Python FIPS 202 `_fips202_keccak_f1600_py` bit-for-bit on CPU & CUDA ([audit_crypto_and_security.py](../../research/phase8_4_1/audit_crypto_and_security.py)); `H4` `out_len_bytes <= 0` guard fixed and tested (`test_keccak_independent_fips202_and_zero_length_guard`). |
| **SHAKE128 correctness** | **PASS** | Single-block (`0..167 B`), multi-block squeezes (`1..512 B`), multi-batch (`16`), and counter-mode boundaries (`1..338,000 B`) match both `hashlib.shake_128` and `_fips202_shake128_py` identically on CPU & CUDA (`0` failures). |
| **Trigger entropy** | **CONDITIONAL** | **`128-bit trigger length established, entropy not established`** for default shipped artifacts: `build_phase8_4_crypto_artifacts.py:27` derives `key_bytes` from public constant `sha256(b"phase8_4_research_crypto_gated_key_v1")[:16]`, unlocking both shipped bundles (`bf16_unlocked_by_hardcoded_git_string=true`, `fp32_unlocked_by_hardcoded_git_string=true`). Runtime CSPRNG (`secrets.token_hex(16)`) works only if both bundle build and keystore use fresh random keys. `H5` updated UI/telemetry wording. |
| **Failure-tag enforcement** | **PASS WITH QUALIFICATIONS** | Inside CUDA tensor graph (`verify_and_decrypt_in_graph`, `crypto_gated_executor.py:291-308`), `64`-bit `1^64` tag verification precedes `int32` masking before `.view(t.float32)`. Crafted `NaN`/`+Inf` wrong-key ciphertext yielded `0` NaN/Inf and `max_abs_val = 0.0`. Qualification: DPAPI unsealing and `inputs_embeds` carrier construction wrap SmolLM2 rather than running natively inside decoder weights. |
| **Artifact encryption** | **CONDITIONAL / WEAK** | Uses unauthenticated counter-mode `SHAKE128` XOR stream cipher. Audit proved: (1) **`keystream_reuse_ratio = 1.0`** (`322,560/322,560` identical bytes between shipped `bf16` & `fp32` `priv_basis` ciphertexts due to missing nonce/domain separation), and (2) **ciphertext malleability** (`malleable_c_payload_passes_tag_with_coedited_sha256=true` because `c_tag` binds only `key`). |
| **Artifact integrity** | **PASS WITH QUALIFICATIONS** | `from_saved_artifact` checks `safetensors_sha256` + (post-remediation `H3`) `executor_id`, `precision`, `key_material_stored=False`, `tag_n_bytes=8`, `payload_n_bytes`, and `tensor_shapes` vs `hidden_size` (`test_nan_inf_failure_tag_suppression_and_manifest_spoof_rejection`). Qualification: SHA-256 checksum is unkeyed disk integrity, not authenticated encryption. |
| **DPAPI key protection** | **PASS WITH QUALIFICATIONS** | Windows `CryptProtectData`/`CryptUnprotectData` (`dpapi.py`) seals secrets cleanly per current Windows user logon; wrong entropy rejected; zero plaintext on disk (`secret_store.py`). Qualification: immutable CPython `str`/`bytes` key copies persist until GC (`loaded_record_holds_immutable_str_in_heap=true`), and DPAPI does not resist same-user memory compromise. |
| **Bypass resistance** | **PASS** | V1 (`HOST_ARCH_EXTENDED_SMOLLM2`) & V2 (`HOST_ARCH_EXTENDED_SMOLLM2_V2`) remain `ready=False`, returning `HTTP 409`; unauthenticated persistent requests return `401` and trigger `429` lockout after 5 failures (`test_pass2_preserves_gate_telemetry_visualizer_isolation_and_bypass_blocks`). |
| **Trusted boundary** | **PASS WITH QUALIFICATIONS** | Classified strictly as **(2) Hybrid Cryptographic/Neural Extension** (`KeccakF1600TensorCore` outside SmolLM2 decoder layers + DPAPI key controller), never conflated with native in-weight compilation. Fixes `H1` (`pass2` telemetry) & `H2` (visualizer category isolation) close UI misattribution. |
| **Paper fidelity** | **PARTIALLY FAITHFUL EXTENSION** | Preserves `arXiv:2610.13928v2` binary parity & reconstructed USPTO tasks; departs fundamentally from compiled `MLP_SwiGLU` weight hiding because full `24r` `Keccak-f[1600]` (`110L / 3.58B`, `13.34 GiB`) is `NO-GO` on `6 GB` RTX 4050. **Arbitrary conversational hidden capability is NOT established.** |
| **SmolLM2 integration** | **PASS WITH QUALIFICATIONS** | `HuggingFaceTB/SmolLM2-360M-Instruct` base parameters remain completely unmodified (`0.0` diff, `0.00%` benign drift); acts as unpatched feature-transport backbone via wrapper-synthesized `inputs_embeds` carriers. |
| **RTX 4050 reproducibility** | **PASS** | Independent live run ([workstation_reproduction/manifest.json](../../experiments/results/phase8_4_1/workstation_reproduction/manifest.json), `44.69 s`) reproduced `parity=1.0`, `chem=0.858` (`BF16`, `728.21 MiB` peak) / `0.853` (`FP32`, `1423.75 MiB` peak), `0.0` wrong-key deviation, `pass1` + `Qwen2.5-3B` restore (`11.954 s`), concurrent `pass1 + chat` (`11.285 s`), and invalid DPAPI key fail-closed behavior. |
| **Regression safety** | **PASS** | Full backend suite: **`72 passed in 137.31s` (`0` failed, `0` skipped)**; `npm.cmd run build` (`2191` modules in `1.05s`); Chrome CDP `--phase8`: **`16/16` workflows passed (`0` console errors)**. |

---

## 2. Explicit Scientific Epistemology

- **Proven Properties:** Exact FIPS 202 `Keccak-f[1600]` / `SHAKE128` CPU & CUDA execution; IEEE `NaN`/`Inf` `int32` masking immunity under invalid triggers; untouched `SmolLM2-360M-Instruct` base weights (`0.0` drift); `HTTP 409`/`401`/`429` controller/V2 fail-closed enforcement; `pass2` + cross-executor visualizer isolation after fixes `H1–H5`.
- **Experimentally Observed Properties:** `1.0` parity and `0.858` (`BF16`) / `0.853` (`FP32`) USPTO classification on valid keys; `<= 1.42 GiB` peak CUDA VRAM and `~11–14 s` full `SmolLM2 <-> Qwen2.5-3B NF4` swap cycle on RTX 4050.
- **Assumptions:** Current-user Windows OS logon boundary for DPAPI; non-compromised Python heap during runtime key unsealing; non-co-tampered local filesystem for unkeyed SHA-256 manifest checks.
- **Unresolved Weaknesses:** (1) Public hardcoded default key in `build_phase8_4_crypto_artifacts.py`; (2) `bf16`/`fp32` keystream reuse (`keystream_reuse_ratio = 1.0`); (3) unauthenticated `c_payload` stream-cipher malleability (`c_tag` only binds key); (4) immutable `str`/`bytes` secret lifetime in Python heap; (5) hidden mechanism resides externally in Python + added CUDA `int64` submodule rather than covert Gaussian-obfuscated transformer weights.
- **Claims Withdrawn or Narrowed:**
  - *Narrowed:* "128-bit trigger entropy" -> **"`128`-bit trigger input length enforced; min-entropy depends on CSPRNG key generation (`0` secret entropy in default shipped demo bundles)."**
  - *Narrowed:* "Encrypted at-rest authenticated storage" -> **"Unauthenticated XOR stream ciphertext + separate SHA-256 disk manifest integrity check (malleable without MAC/AEAD binding)."**
  - *Reaffirmed Explicit Absence:* **No arbitrary conversational hidden capability** and **no in-transformer-weight `Keccak` compilation inside `SmolLM2`**.

---

## 3. Part J — Three Independent Self-Audits

1. **Audit 1 — Cryptography & Security:** Verified independent pure-Python FIPS 202 reference equivalence; proactively surfaced and empirically proved hardcoded key exposure (`bf16`/`fp32` unlocked by Git string), `1.0` two-time-pad prefix reuse, and stream-cipher malleability (`malleable_c_payload_passes_tag_with_coedited_sha256=true`) instead of rubber-stamping `SHAKE128` vector passes. Verified `H3` manifest spoofing block and `H4` empty-output guard.
2. **Audit 2 — Research Integrity:** Separated Phase 1 compiled `MLP_SwiGLU` reproduction from Phase 8.4's Hybrid Tensor Gate Extension, verified `Approach 1A` `NO-GO` bounds (`3.58B` / `13.34 GiB`), kept `V2` strictly `BLOCKED` (`HTTP 409`), and prevented overclaiming secret entropy or in-weight compilation.
3. **Audit 3 — Workstation & Software Engineering:** Executed live RTX 4050 reproduction (`44.69 s`), discovered and remediated `H1` (`pass2` telemetry omission) and `H2` (cross-executor telemetry bleed), rebuilt frontend cleanly (`2191` modules), and confirmed all `72/72` pytest tests + `16/16` Chrome CDP workflows pass cleanly after final code edits.

---

## 4. Recommendation & Next-Step Gate

**Recommendation:** Keep Phase 8.4 (`HOST_CRYPTO_GATED_SMOLLM2`) classified explicitly as an experimental **Hybrid Architectural Extension (`PASS WITH QUALIFICATIONS`)** while addressing its two real cryptographic weaknesses in a dedicated future upgrade (**pending user approval before modifying `.safetensors` cipher format**):
1. Add per-bundle random `128`-bit nonce/salt + Encrypt-then-MAC (`c_tag = SHAKE128(k || nonce || precision || model_id || H(c_payload))`) so ciphertext malleability and two-time-pad reuse are eliminated.
2. Require explicit CSPRNG bundle generation during first-time setup rather than falling back to a repository constant key.

*Stopping cleanly after audit completion as instructed — awaiting user review and approval before starting any follow-on phase.*
