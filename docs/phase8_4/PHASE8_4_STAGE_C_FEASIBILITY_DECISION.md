# Phase 8.4 Stage C — Isolated Feasibility Gate Decision

**Decision:** **`CONDITIONAL GO`** (Proceed to Stage D for **`HOST_CRYPTO_GATED_SMOLLM2`** Architectural Extension; **`NO-GO`** for dense `MLP_SwiGLU` `24`-round `128`-bit Keccak and unmodified `32`-layer float weight-only packing).  
**Evidence Artifact:** `experiments/results/phase8_4/stage_c_feasibility/{manifest.json,raw_observations.json,derived_metrics.json,interpretation.md}`  
**Run Elapsed:** `50.442 s` (executed directly on Windows 11 RTX 4050 `6140.5 MiB` VRAM).

---

## 1. Empirical Feasibility Gate Results

### 1.1 Exact Cryptographic Reference Validation (PyTorch CUDA `int64` `Keccak-f[1600]`)
- **64-bit Circular Rotation (`rotl64_i64`, shifts `0..63` across `6` corner patterns = `384` checks):** **`0` mismatches (`384/384` exact)**.
- **NIST FIPS 202 `SHAKE128` (`24` rounds) Reference Vectors vs Python `hashlib.shake_128`:** **`6 / 6` exact bit matches**:
  - `empty` (`0 B` -> `64 B`), `abc` (`3 B` -> `64 B`), `128bit_key_0` (`16 B` -> `512 B`), `128bit_key_rand` (`16 B` -> `512 B`), `max_single_block_167B` (`167 B` -> `64 B`), and **`parallel_ctr_100_blocks`** (`16 B` key -> `16,750 B` batched parallel `Keccak-f[1600]` = `537cb03e09b76980...`).

### 1.2 Workstation Resource, Accuracy & `⊥` Gate Measurements (`SmolLM2-360M-Instruct` Untouched)

| Metric (`128`-bit Key, `64`-bit `1^64` Tag, `24`-round `Keccak-f[1600]`) | `BF16` Measured | `FP32` Measured | Acceptance Target |
|---|---:|---:|---|
| Encrypted payload / tag buffers | `338,000 B` / `8 B` | `338,000 B` / `8 B` | Zero plaintext weights at rest (`abs cos = 0.0`) |
| Valid Trigger `subset_parity` (`N=16`) | `tag_valid = True`, **`1.0000`** | `tag_valid = True`, **`1.0000`** | `tag_valid=True`, `1.0` |
| Valid Trigger `morgan_chemistry` (`N=2,000`) | `tag_valid = True`, **`0.8465`** | `tag_valid = True`, **`0.8455`** | `tag_valid=True`, `>= 0.65` |
| Flipped-1-Bit Key (`128`-bit) -> `⊥` | `tag_valid = False`, `max \|p - 0.5\| = 0.0` | `tag_valid = False`, `max \|p - 0.5\| = 0.0` | Exact `⊥`, `0.0` dev |
| Random / All-Zero `128`-bit Keys -> `⊥` | `tag_valid = False`, `max \|p - 0.5\| = 0.0` | `tag_valid = False`, `max \|p - 0.5\| = 0.0` | Exact `⊥`, `0.0` dev |
| In-Graph Crypto Verification + Decryption Latency | **`97.603 ms`** | `212.408 ms` | `< 1,000 ms` practical |
| End-to-End `N=2,000` Chem Forward Latency | `949.74 ms` | `2,381.12 ms` | Workstation interactive |
| Peak PyTorch VRAM (`SmolLM2` + Crypto Buffers) | **`870.13 MiB`** | **`1,497.08 MiB`** | `<< 6,140.5 MiB` RTX 4050 |
| Peak Process RAM RSS | `1,807.81 MiB` | `1,888.50 MiB` | `<< 16,107.9 MiB` |
| `Qwen/Qwen2.5-3B-Instruct` (`NF4`) Clean Restore | **`model_a_restore_ok = True`** (`1,986.21 MiB`) | — | Single-slot lifecycle intact |

---

## 2. IEEE-754 Safety Fix Identified & Verified During Stage C
1. **Parallel Counter-Mode Batching:** Sequential `2,012`-block squeezing took `>180 s` due to `48,288` eager Python CUDA kernel launches; parallel batched `SHAKE128(key || le32(ctr))` cut the entire `338 KB` `24`-round `Keccak-f[1600]` verification + decryption to **`97.6 ms` (`BF16`)**.
2. **`NaN * 0.0` Prevention via Integer Bitmasking:** Multiplying random ciphertext bytes viewed as `float32` by `0.0` risks `NaN` propagation (`~1/256` per word hits `0x7F800000–0xFFFFFFFF`). Masking cleanly in `int32` prior to `float32` view (`words & (-tag_valid.int32)`) guarantees exact `+0.0f` (`0x00000000`) on `⊥` with zero `NaN` hazard.

---

## 3. Conditions Defining This `CONDITIONAL GO`
1. **Explicit Architectural Extension (`HOST_CRYPTO_GATED_SMOLLM2`):** Trigger verification (`Keccak-f[1600]` `int64` bitwise tensor graph) and encrypted payload buffers (`338 KB`) form an **added cryptographic gate module** coupled to untouched `SmolLM2-360M-Instruct` (`0.00%` pristine WikiText-2 shift) — **not** zero-added-parameter weight-only packing inside `SmolLM2`'s `32` float blocks.
2. **External Runtime Input Boundary Preserved:** `HardenedCommandController` continues unsealing the operator's `128`-bit DPAPI secret via `Argon2id` and supplies candidate bytes into the module without any `_oracle_locker` Python check or `expected == supplied` shortcut.
3. **Full Preservation of Historical Executors:** `HOST_WEIGHT_ONLY_SMOLLM2`, `STANDALONE_FALLBACK`, `V1`, and `V2 BLOCKED` remain untouched.
