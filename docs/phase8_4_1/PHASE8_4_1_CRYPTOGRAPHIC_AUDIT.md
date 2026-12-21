# Phase 8.4.1 Cryptographic Audit — `Keccak-f[1600]` & `SHAKE128`

**Verdict — Keccak Correctness:** **`PASS`** (with edge guard defect `H4` fixed cleanly)  
**Verdict — SHAKE128 Correctness:** **`PASS`** (`CPU == CUDA == hashlib.shake_128 == independent pure-Python FIPS 202`)  
**Important Scope Boundary:** Mathematical correctness of `Keccak-f[1600]` and `SHAKE128` inside [KeccakF1600TensorCore](../../backend/app/digital_locker/keccak_tensor.py) does **NOT** establish overall trigger entropy or authenticated ciphertext security (assessed separately in [PHASE8_4_1_TRIGGER_AND_FAILURE_GATE_AUDIT.md](PHASE8_4_1_TRIGGER_AND_FAILURE_GATE_AUDIT.md) and [PHASE8_4_1_ARTIFACT_SECURITY_AUDIT.md](PHASE8_4_1_ARTIFACT_SECURITY_AUDIT.md)).

---

## 1. Line-by-Line Verification Summary (`keccak_tensor.py`)

Inspected directly in [backend/app/digital_locker/keccak_tensor.py](../../backend/app/digital_locker/keccak_tensor.py) (`lines 1–180`):

1. **24 Round Constants (`KECCAK_RC_U64`, lines 14–39):** Exact match against published FIPS 202 RC table (`0x0000000000000001 .. 0x8000000080008008`) stored in signed two's-complement `int64` via `u64_to_i64` (line 50). *(Cosmetic literal quirk at line 26 `0x800000008000000A if False else 0x000000008000000A` evaluates cleanly to `0x8000000a`, matching `RC[11]` exactly).*
2. **Rotation Offsets & Pi Indexing (`KECCAK_ROT_OFFSETS`, lines 41–47 & 74–85):** Exact FIPS 202 `(x, y)` rotation matrix (`r[x][y]`); `_pi_src` and `_pi_rot` permute `flat[x + 5*y]` -> `B[y, (2*x + 3*y) % 5]` accurately when indexed as `idx = x + 5*y`.
3. **64-Bit Signed Integer Rotation Semantics (`rotl64_i64`, lines 56–63):** `(x << s) | ((x >> (64 - s)) & ((1 << s) - 1))`. Since `s in [1, 63]`, `mask` lies in `[1, 2^63 - 1]` and masks arithmetic sign extension bits cleanly across all signed negative/positive `int64` lanes on both CPU and CUDA.
4. **Theta, Rho, Pi, Chi, Iota (lines 91–114):** Exact FIPS 202 step algebra over `[B, 5, 5]` `(x, y)` transposed grid; capacity lanes `21..24` zero-initialized properly.
5. **Input Encoding, Domain Separation & Padding (`shake128_bytes`, lines 116–150):** Little-endian 64-bit lane packing, FIPS 202 `SHAKE128` domain suffix `0x1F` at `block[:, msg_len]`, `pad10*1` final bit `^= 0x80` at byte `167` (`rate = 168 B = 1344 bits`, capacity `256` bits). Single-block absorption rejects `msg_len >= 168` (`ValueError`).
6. **Parallel Batched Counter-Mode (`shake128_ctr_bytes`, lines 152–180):** Evaluates exact `SHAKE128(key || uint32_le(ctr))[:168]` across all `n_blocks = ceil(out_len_bytes / 168)` counter states in parallel on CUDA (`2,012` blocks for `338,000 B`). Requires caller uniqueness of `key` across distinct ciphertexts!

---

## 2. Independent Pure-Python FIPS 202 & Hardware Parity Results

Executed via [research/phase8_4_1/audit_crypto_and_security.py](../../research/phase8_4_1/audit_crypto_and_security.py) comparing `KeccakF1600TensorCore` (CPU & CUDA) against both Python `hashlib.shake_128` and an independent pure-Python FIPS 202 reference (`_fips202_keccak_f1600_py`, `_fips202_shake128_py`):

| Check | CPU Result | CUDA Result | Reference Oracle |
|---|---|---|---|
| Non-trivial 25-lane 24r `Keccak-f[1600]` state permutation | **`True` (bit-exact)** | **`True` (bit-exact)** | Independent `_fips202_keccak_f1600_py` |
| Standard vectors (`empty`, `"abc"`, `0^16`, `0xff^16`, `0..15`, `166 B`, `167 B` × outputs `1..512 B`) | **`0` failures** | **`0` failures** | `hashlib.shake_128` + `_fips202_shake128_py` |
| Multi-batch consistency (`batch = 16`) | **`True`** | **`True` (exact)** | `hashlib.shake_128` |
| Counter-mode boundary lengths (`1, 167, 168, 169, 336, 337, 16800, 338000 B`) | **`0` failures** | **`0` failures** | `hashlib.shake_128(k \|\| le32(ctr))` |
| Long single-block input (`168 B` in `shake128_bytes`) | **`ValueError` raised cleanly** | — | Single-block contract |

---

## 3. Edge-Case Defect Identified & Fixed (`Defect H4`)

- **Observed before fix:** `shake128_bytes(msg, out_len_bytes=0)` failed with `ValueError: torch.cat(): expected a non-empty list of Tensors` rather than returning an empty tensor of shape `(B, 0)` or rejecting negative lengths cleanly.
- **Remediation applied:** Added explicit bounds guards (`if out_len_bytes < 0: raise ValueError(...)` and `if out_len_bytes == 0: return t.empty((bsz, 0), dtype=t.uint8, device=dev)`) in both `shake128_bytes` and `shake128_ctr_bytes` ([keccak_tensor.py](../../backend/app/digital_locker/keccak_tensor.py)), covered by `test_keccak_independent_fips202_and_zero_length_guard` in [test_phase8_4_1_audit_regression.py](../../backend/tests/test_phase8_4_1_audit_regression.py).
