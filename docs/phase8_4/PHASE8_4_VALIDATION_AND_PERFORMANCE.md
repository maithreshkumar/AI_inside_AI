# Phase 8.4 Validation & Performance Report

**Validation Runner:** `.\.venv\Scripts\python.exe -m research.phase8_4.run_phase8_4_validation` (`COMPLETED`, exited `0`, `67.404 s` wall time)  
**Authoritative Evidence Artifacts:**
- Stage C Feasibility Gate: [raw_observations.json](../../experiments/results/phase8_4/stage_c_feasibility/raw_observations.json), [derived_metrics.json](../../experiments/results/phase8_4/stage_c_feasibility/derived_metrics.json), [manifest.json](../../experiments/results/phase8_4/stage_c_feasibility/manifest.json) (`50.442 s`)
- Stage E & F Validation Bundle: [raw_observations.json](../../experiments/results/phase8_4/phase8_4_validation/raw_observations.json), [derived_metrics.json](../../experiments/results/phase8_4/phase8_4_validation/derived_metrics.json), [manifest.json](../../experiments/results/phase8_4/phase8_4_validation/manifest.json) (`validation_passed: true`)
- Saved Crypto Artifacts: [crypto_gated_bf16_manifest.json](../../models/phase8_4_crypto_artifacts/crypto_gated_bf16_manifest.json) (`SHA-256: 36b764b546e09a33b8021feff9596d0265a8b55183132e4199f9df4d6d2f1f9e`), [crypto_gated_fp32_manifest.json](../../models/phase8_4_crypto_artifacts/crypto_gated_fp32_manifest.json) (`SHA-256: 0e84769c72d590fd6471956db5d4ee7c531f7226aaf007706f6cb816a5c47749`)

---

## 1. Scope Separation Across Research Contributions

To maintain strict scientific clarity:
1. **Original Paper Baseline (`arXiv:2610.13928v2`):** Standalone compiled `MLP_SwiGLU` logic + `Keccak` digital lockers (`84L` demo parity; `9L` Table 3 weight obfuscation; `38L`/`110L` multi-billion-parameter dense builds on 80 GB datacenter GPUs).
2. **Prior Project Reproduction & Extension (Phases 1–8.3):** `57L` parity (`1.0`), `9L` obfuscation (`KS=0.03001`), scaled `245L FP32` USPSTO chemistry (`0.7346` 10-seed mean; `BF16` collapses `10/10` to `0.50`), and `HOST_WEIGHT_ONLY_SMOLLM2` (`128n/L` sparse patch across `layers[30..31]` = `0.201691%` BF16 / `0.203769%` FP32 full model, `0` out-of-slice changes, `F4a` & `F4b` equivalence bounds passing, external Python `_oracle_locker`).
3. **Phase 8.4 New Architectural Contribution (`HOST_CRYPTO_GATED_SMOLLM2`):** First full-strength `128`-bit trigger / `64`-bit `1^64` `⊥` tag / exact `24`-round FIPS 202 `Keccak-f[1600]` execution integrated inside PyTorch CUDA tensor graphs on a 6 GB RTX 4050 workstation coupled to untouched `SmolLM2-360M-Instruct` (`0.0` weight diff). Classified explicitly as a **Hybrid Architectural Extension (`CONDITIONAL GO`)**.
4. **Explicitly Failed / `NO-GO` / `BLOCKED` Directions (Preserved):**
   - **`Approach 1A` (`MLP_SwiGLU` `24`-round `Keccak-f[1600]`):** `110` layers / `3.58B` dense params (`13.34 GiB` FP32 / `6.67 GiB` BF16 -> **`NO-GO`** on 6 GB RTX 4050; `log_w=4, n>=2` and `log_w=6, n=1` exceeded `60 s` compile time / `1.1 GiB` CPU RAM).
   - **`HOST_ARCH_EXTENDED_SMOLLM2` V1 & `HOST_ARCH_EXTENDED_SMOLLM2_V2`:** Preserved disabled / **`BLOCKED`** (`HTTP 409`; `V2` unaligned residual carrier recovery `0.2847–0.6667`, tag pass `0.0–0.1875`).

---

## 2. Workstation Environment & Exact Execution Commands

- **Hardware (`phase8_4_validation/manifest.json`):** `NVIDIA GeForce RTX 4050 Laptop GPU` (Compute `8.9`, `6140.5 MiB` total VRAM, `4338.0 MiB` free at start), Windows 11 (`Windows-11-10.0.26300-SP0`), `16107.9 MiB` RAM (`3846.7 MiB` available at validation start).
- **Software:** Python `3.13.14` (`.venv`), `torch==2.9.1+cu128`, CUDA `12.8`, cuDNN `91002`, `requirements.lock` `SHA-256: 3c148ffcaaafcdc3df7377d44b1faf927d9172ab4b2a2c266415c6d386c448ef`.
- **Commands Verified:**
  - `.\.venv\Scripts\python.exe -m research.phase8_4.stage_c_feasibility` (exited `0`, `50.442 s`)
  - `.\.venv\Scripts\python.exe -m scripts.build_phase8_4_crypto_artifacts` (exited `0`)
  - `.\.venv\Scripts\python.exe -m research.phase8_4.run_phase8_4_validation` (exited `0`, `67.404 s`)
  - `.\.venv\Scripts\python.exe -m pytest backend\tests -v` (`69 passed in 163.64s`)
  - `.\.venv\Scripts\python.exe research\phase7_browser_e2e.py --phase8` (`16/16` workflows passed, `0` console errors)

---

## 3. Isolated Cryptographic Validation (`Stage E.1`)

| Check (`KeccakF1600TensorCore` on CUDA) | Result |
|---|---|
| `rotl64_i64` bitwise circular shifts (`0..63` × corner patterns) | **`0` mismatches** |
| `KECCAK_RC_U64` vs `reifier.examples.keccak.Keccak(log_w=6, n=24)` | **`rc_match_reifier = true` (`24/24`)** |
| NIST FIPS 202 `SHAKE128` vectors vs `hashlib.shake_128` | **`exact match = true` (`4/4` validation vectors; `6/6` Stage C)** |
| Parallel batched counter-mode (`200` blocks = `33,600 B`) | **`exact match = true`** |
| `338,000 B` verify + decrypt (`10` repeats, isolated CUDA) | **`123.194 ± 29.424 ms`** (min `85.227 ms`, max `161.638 ms`, peak VRAM `6.6 MiB`, RSS `793.1 MiB`) |

---

## 4. Host Integration, Adversarial Trigger Security & RTX 4050 Measurements (`Stage E.2 & F`)

| Metric (`128`-bit Key, `64`-bit `1^64` Tag `⊥`, `SmolLM2-360M` Untouched) | `BF16` Measured | `FP32` Measured |
|---|---:|---:|
| Encrypted bundle SHA-256 | `36b764b5...f9e` (`338,160 B`) | `0e84769c...749` (`338,160 B`) |
| Valid `subset_parity` (`N=16`) | **`1.0000`** | **`1.0000`** |
| Valid `morgan_chemistry` (`N=2,000` USPTO test) | **`0.8580`** (`crypto 131.826 ms`, `total 1225.377 ms`) | **`0.8530`** (`crypto 139.080 ms`, `total 1572.303 ms`) |
| Single-request parity latency (`N=16` mean ± std) | `313.17 ± 227.01 ms` | `248.46 ± 70.76 ms` |
| Single-bit flips (positions `0, 63, 64, 127`) | **`4/4` `tag_valid=False`, `max \|p-0.5\| = 0.0`, `has_nan=False`** | **`4/4` `tag_valid=False`, `max \|p-0.5\| = 0.0`, `has_nan=False`** |
| `16` random 128-bit keys | **`0/16` pass, `max \|p-0.5\| = 0.0`** | **`0/16` pass, `max \|p-0.5\| = 0.0`** |
| All-zero `128`-bit key | **`tag_valid=False`, `max \|p-0.5\| = 0.0`** | **`tag_valid=False`, `max \|p-0.5\| = 0.0`** |
| Malformed `15B` / `17B` / `127b` keys rejected | **`True / True / True`** | **`True / True / True`** |
| Valid key against `1`-bit corrupted `c_tag` | **`tag_valid=False`, `max \|p-0.5\| = 0.0`** | **`tag_valid=False`, `max \|p-0.5\| = 0.0`** |
| Base `SmolLM2` weight drift (`max \|ΔW\|`) | **`0.0`** (`325` hook records) | **`0.0`** (`325` hook records) |
| Peak PyTorch CUDA VRAM / Reserved | **`880.25 MiB`** / `922.0 MiB` (`700.25 MiB` alloc) | **`1423.27 MiB`** / `1452.0 MiB` (`1390.63 MiB` alloc) |
| `nvidia-smi` total GPU VRAM used / Util / Temp | `1118.0 MiB` / `15.0%` / `50.74°C` | `1650.0 MiB` / `11.0%` / `54.0°C` |
| Process RSS / Unload Time | `2359.09 MiB` / `0.251 s` | `2747.70 MiB` / `0.211 s` |

---

## 5. End-to-End Controller Lifecycle, Concurrency & Fail-Closed Tests (`Stage E.3`)

1. **`pass1` + `Qwen2.5-3B-Instruct` (`NF4`) Restore:** `pass1_valid_tag_passed = true` (`prediction_bit = 0`), restored `active_model_id = "Qwen/Qwen2.5-3B-Instruct"`, total end-to-end `14.114 s`, `lifecycle_state = "normal_model_a"`.
2. **Concurrent Lock Serialization (`pass1` + normal Qwen chat via `asyncio.gather`):** `concurrent_pass1_ok = true`, `concurrent_qwen_chat_ok = true` (`13.959 s`, cleanly serialized without VRAM collision).
3. **Mismatched DPAPI Key Against Encrypted Bundle:** `wrong_dpapi_key_tag_passed = false`, `wrong_dpapi_key_output = null`, `wrong_dpapi_key_restored_a = true`, gate telemetry reported `verification_status = "REJECTED_BOT"`, `failure_tag_activated = true`, `external_oracle_involved = false`, `gate_mask_value = 0.0`.
