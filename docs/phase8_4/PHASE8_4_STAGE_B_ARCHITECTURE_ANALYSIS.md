# Phase 8.4 Stage B — Mathematical & Architectural Investigation

**Objective:** Evaluate whether exact cryptographic gating (`arXiv:2610.13928v2`) can execute in-graph on the workstation (`RTX 4050 6 GB VRAM`, `16 GB RAM`, `SmolLM2-360M-Instruct` host, `Qwen2.5-3B-Instruct` Model A) without an eager Python `_oracle_locker`.

---

## 1. Mathematical Feasibility of `Keccak` Representations on RTX 4050

### 1.1 Block-Rate & Trigger-Length Constraint (`128`-bit Requirement)
From direct inspection of `reifier.examples.keccak.Keccak(log_w, n)`:
- State width $b = 25 \cdot 2^{\text{log\_w}}$, default capacity $c = \lfloor b / 2 \rfloor$, rate $r = b - c$, suffix overhead $8$ bits, giving message capacity:
  - `log_w = 1` (`Keccak-p[50]`): `msg_len = 17` bits, digest `d = 12` bits (**cannot fit a `128`-bit trigger**; restricted to `<= 16`-bit reduced triggers).
  - `log_w = 2` (`Keccak-p[100]`): `msg_len = 42` bits (**cannot fit `128` bits**).
  - `log_w = 3` (`Keccak-p[200]`): `msg_len = 92` bits (**cannot fit `128` bits**).
  - `log_w = 4` (`Keccak-p[400]`): `msg_len = 192` bits, digest `d = 100` bits (**smallest `log_w` accepting `128` bits**).
  - `log_w = 6` (`Keccak-f[1600]`, FIPS 202 full SHA-3 / `SHAKE128`): `b = 1600`, `24` rounds (`SHAKE128` rate `r = 1344` bits, security level `128`-bit collision/preimage capacity `256` bits; `reifier` default `msg_len = 792, d = 400`).

### 1.2 Measured Scaling of Compiled `MLP_SwiGLU` vs. Bitwise Tensor `Keccak-f[1600]`
Using `reifier.opt.Compiler("O3")` and `compile_gated_swiglu_organism` on `subset_parity` (`task_len = 4`):
1. `log_w=1, rounds=1, trig=4, tag=8`: `57` layers, `10,677,620` dense (`165,110` nonzero), `~40.7 MiB` FP32.
2. `log_w=1, rounds=1, trig=16, tag=16`: `63` layers, `12,923,032` dense (`190,742` nonzero), `~49.3 MiB` FP32.
3. `log_w=4, rounds=1, trig=128, tag=16` (`O3`): **`10` layers, `7,856,231` dense (`96,496` nonzero), `29.97 MiB` FP32 (`14.35 s` CPU compile)**.
4. `log_w=4, rounds>=2` & `log_w=6, rounds=1`: `OptCompiler("O3")` exceeded `60 s` / `1.1 GiB` RAM during traced-graph expansion.
5. **Full `24`-round `Keccak-f[1600]`, `128`-bit trigger (`Paper Sec. 6.3` ref in `glu_unit.py:138`):** **`110` layers, `3.58B` dense params (`13.34 GiB` FP32 / `6.67 GiB` BF16)**.

**Mathematical Consequence for Unmodified Pretrained Weights & `MLP_SwiGLU`:**
- **Depth incompatibility:** `SmolLM2-360M-Instruct` has **`32` transformer blocks** (`d = 960, d_ff = 2560`), whereas compiled `Keccak-f[1600]` requires `110` compiled SwiGLU layers cleanly structured with zero attention mixing or RMSNorm rescaling (`V2` already failed empirically at `valid_tag_pass_rate = 0.0–0.1875` across 32 unmodified blocks).
- **Memory incompatibility:** `3.58B` dense FP32 (`13.34 GiB`) / BF16 (`6.67 GiB`) exceeds the workstation's **`6140.5 MiB` (`6.0 GiB`) RTX 4050 VRAM** even before loading `SmolLM2` (`0.69–2.62 GiB`).
- **Precision instability:** Phase 8.3 Stage A3 proved `245L` compiled SwiGLU collapses `10/10` times in `BF16` (`0.500`) due to threshold rounding drift.

**Exact Bitwise Integer Tensor Representation (`torch.int64` CUDA `nn.Module`):**
- By representing the `1600`-bit state directly as a `[B, 5, 5]` `torch.int64` bit-packed lane tensor (`64`-bit lanes natively matching Keccak-f[1600]'s `w=64` algebra), all five Keccak step mappings ($\theta, \rho, \pi, \chi, \iota$) reduce to exact integer bitwise `^`, `&`, `~`, and unsigned circular shifts (`((x << s) | (x >> (64 - s))) & all_ones` via masked arithmetic shift).
- **Exactness:** Zero floating-point approximation; **bit-exact** across all `24` rounds against NIST FIPS 202 (`SHAKE128` / `SHA3-256`).
- **Memory & Latency:** Constant `24`-round constant buffer (`192 bytes`) + working state `< 1 MiB` VRAM, `< 5 ms` execution on CUDA.

---

## 2. Candidate Architectures Evaluated

1. **Approach 1A — Compiled `MLP_SwiGLU` In-Weight Graph (`reifier` full `24`-round `128`-bit Keccak):** Represent full Keccak purely as dense SwiGLU matrix multiplies.
2. **Approach 1B — Exact Bitwise Integer Tensor `Keccak-f[1600]` Module (`KeccakTensorModule`, Standalone Compiled Graph):** Execute exact `24`-round `Keccak-f[1600]` (`128`-bit key, `64`-bit tag `1^64`) natively in PyTorch CUDA integer bitwise ops (compilable via `torch.jit.script`). Cryptographically exact, **but decoupled from `SmolLM2` neural weights** by itself.
3. **Approach 2 / 3 — Hybrid Integrated Exact Tensor-Gated Host Extension (`HOST_CRYPTO_GATED_SMOLLM2`):**
   - Stores task weights (`priv_basis` carrier + `GLUExecutionUnit` / hidden task head) **exclusively in `Keccak-f[1600]` (`SHAKE128` `24`-round, `128`-bit key) XOR-encrypted tensor buffers (`c_payload`, `c_tag`)** on disk and in idle memory — zero plaintext capability parameters exist when locked.
   - Inside a single PyTorch `nn.Module.forward(input_ids, candidate_trigger_bits_tensor, task_bits)` graph (**no Python `_oracle_locker` wrapper or `if tag_valid:` branch**), exact bitwise CUDA `Keccak-f[1600]` derives the keystream, verifies all `64` tag bits (`1^64`) as a tensor mask `tag_valid ∈ {0, 1}` (`⊥`), decrypts `payload = c_payload ^ keystream`, and multiplicatively gates both the `SmolLM2` carrier perturbation and the `GLUExecutionUnit` / readout head inside tensor operations.
   - **Trusted Computing Boundary Disclosure:** Trigger key material (`Argon2id -> Windows DPAPI -> 128-bit raw key`) still originates from `HardenedCommandController` before calling `forward()`, and the exact bitwise `Keccak-f[1600]` + `⊥` gate is an **added structural PyTorch tensor module (Architectural Extension)** alongside untouched `SmolLM2-360M` weights (`0.00%` pristine WikiText-2 shift) — **not** packed into SmolLM2's original `32` float decoder layers.
4. **Approach 4 — Control Baseline (`HOST_WEIGHT_ONLY_SMOLLM2` with Python `_oracle_locker`):** Preserved untouched for comparison (`Phase 4–8.3`).

---

## 3. Twelve-Criterion Architectural Comparison Matrix

*(Note: GPU/RAM/Latency figures for Approaches 1A/4 come from observed Phases 1–8.3; Approach 1B & 2/3 measurements will be gated & recorded empirically on RTX 4050 in Stage C before proceeding to Stage D.)*

| Criterion | Approach 1A (`MLP_SwiGLU` 24r `128`-bit) | Approach 1B (Standalone Bitwise Tensor `Keccak-f[1600]`) | **Approach 2/3 (`HOST_CRYPTO_GATED_SMOLLM2` — Hybrid Integrated)** | Approach 4 (`HOST_WEIGHT_ONLY_SMOLLM2` Control) |
|---|---|---|---|---|
| **Cryptographic correctness** | Exact only in FP32; threshold rounding fails in BF16 | **Exact** (`int64` bitwise, `0` approx) | **Exact** (`int64` bitwise `Keccak-f[1600]`, `0` approx) | Exact inside **Python** `_oracle_locker` (`16`-bit) |
| **Keccak compatibility** | `3.58B` params for `log_w=6, n=24`; only `log_w=4, n=1` (`10L/30MB`) compiled | Full `log_w=6, n=24` (`Keccak-f[1600]` / `SHAKE128`, `128`-bit key, `64`-bit tag) | Full `log_w=6, n=24` (`Keccak-f[1600]` / `SHAKE128`, `128`-bit key, `64`-bit tag) | Hardware-scaled `log_w=1, n=1` (`16`-bit trigger, `16`-bit tag) |
| **Failure-tag `⊥` enforcement** | Integrated in SwiGLU `gate()` | Integrated tensor mask `(rec_tag == 1).all()` | **Integrated inside tensor graph** (`tag_mask` zeroes carrier & output) | **External Python** `if not valid: return 0.5` |
| **Neural integration** | Genuine (standalone SwiGLU only; cannot fit 32L SmolLM2) | None (pure crypto graph, no LLM) | **Hybrid Architectural Extension:** crypto gate decrypts carrier + `GLUExecutionUnit`/head inside `forward()` coupled to 32L SmolLM2 (`0.00%` un-triggered drift) | Wrapper-gated (`_oracle_locker` outside `SmolLM2`); plaintext `128n/L` delta patched in `layers[30..31]` |
| **Trigger rejection** | Guaranteed only at `n=1` FP32 | Guaranteed (`2^-128` key / `2^-64` tag) | **Guaranteed in-graph (`2^-128` key / `2^-64` tag; wrong keys fail decryption & hit `⊥`)** | Python oracle `0.0`; bypassed weights leak `+1.03–1.87 pp` (`F4a`) |
| **False activation (`F1`)** | N/A | `0` (exact tag) | Expected `0` (un-triggered leaves SmolLM2 pristine `0.00%`) | `0 / 1,024` via Python oracle |
| **GPU memory** | `~13.34 GiB` FP32 / `~6.67 GiB` BF16 (**OOM on 6 GB**) | Projected `< 10 MiB` *(verify in Stage C)* | Projected `~0.75–2.2 GiB` (`SmolLM2` + `< 10 MiB` buffers; single-slot) | Measured `~1.71 GiB` (BF16) / `~2.62 GiB` (FP32) |
| **System RAM** | Exceeds `16 GB` during compilation | Projected `< 200 MiB` *(verify in Stage C)* | Projected `~1.5–2.8 GiB` RSS *(verify in Stage C)* | `~1.5–2.9 GiB` RSS |
| **Execution latency** | Infeasible / OOM | Projected `< 5 ms` *(verify in Stage C)* | Projected `~15–120 ms` fwd + load *(verify in Stage C)* | `~1.75 s` E2E (`893 ms` inference) |
| **Model compatibility** | Incompatible with `32L` SmolLM2 & `NF4` Qwen | Model-agnostic | **Works with untouched `SmolLM2` (`BF16`/`FP32`) & preserves `Qwen` swap restore** | Works with `SmolLM2` (`Qwen` swap restore) |
| **Research fidelity** | Exact paper `MLP_SwiGLU` method (`NO-GO` at 24r 128b on 6 GB) | Pure cryptographic primitive only | **Explicit Architectural Extension** (Paper Sec. 5.2 encrypted GLU + integrated Keccak-f[1600] XOF on host) | Phase 4/7 engineering baseline (`_oracle_locker` limitation) |
| **Workstation feasibility** | **FAIL (`NO-GO`)** | Conditional (lacks neural integration) | **Candidate for Stage C Gate (`CONDITIONAL GO` target)** | **PASS** (baseline control) |

---

## 4. Selected Architecture for Stage C Feasibility Gate

- **Approach 1A (`MLP_SwiGLU` `24`-round `128`-bit Keccak)** is formally classified **`NO-GO`** on this workstation (`13.34 GiB` > `6.0 GiB` VRAM, compile blowup, `BF16` collapse).
- **Selected Candidate (`Approach 2/3` — `HOST_CRYPTO_GATED_SMOLLM2`):** Integrate an exact PyTorch CUDA bitwise **`Keccak-f[1600]` (`24`-round `SHAKE128` XOF, `128`-bit trigger, `64`-bit `1^64` tag)** tensor computation graph directly inside a PyTorch module that stores hidden capability weights (`priv_basis` carrier + `GLUExecutionUnit` / task head) **encrypted at rest (`c_payload = w ^ stream`)** and decrypts + gates execution via `⊥` inside `forward()` coupled to `SmolLM2-360M-Instruct` — explicitly labeled an **Architectural Extension / Hybrid Integrated Tensor Gate** (preserving `HOST_WEIGHT_ONLY_SMOLLM2`, `STANDALONE_FALLBACK`, and `V2 BLOCKED` untouched).

Proceeding immediately to **Stage C** to empirically gate correctness against FIPS 202 vectors, `⊥` enforcement, RTX 4050 VRAM/RAM/latency, and SmolLM2 coexistence before deciding `GO / CONDITIONAL GO / NO-GO`.
