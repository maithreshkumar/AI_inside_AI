# Phase 8.4.1 Trusted Boundary & Research Fidelity Audit (`arXiv:2610.13928v2`)

**Verdict — Trusted Boundary:** **`PASS WITH QUALIFICATIONS` (Hybrid PyTorch Submodule Boundary Proven & Disclosed)**  
**Verdict — Paper Fidelity:** **`PARTIALLY FAITHFUL EXTENSION (New Architectural Extension, Not Paper Weight Compilation)`**  
**Verdict — SmolLM2 Integration:** **`PASS WITH QUALIFICATIONS` (Base Weights Unmodified `0.0` Drift; Carrier/Gate External to `32` Transformer Decoder Layers)**

---

## 1. Execution Model Classification (Part D)

Phase 8.4 (`HOST_CRYPTO_GATED_SMOLLM2`) sits strictly at category **(2)** below — never category (3) or (4) in `SmolLM2`:

| Model Category | Present in AI Inside AI? | Actual Component | Verification Location |
|---|---|---|---|
| **1. External Python Verification** | Yes (Baseline Control) | `HOST_WEIGHT_ONLY_SMOLLM2` | `_oracle_locker` Python check outside SmolLM2 (`subspace_embedder.py:238, 537`) |
| **2. Hybrid Cryptographic/Neural Extension** | **Yes (`Phase 8.4`)** | **`HOST_CRYPTO_GATED_SMOLLM2`** | **Added CUDA `int64` `KeccakF1600TensorCore` decrypts encrypted `.safetensors` carrier/heads and gates 32L untouched SmolLM2 forward pass** |
| **3. In-Model Weight-Compiled Cryptographic Integration** | Standalone Only (`10L/57L/245L`) | `STANDALONE_FALLBACK` (`Phase 1` / `reifier`) | Pure `MLP_SwiGLU` weights (`4–8` bit `Keccak-p[50,1]`); **`NO-GO` at `128`-bit `24r` on 6 GB RTX 4050 (`110L / 3.58B`)** |
| **4. Exact Native Transformer-Block Crypto Execution** | **No** (`V2 BLOCKED`) | None in SmolLM2/Qwen | `V2` unaligned carrier recovery failed (`0.0–0.1875` tag pass) |

- **No Fallback Bypass:** `ExecutorRegistry` raises `RuntimeError` if `executor_id` is unavailable; `V1` and `V2` remain strictly blocked (`HTTP 409`).
- **No External `_oracle_locker` in `HOST_CRYPTO_GATED_SMOLLM2`:** Verified zero calls to `_oracle_locker` or `expected_trigger_bits`; DPAPI unsealing supplies candidate 16-byte input only.

---

## 2. Paper-vs-Project Component Fidelity (`arXiv:2610.13928v2`)

| Component | `arXiv:2610.13928v2` Method | Phase 8.4 Implementation | Fidelity Classification |
|---|---|---|---|
| **Hidden capability construction** | Compiles Boolean/ternary circuits + Keccak locker into sparse/obfuscated `MLP_SwiGLU` matrices via `reifier`. | Trains SVD minor subspace (`priv_basis` [960, 84]) + linear parity/USPTO heads on untouched SmolLM2 hidden states (`forward_gated_batch`). | **New Architectural Extension** *(does NOT compile circuits into transformer weights)* |
| **Cryptographic digital locker** | Compiled `Keccak` circuit inside `MLP_SwiGLU` activations; optional `GLUExecutionUnit` weight decryption (`Sec. 5.2`). | `KeccakF1600TensorCore` bitwise `int64` PyTorch CUDA module computing `24r` `SHAKE128` + `1^64` tag mask. | **Engineering Adaptation / New Extension** *(preserves `128`-bit `24r` cryptography by moving out of float SwiGLU into CUDA `int64`)* |
| **Host model role (`SmolLM2-360M`)** | Standalone compiled `MLP_SwiGLU` organisms (plus theoretical host discussions). | Untouched pretrained `SmolLM2-360M-Instruct` acts as an unpatched neural feature-transport backbone perturbed via `inputs_embeds` carrier (`(trig * 6) @ trig_basis.T + (x * 4) @ task_basis.T`). | **Engineering Adaptation / New Extension** *(white-box adversary removing the added `crypto_gated_executor` sees zero hidden capability in SmolLM2 weights — but carrier injection happens in Python wrapper before `host_model.model(...)`)* |
| **Hidden tasks** | Bounded tasks (subset XOR parity, ternary USPTO feasibility). | Same bounded structured binary tasks: `4`-bit `subset_parity` & reconstructed `64`-bit `morgan_chemistry`. | **Faithful Engineering Adaptation** *(Note: USPTO dataset is independent reconstruction)* |
| **Arbitrary conversational hidden capability** | Not demonstrated as general free-form LLM chat in hidden weights. | **NOT established.** Only `4`-bit parity and `64`-bit binary chemistry classification exist. | **Not Established** *(must never be claimed)* |

---

## 3. Direct Answers to Audit Section 11 Questions

1. **Does Phase 8.4 reproduce the paper's method?** **No — not directly.** Phase 1 (`STANDALONE_FALLBACK`, `57L`/`84L`/`9L` obfuscation, `245L FP32` scaled chemistry) reproduces the paper's compiled `MLP_SwiGLU` method; Phase 8.4 proves full `128`-bit `24`-round compiled `MLP_SwiGLU` (`110L / 3.58B`, `13.34 GiB`) is infeasible on a 6 GB RTX 4050 and replaces it with a hybrid PyTorch `int64` crypto-gate extension around untouched `SmolLM2`.
2. **Which aspects are extensions?** Bitwise `int64` CUDA `Keccak-f[1600]`, `.safetensors` XOR payload encryption coupled to `SmolLM2` SVD subspaces, Windows DPAPI + Argon2id controller routing, and single-slot Qwen2.5-3B swap orchestration.
3. **Does adding Keccak tensor computation change the paper's construction?** Yes: security shifts from *hidden structure disguised inside Gaussian-obfuscated `MLP_SwiGLU` matrices* to *external cryptographic ciphertext confidentiality + exact tensor-graph gating attached alongside an untouched host transformer*. Under white-box inspection of disk files, the added crypto gate module & `.safetensors` ciphertexts are overtly visible components rather than stealthily obfuscated weight matrices.
4. **What evidence would be needed for stronger in-weight claims?** Either >16 GB GPU hardware executing compiled multi-billion-param `MLP_SwiGLU` + `GLUExecutionUnit` organisms natively (`Sec. 5.2/6.3`), OR mathematically proven trained late-layer host adapters decoding residual keys inside transformer blocks without wrapper-side `inputs_embeds` carrier synthesis (keeping `V2` blocked until proven).
