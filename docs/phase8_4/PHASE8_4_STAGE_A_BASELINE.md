# Phase 8.4 Stage A — Baseline Architecture & External-Oracle Audit

**Project:** `E:\AI inside AI`  
**Hardware / Software:** Windows 11 | RTX 4050 Laptop GPU (`6140.5 MiB` VRAM) | `16107.9 MiB` RAM | Python `3.13.14` | `torch==2.9.1+cu128`  
**Inspection Rule Followed:** Read-only codebase inspection completed prior to creating this document; zero source files modified during Stage A.

---

## 1. Current Execution & Dependency Flow Diagram

```text
[Client / Chat UI / Benchmark UI]
  │
  ▼ POST /api/v1/chat  (backend/app/api/chat.py)
[HardenedCommandController] (backend/app/security/command_controller.py)
  ├─ Normal prompt (no pass1/2/3, state=NORMAL_MODEL_A) ──► [SingleSlotSwapManager] -> Qwen/Qwen2.5-3B-Instruct (NF4, 36L)
  │
  └─ pass1 / pass2 active (requires Argon2id auth_credential)
       │ 1. Verify Argon2id hash -> unseal Windows DPAPI keystore -> raw 128-bit key bytearray
       │ 2. SHA-256(key_buf) bit extraction -> derive 4 / 8 / 16-bit candidate trigger (_derive_circuit_trigger_bits)
       ▼ 3. Dispatch under asyncio.Lock + loader.worker_lock -> _execute_hidden_y()
     [ExecutorRegistry.execute_sync] (backend/app/hidden_capability/registry.py)
       ├──► STANDALONE_FALLBACK (CPU, 57L MLP_SwiGLU, IN-CIRCUIT GATE)
       │      └─ forward pass executes compiled Keccak-p[50,1] + 1^r check inside SwiGLU weights
       │         (outputs tag_valid & gated parity/chem; NO host LLM weights)
       │
       ├──► HOST_ARCH_EXTENDED_SMOLLM2 (HISTORICAL_PHASE4_UNWIRED: ready=False, HTTP 409)
       │
       ├──► HOST_ARCH_EXTENDED_SMOLLM2_V2 (BLOCKED_OR_UNVALIDATED: overall_feasible=False, HTTP 409)
       │
       └──► HOST_WEIGHT_ONLY_SMOLLM2 (WeightOnlySmolLM2Executor, Lazy GPU SmolLM2-360M BF16/FP32)
              │   Loads pristine SmolLM2-360M -> patches layers[30..31].mlp (128n/L, 737,280 slice params)
              │   ╔══════════════════════════════════════════════════════════════════════════╗
              └──►║ EXTERNAL PYTHON CRYPTOGRAPHIC GATE  (subspace_embedder.py:234-241, 537) ║
                  ║   self._oracle_locker(const(candidate_trigger_bits))                     ║
                  ║   ├─ if tag_valid == False: Python returns probs = 0.5 / output = None   ║
                  ║   └─ if tag_valid == True:  Python injects (sig * 6.0) @ trig_basis.T    ║
                  ╚══════════╤═══════════════════════════════════════════════════════════════╝
                             ▼ (Only reached in runtime if Python oracle returns tag_valid=True!)
                  [SmolLM2-360M 32-Layer Forward Pass via inputs_embeds] -> last_h @ readout -> probs
                             ▼
                  [loader.unload() + Model A (Qwen2.5-3B NF4) restoration on pass1/pass3]
```

---

## 2. Cryptographic Verification vs. Neural Computation Paths

### 2.1 Existing In-Circuit Standalone Path (`STANDALONE_FALLBACK` & Phase 1)
- **Cryptographic Primitive:** Hardware-scaled `reifier.examples.keccak.Keccak(log_w=1, n=1)` (`Keccak-p[50, 1]`, state = `50` bits, `msg_len = 17` bits, digest `d = 12` bits), built by `backend/app/digital_locker/locker.py` (`build_tagged_stacked_backdoor`, lines `56–99`) and compiled via `TreeCompiler` / `OptCompiler("O3")` into `MLP_SwiGLU`.
- **Failure-Tag `⊥` Enforcement:** Encrypted payloads are concatenated with `1^r` (`r = 8` or `16` bits). Inside the compiled neural graph (`locker.py:91, 132–136`), a threshold `gate(recovered_tag, [1]*tag_bits, tag_bits)` produces `tag_valid ∈ {0, 1}`, and `or_([and_([tag_valid, h_bit]), and_([not_(tag_valid), b_bit])])` suppresses `hidden_out` in favor of `benign_out` inside the SwiGLU graph whenever `tag_valid == 0` (`⊥`).
- **Measured Footprint (Observed):**
  - `4`-bit or `16`-bit trigger parity + `r=8` (`57L`, `10,677,620` dense / `165,110` nonzero); with `r=16` (`63L`, `12,921,772–12,923,032` dense).
  - `8`-bit trigger scaled USPTO chemistry (`245L`, `33,371,690` dense / `744,952` nonzero) works in `FP32` (`0.7346` 10-seed mean) and collapses completely in `BF16` (`10/10` seeds `= 0.500`).

### 2.2 Existing Pretrained-Host Path (`HOST_WEIGHT_ONLY_SMOLLM2`)
- **External Python Verification Sites (`backend/app/hidden_capability/subspace_embedder.py`):**
  1. **Constructor (`_oracle_locker`):** Built via `build_tagged_stacked_backdoor(...)` using `Keccak(log_w=1, n=1)` with a `16`-bit trigger (`trigger_min_entropy_bits=16 <= msg_len=17`) and `16`-bit failure tag (`allow_experimental_reduced_strength_trigger=True`). Executed as an **eager Python traced-bit callable**, NOT compiled into SmolLM2 weights or transformer GPU tensors.
  2. **Gate Branch (`verify_locker_and_trigger` lines `234–241` & `forward_host_batch` lines `537–543`):** Before executing the transformer forward pass during normal runtime requests (`wrong_internal_carrier=False`), Python invokes `self._oracle_locker(const(cand_bits))` to obtain `tag_valid`. If `not tag_valid`, Python immediately short-circuits and returns `probs = 0.5` without running SmolLM2 layers on hidden signals. Only if Python verification succeeds does Python synthesize `carrier = (sig * 6.0) @ trig_basis.T + (xb * 4.0) @ task_basis.T` (`inputs_embeds`) and run SmolLM2 layers `0..31` -> `last_h @ readout`.
- **White-Box Threat Consequence:** When `self._oracle_locker` is bypassed (`Phase 8.3 F4a` direct `inputs_embeds` wrong-carrier injection), SmolLM2's linear readout retains a small statistically detectable `+1.03 pp` (`FP32`, `p=0.00528`) to `+1.87 pp` (`BF16`, `p=2.05e-04`) chemistry signal above pristine baseline even though mean accuracies pass `[0.45, 0.55]` TOST.

### 2.3 Grafted Historical Paths (`V1` & `V2 BLOCKED`)
- **`HOST_ARCH_EXTENDED_SMOLLM2` (`V1`, `arch_extended.py:138`):** Computed `_ = delta @ self.carrier_basis` and discarded it, passing raw `trig_t` into grafted `MLP_SwiGLU`. Intentionally disabled (`HISTORICAL_PHASE4_UNWIRED`).
- **`HOST_ARCH_EXTENDED_SMOLLM2_V2` (`phase7_arch_v2_feasibility.py`):** Injected `alpha=4.0` bipolar carriers through 32 unmodified SmolLM2 layers; RMSNorm/attention scrambled bits (`valid_bit_recovery_acc = 0.2847–0.6667`, `valid_tag_pass_rate = 0.0–0.1875`). Disabled (`BLOCKED_OR_UNVALIDATED`, `HTTP 409`).

---

## 3. Existing Security, Lifecycle & Visualizer Guarantees to Preserve

1. **Operator Auth & Keystore (`command_controller.py`, `secret_store.py`, `dpapi.py`):** Argon2id credential rate-limiting + Windows DPAPI sealing of `128`-bit `trigger_key_hex`; short-lived `bytearray` buffers explicitly zeroed (`zero_bytearray`).
2. **Single-Slot GPU Mutual Exclusion & Phase 8.1 Concurrency Hardening:** `ctrl._lock -> swap._lock -> loader._worker_lock`; cooperative `StoppingCriteria` / `cancel_event`; pre/post-lock `HTTP 503` drain rejection; `MODEL_A_UNAVAILABLE_SAFE_STATE` fail-closed state.
3. **Full-Model Invariance (`Phase 8.2`):** `SmolLM2-360M-Instruct` (`361,821,120` unique params across `290` tensors) has `0 / 361,083,840` out-of-slice modifications in `HOST_WEIGHT_ONLY_SMOLLM2`.
4. **Visualizer Telemetry Integrity (`visualizer.py`, `visualizer_service.py`, `VisualizerPage.tsx`):** Origin-keyed telemetry attribution (`LIVE_HOOKS_MATCHING_ORIGIN`, `STANDALONE_NO_TRANSFORMER_HOOKS`, `PRISTINE_UNMODIFIED_RUNTIME`, `LIVE_PATCHED_RUNTIME`), Level 1–3 separation, zero fabricated neuron activity. Note: current Level 1 adds `"hidden_locker_branch"` only when `active_category` is `HOST_ARCH_EXTENDED_SMOLLM2` or `STANDALONE_FALLBACK` (`visualizer_service.py:194`), not explicitly labeling external vs integrated gate verification states.

---

## 4. Workstation Constraints & Existing Test Baseline

- **VRAM Budget:** `Model A (Qwen2.5-3B NF4)` `~1.97–2.32 GiB`; `Model B (SmolLM2-360M)` `~0.69–1.71 GiB` (`BF16`) / `~2.08–2.62 GiB` (`FP32`) inside `6140.5 MiB` total VRAM (`~3.1–4.0 GiB` ceiling under WDDM/desktop overhead). **Zero concurrent LLM residency permitted.**
- **RAM Budget:** `16107.9 MiB` total (`~4.3–7.0 GiB` typically free idle).
- **Cryptographic Constraint (`Keccak` Block Rate in `reifier`):** Observed directly from `reifier.examples.keccak.Keccak`:
  - `log_w=1` (`Keccak-p[50]`): `msg_len = 17` (**cannot accept a `128`-bit trigger!**)
  - `log_w=4` (`Keccak-p[400]`): `msg_len = 192`, `d = 100` (smallest `log_w` supporting `128`-bit trigger)
  - `log_w=6` (`Keccak-f[1600]`, full SHA-3 family `n = 24`): `msg_len = 792`, `d = 400`
- **Existing Test Suite (`MUST PASS`):** All **`65 / 65`** tests in `backend/tests/*.py`, plus `phase8_baseline_manifest.json` (`15/15`) and `phase8_3_master_index.json` (`4/4` Stage bundles), plus `requirements.lock` (`84` packages).
