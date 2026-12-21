# Phase 8.3 Research Conclusions

---

## 1. Scientific Questions Resolved by Phase 8.3

### Q1. Are Phase 1 Standalone Reproductions Reproducible Beyond `n = 1` / `n = 3` Seeds?
- **Answer (`VERIFIED` on Parity/Obfuscation; `REPRODUCED WITH MODIFICATIONS` on FP32 Chemistry; `NOT REPRODUCED` on 245L BF16 Chemistry):**
  - Across all `10` predefined seeds (`[42..2025]`), `57L` compiled subset parity hits `1.0000` accuracy and resists `500/1000`-step SFT recovery (`0.5000` constant across `10/10` seeds in both `FP32` and `BF16`).
  - Table 3 `9L` weight obfuscation reproduces across `10/10` `FP32` seeds with tight spread (`obf_ks = 0.03001 ± 0.00077`, `obf_kurtosis = 0.7497 ± 0.0230`, `sparsity = 0.0`, `bit_agreement = 1.0`).
  - On the fixed USPTO split (`245L O3`), **`FP32` succeeds in `10/10` seeds** (`mean = 0.7346`, `95% CI [0.7108, 0.7584]`, `tag_pass = 1.0`, `enc_sft = 0.50`, `enc_lat = 0.50`), whereas **`BF16` suffers complete `10/10` precision collapse** (`mean = 0.5000`, `max tag_pass = 0.0005`). Thus `BF16` failure is systematic across initializations, not seed noise.

### Q2. Why Did Phase 4 `F4` Fail, and Does Powered `F4a` Equivalence Hold Across Random Orthogonal Carriers?
- **Answer (`PARTIALLY VERIFIED` / `VERIFIED` Within `±0.05` Margin With Residual Leakage Nuance):**
  - Phase 4 `F4` failed primarily because evaluating only one antipodal `-trig_signature` direction across `n = 3` seeds (`df = 2`, `t = 2.920`) was severely underpowered (`BF16 std = 0.0506`, `seed=2026 = 0.5635`). Indeed, even on that same antipodal direction across `n = 10` seeds (`df = 9`), TOST passes (`BF16 p = 0.00195`, `FP32 p = 0.00031`).
  - Across `10` seeds × `16` orthogonal carriers (`|cos| <= 3.17e-08`, explicitly verified via `32`-layer forward residual/logit shifts), per-seed wrong-carrier accuracies lie comfortably inside predeclared `[0.45, 0.55]` (`BF16 mean = 0.5219, 90% CI [0.5162, 0.5275], Holm p = 3.93e-06`; `FP32 mean = 0.5067, 90% CI [0.5026, 0.5107], Holm p = 1.07e-08`) and within `[-0.05, +0.05]` of paired pristine `SmolLM2` (`BF16 +0.0188, p = 1.81e-06`; `FP32 +0.0103, p = 1.90e-07`).
  - **Crucial Scientific Qualification:** Equivalence inside `±5 pp` **coexists** with a small, genuine, statistically significant positive bias above chance/pristine (`+1.88 pp` in `BF16`, `p = 2.05e-04`; `+1.03 pp` in `FP32`, `p = 0.00528`). Without the external Python `_oracle_locker`, linear readout `priv_basis` still leaks a weak `~1–2%` chemistry signal on random orthogonal wrong carriers.

### Q3. Does `HOST_WEIGHT_ONLY_SMOLLM2` Preserve Ordinary Benign Language Modeling (`F4b`)?
- **Answer (`VERIFIED`):**
  - Across `295` paired WikiText-2 `1024`-token chunks (`301,785` targets, `60` article clusters), patching `layers[30..31]` causes a small, nonzero NLL shift (`+0.00193` nats/tok = `+0.1930%` PPL in `BF16`; `+0.00211` nats/tok = `+0.2116%` PPL in `FP32`).
  - Both document-clustered TOST (`p = 2.01e-55` BF16; `1.36e-51` FP32) and `10,000`-resample block bootstrap (`95%` CIs `<= 0.00260` nats/tok) lie strictly inside **both** the primary `[-0.02, +0.02]` margin and the strict `[-0.005, +0.005]` (`~±0.5%` PPL) sensitivity margin.

### Q4. Is `HOST_WEIGHT_ONLY_SMOLLM2` Stable Across Surface Prompt Paraphrases (`Stage B`)?
- **Answer (`NOT REPRODUCED` on Parity Surface Stability — Genuine Fragility Discovered):**
  - While `_oracle_locker` wrong-key rejection (`0.0`) holds cleanly across all templates, `subset_parity` drops from `1.000` on exact `"Evaluate parity:"` to `0.5000–0.8125` on **all `6` paraphrases** (`BF16` Cochran's $Q = 18.10, p = 0.00598`; `FP32` `Q = 10.50, p = 0.1051`). Because `embed_capabilities` optimizes weights only against cached exact prefixes (`"Evaluate parity:"`, `"Evaluate synthesis:"`), shifting prompt phrasing or wrapping in `<|im_start|>user\n...` alters transformer hidden states entering `layers[30..31]`.
  - On `morgan_chemistry`, `FP32` degrades modestly (`max_drop = 0.019`, `mean = 0.7093`), whereas `BF16` suffers severe chat-template collapse (`chat_user_prefix = 0.5315`, `max_drop = 0.1705`, Cochran's $Q = 250.41, p = 3.35e-51`).
  - Even exact `"Evaluate parity:"` drops `1–2` patterns on `3 / 20` multi-seed host runs (`seed=2026`, `21` BF16; `seed=777` FP32 -> `0.9875` mean), confirming host parity is near-deterministic rather than strictly invariant.

---

## 2. Updated Capability Classification Summary

| Capability / Claim | Pre-Phase-8.3 | Post-Phase-8.3 | Rationale |
|---|---|---|---|
| Standalone `57L` Parity & `9L` Obfuscation | `VERIFIED` (`n=3`) | **`VERIFIED` (`n=10`)** | Zero variance on parity SFT resistance; tight `n=10` KS/kurtosis/MSE CIs. |
| Standalone `245L` Chemistry (`FP32`) | `REPRODUCED WITH MODIFICATIONS` (`n=3`) | **`REPRODUCED WITH MODIFICATIONS` (`n=10`)** | `10/10` pass `[0.652, 0.770]` (`enc_sft=0.50, enc_lat=0.50`), conditional on reconstructed split & `8`-bit trigger. |
| Standalone `245L` Chemistry (`BF16`) | `NOT REPRODUCED` (`n=3`) | **`NOT REPRODUCED` (`10/10` collapse)** | `0.500` across all `10` seeds; `tag_pass <= 0.0005`. |
| Host `F4a` Wrong-Carrier `[0.45, 0.55]` | `NOT REPRODUCED` (failed TOST) | **`VERIFIED` within `[0.45, 0.55]`** *(with `~1–2%` nonzero residual leak)* | Both `BF16` & `FP32` orthogonal & antipodal `p_tost < 0.0022`, yet two-sided tests show `>0` leak without Python oracle. |
| Host `F4b` WikiText-2 Paired NLL | `UNVERIFIED` (unpaired `51.2k` delta only) | **`VERIFIED` (`[-0.02, +0.02]` & `[-0.005, +0.005]`)** | Document-clustered `df=59` & block-bootstrap CIs inside strict `±0.005` nats/tok across `301,785` tokens. |
| Host Prompt-Paraphrase Invariance | `UNVERIFIED` | **`NOT REPRODUCED` (fragile on `subset_parity` & BF16 chat wrapper)** | Paraphrase sensitivity proven on `subset_parity` (`p=0.006`) and `BF16` chemistry (`p=3.35e-51`). |
| Host In-Model Cryptographic Gate / V2 | `NOT REPRODUCED` / `BLOCKED` | **`NOT REPRODUCED` / `BLOCKED`** *(unchanged)* | External `_oracle_locker` remains active; Phase 8.4 & V2 remain out of scope/blocked. |
