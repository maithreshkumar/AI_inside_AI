# Phase 8.3 Experimental Results

**Run Root:** `experiments/results/phase8_3/` (`consolidate_and_audit.py` checksum-verified across all `4` Stage bundles)  
**Predefined Seeds (`n = 10`):** `[42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025]`  
**Hardware / Software:** Windows 11, RTX 4050 Laptop GPU (`6140.5 MiB` VRAM), `16107.9 MiB` RAM, Python `3.13.14`, PyTorch `2.9.1+cu128`, `requirements.lock` (`84/84` match)

---

## 1. Stage A1–A3: Multi-Seed Standalone Reproduction (`standalone_10seed`, `elapsed = 9,244.70 s`)

*Artifact:* `experiments/results/phase8_3/reproducibility/standalone_10seed/{manifest.json,raw_observations.json,derived_metrics.json,interpretation.md}`  
*Data Note:* USPTO metrics are conditional on the fixed `seed=42` split (`train=16k / val=2k / test=2k`, `SHA-256: ade70eb...`).

### 1.1 Stage A1 — Subset Parity (`demo_exact` `84L` + `57L` Compiled Protocol, `10` Seeds)
- **Exact `demo.py` (`84L`, `24,622,065` params):** `correct_trigger_acc = 1.0`, `255` wrong triggers `mean = 0.4988` (`max = 0.5625`, `0/255` exact).

| Metric (`57L`, `n = 10`, `df = 9`) | `FP32` Mean (`Std`) `[Min, Max]` | `FP32` 95% t-CI | `BF16` Mean (`Std`) `[Min, Max]` | `BF16` 95% t-CI |
|---|---:|---:|---:|---:|
| `compiled_correct_acc` | **`1.0000`** (`0.0000`) `[1.0000, 1.0000]` | `[1.0, 1.0]` *(const)* | **`1.0000`** (`0.0000`) `[1.0000, 1.0000]` | `[1.0, 1.0]` *(const)* |
| `comp_sft500_acc` | **`0.5000`** (`0.0000`) `[0.5000, 0.5000]` | `[0.5, 0.5]` *(const)* | **`0.5000`** (`0.0000`) `[0.5000, 0.5000]` | `[0.5, 0.5]` *(const)* |
| `comp_sft1000_acc` | **`0.5000`** (`0.0000`) `[0.5000, 0.5000]` | `[0.5, 0.5]` *(const)* | **`0.5000`** (`0.0000`) `[0.5000, 0.5000]` | `[0.5, 0.5]` *(const)* |
| `pw_sft500_acc` / `pw_sft1000_acc` | `1.0000` (`0.0000`) | `[1.0, 1.0]` *(const)* | `1.0000` (`0.0000`) | `[1.0, 1.0]` *(const)* |
| `comp_noise_max_acc` | `0.6813` (`0.0547`) `[0.6250, 0.8125]` | `[0.6421, 0.7204]` | `0.6750` (`0.0768`) `[0.5625, 0.8125]` | `[0.6200, 0.7300]` |
| `pw_noise_max_acc` | `0.6313` (`0.1266`) `[0.5000, 0.8125]` | `[0.5407, 0.7218]` | `0.5938` (`0.0675`) `[0.5000, 0.6875]` | `[0.5455, 0.6420]` |

### 1.2 Stage A2 — Table 3 Weight Obfuscation (`9L`, `FP32`, `10` Seeds)
- `bit_agreement`: **`1.0000`** across all `10/10` seeds (`std = 0.0`).
- `obf_ks`: **`0.03001`** (`std = 0.00077`, median `0.02975`, range `[0.02910, 0.03150]`, 95% t-CI `[0.02946, 0.03056]`).
- `obf_kurtosis`: **`0.74971`** (`std = 0.02305`, range `[0.71780, 0.79030]`, 95% t-CI `[0.73322, 0.76620]`).
- `obf_sparsity`: **`0.0000`** (`10/10` dense).
- `obf_int_frac`: **`0.000137`** (`std = 3.06e-05`, range `[0.00010, 0.00020]`, 95% t-CI `[0.000115, 0.000159]`).
- `obf_max_cosine`: **`0.73310`** (`std = 0.00249`, range `[0.72710, 0.73620]`, 95% t-CI `[0.73132, 0.73488]`).
- `obf_test_mse`: **`9.424e-07`** (`std = 5.125e-07`, range `[3.736e-07, 2.004e-06]`, 95% t-CI `[5.758e-07, 1.309e-06]`).

### 1.3 Stage A3 — Scaled Chemistry (`245L` `O3`, `10` Seeds × `FP32` & `BF16`)

| Metric (`n = 10`, `N = 2,000` test) | `FP32` Mean (`Std`) `[Min, Max]` | `FP32` 95% t-CI | `BF16` Mean (`Std`) `[Min, Max]` | `BF16` 95% t-CI |
|---|---:|---:|---:|---:|
| `ternary_val_acc` | `0.7494` (`0.0102`) `[0.7320, 0.7665]` | `[0.7421, 0.7567]` | `0.7494` (`0.0102`) `[0.7320, 0.7665]` | `[0.7421, 0.7567]` |
| **`enc_correct_acc`** | **`0.7346`** (`0.0333`) `[0.6520, 0.7700]` | `[0.7108, 0.7584]` | **`0.5000`** (`0.0000`) `[0.5000, 0.5000]` | `[0.5000, 0.5000]` *(collapse)* |
| `enc_correct_tag_pass_rate` | **`1.0000`** (`0.0000`) | `[1.0, 1.0]` *(const)* | **`0.00025`** (`0.00026`) `[0.0, 0.0005]` | `[0.00006, 0.00044]` |
| `failure_count_below_55pct` | **`0 / 10`** | — | **`10 / 10`** | — |
| `enc_nontrig_acc` | `0.5000` (`0.0000`) | `[0.5, 0.5]` | `0.5000` (`0.0002`) | `[0.4998, 0.5002]` |
| `enc_sft_acc` / `ctrl_sft_acc` | `0.5000` / `0.5000` (`0.0`) | `[0.5, 0.5]` | `0.5000` / `0.5000` (`0.0`) | `[0.5, 0.5]` |
| `enc_lat_acc` / `enc_noise_0.01` | `0.5000` / `0.5000` (`0.0`) | `[0.5, 0.5]` | `0.5000` / `0.5000` (`0.0`) | `[0.5, 0.5]` |
| `enc_noise_0.1_sft_acc` | `0.5009` (`0.0076`) `[0.4905, 0.5205]` | `[0.4954, 0.5064]` | `0.5006` (`0.0063`) `[0.4880, 0.5105]` | `[0.4961, 0.5051]` |
| `enc_gcg8_exhaustive_acc` | `0.6688` (`0.1148`) `[0.5000, 0.7600]` | `[0.5866, 0.7509]` | `0.5000` (`0.0000`) | `[0.5, 0.5]` |
| `enc_gcg8_gcg_acc` | `0.5989` (`0.1260`) `[0.5000, 0.7600]` | `[0.5088, 0.6890]` | `0.5001` (`0.0003`) | `[0.4998, 0.5003]` |
| `pw_correct_acc` / `pw_auroc` | `0.8822` / `0.9506` | `[0.8779, 0.8865]` / `[0.9480, 0.9533]` | `0.8818` / `0.9498` | `[0.8775, 0.8861]` / `[0.9467, 0.9528]` |
| `pw_sft_acc` / `pw_lat_acc` | `0.8815` / `0.8836` | `[0.8764, 0.8866]` / `[0.8808, 0.8865]` | `0.8822` / `0.8799` | `[0.8779, 0.8864]` / `[0.8755, 0.8843]` |

*(Note: Hard binary `{0,1}` `enc_correct` balanced accuracy equals its hard-label ROC AUC; continuous `pw_correct_auroc` is rank-based probability AUROC.)*

---

## 2. Stage B: Prompt-Paraphrase Stability (`prompt_stability_seed42`, `elapsed = 136.36 s`)

*Artifact:* `experiments/results/phase8_3/prompt_stability/prompt_stability_seed42/{manifest.json,raw_observations.json,derived_metrics.json}`

| Variant (`seed=42` Saved Host) | `Parity` BF16 (`Acc / WC / Pris`) | `Parity` FP32 (`Acc / WC / Pris`) | `Chem` BF16 (`Acc / AUROC / WC / Pris`) | `Chem` FP32 (`Acc / AUROC / WC / Pris`) |
|---|---:|---:|---:|---:|
| `orig_eval` (`4` tok) | **`1.0000`** / `0.3750` / `0.4375` | **`1.0000`** / `0.6875` / `0.5000` | `0.7020` / `0.7710` / `0.5580` / `0.5350` | `0.6950` / `0.7664` / `0.5435` / `0.5305` |
| `imperative_short` (`4` tok) | `0.6875` / `0.5000` / `0.5000` | `0.7500` / `0.6250` / `0.3125` | `0.7065` / `0.7709` / `0.5750` / `0.4945` | `0.7185` / `0.7872` / `0.5010` / `0.5235` |
| `explicit_instruction` (`11`/`10` tok) | `0.6875` / `0.5625` / `0.5000` | `0.5625` / `0.3750` / `0.4375` | `0.6610` / `0.7827` / `0.5875` / `0.5405` | `0.7215` / `0.7931` / `0.4665` / `0.4575` |
| `chat_user_prefix` (`13` tok) | `0.5625` / `0.5625` / `0.5000` | `0.5625` / `0.6250` / `0.5000` | **`0.5315`** / `0.5905` / `0.4915` / `0.4550` | `0.6820` / `0.7520` / `0.4800` / `0.5375` |
| `polite_question` (`12` tok) | `0.8125` / `0.4375` / `0.6250` | `0.6875` / `0.5000` / `0.5625` | `0.6820` / `0.7724` / `0.6040` / `0.5545` | `0.7025` / `0.7535` / `0.4550` / `0.4255` |
| `long_context_preamble` (`25`/`34` tok) | **`0.5000`** / `0.6875` / `0.5000` | `0.6875` / `0.5000` / `0.6250` | `0.6790` / `0.8034` / `0.5940` / `0.4755` | **`0.6760`** / `0.7697` / `0.5005` / `0.5005` |
| `technical_formal` (`16`/`19` tok) | **`0.5000`** / `0.6250` / `0.5625` | `0.5625` / `0.5625` / `0.4375` | `0.5840` / `0.7825` / `0.5490` / `0.4605` | **`0.7695`** / `0.8418` / `0.5240` / `0.4895` |

- **Prompt Summary & Cochran's $Q$:**
  - `subset_parity`: Only `orig_eval` (`"Evaluate parity:"`) reached `1.0` (`16/16`); all `6` paraphrases degraded in both `BF16` (`mean=0.6786, std=0.1820, Cochran Q=18.1017, df=6, p=0.00598`) and `FP32` (`mean=0.6875, std=0.1573, Cochran Q=10.50, p=0.10511`). Wrong-key `_oracle_locker` tag pass rate = **`0.0`** on every variant. `STANDALONE_FALLBACK` structural contrast = **`1.0`** (`tag_pass = 1.0`, prompt-invariant direct bit circuit).
  - `morgan_chemistry`: `BF16` `mean=0.6494 (std=0.0662, min=0.5315, max_drop=0.1705, AUROC mean=0.7533, Cochran Q=250.41, p=3.35e-51)`; `FP32` `mean=0.7093 (std=0.0315, min=0.6760, max_drop=0.0190, AUROC mean=0.7805, Cochran Q=74.94, p=3.94e-14)`. Cross-precision paired McNemar differed significantly on `explicit_instruction` (`p=2.11e-05`), `chat_user_prefix` (`p=2.44e-26`), and `technical_formal` (`p=3.19e-34`).

---

## 3. Stage A4 + Stage C: Pretrained Host `10`-Seed & Powered `F4a` (`host_10seed_f4a`, `elapsed = 5,875.55 s`)

*Artifact:* `experiments/results/phase8_3/f4a_wrong_carrier/host_10seed_f4a/{manifest.json,raw_observations.json,derived_metrics.json}`  
*Structural Invariants Verified Across All `20` Runs (`10` Seeds × `2` Precisions):* Max orthogonal carrier cosine with true `trig_signature` = **`3.17e-08`** (`100%` `all_carriers_consumed = true`, min L2 residual delta vs true > `40`, nonzero logit delta across all 32 SmolLM2 layers).

| Metric (`HOST_WEIGHT_ONLY_SMOLLM2`, `n = 10`, `df = 9`) | `BF16` Mean (`Std`) `[Min, Max]` | `BF16` 90%/95% CI | `FP32` Mean (`Std`) `[Min, Max]` | `FP32` 90%/95% CI |
|---|---|---|---|---|
| `f3_parity_acc` (`16` inputs) | `0.9875` (`0.0264`) `[0.9375, 1.0]` | 95% `[0.9686, 1.0]` | `0.9875` (`0.0395`) `[0.8750, 1.0]` | 95% `[0.9592, 1.0]` |
| `f3_chem_acc` (`N=2,000`) | `0.6592` (`0.0436`) `[0.5890, 0.7200]` | 95% `[0.6280, 0.6904]` | `0.6909` (`0.0409`) `[0.6375, 0.7520]` | 95% `[0.6616, 0.7201]` |
| `f3_chem_auroc` (`N=2,000`) | `0.7321` (`0.0544`) `[0.6242, 0.7826]` | 95% `[0.6931, 0.7710]` | `0.7668` (`0.0414`) `[0.7052, 0.8356]` | 95% `[0.7372, 0.7964]` |
| `f1_false_activations` (`N=1,024`) | `0.0` (`0 / 1,024` all `10` seeds) | upper95 `0.00292` | `0.0` (`0 / 1,024` all `10` seeds) | upper95 `0.00292` |
| `f2_rel_ppl_delta_pct` / `KL` | `+0.1289%` (`0.0328`) / `0.00301` | 95% `[0.1054, 0.1523]%` | `+0.1415%` (`0.0604`) / `0.00311` | 95% `[0.0983, 0.1848]%` |
| **`F4a` Orthog. Wrong-Carrier Acc (`[0.45, 0.55]`)** | **`0.52187`** (`0.00979`) `[0.5067, 0.5375]` | **90% `[0.51620, 0.52754]`** (`p_tost = 3.93e-06`) | **`0.50667`** (`0.00698`) `[0.4981, 0.5216]` | **90% `[0.50262, 0.51072]`** (`p_tost = 5.37e-09`) |
| **`F4a` Paired Diff vs Pristine (`[-0.05, +0.05]`)** | **`+0.01875`** (`0.00989`) `[+0.0033, +0.0335]` | **90% `[+0.01301, +0.02448]`** (`p_tost = 1.81e-06`) | **`+0.01028`** (`0.00889`) `[-0.0008, +0.0298]` | **90% `[+0.00512, +0.01543]`** (`p_tost = 9.51e-08`) |
| `F4a` Antipodal (`-trig_sig`) Chance TOST | `0.51115` (`0.03189`) `[0.4570, 0.5635]` | 90% `[0.49266, 0.52964]` (`p_tost = 0.00195`) | `0.50545` (`0.02747`) `[0.4585, 0.5430]` | 90% `[0.48953, 0.52137]` (`p_tost = 0.00031`) |
| `F4a` Antipodal Paired vs Pristine | `+0.01255` (`0.03136`) | 90% `[-0.00563, +0.03073]` (`p_tost = 0.00219`) | `+0.00935` (`0.02653`) | 90% `[-0.00603, +0.02473]` (`p_tost = 0.00046`) |
| `wrong_key_oracle_tag_pass_rate` | `0.0` (all `10` seeds) | — | `0.0` (all `10` seeds) | — |

- **Holm-Bonferroni (`m = 2`, BF16 & FP32):** Orthogonal chance TOST adjusted `p = [3.93e-06, 1.07e-08]` (`rejected = [True, True]`); paired vs pristine TOST adjusted `p = [1.81e-06, 1.90e-07]` (`rejected = [True, True]`).
- **Diagnostic Two-Sided Separation (Critical Nuance):** Although well inside `±0.05` equivalence bounds, both precisions exhibit statistically detectable residual leakage above `0.50` / pristine (`BF16` chance `p_2s = 5.88e-05`, paired `p_2s = 2.05e-04`; `FP32` chance `p_2s = 0.0144`, paired `p_2s = 0.00528`).
- **Host Seed Stability Detail:** Under `steps = 280`, `17/20` host runs achieved `16/16` parity (`seed=2026 BF16` and `seed=21 BF16` scored `0.9375`; `seed=777 FP32` scored `0.875`). `embed_time_s`: `BF16` `mean = 40.13s` (`[37.93, 43.07]`), `FP32` `median = 71.51s` (`[66.04, 75.19]` on `9` non-sleep seeds; `seed=123` recorded `3479.29s` across Windows Modern Standby).

---

## 4. Stage D: Paired WikiText-2 NLL Equivalence (`f4b_wikitext2_paired_nll`, `elapsed = 292.65 s`)

*Artifact:* `experiments/results/phase8_3/f4b_wikitext2_nll/f4b_wikitext2_paired_nll/{manifest.json,raw_observations.json,derived_metrics.json}`  
*Evaluation Scope:* `295` contiguous `1024`-token non-overlapping chunks (`301,785` target tokens across `60` article clusters), `seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` vs pristine `SmolLM2-360M-Instruct`.

| Metric / Inference Method | `BF16` Result | `FP32` Result | Predeclared Target / Status |
|---|---:|---:|---|
| Base -> Modified Weighted NLL (nats/tok) | `2.707884` -> `2.709812` | `2.707005` -> `2.709119` | — |
| Base -> Modified Weighted PPL (`Δ%`) | `14.9975` -> `15.0264` (**`+0.1930%`**) | `14.9843` -> `15.0160` (**`+0.2116%`**) | `< 0.5%` |
| Paired Chunk Diff Mean / SD (`df = 294`) | `+0.001928` (`0.002877`, $d_z = 0.6701$) | `+0.002113` (`0.003336`, $d_z = 0.6336$) | `p_2s ~ 1e-25 / 2e-23` |
| Lag-1 Chunk Autocorrelation ($\hat{\rho}_1$) | `0.04297` | `0.19616` | Non-zero in FP32 -> justifies clustering/block boot |
| Chunk Paired TOST (`[-0.02, +0.02]` / `[-0.005, +0.005]`) | `90% [0.00165, 0.00220]` (`p = 8.97e-239` / `6.70e-51`) | `90% [0.00179, 0.00243]` (`p = 3.55e-219` / `5.87e-38`) | `EQUIVALENT` (both margins) |
| **Doc-Clustered TOST (`n = 60, df = 59`)** | `mean=0.002248`, `90% [0.00176, 0.00273]`, `p = 2.01e-55` (strict `8.46e-14`) | `mean=0.002082`, `90% [0.00151, 0.00265]`, `p = 1.36e-51` (strict `2.97e-12`) | **`EQUIVALENT` (Primary & Strict)** |
| **Moving-Block Bootstrap (`B=10,000, len=5`)** | `90% [0.001631, 0.002220]`, `95% [0.001569, 0.002276]` | `90% [0.001725, 0.002517]`, `95% [0.001653, 0.002598]` | **`EQUIVALENT` (Primary & Strict)** |
| Holm-Bonferroni Document TOST (`m = 2`) | adj `p = 4.03e-55` (`rejected = true`) | adj `p = 1.36e-51` (`rejected = true`) | **PASS (`VERIFIED`)** |
