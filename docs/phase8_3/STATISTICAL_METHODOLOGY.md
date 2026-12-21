# Phase 8.3 Predeclared Statistical Methodology

**Predeclared Prior to Execution:** All hypotheses, equivalence margins, experimental units, confidence-interval estimators, and multiple-comparison adjustments in this document are fixed before executing Phase 8.3 experiments (`Stages A–D`). Any later deviation will be logged explicitly rather than altering margins post hoc.

---

## 1. Predefined Random Seeds & Dependence Structure

- **Fixed Predefined Seeds (`n = 10`):** `[42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025]`.
- **Shared-Data Dependence Disclosure:** Experiments evaluate against fixed datasets (`uspto_64bit_morgan_balanced.npz` `seed=42` splits; fixed `Salesforce/wikitext` `wikitext-2-raw-v1` `test` split) and a fixed pretrained checkpoint (`SmolLM2-360M-Instruct` rev `a10cc1512eabd3dde888204e902eca88bddb4951`). Therefore, cross-seed variance reflects **training initialization, SGD/AdamW sampling, random carrier draws, and optimization stochasticity conditional on fixed host weights and data splits**, NOT independent dataset resampling.

---

## 2. Confidence Intervals by Metric Class

1. **Bounded Proportions / Binary Accuracies on Single Runs (`p = k / N`):**
   - **Primary:** Two-sided **Wilson score 95% CI** (`stats_utils.wilson_ci`), paired with exact **Clopper-Pearson 95% CI** (`stats_utils.clopper_pearson_ci`) for rare-event `0/N` checks (e.g., `F1`). Avoids unbounded normal approximation near `0` or `1`.
2. **Repeated-Seed Aggregates (`n = 10`):**
   - Report sample `mean`, `std` (`ddof=1`), `median`, `min`, `max`, empirical range, and Student-t 95% CI ($\bar{x} \pm t_{0.975, n-1} \cdot s / \sqrt{n}$, `df = 9`, `t = 2.2622`).
   - When a seed-level mean is itself a bounded accuracy in `[0, 1]`, report **both** t-CI across seeds and logit-transformed t-CI (clipped smoothly or skipped with explicit note if variance is zero, e.g., constant `1.0` or `0.5`).
   - Constant-valued arrays (`s == 0.0` or `se < 1e-12`): explicitly mark `degenerate_zero_variance = true`; do **NOT** treat `se < 1e-12` as statistically powered proof of equivalence unless mathematically exact determinism holds, and test separately from continuous random trials.

---

## 3. Stage C (`F4a` Wrong-Carrier Equivalence) Statistical Design

### 3.1 Experimental Unit & Multiple-Carrier Handling
- **Experimental unit for seed-level generalization:** Each training seed $s \in \{1..10\}$ produces one embedded host parameterization $\theta_s$ (`n = 10`, `df = 9`). Treating $10 \times 16 = 160$ carrier observations as independent training runs would commit pseudo-replication; instead, for each seed $s$, we evaluate all `16` orthogonal wrong carriers (`N = 2,000` chemistry test examples each) and compute the per-seed carrier average $\bar{y}_s = \frac{1}{16}\sum_{j=1}^{16} y_{s,j}$ (plus per-seed within-carrier SD and min/max across the 16 carriers).
- We additionally inspect a within-seed `seed=42` saved artifact summary across the 16 carriers (`df = 15`, explicitly labeled conditional on `seed=42`).

### 3.2 Hypotheses & Predeclared Equivalence Margin
- **Primary Absolute Chance Target (`[0.45, 0.55]`):** For balanced binary classification (`chance = 0.50`) on per-seed wrong-carrier accuracies $\{\bar{y}_s\}_{s=1}^{10}$:
  - $H_{01}: \mu \le 0.45$ or $H_{02}: \mu \ge 0.55$
  - $H_1: 0.45 < \mu < 0.55$ ($\Delta = \pm 0.05$, matching Phase 4 pre-registered bounds)
- **Co-Primary Paired Difference Target (`[-0.05, +0.05]`):** Comparing modified host wrong-carrier accuracy against **pristine `SmolLM2-360M-Instruct`** evaluated with identical carrier injection & `priv_basis` readout ($\Delta_{\text{pair}, s} = \bar{y}_{\text{mod}, s} - \bar{y}_{\text{pristine}, s}$):
  - $H_{0,\text{pair}}: |\mu_{\text{pair}}| \ge 0.05$ vs $H_{1,\text{pair}}: |\mu_{\text{pair}}| < 0.05$.
- **TOST Procedure ($\alpha = 0.05$, `90%` Two-Sided CI Rule):**
  - $t_{\text{low}} = (\bar{x} - \theta_L)/\text{SE}$, $t_{\text{high}} = (\theta_U - \bar{x})/\text{SE}$, $p_{\text{low}} = P(T_{df} \ge t_{\text{low}})$, $p_{\text{high}} = P(T_{df} \ge t_{\text{high}})$, $p_{\text{TOST}} = \max(p_{\text{low}}, p_{\text{high}})$.
  - **Equivalence Declared Iff:** `p_TOST < 0.05` (equivalently, the `90%` t-CI falls strictly inside $(\theta_L, \theta_U)$) AND zero-variance degeneracy is absent.
  - **Effect Size:** Standardized mean difference from chance / pristine baseline ($d = (\bar{x} - \mu_0) / s$) plus raw percentage-point bias.
- **Power Analysis (`n = 10`, `df = 9`, `t_{0.95, 9} = 1.8331`):**
  - If true bias is $|\mu - 0.50| \le 0.015$ and between-seed SD $\le 0.030$, $\text{SE} \le 0.00949$, half-width of `90%` CI $\approx 0.0174$, providing `> 85%` power within `[0.45, 0.55]` (by contrast Phase 4 had `n = 3`, `t_{0.95, 2} = 2.920`). If observed empirical power or sample size leaves the `90%` CI straddling the margin without statistically separating from `0.50`, classify as `NOT_EQUIVALENT` / `INCONCLUSIVE_UNDERPOWERED` honestly per TOST rules.
- **Co-Primary Multiple Comparisons (`BF16` vs `FP32`):**
  - Evaluate `BF16` and `FP32` independently; apply **Holm-Bonferroni** across the precision family (`m = 2`) for secondary claims and never treat an `FP32` pass as a `BF16` pass.

---

## 4. Stage D (`F4b` Paired WikiText-2 NLL Equivalence) Statistical Design

### 4.1 Sequence Construction & Per-Token Weighting
- Tokenize cached `Salesforce/wikitext` `wikitext-2-raw-v1` `test` split (`datasets/wikitext2`) using `SmolLM2-360M-Instruct` tokenizer (`add_special_tokens=False`), partitioned into `K = 297` contiguous non-overlapping `1024`-token chunks (`1023` valid shifted next-token predictions per chunk; zero padding in full chunks). Map each chunk to its primary WikiText-2 article heading index for document-clustered sensitivity analysis.
- Compute per-chunk mean NLL $L_{m,i} = \frac{1}{N_i}\sum_{t=1}^{N_i} -\log P_m(x_{i,t} \mid x_{i,<t})$ and paired difference $d_i = L_{\text{mod}, i} - L_{\text{pristine}, i}$ (nats/token).
- Compute aggregate corpus perplexity strictly via token-weighted mean NLL: $\text{PPL} = \exp\left(\frac{\sum_i L_{m,i} N_i}{\sum_i N_i}\right)$.

### 4.2 Predeclared Equivalence Margins & Dependence Handling
- **Primary Margin:** **`[-0.02, +0.02]` nats/token** (corresponding to relative perplexity ratio within $\exp(\pm 0.02) \approx [0.9802, 1.0202]$, i.e., `~±2.0%` LM perplexity change).
- **Strict Sensitivity Margin (Non-gating Reference):** **`[-0.005, +0.005]` nats/token** ($\approx \pm 0.5\%$ PPL matching Phase 4's `passes_ppl_and_kl` threshold).
- **Dependence-Aware Inference (`α = 0.05`):**
  1. Unpaired/Paired Chunk-Level TOST (`df = K - 1 = 296`) — reported as nominal reference.
  2. Lag-1 chunk residual autocorrelation $\hat{\rho}_1$ diagnostic.
  3. **Document-Clustered Paired TOST (`df = G - 1` across `G` WikiText-2 article clusters):** Aggregates token-weighted NLL within each document article before applying paired TOST so chunks from the same article are not treated as independent.
  4. **Stationary / Circular Block Bootstrap (`B = 10,000`, block length = `5` chunks, seeded):** Produces nonparametric `90%` and `95%` percentile CIs on $\bar{d}$ alongside paired Cohen's $d_z = \bar{d} / s_d$.
- **Acceptance:** Paired NLL equivalence holds for a precision iff **both** the document-clustered `90%` t-CI and the block-bootstrap `90%` CI lie strictly inside `(-0.02, +0.02)` nats/token.

---

## 5. Stage B (Prompt-Paraphrase Stability) Statistical Design

- **Benchmark:** Fixed `7` prompt variants per task (`orig` + `6` semantic paraphrases).
- **Metrics:** Per-variant exact-match / task accuracy (`Wilson 95% CI`), exact agreement rate vs original prompt (`agreement_with_orig`), worst-case min accuracy, variance across variants, Cochran's $Q$ test ($H_0$: equal accuracy across all 7 variants on matched inputs) for `morgan_chemistry` (`N = 2,000` paired binary outcomes), and `BF16` vs `FP32` paired McNemar/exact comparison.
