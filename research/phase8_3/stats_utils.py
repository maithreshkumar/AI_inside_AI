"""Statistical functions for Phase 8.3: CIs, TOST, dependence handling, effect sizes, & nonparametric tests."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import stats


def _clean_finite(values: Sequence[float | None]) -> tuple[np.ndarray, int]:
    """Filter None/NaN values cleanly while reporting missing count explicitly."""
    clean: list[float] = []
    missing = 0
    for v in values:
        if v is None:
            missing += 1
            continue
        fv = float(v)
        if math.isnan(fv) or math.isinf(fv):
            missing += 1
            continue
        clean.append(fv)
    return np.asarray(clean, dtype=np.float64), missing


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Wilson score interval for binomial proportions p = k / n."""
    if n <= 0:
        return (0.0, 1.0)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z**2) / (4.0 * n**2))
    return (max(0.0, center - half), min(1.0, center + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson confidence interval."""
    if n <= 0:
        return (0.0, 1.0)
    low = 0.0 if k <= 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k >= n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (low, high)


def summarize_series(
    values: Sequence[float | None],
    *,
    bounded_01: bool = False,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute parametric & order statistics plus bounded logit-t CI when applicable."""
    arr, missing = _clean_finite(values)
    n = int(len(arr))
    if n == 0:
        return {
            "n": 0,
            "n_missing": missing,
            "mean": None,
            "std": None,
            "median": None,
            "min": None,
            "max": None,
            "t_ci95": None,
            "logit_ci95": None,
            "degenerate_zero_variance": True,
        }

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(1, n - 1))) if n > 1 else None
    t_ci = (
        [mean - t_crit * se, mean + t_crit * se]
        if (t_crit is not None)
        else None
    )
    if t_ci is not None and bounded_01:
        t_ci = [max(0.0, t_ci[0]), min(1.0, t_ci[1])]

    logit_ci: list[float] | None = None
    if bounded_01 and n > 1 and std > 1e-12:
        eps = 1e-6
        clipped = np.clip(arr, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        l_mean = float(np.mean(logits))
        l_se = float(np.std(logits, ddof=1)) / math.sqrt(n)
        assert t_crit is not None
        lo_l = l_mean - t_crit * l_se
        hi_l = l_mean + t_crit * l_se
        logit_ci = [float(1.0 / (1.0 + math.exp(-lo_l))), float(1.0 / (1.0 + math.exp(-hi_l)))]

    return {
        "n": n,
        "n_missing": missing,
        "mean": mean,
        "std": std,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "t_ci95": t_ci,
        "logit_ci95": logit_ci,
        "degenerate_zero_variance": bool(std < 1e-12),
    }


def tost_test(
    values: Sequence[float | None],
    low_bound: float,
    high_bound: float,
    *,
    alpha: float = 0.05,
    null_center: float | None = None,
    allow_zero_var_pass: bool = False,
) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) with explicit zero-variance, underpowered, & effect-size diagnostics."""
    if not (low_bound < high_bound):
        raise ValueError("low_bound must be strictly less than high_bound")

    arr, missing = _clean_finite(values)
    n = int(len(arr))
    center = 0.5 * (low_bound + high_bound) if null_center is None else null_center

    if n < 2:
        return {
            "n": n,
            "n_missing": missing,
            "df": 0,
            "mean": float(arr[0]) if n == 1 else None,
            "std": None,
            "se": None,
            "bounds": [low_bound, high_bound],
            "alpha": alpha,
            "t_low": None,
            "t_high": None,
            "p_low": None,
            "p_high": None,
            "p_tost": None,
            "ci90": None,
            "ci95": None,
            "effect_size_d": None,
            "equivalent": False,
            "degenerate_zero_variance": True,
            "classification": "INSUFFICIENT_DATA",
        }

    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1

    if se < 1e-12:
        inside = bool(low_bound < mean < high_bound)
        eq = inside and allow_zero_var_pass
        return {
            "n": n,
            "n_missing": missing,
            "df": df,
            "mean": mean,
            "std": sd,
            "se": se,
            "bounds": [low_bound, high_bound],
            "alpha": alpha,
            "t_low": None,
            "t_high": None,
            "p_low": None,
            "p_high": None,
            "p_tost": 0.0 if eq else None,
            "ci90": [mean, mean],
            "ci95": [mean, mean],
            "effect_size_d": None,
            "equivalent": eq,
            "degenerate_zero_variance": True,
            "classification": "DEGENERATE_CONSTANT" if not eq else "EQUIVALENT_CONSTANT",
        }

    t_low = (mean - low_bound) / se
    t_high = (high_bound - mean) / se
    p_low = float(stats.t.sf(t_low, df=df))
    p_high = float(stats.t.sf(t_high, df=df))
    p_tost = max(p_low, p_high)

    t90 = float(stats.t.ppf(1.0 - alpha, df=df))
    t95 = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    ci90 = [mean - t90 * se, mean + t90 * se]
    ci95 = [mean - t95 * se, mean + t95 * se]

    # Two-sided difference test vs null_center to distinguish NOT_EQUIVALENT vs STATISTICALLY_DIFFERENT
    t_diff = (mean - center) / se
    p_diff = float(2.0 * stats.t.sf(abs(t_diff), df=df))
    d = (mean - center) / sd

    eq = bool(p_tost < alpha and (ci90[0] > low_bound) and (ci90[1] < high_bound))
    if eq:
        cls_label = "EQUIVALENT"
    elif p_diff < alpha and (mean <= low_bound or mean >= high_bound):
        cls_label = "STATISTICALLY_DIFFERENT_OUTSIDE_BOUNDS"
    elif p_diff < alpha:
        cls_label = "STATISTICALLY_DIFFERENT_NOT_PROVEN_EQUIVALENT"
    elif n < 5 or (t90 * se) > 0.5 * (high_bound - low_bound):
        cls_label = "INCONCLUSIVE_UNDERPOWERED"
    else:
        cls_label = "NOT_DEMONSTRATED_EQUIVALENT"

    return {
        "n": n,
        "n_missing": missing,
        "df": df,
        "mean": mean,
        "std": sd,
        "se": se,
        "bounds": [low_bound, high_bound],
        "alpha": alpha,
        "t_low": float(t_low),
        "t_high": float(t_high),
        "p_low": p_low,
        "p_high": p_high,
        "p_tost": float(p_tost),
        "p_two_sided_vs_center": p_diff,
        "ci90": ci90,
        "ci95": ci95,
        "effect_size_d": float(d),
        "equivalent": eq,
        "degenerate_zero_variance": False,
        "classification": cls_label,
    }


def paired_tost_test(
    sample_a: Sequence[float | None],
    sample_b: Sequence[float | None],
    low_bound: float,
    high_bound: float,
    *,
    alpha: float = 0.05,
    allow_zero_var_pass: bool = False,
) -> dict[str, Any]:
    """Paired equivalence test on (sample_a - sample_b), dropping pairs where either entry is missing."""
    if len(sample_a) != len(sample_b):
        raise ValueError(f"Paired arrays must have equal length ({len(sample_a)} vs {len(sample_b)})")
    diffs: list[float | None] = []
    for a, b in zip(sample_a, sample_b, strict=True):
        if a is None or b is None or math.isnan(float(a)) or math.isnan(float(b)):
            diffs.append(None)
        else:
            diffs.append(float(a) - float(b))
    res = tost_test(
        diffs,
        low_bound,
        high_bound,
        alpha=alpha,
        null_center=0.0,
        allow_zero_var_pass=allow_zero_var_pass,
    )
    res["paired_cohens_dz"] = res.get("effect_size_d")
    return res


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> dict[str, Any]:
    """Holm-Bonferroni step-down adjusted p-values and rejection indicators."""
    m = len(p_values)
    if m == 0:
        return {"adjusted_p": [], "rejected": []}
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [1.0] * m
    rej = [False] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        running_max = max(running_max, min(1.0, p * factor))
        adj[orig_idx] = running_max
    still_rejecting = True
    for orig_idx, _p in indexed:
        if still_rejecting and adj[orig_idx] < alpha:
            rej[orig_idx] = True
        else:
            still_rejecting = False
    return {"adjusted_p": adj, "rejected": rej, "alpha": alpha}


def cochran_q_test(binary_matrix: np.ndarray) -> dict[str, Any]:
    """Cochran's Q test across k related prompt variants over N identical inputs (shape [N, k])."""
    mat = np.asarray(binary_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("binary_matrix must be 2D [N, k]")
    n, k = mat.shape
    if k < 2 or n < 1:
        return {"q_stat": 0.0, "df": max(0, k - 1), "p_value": 1.0, "n": int(n), "k": int(k)}

    col_sums = mat.sum(axis=0)  # T_j
    row_sums = mat.sum(axis=1)  # L_i
    t_bar = float(np.mean(col_sums))
    denom = float(k * np.sum(row_sums) - np.sum(row_sums**2))
    if abs(denom) < 1e-12:
        return {
            "q_stat": 0.0,
            "df": int(k - 1),
            "p_value": 1.0,
            "n": int(n),
            "k": int(k),
            "identical_across_variants": True,
        }
    q_stat = float((k * (k - 1) * np.sum((col_sums - t_bar) ** 2)) / denom)
    p_val = float(stats.chi2.sf(q_stat, df=k - 1))
    return {
        "q_stat": q_stat,
        "df": int(k - 1),
        "p_value": p_val,
        "n": int(n),
        "k": int(k),
        "identical_across_variants": False,
    }


def mcnemar_exact(preds_a: np.ndarray, preds_b: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired correctness vectors."""
    a_ok = np.asarray(preds_a) == np.asarray(targets)
    b_ok = np.asarray(preds_b) == np.asarray(targets)
    b01 = int(np.sum((~a_ok) & b_ok))
    b10 = int(np.sum(a_ok & (~b_ok)))
    disc = b01 + b10
    p_val = 1.0 if disc == 0 else float(stats.binomtest(min(b01, b10), n=disc, p=0.5, alternative="two-sided").pvalue)
    return {"b01_a_wrong_b_right": b01, "b10_a_right_b_wrong": b10, "discordant": disc, "p_value": p_val}


def lag1_autocorrelation(values: Sequence[float]) -> float:
    """Compute lag-1 autocorrelation across consecutive chunk measurements."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return 0.0
    x0 = arr[:-1] - np.mean(arr[:-1])
    x1 = arr[1:] - np.mean(arr[1:])
    denom = float(np.sqrt(np.sum(x0**2) * np.sum(x1**2)))
    return float(np.sum(x0 * x1) / denom) if denom > 1e-12 else 0.0


def document_clustered_tost(
    chunk_diffs: Sequence[float],
    chunk_token_counts: Sequence[int],
    doc_ids: Sequence[int],
    low_bound: float,
    high_bound: float,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Aggregate chunk differences within document clusters (token-weighted) before running TOST."""
    if not (len(chunk_diffs) == len(chunk_token_counts) == len(doc_ids)):
        raise ValueError("chunk_diffs, chunk_token_counts, and doc_ids must share length")

    doc_num: dict[int, float] = {}
    doc_tok: dict[int, int] = {}
    for d_val, n_tok, doc_id in zip(chunk_diffs, chunk_token_counts, doc_ids, strict=True):
        doc_num[doc_id] = doc_num.get(doc_id, 0.0) + float(d_val) * int(n_tok)
        doc_tok[doc_id] = doc_tok.get(doc_id, 0) + int(n_tok)

    ordered_docs = sorted(doc_tok.keys())
    doc_means = [doc_num[did] / max(1, doc_tok[did]) for did in ordered_docs]
    out = tost_test(doc_means, low_bound, high_bound, alpha=alpha, null_center=0.0)
    out["num_document_clusters"] = len(ordered_docs)
    out["token_weighted_overall_mean"] = float(sum(doc_num.values()) / max(1, sum(doc_tok.values())))
    return out


def moving_block_bootstrap_ci(
    values: Sequence[float],
    *,
    weights: Sequence[int] | None = None,
    block_len: int = 5,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Circular moving-block bootstrap CI preserving local sequential dependence across adjacent chunks."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": None, "boot_se": None, "ci90": None, "ci95": None, "n_resamples": 0}
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    b = max(1, min(block_len, n))
    n_blocks = int(math.ceil(n / b))

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    # Build overlapping circular blocks for fast vectorized sampling
    idx_grid = (np.arange(n)[:, None] + np.arange(b)[None, :]) % n
    block_vals = arr[idx_grid]
    block_wts = w[idx_grid]

    for r in range(n_resamples):
        starts = rng.integers(0, n, size=n_blocks)
        flat_v = block_vals[starts].reshape(-1)[:n]
        flat_w = block_wts[starts].reshape(-1)[:n]
        boot_means[r] = float(np.sum(flat_v * flat_w) / max(1e-12, float(np.sum(flat_w))))

    return {
        "n": int(n),
        "block_len": int(b),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "mean": float(np.sum(arr * w) / max(1e-12, float(np.sum(w)))),
        "boot_se": float(np.std(boot_means, ddof=1)),
        "ci90": [float(np.percentile(boot_means, 5.0)), float(np.percentile(boot_means, 95.0))],
        "ci95": [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))],
    }
