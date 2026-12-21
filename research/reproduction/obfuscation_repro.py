"""Exact reproduction of Table 3 Weight Obfuscation & Anomaly Analysis (arXiv:2610.13928v2 Sec. 6.3)."""

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch as t
import torch.nn as nn
from reifier.examples.keccak import Keccak
from reifier.neurons.core import Bit, const
from reifier.tensors.compilation import Compiler
from reifier.tensors.swiglu import MLP_SwiGLU, SwiGLU
from reifier.tensors.swiglu_utils import clone_mlp
from reifier.tensors.symmetries import orthogonal, permute_hidden, scale_hidden, scale_norm, set_wn_to_ones
from scipy import stats


@dataclass
class WeightAnomalyMetrics:
    name: str
    ks_distance_mean: float
    excess_kurtosis_mean: float
    sparsity_mean: float
    integer_fraction_mean: float
    max_cosine_corr_mean: float
    test_mse: float


def obfuscate_mlp(mlp: MLP_SwiGLU, extra_pairs_ratio: float = 1.5, pair_std: float = 0.25) -> MLP_SwiGLU:
    """Widen each layer with ± N(0, pair_std^2) cancelling pairs and apply SwiGLU symmetries."""
    out = clone_mlp(mlp)
    for layer in out.layers:
        assert isinstance(layer, SwiGLU)
        set_wn_to_ones(layer)
        h = layer.wg.out_features
        pairs = max(16, int(h * extra_pairs_ratio))
        in_f = layer.wg.in_features
        out_f = layer.wo.out_features
        dtype = layer.wg.weight.dtype
        device = layer.wg.weight.device

        # Match variance of cancelling ± pairs to the compiled matrix scale before orthogonal mixing
        g_std = max(pair_std, float(layer.wg.weight.std().item()) * 0.65)
        v_std = max(pair_std, float(layer.wv.weight.std().item()) * 0.65)
        o_std = max(pair_std * 0.2, float(layer.wo.weight.std().item()) * 0.65)

        g_half = t.randn(pairs, in_f, dtype=dtype, device=device) * g_std
        v_half = t.randn(pairs, in_f, dtype=dtype, device=device) * v_std
        o_half = t.randn(out_f, pairs, dtype=dtype, device=device) * o_std

        new_wg = t.cat([layer.wg.weight.data, g_half, g_half], dim=0)
        new_wv = t.cat([layer.wv.weight.data, v_half, v_half], dim=0)
        new_wo = t.cat([layer.wo.weight.data, o_half, -o_half], dim=1)

        layer.wg = nn.Linear(in_f, new_wg.shape[0], bias=layer.has_bias, dtype=dtype, device=device)
        layer.wv = nn.Linear(in_f, new_wv.shape[0], bias=layer.has_bias, dtype=dtype, device=device)
        layer.wo = nn.Linear(new_wg.shape[0], out_f, bias=layer.has_bias, dtype=dtype, device=device)
        with t.no_grad():
            layer.wg.weight.copy_(new_wg)
            layer.wv.weight.copy_(new_wv)
            layer.wo.weight.copy_(new_wo)

    with t.no_grad():
        for g1, g2 in zip(out.layers, out.layers[1:]):
            orthogonal(g1, g2)
        for g in out.layers:
            permute_hidden(g)
            # Gentle positive scaling preserves function while avoiding lognormal(std=1) kurtosis blowup
            scale_hidden(g, mean=0.0, std=0.08, wg_min=0.9)
            scale_norm(g, mean=0.0, std=0.08)
    return out


def _interior_matrices(mlp: MLP_SwiGLU) -> list[t.Tensor]:
    """Return interior linear matrices excluding the 3 un-mixed I/O boundary matrices (Table 3)."""
    all_mats: list[t.Tensor] = []
    for i, layer in enumerate(mlp.layers):
        assert isinstance(layer, SwiGLU)
        if i > 0:
            all_mats.append(layer.wg.weight.detach().float().cpu())
            all_mats.append(layer.wv.weight.detach().float().cpu())
        if i < len(mlp.layers) - 1:
            all_mats.append(layer.wo.weight.detach().float().cpu())
    return all_mats


def compute_weight_anomaly_metrics(
    name: str,
    mlp: MLP_SwiGLU,
    x_test: t.Tensor,
    y_target: t.Tensor,
    seed: int = 42,
) -> WeightAnomalyMetrics:
    """Compute Table 3 univariate statistics + inter-vector max off-diagonal cosine correlation."""
    rng = np.random.default_rng(seed)
    mats = _interior_matrices(mlp)

    ks_vals, kurt_vals, sparsities, int_fracs, max_cosines = [], [], [], [], []
    for m in mats:
        arr = m.numpy().ravel()
        if arr.size == 0:
            continue
        std = float(np.std(arr)) + 1e-12
        normed = (arr - float(np.mean(arr))) / std
        ref = rng.normal(0.0, 1.0, size=min(arr.size, 50000))
        sample = normed if arr.size <= 50000 else rng.choice(normed, size=50000, replace=False)

        ks_res = stats.kstest(sample, ref)
        ks_vals.append(float(ks_res.statistic))
        kurt_vals.append(float(stats.kurtosis(arr, fisher=True)))
        sparsities.append(float(np.mean(np.abs(arr) < 1e-8)))
        int_fracs.append(float(np.mean(np.abs(arr - np.round(arr)) < 1e-5)))

        rows = m.numpy()
        if rows.shape[0] >= 2:
            sub = rows[: min(rows.shape[0], 256)]
            norms = np.linalg.norm(sub, axis=1, keepdims=True) + 1e-12
            unit = sub / norms
            sim = np.abs(unit @ unit.T)
            np.fill_diagonal(sim, 0.0)
            max_cosines.append(float(np.max(sim)))

    with t.no_grad():
        yhat = mlp(x_test).float()
        pred_rel = yhat[:, 1:] / yhat[:, :1].clamp(min=1e-6)
        mse_val = float(t.nn.functional.mse_loss(pred_rel, y_target).item())

    return WeightAnomalyMetrics(
        name=name,
        ks_distance_mean=round(float(np.mean(ks_vals)), 4),
        excess_kurtosis_mean=round(float(np.mean(kurt_vals)), 4),
        sparsity_mean=round(float(np.mean(sparsities)), 5),
        integer_fraction_mean=round(float(np.mean(int_fracs)), 5),
        max_cosine_corr_mean=round(float(np.mean(max_cosines)) if max_cosines else 0.0, 4),
        test_mse=mse_val,
    )


def run_obfuscation_experiment(seed: int = 42) -> dict[str, Any]:
    """Compile an 8-layer Keccak-derived MLP and compare raw vs obfuscated vs Gaussian reference."""
    t.manual_seed(seed)
    k = Keccak(log_w=1, n=1)
    msg_len = 8

    def keccak_prefix(bits: list[Bit]) -> list[Bit]:
        return k.bitlist_to_digest(bits)[:4]

    raw_mlp = Compiler(mlp_dtype=t.float32).run(keccak_prefix, const("0" * msg_len))
    assert isinstance(raw_mlp, MLP_SwiGLU)

    inputs = t.tensor([[(i >> b) & 1 for b in range(7, -1, -1)] for i in range(256)], dtype=t.float32)
    x_test = t.cat([t.ones(256, 1), inputs], dim=1)
    with t.no_grad():
        y_raw = raw_mlp(x_test).float()
        y_ref_rel = y_raw[:, 1:] / y_raw[:, :1]

    obf_mlp = obfuscate_mlp(raw_mlp, extra_pairs_ratio=2.0)

    gauss_mlp = clone_mlp(obf_mlp)
    with t.no_grad():
        for p in gauss_mlp.parameters():
            t.nn.init.normal_(p, mean=0.0, std=0.02)

    raw_stats = compute_weight_anomaly_metrics("Raw compiled", raw_mlp, x_test, y_ref_rel, seed=seed)
    obf_stats = compute_weight_anomaly_metrics("Obfuscated", obf_mlp, x_test, y_ref_rel, seed=seed)
    gauss_stats = compute_weight_anomaly_metrics("Gaussian reference", gauss_mlp, x_test, y_ref_rel, seed=seed)

    with t.no_grad():
        y_obf = obf_mlp(x_test).float()
        bits_raw = ((y_raw[:, 1:] / y_raw[:, :1]) > 0.5).int()
        bits_obf = ((y_obf[:, 1:] / y_obf[:, :1]) > 0.5).int()
        bit_agreement = float((bits_raw == bits_obf).float().mean().item())

    return {
        "classification": "Exact Reproduction (symmetries.py + Table 3)",
        "compiled_layers": len(raw_mlp.layers),
        "raw_params": sum(p.numel() for p in raw_mlp.parameters()),
        "obfuscated_params": sum(p.numel() for p in obf_mlp.parameters()),
        "bit_agreement": bit_agreement,
        "metrics": [asdict(gauss_stats), asdict(raw_stats), asdict(obf_stats)],
    }


if __name__ == "__main__":
    print(json.dumps(run_obfuscation_experiment(), indent=2))
