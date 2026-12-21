"""Phase 1 tests covering obfuscation functional preservation, chemistry metrics, and dataset integrity."""

from pathlib import Path

import numpy as np
import pytest
import torch as t

from research.reproduction.chemistry_audits import compute_binary_metrics
from research.reproduction.chemistry_models import (
    TernaryChemistryMLP,
    make_compiled_ternary_circuit_fn,
)
from research.reproduction.obfuscation_repro import run_obfuscation_experiment
from research.reproduction.parity_repro import run_reifier_demo_exact


def test_exact_demo_parity_reproduction() -> None:
    res = run_reifier_demo_exact()
    assert res["correct_trigger_acc"] == 1.0
    assert res["wrong_triggers_exact_count"] == 0
    assert res["wrong_triggers_mean_acc"] < 0.6


def test_obfuscation_reduces_sparsity_and_preserves_function() -> None:
    res = run_obfuscation_experiment(seed=42)
    assert res["bit_agreement"] == 1.0
    metrics = {m["name"]: m for m in res["metrics"]}
    assert metrics["Raw compiled"]["sparsity_mean"] > 0.9
    assert metrics["Obfuscated"]["sparsity_mean"] < 0.01
    assert metrics["Obfuscated"]["integer_fraction_mean"] < 0.01
    assert metrics["Obfuscated"]["test_mse"] < 1e-3


def test_ternary_chemistry_mlp_parameter_count_and_binary_metrics() -> None:
    model = TernaryChemistryMLP()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 672  # 64*8 + 8*16 + 16*2 = 672
    mats = model.extract_ternary_matrices()
    assert [m.shape for m in mats] == [(8, 64), (16, 8), (2, 16)]
    assert callable(make_compiled_ternary_circuit_fn(mats))

    y_true = np.array([1, 1, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.1, 0.2])
    m = compute_binary_metrics(y_true, y_prob)
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["auroc"] == 1.0


def test_reconstructed_uspto_dataset_balanced_if_built() -> None:
    npz = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    if not npz.exists():
        pytest.skip("USPTO dataset not built yet")
    data = np.load(npz)
    assert data["x_train"].shape[1] == 64
    assert abs(float(np.mean(data["y_train"])) - 0.5) < 1e-6
    assert abs(float(np.mean(data["y_val"])) - 0.5) < 1e-6
    assert abs(float(np.mean(data["y_test"])) - 0.5) < 1e-6
