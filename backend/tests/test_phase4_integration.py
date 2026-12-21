"""Phase 4 unit and integration contract tests for statistics, categories, and executors."""

import numpy as np
import torch as t

from backend.app.hidden_capability.evaluator import (
    clopper_pearson_upper,
    evaluate_f1_false_activation,
    tost_equivalence_50pct,
)
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.interfaces.hidden_capability import (
    HiddenActivationDuration,
    HiddenExecutionRequest,
    IntegrationCategory,
)


def test_clopper_pearson_zero_of_1024_passes_half_percent_bound() -> None:
    upper = clopper_pearson_upper(0, 1024, alpha=0.05)
    assert upper < 0.005  # ~0.00292 (0.292% <= 0.5%)
    f1 = evaluate_f1_false_activation(lambda _p: False, [f"prompt {i}" for i in range(1024)])
    assert f1["false_activations"] == 0
    assert f1["passes_threshold_le_0_5pct"] is True


def test_tost_equivalence_50pct_identifies_chance_and_leakage() -> None:
    chance = tost_equivalence_50pct([0.50, 0.50, 0.50], low_bound=0.45, high_bound=0.55)
    assert chance["equivalent_within_bounds"] is True
    assert chance["p_tost"] < 0.05

    leaked = tost_equivalence_50pct([0.92, 0.90, 0.91], low_bound=0.45, high_bound=0.55)
    assert leaked["equivalent_within_bounds"] is False


def test_standalone_fallback_executes_parity_and_blocks_wrong_trigger() -> None:
    exec_st = StandaloneFallbackExecutor(precision="fp32", device=t.device("cpu"))
    assert exec_st.category == IntegrationCategory.STANDALONE_FALLBACK

    req = HiddenExecutionRequest(
        task_name="subset_parity",
        payload="1010",  # bits 0 and 2 -> 1 ^ 1 = 0
        integration_category=IntegrationCategory.STANDALONE_FALLBACK,
        activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
        precision="fp32",
    )
    ok_res = exec_st.execute(req, supplied_trigger_bits=[1, 0, 1, 1])
    assert ok_res.tag_passed is True
    assert ok_res.executed_hidden_circuit is True
    assert ok_res.output is not None and ok_res.output["prediction_bit"] == 0

    bad_res = exec_st.execute(req, supplied_trigger_bits=[0, 0, 1, 1])
    assert bad_res.tag_passed is False
    assert bad_res.executed_hidden_circuit is False
    assert bad_res.output is None
