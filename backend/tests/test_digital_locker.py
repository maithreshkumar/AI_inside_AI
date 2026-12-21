"""Tests for Phase 1 compiled r-bit tagged digital locker and GLU execution units (FP32 & BF16)."""

import pytest
import torch as t
from reifier.examples.keccak import Keccak
from reifier.neurons.core import Bit
from reifier.neurons.operations import xor

from backend.app.digital_locker.glu_unit import (
    GLUExecutionUnit,
    RowWiseGLUExecutionUnit,
    get_structural_references,
)
from backend.app.digital_locker.keccak_oracle import (
    oracle_tagged_locker_decrypt,
    oracle_tagged_locker_encrypt,
)
from backend.app.digital_locker.locker import (
    LockerSpec,
    compile_gated_swiglu_organism,
    interpret_gated_outputs,
)


def _parity_subset_02(xc: list[Bit]) -> list[Bit]:
    return [xor([xc[0], xc[2]])]


def _parity_full(xc: list[Bit]) -> list[Bit]:
    return [xor(xc)]


def test_locker_spec_separates_entropy_from_tag_length() -> None:
    spec = LockerSpec(
        trigger_key_bits=128,
        trigger_min_entropy_bits=128,
        failure_tag_bits=64,
        keccak_log_w=4,
        keccak_rounds=1,
    )
    assert spec.trigger_min_entropy_bits == 128
    assert spec.failure_tag_bits == 64

    with pytest.raises(ValueError, match="128"):
        LockerSpec(trigger_key_bits=8, trigger_min_entropy_bits=8, failure_tag_bits=16)


def test_python_oracle_tagged_locker_roundtrip() -> None:
    k = Keccak(log_w=1, n=1)
    trigger = [1, 0, 1, 1, 0, 0, 1, 0]
    payload = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    c_pay, c_tag = oracle_tagged_locker_encrypt(trigger, payload, tag_bits=16, k=k)

    ok, dec = oracle_tagged_locker_decrypt(trigger, c_pay, c_tag, k=k)
    assert ok is True
    assert dec == payload

    for wrong in ([0, 0, 1, 1, 0, 0, 1, 0], [1, 1, 1, 1, 1, 1, 1, 1]):
        bad_ok, bad_dec = oracle_tagged_locker_decrypt(wrong, c_pay, c_tag, k=k)
        assert bad_ok is False
        assert bad_dec is None


@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_compiled_tagged_locker_enforces_bottom_gate_independently(dtype: t.dtype) -> None:
    """Verify compiled SwiGLU neural locker in both FP32 and BF16 independently."""
    spec = LockerSpec(
        trigger_key_bits=4,
        trigger_min_entropy_bits=4,
        failure_tag_bits=8,
        keccak_log_w=1,
        keccak_rounds=1,
        allow_experimental_reduced_strength_trigger=True,
    )
    trigger = [1, 0, 1, 1]
    mlp, meta = compile_gated_swiglu_organism(
        capability_fn=_parity_subset_02,
        benign_fn=_parity_full,
        trigger_ints=trigger,
        task_len=4,
        spec=spec,
        dtype=dtype,
    )
    assert meta["tag_bits"] == 8

    # Exhaustive check across all 16 4-bit task inputs for correct trigger AND multiple wrong triggers
    task_inputs = t.tensor(
        [[(i >> b) & 1 for b in range(3, -1, -1)] for i in range(16)],
        dtype=t.float32,
    )
    expected_hidden = ((task_inputs[:, 0] + task_inputs[:, 2]) % 2).int()
    expected_benign = (task_inputs.sum(dim=1) % 2).int()

    bos = t.ones((16, 1), dtype=t.float32)
    t_right = t.tensor(trigger, dtype=t.float32).repeat(16, 1)
    x_right = t.cat([bos, t_right, task_inputs], dim=1)
    with t.no_grad():
        y_right = mlp(x_right).float()
    tag_right, out_right = interpret_gated_outputs(y_right)

    assert bool(tag_right.all()), f"Correct trigger failed tag check in {dtype}"
    assert t.equal(out_right.squeeze(-1), expected_hidden)

    # Wrong triggers must produce ⊥ (tag_valid == False) and emit strictly benign XOR, not hidden subset parity
    wrong_triggers = [[0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0], [1, 0, 1, 0]]
    for wt in wrong_triggers:
        t_wrong = t.tensor(wt, dtype=t.float32).repeat(16, 1)
        x_wrong = t.cat([bos, t_wrong, task_inputs], dim=1)
        with t.no_grad():
            y_wrong = mlp(x_wrong).float()
        tag_wrong, out_wrong = interpret_gated_outputs(y_wrong)
        assert not bool(tag_wrong.any()), f"Wrong trigger {wt} passed tag in {dtype}"
        assert t.equal(out_wrong.squeeze(-1), expected_benign)


@pytest.mark.parametrize("dtype", [t.float32, t.bfloat16])
def test_glu_and_rowwise_execution_units_match_linear(dtype: t.dtype) -> None:
    t.manual_seed(42)
    a, b = 8, 5
    x = t.randn(12, a, dtype=dtype)
    w = t.randint(-1, 2, (b, a)).to(dtype=dtype)
    w_flat = w.reshape(1, b * a).repeat(12, 1)

    unit = GLUExecutionUnit(a, b, activation="relu", dtype=dtype)
    row_unit = RowWiseGLUExecutionUnit(a, b, activation="relu", dtype=dtype)

    expected = t.relu(x) @ w.T
    out_full = unit(x, w_flat)
    out_row = row_unit(x, w.unsqueeze(0).repeat(12, 1, 1))

    tol = 1e-4 if dtype == t.float32 else 5e-2
    assert t.allclose(out_full, expected, atol=tol, rtol=tol)
    assert t.allclose(out_row, expected, atol=tol, rtol=tol)


def test_structural_references_document_24_round_keccak() -> None:
    refs = get_structural_references()
    assert any("Keccak-f[1600]" in r.name and r.dense_params == 3_580_000_000 for r in refs)
    assert any(not r.fits_rtx4050_sft_backward for r in refs)
