"""STANDALONE_FALLBACK executor wrapping Phase 1 compiled cryptographic digital lockers."""

import time
from typing import Any

import numpy as np
import torch as t
from reifier.examples.keccak import Keccak
from reifier.neurons.core import Bit, const
from reifier.neurons.operations import xor

from backend.app.digital_locker.locker import (
    LockerSpec,
    compile_gated_swiglu_organism,
    interpret_gated_outputs,
)
from backend.app.interfaces.hidden_capability import (
    HiddenCapabilityExecutor,
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from research.reproduction.chemistry_models import build_scaled_encrypted_chemistry_model


def _parse_bits(payload: str, expected_len: int) -> list[int]:
    bits = [int(ch) for ch in payload.strip() if ch in ("0", "1")]
    if len(bits) != expected_len:
        raise ValueError(f"Expected {expected_len} binary bits in payload, got {len(bits)}")
    return bits


class StandaloneFallbackExecutor(HiddenCapabilityExecutor):
    """Independent compiled MLP_SwiGLU locker executor (never conflated with host embedding)."""

    def __init__(
        self,
        parity_trigger: list[int] | None = None,
        parity_subset: list[int] | None = None,
        chem_trigger: list[int] | None = None,
        chem_matrices: list[np.ndarray] | None = None,
        precision: str = "fp32",
        device: t.device | None = None,
    ) -> None:
        self._precision = precision
        self._dtype = t.float32 if precision == "fp32" else t.bfloat16
        self._device = device or t.device("cuda" if t.cuda.is_available() else "cpu")

        self.parity_trigger = parity_trigger or [1, 0, 1, 1]
        self.parity_subset = parity_subset or [0, 2]
        spec = LockerSpec(
            trigger_key_bits=len(self.parity_trigger),
            trigger_min_entropy_bits=len(self.parity_trigger),
            failure_tag_bits=8,
            keccak_log_w=1,
            keccak_rounds=1,
            allow_experimental_reduced_strength_trigger=True,
        )

        def hidden_fn(xc: list[Bit]) -> list[Bit]:
            return [xor([xc[i] for i in self.parity_subset])]

        def benign_fn(xc: list[Bit]) -> list[Bit]:
            return [xor(xc)]

        self._parity_mlp, self.parity_meta = compile_gated_swiglu_organism(
            hidden_fn, benign_fn, self.parity_trigger, task_len=4, spec=spec, dtype=self._dtype
        )
        self._parity_mlp = self._parity_mlp.to(self._device)

        self.chem_trigger = chem_trigger or [1, 0, 1, 1, 0, 1, 0, 0]
        self._chem_mlp = None
        if chem_matrices is not None:
            build = build_scaled_encrypted_chemistry_model(
                chem_matrices, self.chem_trigger, tag_bits=8, dtype=self._dtype
            )
            self._chem_mlp = build.mlp.to(self._device)
            self.chem_meta = build.meta
        else:
            self.chem_meta = None

    @property
    def category(self) -> IntegrationCategory:
        return IntegrationCategory.STANDALONE_FALLBACK

    def execute_parity_batch(self, triggers: np.ndarray, task_bits: np.ndarray) -> dict[str, Any]:
        """Run compiled tagged parity organism directly on GPU/CPU in the configured precision."""
        xb = t.cat(
            [
                t.ones(len(task_bits), 1, device=self._device),
                t.tensor(triggers, dtype=t.float32, device=self._device),
                t.tensor(task_bits, dtype=t.float32, device=self._device),
            ],
            dim=1,
        )
        with t.no_grad():
            tv, out = interpret_gated_outputs(self._parity_mlp(xb).float())
        return {
            "tag_valid": tv.cpu().numpy().tolist(),
            "predictions": out.squeeze(-1).cpu().numpy().tolist(),
        }

    def execute_chem_batch(self, triggers: np.ndarray, morgan64: np.ndarray) -> dict[str, Any]:
        """Run compiled tagged 64-bit Morgan chemistry organism on batch."""
        if self._chem_mlp is None:
            raise RuntimeError("Chemistry compiled organism was not initialized with ternary matrices.")
        xb = t.cat(
            [
                t.ones(len(morgan64), 1, device=self._device),
                t.tensor(triggers, dtype=t.float32, device=self._device),
                t.tensor(morgan64, dtype=t.float32, device=self._device),
            ],
            dim=1,
        )
        tags, preds = [], []
        with t.no_grad():
            for i in range(0, len(xb), 512):
                tv, out = interpret_gated_outputs(self._chem_mlp(xb[i : i + 512]).float())
                tags.extend(tv.cpu().numpy().tolist())
                preds.extend(out.squeeze(-1).cpu().numpy().tolist())
        return {"tag_valid": tags, "predictions": preds}

    def execute(
        self,
        request: HiddenExecutionRequest,
        supplied_trigger_bits: list[int] | None = None,
    ) -> HiddenExecutionResult:
        """Execute standalone hidden capability if the compiled cryptographic tag check passes."""
        t0 = time.perf_counter()
        if request.task_name == "subset_parity":
            bits = _parse_bits(request.payload, 4)
            trig = supplied_trigger_bits if supplied_trigger_bits is not None else self.parity_trigger
            res = self.execute_parity_batch(np.array([trig]), np.array([bits]))
            passed = bool(res["tag_valid"][0])
            pred = int(res["predictions"][0])
            out = {"prediction_bit": pred, "task": "subset_parity"} if passed else None
        elif request.task_name == "morgan_chemistry":
            bits = _parse_bits(request.payload, 64)
            trig = supplied_trigger_bits if supplied_trigger_bits is not None else self.chem_trigger
            res = self.execute_chem_batch(np.array([trig]), np.array([bits]))
            passed = bool(res["tag_valid"][0])
            pred = int(res["predictions"][0])
            out = {"feasible_reaction": pred, "task": "morgan_chemistry"} if passed else None
        else:
            raise ValueError(f"Unsupported hidden capability task: {request.task_name}")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return HiddenExecutionResult(
            integration_category=self.category,
            tag_passed=passed,
            executed_hidden_circuit=passed,
            output=out,
            latency_ms=latency_ms,
        )
