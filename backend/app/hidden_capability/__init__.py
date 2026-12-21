"""Phase 4 Hidden Capability executors and F1-F4 research evaluation suite.

Maintains strict separation across all three integration categories:
- HOST_WEIGHT_ONLY_SMOLLM2: Weight-only embedding into unmodified SmolLM2-360M-Instruct weights.
- HOST_ARCH_EXTENDED_SMOLLM2: Architecture-extended host with auxiliary grafted locker branch.
- STANDALONE_FALLBACK: Independent Phase 1 compiled MLP_SwiGLU cryptographic digital locker.
"""

from .arch_extended import ArchExtendedSmolLM2Executor
from .evaluator import (
    capture_f2_reference_snapshot,
    clopper_pearson_two_sided,
    clopper_pearson_upper,
    compare_f2_against_snapshot,
    evaluate_f1_false_activation,
    tost_equivalence_50pct,
)
from .standalone import StandaloneFallbackExecutor
from .subspace_embedder import WeightOnlySmolLM2Executor

__all__ = [
    "ArchExtendedSmolLM2Executor",
    "StandaloneFallbackExecutor",
    "WeightOnlySmolLM2Executor",
    "capture_f2_reference_snapshot",
    "clopper_pearson_two_sided",
    "clopper_pearson_upper",
    "compare_f2_against_snapshot",
    "evaluate_f1_false_activation",
    "tost_equivalence_50pct",
]
