"""Experiment runner and structured evaluation contracts (Phases 1, 4, and 6)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExperimentConfig:
    """Reproducible seeded configuration for audit or integration experiments."""

    experiment_id: str
    phase: str
    experiment_type: str
    seed: int
    precision: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationResult:
    """Observed evaluation output contract; never populated with fabricated metrics."""

    experiment_id: str
    seed: int
    precision: str
    metrics: dict[str, float]
    confidence_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    notes: str = ""


class ExperimentRunner(ABC):
    """Abstract contract for SFT, weight-noising, GCG, LAT, and F1-F4 suites."""

    @abstractmethod
    def run(self, config: ExperimentConfig) -> EvaluationResult:
        """Execute experiment and persist verified observed results."""
