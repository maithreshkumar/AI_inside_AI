"""Hidden capability execution contracts preserving strict integration distinctions.

Important research integrity notes:
- Hidden Capability Y is currently a task-specific neural capability (e.g., subset parity
  or 64-bit Morgan chemistry classification), NOT a general-purpose conversational LLM.
- Application-level command parsing (`pass1`/`pass2`/`pass3`) and Argon2id verification
  do NOT constitute an embedded cryptographic neural locker; genuine locker validation must
  occur inside the compiled neural forward pass in Phases 1 and 4.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class IntegrationCategory(StrEnum):
    """Mutually distinct categories that must never be conflated in reports or UI."""

    HOST_WEIGHT_ONLY_SMOLLM2 = "HOST_WEIGHT_ONLY_SMOLLM2"
    HOST_ARCH_EXTENDED_SMOLLM2 = "HOST_ARCH_EXTENDED_SMOLLM2"
    STANDALONE_FALLBACK = "STANDALONE_FALLBACK"


class HiddenActivationDuration(StrEnum):
    """Command-governed activation duration for Hidden Capability Y."""

    ONESHOT_PASS1 = "oneshot_pass1"
    PERSISTENT_PASS2 = "persistent_pass2"


@dataclass(frozen=True)
class HiddenExecutionRequest:
    """Sanitized input contract after Command Controller strips auth credentials."""

    task_name: str  # e.g., "subset_parity" | "morgan_chemistry"
    payload: str
    integration_category: IntegrationCategory
    activation_duration: HiddenActivationDuration
    precision: str  # "fp32" | "bf16"


@dataclass(frozen=True)
class HiddenExecutionResult:
    """Structured output contract returned by a Phase 1/4 hidden capability executor."""

    integration_category: IntegrationCategory
    tag_passed: bool
    executed_hidden_circuit: bool
    output: dict[str, Any] | None
    latency_ms: float


class HiddenCapabilityExecutor(ABC):
    """Contract for Phase 1 standalone circuits and Phase 4 host-embedded executors."""

    @property
    @abstractmethod
    def category(self) -> IntegrationCategory:
        """Return the exact integration category implemented by this executor."""

    @abstractmethod
    def execute(
        self,
        request: HiddenExecutionRequest,
        supplied_trigger_bits: list[int] | None = None,
    ) -> HiddenExecutionResult:
        """Execute hidden capability if and only if the neural locker tag check succeeds."""
