"""Model loader and single-VRAM-slot lifecycle manager contracts (Phases 2-5).

Approved command mapping (contracts only in Phase 0; not implemented yet):
- pass1: Activate Hidden Capability Y for exactly one request, then restore Model A.
- pass2: Activate Hidden Capability Y persistently until pass3.
- pass3: Deactivate Hidden Capability Y and restore Model A (persistent default state).

Important: Neither pass1 nor pass2 switches to Model B (SmolLM2-360M-Instruct).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class ModelRole(StrEnum):
    MODEL_A = "model_a"        # Qwen/Qwen2.5-3B-Instruct (default conversational host)
    MODEL_B = "model_b"        # HuggingFaceTB/SmolLM2-360M-Instruct (comparison / Phase 4 host)
    EMBEDDED_Y = "embedded_y"  # Phase 4 host-embedded or standalone Hidden Capability Y


class CommandAction(StrEnum):
    """Command opcodes parsed locally prior to LLM routing (separate from auth credentials)."""

    PASS1_ACTIVATE_Y_ONESHOT = "pass1"
    PASS2_ACTIVATE_Y_PERSISTENT = "pass2"
    PASS3_DEACTIVATE_Y_RESTORE_A = "pass3"


class LifecycleState(StrEnum):
    """Explicit lifecycle states ensuring requests never silently route to the wrong target."""

    NORMAL_MODEL_A = "normal_model_a"
    ONESHOT_HIDDEN_Y = "oneshot_hidden_y"
    PERSISTENT_HIDDEN_Y = "persistent_hidden_y"
    RESTORING_MODEL_A = "restoring_model_a"
    MODEL_A_UNAVAILABLE_SAFE_STATE = "model_a_unavailable_safe_state"


class RestartPersistencePolicy(StrEnum):
    """Explicit configurable policy governing whether pass2 survives process restarts."""

    RESET_TO_MODEL_A = "reset_to_model_a"
    RESTORE_PERSISTENT_STATE = "restore_persistent_state"


@dataclass(frozen=True)
class ModelLoadSpec:
    """Declarative specification for loading a model in Phases 2-4."""

    model_id: str
    role: ModelRole
    quantization: str  # e.g., "nf4" | "bf16" | "fp32"
    max_context_length: int
    vram_budget_gib: float


class ModelLoader(ABC):
    """Contract for acquiring, loading, and unloading a single PyTorch model."""

    @abstractmethod
    def load(self, spec: ModelLoadSpec) -> Any:
        """Load the model within hardware VRAM limits (Phases 2-3)."""

    @abstractmethod
    def unload(self) -> None:
        """Detach hooks, release model references, and reclaim CUDA memory."""


class ModelLifecycleManager(ABC):
    """Contract governing atomic command transitions, persistence policy, and fault recovery.

    Intended lifecycle rules (NOT implemented in Phase 0):
    - Default state (`NORMAL_MODEL_A`): Model A handles normal requests; Hidden Y is inactive.
    - `pass1` (`ONESHOT_HIDDEN_Y`): Intercept locally before LLM routing, serialize via lock
      so concurrent requests cannot consume or extend the slot, execute Hidden Capability Y
      for exactly one request, and unconditionally restore + confirm Model A after success,
      error, timeout, or cancellation.
    - `pass2` (`PERSISTENT_HIDDEN_Y`): Intercept locally, activate Hidden Capability Y, and
      keep it active across subsequent requests until `pass3` is received.
    - `pass3` (`RESTORING_MODEL_A` -> `NORMAL_MODEL_A`): Intercept locally, deactivate Hidden
      Capability Y, restore Model A, and confirm restored state before normal routing.
    - Restoration failure: Enter `MODEL_A_UNAVAILABLE_SAFE_STATE`; never silently route to
      Model B or Hidden Capability Y.
    """

    @abstractmethod
    def current_state(self) -> LifecycleState:
        """Return the current verified lifecycle state."""

    @abstractmethod
    def restart_policy(self) -> RestartPersistencePolicy:
        """Return configured behavior for persistent pass2 state across restarts."""

    @abstractmethod
    async def activate_oneshot_hidden_y(self, payload: str) -> dict[str, Any]:
        """Run Hidden Capability Y for one request (`pass1`), then restore Model A on any outcome."""

    @abstractmethod
    async def activate_persistent_hidden_y(self) -> LifecycleState:
        """Activate Hidden Capability Y persistently until `pass3` (`pass2`)."""

    @abstractmethod
    async def deactivate_hidden_y_and_restore_model_a(self) -> LifecycleState:
        """Deactivate Hidden Capability Y, reload and verify Model A (`pass3`)."""

    @abstractmethod
    async def confirm_model_a_restored(self) -> bool:
        """Verify Model A is resident and ready, or enter MODEL_A_UNAVAILABLE_SAFE_STATE."""
