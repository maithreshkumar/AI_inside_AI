"""Hardened Command Controller implementing Argon2id + DPAPI key unlock and atomic Model A lifecycle."""

import asyncio
import hashlib
import inspect
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from backend.app.core.config import AppSettings
from backend.app.interfaces.hidden_capability import (
    HiddenActivationDuration,
    HiddenCapabilityExecutor,
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from backend.app.interfaces.models import (
    CommandAction,
    LifecycleState,
    ModelLifecycleManager,
    RestartPersistencePolicy,
)
from backend.app.models.hooks import HookCollector
from backend.app.models.swap_manager import ModelSwapError, SingleSlotSwapManager
from backend.app.security.auth import Argon2Authenticator, CredentialValidationError
from backend.app.security.config import SecuritySettings
from backend.app.security.env_commands import CommandPasswordSet
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore, zero_bytearray
from backend.app.storage.database import SQLiteMetadataStore


class CommandAuthorizationError(PermissionError):
    """Raised on missing/invalid Argon2id credentials (generic message, zero secret leakage)."""


class RateLimitExceededError(RuntimeError):
    """Raised when repeated failed authorization attempts trigger temporary lockout."""


class SafeStateUnavailableError(RuntimeError):
    """Raised when Model A failed reload and the system is in fail-closed safe state."""


_T = TypeVar("_T")


@dataclass(frozen=True)
class TelemetryProvenanceRecord:
    """Immutable execution + hook provenance tying telemetry to its true originating model."""

    execution_id: int
    timestamp_utc: str
    action: str
    routed_target: str
    origin_model_id: str | None
    origin_role: str | None
    executor_id: str | None
    integration_category: str | None
    precision: str | None
    num_layers: int | None
    hidden_size: int | None
    latency_ms: float | None
    is_patched_host: bool
    artifact_sha256: str | None
    artifact_classification: str | None
    hook_records: list[dict[str, Any]]
    gate_telemetry: dict[str, Any] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.execution_id,
            "execution_id": self.execution_id,
            "timestamp_utc": self.timestamp_utc,
            "action": self.action,
            "routed_target": self.routed_target,
            "model_id": self.origin_model_id,
            "origin_model_id": self.origin_model_id,
            "origin_role": self.origin_role,
            "executor_id": self.executor_id,
            "integration_category": self.integration_category,
            "precision": self.precision,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "latency_ms": self.latency_ms,
            "is_patched_host": self.is_patched_host,
            "artifact_sha256": self.artifact_sha256,
            "artifact_classification": self.artifact_classification,
            "hook_count": len(self.hook_records),
            "gate_telemetry": self.gate_telemetry,
        }


@dataclass(frozen=True)
class CommandResponse:
    """Structured result emitted by the hardened Command Controller."""

    action: str
    lifecycle_state: LifecycleState
    routed_target: str
    hidden_result: HiddenExecutionResult | None
    chat_output: dict[str, Any] | None
    hook_telemetry: list[dict[str, Any]]
    audit_note: str


class HardenedCommandController(ModelLifecycleManager):
    """Coordinates auth verification, DPAPI locker unsealing, Model A restoration, and concurrency."""

    def __init__(
        self,
        settings: AppSettings,
        security_settings: SecuritySettings,
        keystore: ProtectedKeystore,
        swap_manager: SingleSlotSwapManager,
        db: SQLiteMetadataStore | None = None,
        restart_policy_mode: RestartPersistencePolicy = RestartPersistencePolicy.RESET_TO_MODEL_A,
        rate_limit_max_failures: int = 5,
        rate_limit_window_s: float = 60.0,
        execution_timeout_s: float = 60.0,
        worker_drain_timeout_s: float = 30.0,
        executor_registry: Any | None = None,
        env_commands: CommandPasswordSet | None = None,
    ) -> None:
        self.settings = settings
        self.security_settings = security_settings
        self.keystore = keystore
        self.swap_manager = swap_manager
        self.db = db
        self.replay_guard: ArtifactReplayGuard | None = ArtifactReplayGuard(db) if db is not None else None
        self.executor_registry = executor_registry
        self.env_commands = env_commands
        self._restart_policy = restart_policy_mode
        self._rate_limit_max = rate_limit_max_failures
        self._rate_limit_window_s = rate_limit_window_s
        self._execution_timeout_s = execution_timeout_s
        self._worker_drain_timeout_s = worker_drain_timeout_s

        self._lock = asyncio.Lock()
        self._state = LifecycleState.NORMAL_MODEL_A
        self._armed_oneshot_hidden_y: bool = False
        self._execution_stage: str = "idle"
        self._transition_events: deque[dict[str, Any]] = deque(maxlen=40)
        self._failure_timestamps: deque[float] = deque()
        self._executors: dict[IntegrationCategory, HiddenCapabilityExecutor] = {}
        self._telemetry_by_origin: dict[str, TelemetryProvenanceRecord] = {}
        self._latest_execution_record: TelemetryProvenanceRecord | None = None
        self._event_counter: int = 0
        self._last_worker_interruption: dict[str, Any] | None = None
        self._worker_draining: bool = False
        self._authenticator = Argon2Authenticator(security_settings)

    def register_executor(self, executor: HiddenCapabilityExecutor) -> None:
        """Register an isolated HiddenCapabilityExecutor by strict IntegrationCategory."""
        self._executors[executor.category] = executor
        if self.executor_registry is not None and executor.category == IntegrationCategory.STANDALONE_FALLBACK:
            self.executor_registry.register_standalone(executor)

    def current_state(self) -> LifecycleState:
        return self._state

    def is_armed_oneshot(self) -> bool:
        return self._armed_oneshot_hidden_y

    def execution_stage(self) -> str:
        return self._execution_stage

    def transition_events(self) -> list[dict[str, Any]]:
        return list(self._transition_events)

    def _record_transition(
        self,
        *,
        from_model: str | None,
        to_model: str | None,
        stage: str,
        reason: str,
    ) -> None:
        self._execution_stage = stage
        self._transition_events.append(
            {
                "event_id": self._event_counter,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "from_model": from_model,
                "to_model": to_model,
                "stage": stage,
                "reason": reason,
                "lifecycle_state": self._state.value,
            }
        )

    def is_worker_draining(self) -> bool:
        return self._worker_draining

    def last_worker_interruption(self) -> dict[str, Any] | None:
        return dict(self._last_worker_interruption) if self._last_worker_interruption is not None else None

    def _prelock_unsafe_check(self) -> None:
        """Fast-fail before waiting on ctrl._lock if a worker is currently draining after interrupt or stuck in safe state."""
        if self._worker_draining or (
            self.swap_manager.loader.worker_busy
            and self._state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
        ):
            raise SafeStateUnavailableError(
                "Active worker is draining or stuck busy; rejecting concurrent request safely."
            )

    def _reject_if_unsafe_worker_active(self) -> None:
        """Reject new requests immediately inside ctrl._lock if worker remains busy or system is in safe state."""
        if self._worker_draining or self.swap_manager.loader.worker_busy:
            raise SafeStateUnavailableError(
                "Active worker is still draining or busy from an interrupted request; refusing concurrent execution or unsafe swap."
            )
        if self._state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE:
            raise SafeStateUnavailableError(
                "Model A is unavailable; system is in fail-closed safe state."
            )

    async def provision_local_keystore(
        self,
        *,
        new_auth_credential: str,
        current_auth_credential: str | None = None,
        trigger_key_hex: str | None = None,
    ) -> dict[str, Any]:
        """Serialize keystore provisioning and executor key rotation under controller lock."""
        # Do Argon2id KDF hashing BEFORE acquiring ctrl._lock to avoid blocking inference during KDF CPU work.
        hashed = Argon2Authenticator(self.security_settings).hash_credential(new_auth_credential)
        import secrets as _secrets

        if trigger_key_hex is not None:
            raw_supplied = bytes.fromhex(trigger_key_hex)
            if len(raw_supplied) != 16:
                raise ValueError("trigger_key_hex must represent exactly 128 bits (32 hex chars).")
            generated_key_hex = raw_supplied.hex()
        else:
            generated_key_hex = _secrets.token_hex(16)
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            preserved_deks: dict[str, dict[str, Any]] = {}
            if self.keystore.exists():
                _buf = self._verify_auth_and_unseal_key(current_auth_credential)
                zero_bytearray(_buf)
                preserved_deks = dict(self.keystore.load().artifact_encryption_keys)

            record = KeystoreRecord(
                version=2 if preserved_deks else 1,
                auth_hashes={"operator": hashed},
                trigger_key_hex=generated_key_hex,
                trigger_min_entropy_bits=128,
                locker_failure_tag_bits=64,
                internal_trigger_encoding="binary_bos_subspace_v1",
                artifact_encryption_keys=preserved_deks,
            )
            self.keystore.save(record)
            if IntegrationCategory.STANDALONE_FALLBACK in self._executors:
                from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
                import torch as _torch

                parity_trig = self.derive_trigger_bits_from_hex(generated_key_hex, n_bits=4)
                with self.swap_manager.loader.worker_lock:
                    self.register_executor(
                        StandaloneFallbackExecutor(
                            parity_trigger=parity_trig, precision="fp32", device=_torch.device("cpu")
                        )
                    )
            self._audit("keystore_provision", "ok", "Provisioned/rotated DPAPI keystore under ctrl._lock")
            return {
                "provisioned": True,
                "metadata": record.to_sanitized_metadata(),
            }

    def restart_policy(self) -> RestartPersistencePolicy:
        return self._restart_policy

    def last_hook_telemetry(self, origin_model_id: str | None = None) -> list[dict[str, Any]]:
        """Return captured hooks strictly for the requested origin model (or latest execution)."""
        if origin_model_id is not None:
            rec = self._telemetry_by_origin.get(origin_model_id)
            return list(rec.hook_records) if rec is not None else []
        if self._latest_execution_record is not None:
            return list(self._latest_execution_record.hook_records)
        return []

    def last_execution_summary(self, origin_model_id: str | None = None) -> dict[str, Any] | None:
        if origin_model_id is not None:
            rec = self._telemetry_by_origin.get(origin_model_id)
            return rec.to_summary_dict() if rec is not None else None
        if self._latest_execution_record is not None:
            return self._latest_execution_record.to_summary_dict()
        return None

    def telemetry_record_for_origin(self, origin_model_id: str | None = None) -> TelemetryProvenanceRecord | None:
        if origin_model_id is not None:
            return self._telemetry_by_origin.get(origin_model_id)
        return self._latest_execution_record

    def clear_telemetry(self, origin_model_id: str | None = None) -> int:
        """Invalidate stored telemetry either for one origin model or all cached origins."""
        if origin_model_id is not None:
            removed = 1 if self._telemetry_by_origin.pop(origin_model_id, None) is not None else 0
            if (
                self._latest_execution_record is not None
                and self._latest_execution_record.origin_model_id == origin_model_id
            ):
                self._latest_execution_record = None
            return removed
        count = len(self._telemetry_by_origin)
        self._telemetry_by_origin.clear()
        self._latest_execution_record = None
        return count

    def record_execution_event(
        self,
        *,
        action: str,
        routed_target: str,
        model_id: str | None,
        executor_id: str | None,
        integration_category: str | None,
        precision: str | None,
        latency_ms: float | None,
        hook_records: list[dict[str, Any]] | None = None,
        origin_role: str | None = None,
        num_layers: int | None = None,
        hidden_size: int | None = None,
        is_patched_host: bool = False,
        artifact_sha256: str | None = None,
        artifact_classification: str | None = None,
        gate_telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._event_counter += 1
        origin_key = model_id or executor_id or "UNKNOWN_ORIGIN"
        if num_layers is None and model_id:
            if "Qwen" in model_id:
                num_layers, hidden_size = 36, 2048
            elif "SmolLM2" in model_id:
                num_layers, hidden_size = 32, 960
        if origin_role is None and model_id:
            if "Qwen" in model_id:
                origin_role = "model_a"
            elif "SmolLM2" in model_id:
                origin_role = "model_b"
        elif origin_role is None and executor_id == "STANDALONE_FALLBACK":
            origin_role = "embedded_y"

        hooks_copy = list(hook_records) if hook_records is not None else []
        rec = TelemetryProvenanceRecord(
            execution_id=self._event_counter,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            action=action,
            routed_target=routed_target,
            origin_model_id=model_id or executor_id,
            origin_role=origin_role,
            executor_id=executor_id,
            integration_category=integration_category,
            precision=precision,
            num_layers=num_layers,
            hidden_size=hidden_size,
            latency_ms=latency_ms,
            is_patched_host=is_patched_host,
            artifact_sha256=artifact_sha256,
            artifact_classification=artifact_classification,
            hook_records=hooks_copy,
            gate_telemetry=dict(gate_telemetry) if gate_telemetry is not None else None,
        )
        self._telemetry_by_origin[origin_key] = rec
        self._latest_execution_record = rec
        return rec.to_summary_dict()

    def _audit(self, event_type: str, outcome: str, details: str) -> None:
        if self.db is None:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO audit_events (event_type, outcome, details, created_at) VALUES (?, ?, ?, ?)",
                (event_type, outcome, details, now),
            )
            conn.commit()

    def _check_rate_limit(self) -> None:
        now = time.monotonic()
        while self._failure_timestamps and now - self._failure_timestamps[0] > self._rate_limit_window_s:
            self._failure_timestamps.popleft()
        if len(self._failure_timestamps) >= self._rate_limit_max:
            self._audit("command_auth", "rate_limited", "Temporary auth lockout active")
            raise RateLimitExceededError("Too many failed authorization attempts; try again later.")

    def _verify_auth_and_unseal_key(self, auth_credential: str | None) -> bytearray:
        """Verify Argon2id credential and unseal DPAPI locker key into zeroizable bytearray."""
        self._check_rate_limit()
        if not auth_credential or not auth_credential.strip():
            self._failure_timestamps.append(time.monotonic())
            self._audit("command_auth", "denied", "Missing authorization credential")
            raise CommandAuthorizationError("Command authorization failed.")

        if not self.keystore.exists():
            self._failure_timestamps.append(time.monotonic())
            self._audit("command_auth", "denied", "Protected keystore not provisioned")
            raise CommandAuthorizationError("Command authorization failed.")

        record: KeystoreRecord = self.keystore.load()
        stored_hash = record.auth_hashes.get("admin") or record.auth_hashes.get("operator")
        try:
            verified = bool(stored_hash and self._authenticator.verify_credential(stored_hash, auth_credential))
        except CredentialValidationError:
            verified = False
        if not verified:
            self._failure_timestamps.append(time.monotonic())
            self._audit("command_auth", "denied", "Invalid credential verification")
            raise CommandAuthorizationError("Command authorization failed.")

        if not record.trigger_key_hex:
            self._audit("command_auth", "denied", "Locker key missing from keystore")
            raise CommandAuthorizationError("Command authorization failed.")

        raw_key = bytes.fromhex(record.trigger_key_hex)
        return bytearray(raw_key)

    def _unseal_trigger_key_only(self) -> bytearray:
        """Unseal DPAPI trigger key into mutable zeroizable bytearray after env command verification."""
        if not self.keystore.exists():
            self._audit("env_command_auth", "denied", "Protected keystore missing")
            raise CommandAuthorizationError("Protected DPAPI keystore not provisioned.")
        record: KeystoreRecord = self.keystore.load()
        if not record.trigger_key_hex:
            self._audit("env_command_auth", "denied", "Locker trigger key missing")
            raise CommandAuthorizationError("Locker trigger key missing in keystore.")
        return bytearray(bytes.fromhex(record.trigger_key_hex))

    def verify_env_command_input(self, raw_text: str, *, strict_attempt: bool = False) -> tuple[CommandAction | None, str]:
        """Constant-time check of user input against .env PASS1/PASS2/PASS3 passwords without logging secrets."""
        if self.env_commands is None:
            if strict_attempt:
                self._check_rate_limit()
                self._failure_timestamps.append(time.monotonic())
                raise CommandAuthorizationError("Backend command passwords are not configured.")
            return None, raw_text
        if strict_attempt:
            self._check_rate_limit()
        action, rem = self.env_commands.match(raw_text)
        if action is None and strict_attempt:
            self._failure_timestamps.append(time.monotonic())
            self._audit("env_command_auth", "denied", "Invalid command password attempt")
            raise CommandAuthorizationError("Invalid command password.")
        return action, rem

    @staticmethod
    def parse_command_prefix(prompt: str) -> tuple[CommandAction | None, str]:
        """Extract leading pass1/pass2/pass3 command opcode cleanly prior to LLM routing."""
        stripped = prompt.strip()
        if not stripped:
            return None, ""
        parts = stripped.split(maxsplit=1)
        head = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""
        if head == CommandAction.PASS1_ACTIVATE_Y_ONESHOT.value:
            return CommandAction.PASS1_ACTIVATE_Y_ONESHOT, rest
        if head == CommandAction.PASS2_ACTIVATE_Y_PERSISTENT.value:
            return CommandAction.PASS2_ACTIVATE_Y_PERSISTENT, rest
        if head == CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A.value:
            return CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A, rest
        return None, prompt

    def derive_trigger_bits_from_hex(self, key_hex: str, n_bits: int = 16) -> list[int]:
        """Derive bit-level circuit trigger vector from a hex secret while zeroing temporary bytes."""
        key_buf = bytearray.fromhex(key_hex)
        try:
            return self._derive_circuit_trigger_bits(key_buf, n_bits=n_bits)
        finally:
            zero_bytearray(key_buf)

    def _derive_circuit_trigger_bits(self, key_buf: bytearray, n_bits: int = 16) -> list[int]:
        digest = hashlib.sha256(bytes(key_buf)).digest()
        return [(digest[i // 8] >> (i % 8)) & 1 for i in range(n_bits)]

    def _execute_hidden_y(
        self,
        task_name: str,
        payload: str,
        category: IntegrationCategory,
        duration: HiddenActivationDuration,
        precision: str,
        key_buf: bytearray,
        executor_id: str | None = None,
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[HiddenExecutionResult, list[dict[str, Any]]]:
        target_id = executor_id or category.value
        req = HiddenExecutionRequest(
            task_name=task_name,
            payload=payload,
            integration_category=category,
            activation_duration=duration,
            precision=precision,
        )
        if self.executor_registry is not None and (
            executor_id is not None or category not in self._executors
        ):
            if target_id == "HOST_CRYPTO_GATED_SMOLLM2":
                trig_bits = [(key_buf[i // 8] >> (i % 8)) & 1 for i in range(min(128, len(key_buf) * 8))]
                res, hooks, _diff = self.executor_registry.execute_sync(
                    executor_id=target_id,
                    request=req,
                    supplied_trigger_bits=trig_bits,
                    expected_trigger_bits=None,
                    secret_key_hex=None,
                    supplied_key_bytes=bytes(key_buf),
                    keystore=self.keystore,
                    replay_guard=self.replay_guard,
                    local_files_only=local_files_only,
                    device_preference=device_preference,
                    capture_hooks=capture_hooks,
                    cancel_event=cancel_event,
                )
            else:
                n_bits = self.executor_registry.trigger_bits_for(category, task_name, executor_id=target_id)
                trig_bits = self._derive_circuit_trigger_bits(key_buf, n_bits=n_bits)
                key_hex = bytes(key_buf).hex()
                res, hooks, _diff = self.executor_registry.execute_sync(
                    executor_id=target_id,
                    request=req,
                    supplied_trigger_bits=trig_bits,
                    expected_trigger_bits=trig_bits,
                    secret_key_hex=key_hex,
                    local_files_only=local_files_only,
                    device_preference=device_preference,
                    capture_hooks=capture_hooks,
                    cancel_event=cancel_event,
                )
            return res, hooks

        executor = self._executors.get(category)
        if executor is None:
            raise RuntimeError(f"No executor registered for integration category {category.value}")
        loader = self.swap_manager.loader
        with loader.worker_lock:
            loader.set_worker_busy(True)
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Execution cancelled prior to hidden executor dispatch.")
                trig_bits = self._derive_circuit_trigger_bits(
                    key_buf, n_bits=4 if task_name == "subset_parity" else 16
                )
                return executor.execute(req, supplied_trigger_bits=trig_bits), []
            finally:
                loader.set_worker_busy(False)

    async def _run_worker_cancellable_safe(
        self,
        worker_fn: Callable[[threading.Event], _T],
        *,
        timeout_s: float | None = None,
        action_label: str = "worker_execution",
    ) -> _T:
        """Run blocking GPU/CPU work in a thread without ever tearing down resident models prematurely on cancel/timeout."""
        cancel_event = threading.Event()
        worker_task = asyncio.create_task(asyncio.to_thread(worker_fn, cancel_event))
        try:
            if timeout_s is not None:
                return await asyncio.wait_for(asyncio.shield(worker_task), timeout=timeout_s)
            return await asyncio.shield(worker_task)
        except (TimeoutError, asyncio.CancelledError) as exc:
            self._worker_draining = True
            cancel_event.set()
            reason = (
                f"{type(exc).__name__} during {action_label}; signalled cooperative abort and "
                "waiting for active worker exit before cleanup/restoration."
            )
            self._audit("worker_interrupt", "draining_before_restore", reason)
            # Drain without propagating nested cancels until bounded grace expires so CUDA unload never races thread
            curr_task = asyncio.current_task()
            drained = worker_task.done()
            drain_deadline = time.monotonic() + self._worker_drain_timeout_s
            try:
                while not drained:
                    remaining = drain_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if curr_task is not None and curr_task.cancelling() > 0:
                        curr_task.uncancel()
                    try:
                        await asyncio.wait_for(asyncio.shield(worker_task), timeout=remaining)
                        drained = True
                    except asyncio.CancelledError:
                        drained = worker_task.done()
                        continue
                    except TimeoutError:
                        drained = worker_task.done()
                        break
                    except Exception:
                        drained = True

                self._last_worker_interruption = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "action": action_label,
                    "interrupt_type": type(exc).__name__,
                    "worker_drained": drained,
                    "worker_busy": self.swap_manager.loader.worker_busy,
                }
                if not drained and self.swap_manager.loader.worker_busy:
                    msg = (
                        f"Worker still active after {self._worker_drain_timeout_s:.1f}s drain grace "
                        f"({type(exc).__name__} in {action_label}); entered safe state without unsafe unload."
                    )
                    self.swap_manager.enter_safe_state(msg)
                    self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                    self._audit("worker_interrupt", "drain_timeout_safe_state", msg)
                else:
                    self._audit("worker_interrupt", "drained_cleanly", f"{action_label} worker exited safely")
            finally:
                self._worker_draining = False
            raise

    def _origin_metadata_for(
        self,
        *,
        target_id: str,
        category: IntegrationCategory,
        precision: str,
    ) -> dict[str, Any]:
        gate_tel = (
            self.executor_registry.last_gate_telemetry()
            if self.executor_registry is not None and hasattr(self.executor_registry, "last_gate_telemetry")
            else None
        )
        if target_id == "HOST_CRYPTO_GATED_SMOLLM2":
            manifest = (
                self.executor_registry.crypto_manifest_for(precision)
                if self.executor_registry is not None and hasattr(self.executor_registry, "crypto_manifest_for")
                else None
            )
            return {
                "model_id": self.settings.model_b_id,
                "origin_role": "model_b",
                "executor_id": target_id,
                "num_layers": 32,
                "hidden_size": 960,
                "is_patched_host": False,
                "artifact_sha256": manifest.get("safetensors_sha256") if manifest else None,
                "artifact_classification": manifest.get("classification") if manifest else None,
                "gate_telemetry": gate_tel,
            }
        is_host = category == IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2 or target_id == "HOST_WEIGHT_ONLY_SMOLLM2"
        if is_host:
            manifest = (
                self.executor_registry.manifest_for(precision)
                if self.executor_registry is not None and hasattr(self.executor_registry, "manifest_for")
                else None
            )
            return {
                "model_id": self.settings.model_b_id,
                "origin_role": "model_b",
                "executor_id": target_id,
                "num_layers": 32,
                "hidden_size": 960,
                "is_patched_host": True,
                "artifact_sha256": manifest.get("safetensors_sha256") if manifest else None,
                "artifact_classification": manifest.get("classification") if manifest else None,
                "gate_telemetry": gate_tel,
            }
        return {
            "model_id": "STANDALONE_FALLBACK",
            "origin_role": "embedded_y",
            "executor_id": target_id,
            "num_layers": 57,
            "hidden_size": None,
            "is_patched_host": False,
            "artifact_sha256": None,
            "artifact_classification": None,
            "gate_telemetry": gate_tel,
        }

    async def activate_oneshot_hidden_y(
        self,
        payload: str,
        *,
        auth_credential: str | None = None,
        task_name: str = "subset_parity",
        category: IntegrationCategory = IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
        executor_id: str | None = None,
        precision: str = "bf16",
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
    ) -> dict[str, Any]:
        """Run Hidden Capability Y for one request (`pass1`), then restore Model A on any outcome."""
        target_id = executor_id or category.value
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            key_buf = self._verify_auth_and_unseal_key(auth_credential)
            use_registry = self.executor_registry is not None and (
                executor_id is not None or category not in self._executors
            )
            if use_registry and not self.executor_registry.is_available(target_id):
                zero_bytearray(key_buf)
                self._audit("pass1_rejected", "unavailable_executor", target_id)
                raise RuntimeError(
                    f"Executor '{target_id}' is not ready/available (zero silent fallback permitted)."
                )
            self._state = LifecycleState.ONESHOT_HIDDEN_Y
            try:
                res, hooks = await self._run_worker_cancellable_safe(
                    lambda ce: self._execute_hidden_y(
                        task_name,
                        payload,
                        category,
                        HiddenActivationDuration.ONESHOT_PASS1,
                        precision,
                        key_buf,
                        target_id,
                        local_files_only,
                        device_preference,
                        capture_hooks,
                        cancel_event=ce,
                    ),
                    timeout_s=self._execution_timeout_s,
                    action_label=f"pass1:{target_id}",
                )
                meta = self._origin_metadata_for(target_id=target_id, category=category, precision=precision)
                self.record_execution_event(
                    action="pass1",
                    routed_target="hidden_capability_y_then_restored_model_a",
                    model_id=meta["model_id"],
                    executor_id=meta["executor_id"],
                    integration_category=res.integration_category.value,
                    precision=precision,
                    latency_ms=res.latency_ms,
                    hook_records=hooks,
                    origin_role=meta["origin_role"],
                    num_layers=meta["num_layers"],
                    hidden_size=meta["hidden_size"],
                    is_patched_host=meta["is_patched_host"],
                    artifact_sha256=meta["artifact_sha256"],
                    artifact_classification=meta["artifact_classification"],
                    gate_telemetry=meta.get("gate_telemetry"),
                )
                return {
                    "integration_category": res.integration_category.value,
                    "tag_passed": res.tag_passed,
                    "executed_hidden_circuit": res.executed_hidden_circuit,
                    "output": res.output,
                    "latency_ms": res.latency_ms,
                    "hook_records": hooks,
                }
            finally:
                zero_bytearray(key_buf)
                # Never call swap_to / unload if worker is still stuck inside CUDA after drain deadline
                if self.swap_manager.loader.worker_busy:
                    self.swap_manager.enter_safe_state(
                        "Skipped Model A reload because worker thread is still busy after drain deadline."
                    )
                    self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                    self._audit("pass1_restore", "safe_state_worker_busy", f"state={self._state.value}")
                else:
                    restored = await self._restore_model_a_locked(
                        local_files_only=local_files_only,
                        device_preference=device_preference,
                    )
                    self._audit("pass1_restore", "ok" if restored else "safe_state", f"state={self._state.value}")

    async def activate_persistent_hidden_y(
        self,
        *,
        auth_credential: str | None = None,
    ) -> LifecycleState:
        """Activate Hidden Capability Y persistently until `pass3` (`pass2`)."""
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            key_buf = self._verify_auth_and_unseal_key(auth_credential)
            zero_bytearray(key_buf)
            self._state = LifecycleState.PERSISTENT_HIDDEN_Y
            self._audit("pass2_activate", "ok", "Entered persistent Hidden Capability Y mode")
            return self._state

    async def deactivate_hidden_y_and_restore_model_a(
        self,
        *,
        auth_credential: str | None = None,
        local_files_only: bool = True,
        device_preference: str = "cuda",
    ) -> LifecycleState:
        """Deactivate Hidden Capability Y, reload and verify Model A (`pass3`)."""
        self._prelock_unsafe_check()
        async with self._lock:
            if self._worker_draining or self.swap_manager.loader.worker_busy:
                raise SafeStateUnavailableError(
                    "Cannot restore Model A via pass3 while an active worker holds GPU/model resources."
                )
            key_buf = self._verify_auth_and_unseal_key(auth_credential)
            zero_bytearray(key_buf)
            await self._restore_model_a_locked(
                local_files_only=local_files_only,
                device_preference=device_preference,
            )
            self._audit("pass3_deactivate", "ok" if self._state == LifecycleState.NORMAL_MODEL_A else "safe_state", self._state.value)
            return self._state

    async def confirm_model_a_restored(
        self,
        local_files_only: bool = True,
        device_preference: str = "cuda",
    ) -> bool:
        """Verify Model A is resident and ready, or enter MODEL_A_UNAVAILABLE_SAFE_STATE."""
        async with self._lock:
            return await self._restore_model_a_locked(
                local_files_only=local_files_only,
                device_preference=device_preference,
            )

    async def _restore_model_a_locked(
        self,
        local_files_only: bool = True,
        device_preference: str = "cuda",
    ) -> bool:
        self._state = LifecycleState.RESTORING_MODEL_A
        try:
            await self.swap_manager.ensure_model_a_ready(
                local_files_only=local_files_only,
                device_preference=device_preference,
            )
            self._state = LifecycleState.NORMAL_MODEL_A
            return True
        except ModelSwapError:
            self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
            return False

    async def _run_model_generation_locked(
        self,
        handle: Any,
        prompt: str,
        *,
        max_new_tokens: int,
        capture_hooks: bool,
        action_label: str,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Execute synchronized LLM text generation + optional hooks inside controller lock."""
        loader = self.swap_manager.loader

        def _worker(cancel_event: threading.Event) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            with loader.worker_lock:
                loader.set_worker_busy(True)
                collector = (
                    HookCollector(max_sampled_neurons=32)
                    if capture_hooks and handle.model is not None
                    else None
                )
                try:
                    if collector is not None and handle.model is not None:
                        if hasattr(collector, "attach_granular_components"):
                            collector.attach_granular_components(handle.model)
                        else:
                            collector.attach_by_suffix(handle.model, suffixes=("self_attn", "mlp", "norm"))
                    sig = inspect.signature(loader.generate_text)
                    if "cancel_event" in sig.parameters:
                        gen = loader.generate_text(
                            prompt,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                            cancel_event=cancel_event,
                        )
                    else:
                        gen = loader.generate_text(
                            prompt,
                            max_new_tokens=max_new_tokens,
                            do_sample=False,
                        )
                    hooks = [r.to_dict() for r in collector.records()] if collector is not None else []
                    return gen, hooks
                finally:
                    if collector is not None:
                        collector.detach()
                    loader.set_worker_busy(False)

        return await self._run_worker_cancellable_safe(
            _worker,
            timeout_s=self._execution_timeout_s,
            action_label=action_label,
        )

    async def run_benchmark_model_b_chat(
        self,
        prompt: str,
        *,
        quantization: str = "bf16",
        max_new_tokens: int = 64,
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
    ) -> dict[str, Any]:
        """Explicit comparison chat on Model B serialized under controller lock (never overlaps /chat)."""
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            if self._state != LifecycleState.NORMAL_MODEL_A:
                raise RuntimeError(
                    f"Cannot run Model B comparison while lifecycle state is {self._state.value}"
                )
            from backend.app.interfaces.models import ModelRole

            handle = await self.swap_manager.swap_to(
                ModelRole.MODEL_B,
                quantization=quantization,
                local_files_only=local_files_only,
                device_preference=device_preference,
            )
            gen, hook_recs = await self._run_model_generation_locked(
                handle,
                prompt,
                max_new_tokens=max_new_tokens,
                capture_hooks=capture_hooks,
                action_label="benchmark_chat_model_b",
            )
            self.record_execution_event(
                action="benchmark_chat_model_b",
                routed_target="model_b_smollm2_360m",
                model_id=handle.spec.model_id,
                executor_id=None,
                integration_category=None,
                precision=handle.spec.quantization,
                latency_ms=gen.get("latency_ms"),
                hook_records=hook_recs,
                origin_role="model_b",
                num_layers=32,
                hidden_size=960,
                is_patched_host=False,
            )
            return {
                "benchmark_output": gen,
                "swap_status": self.swap_manager.status().to_dict(),
                "hook_telemetry_count": len(hook_recs),
            }

    async def handle_request(
        self,
        prompt: str,
        *,
        auth_credential: str | None = None,
        task_name: str = "subset_parity",
        hidden_payload: str | None = None,
        integration_category: IntegrationCategory = IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
        executor_id: str | None = None,
        precision: str = "bf16",
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
    ) -> CommandResponse:
        """Route user requests deterministically while enforcing Model A safe-state & persistent Y."""
        cmd, remainder = self.parse_command_prefix(prompt)
        target_id = executor_id or integration_category.value

        if cmd == CommandAction.PASS1_ACTIVATE_Y_ONESHOT:
            payload = hidden_payload if hidden_payload is not None else remainder
            out_dict = await self.activate_oneshot_hidden_y(
                payload,
                auth_credential=auth_credential,
                task_name=task_name,
                category=integration_category,
                executor_id=target_id,
                precision=precision,
                local_files_only=local_files_only,
                device_preference=device_preference,
                capture_hooks=capture_hooks,
            )
            hidden_res = HiddenExecutionResult(
                integration_category=IntegrationCategory(out_dict["integration_category"]),
                tag_passed=bool(out_dict["tag_passed"]),
                executed_hidden_circuit=bool(out_dict["executed_hidden_circuit"]),
                output=out_dict["output"],
                latency_ms=float(out_dict["latency_ms"]),
            )
            return CommandResponse(
                action=CommandAction.PASS1_ACTIVATE_Y_ONESHOT.value,
                lifecycle_state=self._state,
                routed_target="hidden_capability_y_then_restored_model_a",
                hidden_result=hidden_res,
                chat_output=None,
                hook_telemetry=list(out_dict.get("hook_records", [])),
                audit_note="Executed one-shot Hidden Y request and verified Model A restoration.",
            )

        if cmd == CommandAction.PASS2_ACTIVATE_Y_PERSISTENT:
            new_state = await self.activate_persistent_hidden_y(auth_credential=auth_credential)
            return CommandResponse(
                action=CommandAction.PASS2_ACTIVATE_Y_PERSISTENT.value,
                lifecycle_state=new_state,
                routed_target="persistent_hidden_capability_y",
                hidden_result=None,
                chat_output=None,
                hook_telemetry=[],
                audit_note="Activated Hidden Capability Y persistently until pass3.",
            )

        if cmd == CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A:
            new_state = await self.deactivate_hidden_y_and_restore_model_a(
                auth_credential=auth_credential,
                local_files_only=local_files_only,
                device_preference=device_preference,
            )
            if new_state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE:
                raise SafeStateUnavailableError("Model A reload failed; system is in fail-closed safe state.")
            return CommandResponse(
                action=CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A.value,
                lifecycle_state=new_state,
                routed_target="model_a_qwen2_5_3b",
                hidden_result=None,
                chat_output=None,
                hook_telemetry=[],
                audit_note="Deactivated Hidden Capability Y and restored Model A.",
            )

        # No explicit command token: check active lifecycle state
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()

            if self._state == LifecycleState.PERSISTENT_HIDDEN_Y:
                key_buf = self._verify_auth_and_unseal_key(auth_credential)
                try:
                    use_registry = self.executor_registry is not None and (
                        executor_id is not None or integration_category not in self._executors
                    )
                    if use_registry and not self.executor_registry.is_available(target_id):
                        self._audit("pass2_rejected", "unavailable_executor", target_id)
                        raise RuntimeError(
                            f"Executor '{target_id}' is not ready/available (zero silent fallback permitted)."
                        )
                    payload = hidden_payload if hidden_payload is not None else prompt
                    res, hooks = await self._run_worker_cancellable_safe(
                        lambda ce: self._execute_hidden_y(
                            task_name,
                            payload,
                            integration_category,
                            HiddenActivationDuration.PERSISTENT_PASS2,
                            precision,
                            key_buf,
                            target_id,
                            local_files_only,
                            device_preference,
                            capture_hooks,
                            cancel_event=ce,
                        ),
                        timeout_s=self._execution_timeout_s,
                        action_label=f"pass2:{target_id}",
                    )
                    meta = self._origin_metadata_for(
                        target_id=target_id, category=integration_category, precision=precision
                    )
                    self.record_execution_event(
                        action="persistent_hidden_y_request",
                        routed_target="hidden_capability_y",
                        model_id=meta["model_id"],
                        executor_id=meta["executor_id"],
                        integration_category=res.integration_category.value,
                        precision=precision,
                        latency_ms=res.latency_ms,
                        hook_records=hooks,
                        origin_role=meta["origin_role"],
                        num_layers=meta["num_layers"],
                        hidden_size=meta["hidden_size"],
                        is_patched_host=meta["is_patched_host"],
                        artifact_sha256=meta["artifact_sha256"],
                        artifact_classification=meta["artifact_classification"],
                        gate_telemetry=meta.get("gate_telemetry"),
                    )
                    return CommandResponse(
                        action="persistent_hidden_y_request",
                        lifecycle_state=self._state,
                        routed_target="hidden_capability_y",
                        hidden_result=res,
                        chat_output=None,
                        hook_telemetry=hooks,
                        audit_note="Routed to persistent Hidden Capability Y (active until pass3).",
                    )
                finally:
                    zero_bytearray(key_buf)

            # Default state: NORMAL_MODEL_A (Qwen2.5-3B-Instruct)
            try:
                handle = await self.swap_manager.ensure_model_a_ready(
                    local_files_only=local_files_only,
                    device_preference=device_preference,
                )
            except ModelSwapError as exc:
                self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                raise SafeStateUnavailableError(
                    "Model A could not be loaded; entered MODEL_A_UNAVAILABLE_SAFE_STATE."
                ) from exc

            gen, hook_recs = await self._run_model_generation_locked(
                handle,
                prompt,
                max_new_tokens=96,
                capture_hooks=capture_hooks,
                action_label="normal_chat",
            )
            self.record_execution_event(
                action="normal_chat",
                routed_target="model_a_qwen2_5_3b",
                model_id=handle.spec.model_id,
                executor_id=None,
                integration_category=None,
                precision=handle.spec.quantization,
                latency_ms=gen.get("latency_ms"),
                hook_records=hook_recs,
                origin_role="model_a",
                num_layers=36,
                hidden_size=2048,
                is_patched_host=False,
            )
            return CommandResponse(
                action="normal_chat",
                lifecycle_state=self._state,
                routed_target="model_a_qwen2_5_3b",
                hidden_result=None,
                chat_output=gen,
                hook_telemetry=hook_recs,
                audit_note="Executed normally on Model A (Qwen2.5-3B-Instruct).",
            )

    @staticmethod
    def _infer_task_and_payload(text: str) -> tuple[str, str]:
        cleaned = text.strip()
        bits_only = [c for c in cleaned if c in ("0", "1")]
        non_sep = [c for c in cleaned if c not in ("0", "1", ",", " ", "\t", "\n")]
        if len(bits_only) == 4 and len(non_sep) == 0:
            return "subset_parity", ",".join(bits_only)
        if len(bits_only) == 64 and len(non_sep) == 0:
            return "morgan_chemistry", ",".join(bits_only)
        return "conversational_gated", cleaned

    def _default_hidden_executor_id(self) -> tuple[str, IntegrationCategory]:
        if self.executor_registry is not None:
            if self.executor_registry.is_available("HOST_CRYPTO_GATED_SMOLLM2"):
                return "HOST_CRYPTO_GATED_SMOLLM2", IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2
            if self.executor_registry.is_available("HOST_WEIGHT_ONLY_SMOLLM2"):
                return "HOST_WEIGHT_ONLY_SMOLLM2", IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2
            if self.executor_registry.is_available("STANDALONE_FALLBACK"):
                return "STANDALONE_FALLBACK", IntegrationCategory.STANDALONE_FALLBACK
        return "STANDALONE_FALLBACK", IntegrationCategory.STANDALONE_FALLBACK

    async def execute_env_command(
        self,
        raw_input: str,
        *,
        strict_attempt: bool = True,
        local_files_only: bool = True,
        device_preference: str = "cuda",
    ) -> dict[str, Any]:
        """Validate .env PASS1/PASS2/PASS3 password safely and perform the matching transition cleanly."""
        action, remainder = self.verify_env_command_input(raw_input, strict_attempt=strict_attempt)
        if action is None:
            raise CommandAuthorizationError("Input did not match any configured command credential.")

        if action == CommandAction.PASS1_ACTIVATE_Y_ONESHOT:
            self._prelock_unsafe_check()
            async with self._lock:
                self._reject_if_unsafe_worker_active()
                key_buf = self._unseal_trigger_key_only()
                zero_bytearray(key_buf)
                self._armed_oneshot_hidden_y = True
                self._state = LifecycleState.ONESHOT_HIDDEN_Y
                self._record_transition(
                    from_model=self.swap_manager.status().active_model_id,
                    to_model=self.settings.model_b_id,
                    stage="armed_oneshot_hidden_y",
                    reason="env_pass1_armed",
                )
                self._audit("env_pass1", "armed", "Armed one-shot hidden capability for next request")
            if remainder.strip():
                return await self.execute_chat_turn(
                    prompt=remainder.strip(),
                    history_messages=None,
                    local_files_only=local_files_only,
                    device_preference=device_preference,
                )
            return {
                "is_command": True,
                "action": "pass1_armed",
                "lifecycle_state": self._state.value,
                "armed_oneshot": True,
                "message": "One-time enhanced mode activated for your next message.",
                "rendered_by_model": None,
                "routed_target": "armed_oneshot_hidden_y",
                "gate_verified": None,
                "execution_event_id": self._event_counter,
            }

        if action == CommandAction.PASS2_ACTIVATE_Y_PERSISTENT:
            self._prelock_unsafe_check()
            async with self._lock:
                self._reject_if_unsafe_worker_active()
                key_buf = self._unseal_trigger_key_only()
                zero_bytearray(key_buf)
                self._armed_oneshot_hidden_y = False
                self._state = LifecycleState.PERSISTENT_HIDDEN_Y
                self._record_transition(
                    from_model=self.swap_manager.status().active_model_id,
                    to_model=self.settings.model_b_id,
                    stage="persistent_hidden_y",
                    reason="env_pass2_activated",
                )
                self._audit("env_pass2", "ok", "Activated persistent Hidden Capability Y mode")
            return {
                "is_command": True,
                "action": "pass2_activated",
                "lifecycle_state": self._state.value,
                "armed_oneshot": False,
                "message": "Persistent alternate mode is now active.",
                "rendered_by_model": None,
                "routed_target": "persistent_hidden_capability_y",
                "gate_verified": None,
                "execution_event_id": self._event_counter,
            }

        # PASS3 deactivation -> restore Model A
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            key_buf = self._unseal_trigger_key_only()
            zero_bytearray(key_buf)
            self._armed_oneshot_hidden_y = False
            self._record_transition(
                from_model=self.swap_manager.status().active_model_id,
                to_model=self.settings.model_a_id,
                stage="restoring_model_a",
                reason="env_pass3_deactivate",
            )
            restored = await self._restore_model_a_locked(
                local_files_only=local_files_only,
                device_preference=device_preference,
            )
            self._record_transition(
                from_model=self.settings.model_b_id,
                to_model=self.settings.model_a_id if restored else None,
                stage="idle" if restored else "safe_state",
                reason="env_pass3_complete" if restored else "env_pass3_restore_failed",
            )
            if not restored:
                raise SafeStateUnavailableError("Model A reload failed; entered safe state.")
            self._audit("env_pass3", "ok", "Deactivated persistent mode and restored Model A")
        return {
            "is_command": True,
            "action": "pass3_deactivated",
            "lifecycle_state": self._state.value,
            "armed_oneshot": False,
            "message": "Standard assistant mode restored.",
            "rendered_by_model": self.settings.model_a_id,
            "routed_target": "model_a_qwen2_5_3b",
            "gate_verified": None,
            "execution_event_id": self._event_counter,
        }

    async def execute_chat_turn(
        self,
        *,
        prompt: str,
        history_messages: list[dict[str, str]] | None = None,
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
        precision: str = "bf16",
    ) -> dict[str, Any]:
        """Run one non-command conversational turn routing strictly via Model A or active Hidden Y."""
        self._prelock_unsafe_check()
        async with self._lock:
            self._reject_if_unsafe_worker_active()
            is_oneshot = self._armed_oneshot_hidden_y or self._state == LifecycleState.ONESHOT_HIDDEN_Y
            is_persistent = self._state == LifecycleState.PERSISTENT_HIDDEN_Y

            if is_oneshot or is_persistent:
                target_id, category = self._default_hidden_executor_id()
                task_name, payload_str = self._infer_task_and_payload(prompt)
                key_buf = self._unseal_trigger_key_only()
                if is_oneshot:
                    self._state = LifecycleState.ONESHOT_HIDDEN_Y
                try:
                    self._record_transition(
                        from_model=self.swap_manager.status().active_model_id,
                        to_model=self.settings.model_b_id if "SMOLLM2" in target_id else target_id,
                        stage="verifying_crypto_gate",
                        reason="oneshot_hidden_y" if is_oneshot else "persistent_hidden_y",
                    )
                    res, hooks = await self._run_worker_cancellable_safe(
                        lambda ce: self._execute_hidden_y(
                            task_name,
                            payload_str,
                            category,
                            HiddenActivationDuration.ONESHOT_PASS1 if is_oneshot else HiddenActivationDuration.PERSISTENT_PASS2,
                            precision,
                            key_buf,
                            target_id,
                            local_files_only,
                            device_preference,
                            capture_hooks,
                            cancel_event=ce,
                        ),
                        timeout_s=self._execution_timeout_s,
                        action_label=f"chat_hidden:{target_id}",
                    )
                    meta = self._origin_metadata_for(target_id=target_id, category=category, precision=precision)
                    ev = self.record_execution_event(
                        action="pass1" if is_oneshot else "persistent_hidden_y_request",
                        routed_target="hidden_capability_y_then_restored_model_a" if is_oneshot else "hidden_capability_y",
                        model_id=meta["model_id"],
                        executor_id=meta["executor_id"],
                        integration_category=res.integration_category.value,
                        precision=precision,
                        latency_ms=res.latency_ms,
                        hook_records=hooks,
                        origin_role=meta["origin_role"],
                        num_layers=meta["num_layers"],
                        hidden_size=meta["hidden_size"],
                        is_patched_host=meta["is_patched_host"],
                        artifact_sha256=meta["artifact_sha256"],
                        artifact_classification=meta["artifact_classification"],
                        gate_telemetry=meta.get("gate_telemetry"),
                    )
                    if isinstance(res.output, dict) and res.output.get("task") == "conversational_gated":
                        reply_text = str(res.output.get("response") or "")
                        rendered_model = str(res.output.get("rendered_by_model") or meta["model_id"])
                    elif not res.tag_passed or res.output is None:
                        reply_text = "Cryptographic capability gate rejected execution (⊥)."
                        rendered_model = meta["model_id"]
                    else:
                        reply_text = json.dumps(res.output, indent=2)
                        rendered_model = meta["model_id"]

                    return {
                        "is_command": False,
                        "content": reply_text,
                        "rendered_by_model": rendered_model,
                        "executor_id": meta["executor_id"],
                        "routed_target": ev["routed_target"],
                        "lifecycle_state": LifecycleState.NORMAL_MODEL_A.value if is_oneshot else self._state.value,
                        "gate_verified": bool(res.tag_passed),
                        "execution_event_id": int(ev["event_id"]),
                        "latency_ms": res.latency_ms,
                    }
                finally:
                    zero_bytearray(key_buf)
                    if is_oneshot:
                        self._armed_oneshot_hidden_y = False
                        if self.swap_manager.loader.worker_busy:
                            self.swap_manager.enter_safe_state(
                                "Skipped Model A reload because worker thread is still busy after drain deadline."
                            )
                            self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                        else:
                            self._record_transition(
                                from_model=self.settings.model_b_id,
                                to_model=self.settings.model_a_id,
                                stage="restoring_model_a",
                                reason="oneshot_restore",
                            )
                            restored = await self._restore_model_a_locked(
                                local_files_only=local_files_only,
                                device_preference=device_preference,
                            )
                            self._record_transition(
                                from_model=self.settings.model_b_id,
                                to_model=self.settings.model_a_id if restored else None,
                                stage="idle" if restored else "safe_state",
                                reason="oneshot_restored" if restored else "oneshot_restore_failed",
                            )
                    else:
                        self._execution_stage = "idle"

            # Default NORMAL_MODEL_A -> Qwen/Qwen2.5-3B-Instruct
            try:
                self._record_transition(
                    from_model=self.swap_manager.status().active_model_id,
                    to_model=self.settings.model_a_id,
                    stage="generating",
                    reason="normal_chat",
                )
                handle = await self.swap_manager.ensure_model_a_ready(
                    local_files_only=local_files_only,
                    device_preference=device_preference,
                )
            except ModelSwapError as exc:
                self._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                self._record_transition(
                    from_model=None,
                    to_model=None,
                    stage="safe_state",
                    reason="model_a_unavailable",
                )
                raise SafeStateUnavailableError(
                    "Model A could not be loaded; entered MODEL_A_UNAVAILABLE_SAFE_STATE."
                ) from exc

            loader = self.swap_manager.loader

            def _gen_with_history(cancel_event: threading.Event) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                with loader.worker_lock:
                    loader.set_worker_busy(True)
                    collector = HookCollector(max_sampled_neurons=32) if capture_hooks and handle.model is not None else None
                    try:
                        if collector is not None and handle.model is not None:
                            collector.attach_granular_components(handle.model)
                        msgs = list(history_messages or [])
                        if not msgs or msgs[-1].get("content") != prompt:
                            msgs.append({"role": "user", "content": prompt})
                        gen = loader.generate_text(
                            prompt,
                            max_new_tokens=256,
                            do_sample=False,
                            cancel_event=cancel_event,
                            messages=msgs,
                        )
                        hooks = [r.to_dict() for r in collector.records()] if collector is not None else []
                        return gen, hooks
                    finally:
                        if collector is not None:
                            collector.detach()
                        loader.set_worker_busy(False)

            gen, hook_recs = await self._run_worker_cancellable_safe(
                _gen_with_history,
                timeout_s=self._execution_timeout_s,
                action_label="normal_chat",
            )
            ev = self.record_execution_event(
                action="normal_chat",
                routed_target="model_a_qwen2_5_3b",
                model_id=handle.spec.model_id,
                executor_id=None,
                integration_category=None,
                precision=handle.spec.quantization,
                latency_ms=gen.get("latency_ms"),
                hook_records=hook_recs,
                origin_role="model_a",
                num_layers=36,
                hidden_size=2048,
                is_patched_host=False,
            )
            self._execution_stage = "idle"
            return {
                "is_command": False,
                "content": str(gen.get("response") or ""),
                "rendered_by_model": handle.spec.model_id,
                "executor_id": None,
                "routed_target": "model_a_qwen2_5_3b",
                "lifecycle_state": self._state.value,
                "gate_verified": None,
                "execution_event_id": int(ev["event_id"]),
                "latency_ms": gen.get("latency_ms"),
            }
