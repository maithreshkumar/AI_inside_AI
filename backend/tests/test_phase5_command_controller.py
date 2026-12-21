"""Phase 5 Command Controller, Security, Rate-Limiting, Concurrency, Cancellation, & API tests."""

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.interfaces.hidden_capability import (
    HiddenCapabilityExecutor,
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.main import create_app
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.command_controller import (
    CommandAuthorizationError,
    HardenedCommandController,
    RateLimitExceededError,
    SafeStateUnavailableError,
)
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore
from backend.app.storage.database import SQLiteMetadataStore


class _MockLLM(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.proj(x)


class _MockLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, fail_on_restore: bool = False) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self.fail_on_restore = fail_on_restore
        self.load_calls: list[str] = []

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        self.load_calls.append(spec.model_id)
        if self.fail_on_restore and len(self.load_calls) >= 2:
            raise OSError("Simulated Model A reload corruption")
        handle = LoadedModelHandle(
            spec=spec,
            model=_MockLLM(),
            tokenizer=SimpleNamespace(),
            load_time_s=0.01,
            allocated_vram_mib=1969.0 if spec.role == ModelRole.MODEL_A else 690.0,
            reserved_vram_mib=2030.0,
            free_vram_mib_after_load=3000.0,
        )
        self._active = handle
        return handle

    def generate_text(self, prompt: str, max_new_tokens: int = 64, do_sample: bool = False, apply_chat_template: bool = True):
        assert self._active is not None
        return {
            "model_id": self._active.spec.model_id,
            "role": self._active.spec.role.value,
            "quantization": self._active.spec.quantization,
            "prompt_tokens": 5,
            "generated_tokens": 3,
            "latency_ms": 1.0,
            "tokens_per_sec": 3000.0,
            "response": f"ModelA reply to: {prompt}",
        }


class _MockHiddenExecutor(HiddenCapabilityExecutor):
    def __init__(self, category: IntegrationCategory, delay_s: float = 0.0, should_fail: bool = False) -> None:
        self._category = category
        self.delay_s = delay_s
        self.should_fail = should_fail
        self.calls: list[tuple[str, str]] = []

    @property
    def category(self) -> IntegrationCategory:
        return self._category

    def execute(self, request: HiddenExecutionRequest, supplied_trigger_bits=None) -> HiddenExecutionResult:
        if self.delay_s > 0:
            import time

            time.sleep(self.delay_s)
        if self.should_fail:
            raise RuntimeError("Injected Hidden Y fault")
        self.calls.append((request.task_name, request.payload))
        return HiddenExecutionResult(
            integration_category=self._category,
            tag_passed=True,
            executed_hidden_circuit=True,
            output={"prediction_bit": 1, "payload": request.payload},
            latency_ms=2.5,
        )


def _make_controller(tmp_path: Path, fail_on_restore: bool = False, delay_s: float = 0.0, should_fail: bool = False):
    cfg = AppSettings(sqlite_db_path=tmp_path / "cmd.db", hf_cache_dir=tmp_path / "hf")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "keystore.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    db.initialize(cfg.phase, {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})

    keystore = ProtectedKeystore(sec.keystore_dpapi_path)
    authenticator = Argon2Authenticator(sec)
    keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": authenticator.hash_credential("correct-test-passphrase-123")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    loader = _MockLoader(tmp_path, fail_on_restore=fail_on_restore)
    swap = SingleSlotSwapManager(cfg, loader, db=db)
    ctrl = HardenedCommandController(
        cfg, sec, keystore, swap, db=db, rate_limit_max_failures=3, execution_timeout_s=2.0
    )
    exec_mock = _MockHiddenExecutor(IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2, delay_s=delay_s, should_fail=should_fail)
    ctrl.register_executor(exec_mock)
    return ctrl, exec_mock, loader, cfg, sec


@pytest.mark.anyio
async def test_pass1_oneshot_runs_hidden_y_and_restores_model_a_never_model_b(tmp_path: Path) -> None:
    ctrl, exec_mock, loader, cfg, _ = _make_controller(tmp_path)

    res = await ctrl.handle_request(
        "pass1 1010",
        auth_credential="correct-test-passphrase-123",
        device_preference="cpu",
        capture_hooks=False,
    )
    assert res.action == "pass1"
    assert res.lifecycle_state == LifecycleState.NORMAL_MODEL_A
    assert res.hidden_result is not None and res.hidden_result.tag_passed is True
    assert cfg.model_b_id not in loader.load_calls

    # Follow-up normal message must go directly to Model A (not Hidden Y or Model B)
    chat = await ctrl.handle_request("hello", device_preference="cpu", capture_hooks=False)
    assert chat.routed_target == "model_a_qwen2_5_3b"
    assert len(exec_mock.calls) == 1


@pytest.mark.anyio
async def test_pass2_persistent_until_pass3_and_wrong_auth_rejected_with_rate_limit(tmp_path: Path) -> None:
    ctrl, exec_mock, _, _, _ = _make_controller(tmp_path)

    # Wrong credentials rejected cleanly, triggering rate limit on 4th try
    for _ in range(3):
        with pytest.raises(CommandAuthorizationError):
            await ctrl.handle_request("pass2", auth_credential="wrong-passphrase")
    with pytest.raises(RateLimitExceededError):
        await ctrl.handle_request("pass2", auth_credential="correct-test-passphrase-123")

    # Fresh controller tests pass2 -> multiple Y requests -> pass3 -> Model A restored
    ctrl2, exec2, loader2, cfg2, _ = _make_controller(tmp_path / "sub")
    r_p2 = await ctrl2.handle_request("pass2", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert r_p2.lifecycle_state == LifecycleState.PERSISTENT_HIDDEN_Y

    y1 = await ctrl2.handle_request("1101", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    y2 = await ctrl2.handle_request("0110", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert y1.routed_target == "hidden_capability_y"
    assert y2.routed_target == "hidden_capability_y"
    assert len(exec2.calls) == 2
    assert cfg2.model_b_id not in loader2.load_calls

    r_p3 = await ctrl2.handle_request("pass3", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert r_p3.lifecycle_state == LifecycleState.NORMAL_MODEL_A

    chat = await ctrl2.handle_request("hi", device_preference="cpu", capture_hooks=False)
    assert chat.routed_target == "model_a_qwen2_5_3b"


@pytest.mark.anyio
async def test_pass1_restores_model_a_after_error_and_safe_state_on_reload_failure(tmp_path: Path) -> None:
    ctrl, _, _, _, _ = _make_controller(tmp_path, should_fail=True)
    with pytest.raises(RuntimeError, match="Injected Hidden Y fault"):
        await ctrl.handle_request("pass1 1010", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert ctrl.current_state() == LifecycleState.NORMAL_MODEL_A

    # Concurrency test: concurrent normal chat cannot steal or extend pass1 slot
    ctrl_conc, exec_conc, _, _, _ = _make_controller(tmp_path / "conc", delay_s=0.15)
    t_pass1 = asyncio.create_task(
        ctrl_conc.handle_request("pass1 1111", auth_credential="correct-test-passphrase-123", device_preference="cpu", capture_hooks=False)
    )
    await asyncio.sleep(0.02)
    t_normal = asyncio.create_task(ctrl_conc.handle_request("normal query", device_preference="cpu", capture_hooks=False))
    res_p1, res_norm = await asyncio.gather(t_pass1, t_normal)
    assert res_p1.action == "pass1"
    assert res_norm.routed_target == "model_a_qwen2_5_3b"
    assert len(exec_conc.calls) == 1

    # Timeout test on pass1 unconditionally restores Model A
    ctrl_to, _, _, _, _ = _make_controller(tmp_path / "timeout", delay_s=0.5)
    ctrl_to._execution_timeout_s = 0.05
    with pytest.raises(TimeoutError):
        await ctrl_to.handle_request("pass1 1010", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert ctrl_to.current_state() == LifecycleState.NORMAL_MODEL_A

    # Cancellation test on pass1 unconditionally restores Model A
    ctrl_can, _, _, _, _ = _make_controller(tmp_path / "cancel", delay_s=0.4)
    t_can = asyncio.create_task(
        ctrl_can.handle_request("pass1 1010", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    )
    await asyncio.sleep(0.05)
    t_can.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_can
    assert ctrl_can.current_state() == LifecycleState.NORMAL_MODEL_A

    # Failed Model A reload enters safe state and refuses silent routing to Model B or Y
    ctrl_fail, _, loader_fail, _, _ = _make_controller(tmp_path / "fail", fail_on_restore=True)
    await ctrl_fail.handle_request("hi first", device_preference="cpu", capture_hooks=False)
    # Simulate host VRAM swap away from Model A before pass3 tries to reload Model A
    loader_fail.unload()
    r_p2 = await ctrl_fail.handle_request("pass2", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert r_p2.lifecycle_state == LifecycleState.PERSISTENT_HIDDEN_Y
    with pytest.raises(SafeStateUnavailableError):
        await ctrl_fail.handle_request("pass3", auth_credential="correct-test-passphrase-123", device_preference="cpu")
    assert ctrl_fail.current_state() == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    with pytest.raises(SafeStateUnavailableError):
        await ctrl_fail.handle_request("normal query", device_preference="cpu", capture_hooks=False)


def test_phase5_api_provisioning_and_visualizer_and_never_leaks_secrets(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "api5.db", hf_cache_dir=tmp_path / "hf")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "api5.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)
    with TestClient(app) as client:
        prov = client.post(
            "/api/v1/security/provision-local-keystore",
            json={"new_auth_credential": "operator-secret-xyz"},
        )
        assert prov.status_code == 200
        assert "trigger_key_hex" not in prov.text
        assert "operator-secret-xyz" not in prov.text

        vis = client.get("/api/v1/visualizer/snapshot?category=HOST_WEIGHT_ONLY_SMOLLM2")
        assert vis.status_code == 200
        vdata = vis.json()
        assert len(vdata["level1_graph"]["nodes"]) == 34  # embed + 32 blocks + head
        assert vdata["has_live_hook_telemetry"] is False

        exp = client.get("/api/v1/experiments")
        assert exp.status_code == 200
