"""Phase 8.1 Concurrency Hardening & V1-V8 Stress Tests (Barriers, Locks, Busy-Worker Protection & Safe Shutdown)."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.interfaces.hidden_capability import (
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.main import create_app
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import ModelSwapError, SingleSlotSwapManager
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.command_controller import (
    HardenedCommandController,
    SafeStateUnavailableError,
)
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore


class _TinyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = torch.nn.Linear(8, 8)
        self.mlp = torch.nn.Linear(8, 8)


class _TinyModel(torch.nn.Module):
    def __init__(self, n_layers: int) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_TinyBlock() for _ in range(n_layers)])
        self.model.norm = torch.nn.LayerNorm(8)


class _BarrierAwareLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, barrier: threading.Event | None = None, delay_s: float = 0.05) -> None:
        super().__init__(hf_cache_dir=tmp_path, cuda_device_index=0, max_vram_gb=5.5)
        self.barrier = barrier
        self.delay_s = delay_s
        self.unload_while_busy_violations: list[str] = []
        self.concurrent_inference_count = 0
        self.max_concurrent_inference = 0
        self._guard = threading.RLock()

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu") -> LoadedModelHandle:
        with self._guard:
            if self._active is not None:
                self.unload()
            mdl = _TinyModel(36 if spec.role == ModelRole.MODEL_A else 32)
            handle = LoadedModelHandle(
                spec=spec,
                model=mdl,
                tokenizer=SimpleNamespace(),
                load_time_s=0.01,
                allocated_vram_mib=1969.0 if spec.role == ModelRole.MODEL_A else 690.0,
                reserved_vram_mib=2000.0,
                free_vram_mib_after_load=3000.0,
            )
            self._active = handle
            return handle

    def unload(self) -> None:
        with self._guard:
            if self.concurrent_inference_count > 0:
                self.unload_while_busy_violations.append("unload() executed during active inference!")
            self._resident_patched = False
            self._patch_metadata = None
            self._active = None

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        apply_chat_template: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._guard:
            self.concurrent_inference_count += 1
            self.max_concurrent_inference = max(self.max_concurrent_inference, self.concurrent_inference_count)
            spec = self._active.spec
        try:
            if self.barrier is not None:
                # Hold deterministically until barrier is released or deadline hits
                self.barrier.wait(timeout=1.2)
            else:
                steps = max(1, int(self.delay_s / 0.01))
                for _ in range(steps):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    time.sleep(0.01)
            return {
                "model_id": spec.model_id,
                "role": spec.role.value,
                "quantization": spec.quantization,
                "prompt_tokens": 4,
                "generated_tokens": 2,
                "latency_ms": 10.0,
                "tokens_per_sec": 200.0,
                "response": f"ok:{prompt}",
                "cancelled_early": bool(cancel_event and cancel_event.is_set()),
            }
        finally:
            with self._guard:
                self.concurrent_inference_count -= 1


def _make_v81_setup(
    tmp_path: Path,
    *,
    barrier: threading.Event | None = None,
    delay_s: float = 0.04,
    timeout_s: float = 10.0,
    drain_timeout_s: float = 2.0,
    raise_in_worker: bool = False,
):
    cfg = AppSettings(sqlite_db_path=tmp_path / "p81.db", hf_cache_dir=tmp_path / "hf")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "p81.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)
    app.state.db.initialize(cfg.phase, {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})

    loader = _BarrierAwareLoader(cfg.hf_cache_dir, barrier=barrier, delay_s=delay_s)
    swap = SingleSlotSwapManager(cfg, loader, db=app.state.db)

    class _MockReg(ExecutorRegistry):
        def __init__(self) -> None:
            super().__init__(settings=cfg, swap_manager=swap, artifact_dir=Path("models/phase7_host_artifacts"))
            self.active_workers = 0
            self.max_active_workers = 0

        def list_statuses(self):
            out = super().list_statuses()
            for r in out:
                if r.executor_id == "HOST_WEIGHT_ONLY_SMOLLM2" and self._weight_only_manifests:
                    r.ready = True
                    r.status = "READY_LAZY_GPU_ARTIFACT"
            return out

        def execute_sync(
            self,
            *,
            executor_id: str,
            request: HiddenExecutionRequest,
            supplied_trigger_bits: list[int] | None,
            expected_trigger_bits: list[int] | None = None,
            secret_key_hex: str | None = None,
            local_files_only: bool = True,
            device_preference: str = "cuda",
            capture_hooks: bool = True,
            cancel_event: threading.Event | None = None,
        ):
            if executor_id == "STANDALONE_FALLBACK":
                return super().execute_sync(
                    executor_id=executor_id,
                    request=request,
                    supplied_trigger_bits=supplied_trigger_bits,
                    cancel_event=cancel_event,
                )
            with loader.worker_lock:
                loader.set_worker_busy(True)
                self.active_workers += 1
                self.max_active_workers = max(self.max_active_workers, self.active_workers)
                try:
                    spec = swap.spec_for_role(ModelRole.MODEL_B, quantization="bf16")
                    loader.load(spec, local_files_only=True, device_preference="cpu")
                    if raise_in_worker:
                        raise RuntimeError("Simulated GPU worker failure")
                    if barrier is not None:
                        barrier.wait(timeout=1.2)
                    else:
                        steps = max(1, int(delay_s / 0.01))
                        for _ in range(steps):
                            if cancel_event is not None and cancel_event.is_set() and drain_timeout_s > 0.2:
                                break
                            time.sleep(0.01)
                    return (
                        HiddenExecutionResult(
                            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
                            tag_passed=True,
                            executed_hidden_circuit=True,
                            output={"prediction_bit": 1, "task": request.task_name},
                            latency_ms=10.0,
                        ),
                        [],
                        None,
                    )
                finally:
                    loader.unload()
                    self.active_workers -= 1
                    loader.set_worker_busy(False)

    reg = _MockReg()
    ctrl = HardenedCommandController(
        cfg,
        sec,
        ProtectedKeystore(sec.keystore_dpapi_path),
        swap,
        db=app.state.db,
        execution_timeout_s=timeout_s,
        worker_drain_timeout_s=drain_timeout_s,
        executor_registry=reg,
    )
    st_exec = StandaloneFallbackExecutor(device=torch.device("cpu"))
    ctrl.register_executor(st_exec)
    ctrl.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(sec).hash_credential("v81-secret-pass")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    app.state.model_loader = loader
    app.state.swap_manager = swap
    app.state.executor_registry = reg
    app.state.command_controller = ctrl
    return app, ctrl, swap, loader, reg


@pytest.mark.anyio
async def test_v1_v2_v3_v7_v8_concurrent_keystore_exceptions_and_drain(tmp_path: Path) -> None:
    # V1 + V7: Simultaneous normal_chat, benchmark_chat, pass1, and provision_local_keystore
    app, ctrl, _, loader, reg = _make_v81_setup(tmp_path / "v1_v7", delay_s=0.04)
    r_c1, r_b1, r_p1, r_prov = await asyncio.gather(
        ctrl.handle_request("hi 1", device_preference="cpu"),
        ctrl.run_benchmark_model_b_chat("bench 1", device_preference="cpu"),
        ctrl.handle_request(
            "pass1 1010",
            auth_credential="v81-secret-pass",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        ),
        ctrl.provision_local_keystore(new_auth_credential="v81-rotated-pass", current_auth_credential="v81-secret-pass"),
    )
    assert r_c1.routed_target == "model_a_qwen2_5_3b"
    assert r_b1["benchmark_output"]["role"] == "model_b"
    assert r_p1.lifecycle_state == LifecycleState.NORMAL_MODEL_A
    assert r_prov["provisioned"] is True
    assert loader.max_concurrent_inference <= 1
    assert reg.max_active_workers <= 1
    assert loader.unload_while_busy_violations == []

    # V8: Worker exception releases all locks & restores Model A
    _, ctrl_err, _, loader_err, _ = _make_v81_setup(tmp_path / "v8_err", raise_in_worker=True)
    with pytest.raises(RuntimeError, match="Simulated GPU worker failure"):
        await ctrl_err.handle_request(
            "pass1 1010",
            auth_credential="v81-secret-pass",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )
    assert loader_err.worker_busy is False
    assert ctrl_err.current_state() == LifecycleState.NORMAL_MODEL_A
    follow = await ctrl_err.handle_request("recovered?", device_preference="cpu")
    assert follow.routed_target == "model_a_qwen2_5_3b"

    # V2 + V3: Timeout and Cancellation preserve worker_busy integrity until worker exits
    _, ctrl_to, _, loader_to, _ = _make_v81_setup(tmp_path / "v2_to", delay_s=0.25, timeout_s=0.04, drain_timeout_s=2.0)
    with pytest.raises(TimeoutError):
        await ctrl_to.handle_request("timeout normal", device_preference="cpu")
    assert loader_to.worker_busy is False
    assert ctrl_to.last_worker_interruption()["worker_drained"] is True
    assert ctrl_to.current_state() == LifecycleState.NORMAL_MODEL_A


@pytest.mark.anyio
async def test_v4_v5_v6_busy_worker_rejections_blocked_swap_and_safe_shutdown(tmp_path: Path) -> None:
    barrier = threading.Event()
    app, ctrl, swap, loader, _ = _make_v81_setup(
        tmp_path / "v4_v5_v6",
        barrier=barrier,
        timeout_s=0.05,
        drain_timeout_s=0.05,
    )
    # 1. Start pass1 that blocks past both execution_timeout & drain_timeout
    with pytest.raises(TimeoutError):
        await ctrl.handle_request(
            "pass1 1010",
            auth_credential="v81-secret-pass",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )

    # Worker is STILL holding barrier inside thread! Verify V4 & V5 immediately:
    assert loader.worker_busy is True
    assert ctrl.current_state() == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE

    # V4: New /chat, /benchmark/chat, pass2, pass3, provision MUST all reject fail-closed immediately
    with pytest.raises(SafeStateUnavailableError):
        await ctrl.handle_request("blocked normal chat", device_preference="cpu")
    with pytest.raises(SafeStateUnavailableError):
        await ctrl.run_benchmark_model_b_chat("blocked bench", device_preference="cpu")
    with pytest.raises(SafeStateUnavailableError):
        await ctrl.handle_request("pass3", auth_credential="v81-secret-pass", device_preference="cpu")
    with pytest.raises(SafeStateUnavailableError):
        await ctrl.provision_local_keystore(new_auth_credential="new-cred-1234", current_auth_credential="v81-secret-pass")

    # V5: Direct swap_manager.swap_to MUST reject while loader.worker_busy is True
    with pytest.raises(ModelSwapError, match="worker thread holds GPU"):
        await swap.swap_to(ModelRole.MODEL_B, device_preference="cpu")

    # V6: Lifespan shutdown triggered while worker still holds barrier skips forced unload cleanly
    async with app.router.lifespan_context(app):
        assert loader.worker_busy is True
    assert swap.status().lifecycle_state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    assert loader.unload_while_busy_violations == []

    # Release barrier cleanly so worker finishes without orphan leaks
    barrier.set()
    await asyncio.sleep(0.15)
    assert loader.worker_busy is False


def test_http_503_when_worker_draining_during_concurrent_request(tmp_path: Path) -> None:
    barrier = threading.Event()
    app, ctrl, _, loader, _ = _make_v81_setup(
        tmp_path / "http_v4",
        barrier=barrier,
        timeout_s=0.05,
        drain_timeout_s=0.05,
    )
    with TestClient(app) as client:
        r1 = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": "v81-secret-pass",
                "integration_category": "HOST_WEIGHT_ONLY_SMOLLM2",
                "executor_id": "HOST_WEIGHT_ONLY_SMOLLM2",
                "device_preference": "cpu",
            },
        )
        assert r1.status_code == 504
        # Subsequent HTTP /chat, /benchmark/chat & /system/status must reflect busy/safe state accurately
        r_chat = client.post("/api/v1/chat", json={"prompt": "hi", "device_preference": "cpu"})
        r_bench = client.post("/api/v1/benchmark/chat", json={"prompt": "hi", "device_preference": "cpu"})
        r_sys = client.get("/api/v1/system/status").json()
        assert r_chat.status_code == 503
        assert r_bench.status_code == 503
        assert r_sys["runtime"]["lifecycle_state"] == "model_a_unavailable_safe_state"
        assert r_sys["runtime"]["worker_busy"] is True
        barrier.set()
        time.sleep(0.15)
        assert loader.worker_busy is False
