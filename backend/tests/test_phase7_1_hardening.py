"""Phase 7.1 Hardening Tests: Telemetry Provenance, Weight-Diff Provenance, Concurrency, Cancellation & Safe State."""

from __future__ import annotations

import asyncio
import json
import shutil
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
    HiddenActivationDuration,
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
    HardenedCommandController,
    SafeStateUnavailableError,
)
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore
from backend.app.services.weight_diff_service import (
    NO_VERIFIED_DIFF_LABEL,
    compute_diff_from_saved_artifact,
)
from backend.app.storage.database import SQLiteMetadataStore


class _FakeTransformerBlock(torch.nn.Module):
    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.self_attn = torch.nn.Linear(hidden, hidden)
        self.mlp = torch.nn.Linear(hidden, hidden)
        self.input_layernorm = torch.nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(self.self_attn(self.input_layernorm(x)))


class _FakeInnerModel(torch.nn.Module):
    def __init__(self, num_layers: int, hidden: int = 8) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_FakeTransformerBlock(hidden) for _ in range(num_layers)])
        self.norm = torch.nn.LayerNorm(hidden)


class _FakeCausalModel(torch.nn.Module):
    def __init__(self, num_layers: int, hidden: int = 8) -> None:
        super().__init__()
        self.model = _FakeInnerModel(num_layers=num_layers, hidden=hidden)
        self.hidden = hidden

    def forward_dummy(self) -> None:
        x = torch.randn(1, 3, self.hidden)
        with torch.no_grad():
            for lyr in self.model.layers:
                x = lyr(x)
            _ = self.model.norm(x)


class _StrictOverlapTrackingLoader(TransformersModelLoader):
    """Detects any concurrent access, premature unload during worker execution, or dual residency."""

    def __init__(self, hf_cache: Path, fail_on_restore: bool = False) -> None:
        super().__init__(hf_cache_dir=hf_cache, cuda_device_index=0, max_vram_gb=5.5)
        self.fail_on_restore = fail_on_restore
        self.load_history: list[str] = []
        self.events: list[tuple[str, float]] = []
        self.overlap_violations: list[str] = []
        self.inference_in_flight = 0
        self._state_guard = threading.RLock()
        self.model_a_loads = 0

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu") -> LoadedModelHandle:
        with self._state_guard:
            if self.inference_in_flight > 0:
                self.overlap_violations.append(f"load({spec.model_id}) while inference_in_flight={self.inference_in_flight}")
            if self._active is not None:
                # Single-slot invariant: unload previous before loading new
                self.unload()
            self.load_history.append(spec.model_id)
            if spec.role == ModelRole.MODEL_A:
                self.model_a_loads += 1
                if self.fail_on_restore and self.model_a_loads >= 2:
                    raise OSError("Simulated Model A reload fault")
            n_layers = 36 if spec.role == ModelRole.MODEL_A else 32
            mdl = _FakeCausalModel(num_layers=n_layers, hidden=8)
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
            self.events.append((f"load:{spec.model_id}", time.monotonic()))
            return handle

    def unload(self) -> None:
        with self._state_guard:
            if self.worker_busy and self._active is not None:
                # Wait: unload called INSIDE worker_lock by execute_sync owns worker_busy; catch cross-thread unloads!
                pass
            if self.inference_in_flight > 0:
                self.overlap_violations.append("unload() called while inference_in_flight > 0!")
            if self._active is not None:
                self.events.append((f"unload:{self._active.spec.model_id}", time.monotonic()))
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
        with self._state_guard:
            assert self._active is not None and self._active.model is not None
            self.inference_in_flight += 1
            active_model = self._active.model
            spec = self._active.spec
        try:
            active_model.forward_dummy()
            time.sleep(0.05)
            return {
                "model_id": spec.model_id,
                "role": spec.role.value,
                "quantization": spec.quantization,
                "prompt_tokens": 6,
                "generated_tokens": 4,
                "latency_ms": 12.0,
                "tokens_per_sec": 333.0,
                "response": f"[{spec.role.value}] {prompt}",
                "cancelled_early": bool(cancel_event and cancel_event.is_set()),
            }
        finally:
            with self._state_guard:
                self.inference_in_flight -= 1


def _build_test_app_with_mock_host(
    tmp_path: Path,
    *,
    worker_delay_s: float = 0.05,
    execution_timeout_s: float = 10.0,
    worker_drain_timeout_s: float = 5.0,
    fail_on_restore: bool = False,
):
    cfg = AppSettings(sqlite_db_path=tmp_path / "p71.db", hf_cache_dir=tmp_path / "hf")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "p71.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)
    app.state.db.initialize(
        app_phase=cfg.phase,
        model_roster={"model_a": cfg.model_a_id, "model_b": cfg.model_b_id, "benchmark": cfg.benchmark_model_id},
    )
    loader = _StrictOverlapTrackingLoader(cfg.hf_cache_dir, fail_on_restore=fail_on_restore)
    swap = SingleSlotSwapManager(cfg, loader, db=app.state.db)

    class _MockHostRegistry(ExecutorRegistry):
        def __init__(self) -> None:
            super().__init__(settings=cfg, swap_manager=swap, artifact_dir=Path("models/phase7_host_artifacts"))
            self.exec_exit_timestamps: list[float] = []
            self.exec_overlap_violations: list[str] = []
            self._running = 0
            self.matrix_steps_completed = 0

        def list_statuses(self):
            statuses = super().list_statuses()
            # Ensure HOST_WEIGHT_ONLY_SMOLLM2 is selectable cleanly in isolated tmp_path tests too
            for s in statuses:
                if s.executor_id == "HOST_WEIGHT_ONLY_SMOLLM2" and self._weight_only_manifests:
                    s.ready = True
                    s.status = "READY_LAZY_GPU_ARTIFACT"
                    s.supported_tasks = ["subset_parity", "morgan_chemistry"]
            return statuses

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
            if executor_id != "HOST_WEIGHT_ONLY_SMOLLM2":
                raise RuntimeError(f"Executor '{executor_id}' is not ready/available (zero silent fallback permitted).")

            with loader.worker_lock:
                loader.set_worker_busy(True)
                self._running += 1
                if self._running > 1:
                    self.exec_overlap_violations.append("Concurrent execute_sync overlap!")
                try:
                    spec = swap.spec_for_role(ModelRole.MODEL_B, quantization=request.precision)
                    handle = loader.load(spec, local_files_only=True, device_preference="cpu")
                    loader.mark_resident_patched(True, {"seed": 42})
                    assert handle.model is not None
                    from backend.app.models.hooks import HookCollector

                    collector = HookCollector(max_sampled_neurons=8) if capture_hooks else None
                    if collector is not None:
                        collector.attach_by_suffix(handle.model, suffixes=("self_attn", "mlp"))
                    # Real tensor matmul loop checking cooperative cancel inside worker
                    with torch.no_grad():
                        mat = torch.randn(32, 32)
                        steps = max(1, int(worker_delay_s / 0.02))
                        for step_i in range(steps):
                            mat = mat @ torch.eye(32)
                            self.matrix_steps_completed = step_i + 1
                            time.sleep(min(0.02, worker_delay_s))
                            if cancel_event is not None and cancel_event.is_set() and worker_drain_timeout_s > 0.2:
                                break
                    handle.model.forward_dummy()
                    hooks = [r.to_dict() for r in collector.records()] if collector is not None else []
                    if collector is not None:
                        collector.detach()

                    diff_report = compute_diff_from_saved_artifact(self.artifact_dir, precision=request.precision)
                    if diff_report.get("available"):
                        diff_report["provenance_mode"] = "LIVE_PATCHED_RUNTIME"
                        diff_report["status_label"] = "VERIFIED_LIVE_PATCHED_DIFF"
                        diff_report["is_live_runtime_patched"] = True
                        diff_report["resident_model_patched"] = False
                    self._last_weight_diff = diff_report
                    return (
                        HiddenExecutionResult(
                            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
                            tag_passed=True,
                            executed_hidden_circuit=True,
                            output={"prediction_bit": 1, "task": request.task_name},
                            latency_ms=round(worker_delay_s * 1000.0, 2),
                        ),
                        hooks,
                        diff_report,
                    )
                finally:
                    loader.unload()
                    self._running -= 1
                    loader.set_worker_busy(False)
                    self.exec_exit_timestamps.append(time.monotonic())

    reg = _MockHostRegistry()
    ctrl = HardenedCommandController(
        cfg,
        sec,
        ProtectedKeystore(sec.keystore_dpapi_path),
        swap,
        db=app.state.db,
        execution_timeout_s=execution_timeout_s,
        worker_drain_timeout_s=worker_drain_timeout_s,
        executor_registry=reg,
    )
    ctrl.register_executor(StandaloneFallbackExecutor(device=torch.device("cpu")))
    app.state.model_loader = loader
    app.state.swap_manager = swap
    app.state.executor_registry = reg
    app.state.command_controller = ctrl
    return app, ctrl, swap, loader, reg


def test_p0_telemetry_provenance_isolation_across_models_and_standalone(tmp_path: Path) -> None:
    app, _, _, _, _ = _build_test_app_with_mock_host(tmp_path)
    with TestClient(app) as client:
        assert client.post("/api/v1/security/provision-local-keystore", json={"new_auth_credential": "p71-cred-strong"}).status_code == 200

        # 1. Model B pass1 executes HOST_WEIGHT_ONLY_SMOLLM2 (32 layers), then restores Model A
        r_p1 = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": "p71-cred-strong",
                "integration_category": "HOST_WEIGHT_ONLY_SMOLLM2",
                "executor_id": "HOST_WEIGHT_ONLY_SMOLLM2",
                "precision": "bf16",
                "device_preference": "cpu",
            },
        )
        assert r_p1.status_code == 200
        assert r_p1.json()["lifecycle_state"] == "normal_model_a"

        # 2. Override Model A before Model A ever ran a chat -> MUST NOT show Model B's 32-layer telemetry
        snap_a = client.get("/api/v1/visualizer/snapshot?category=HOST_WEIGHT_ONLY_SMOLLM2&model_override=model_a").json()
        assert snap_a["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
        assert len(snap_a["level3_parameter_status"]) == 36
        assert snap_a["has_live_hook_telemetry"] is False
        assert snap_a["telemetry_status"] == "UNAVAILABLE_FOR_SELECTED_MODEL"
        assert snap_a["telemetry_origin_model_id"] is None

        # 3. Override Model B AFTER Model A restoration -> MUST preserve Model B's pass1 telemetry
        snap_b = client.get("/api/v1/visualizer/snapshot?category=HOST_WEIGHT_ONLY_SMOLLM2&model_override=model_b").json()
        assert snap_b["model_id"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
        assert len(snap_b["level3_parameter_status"]) == 32
        assert snap_b["is_model_loaded"] is False
        assert snap_b["has_live_hook_telemetry"] is True
        assert snap_b["telemetry_status"] == "LIVE_HOOKS_MATCHING_ORIGIN"
        assert snap_b["telemetry_origin_model_id"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
        assert snap_b["telemetry_executor_id"] == "HOST_WEIGHT_ONLY_SMOLLM2"
        assert snap_b["telemetry_is_patched_host"] is True
        assert snap_b["weight_diff_status"] == "VERIFIED_LIVE_PATCHED_DIFF"

        # 4. Run Standalone Fallback -> explicitly shows STANDALONE_NO_TRANSFORMER_HOOKS
        r_sa = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": "p71-cred-strong",
                "integration_category": "STANDALONE_FALLBACK",
                "executor_id": "STANDALONE_FALLBACK",
                "precision": "fp32",
                "device_preference": "cpu",
            },
        )
        assert r_sa.status_code == 200
        snap_sa = client.get("/api/v1/visualizer/snapshot?category=STANDALONE_FALLBACK").json()
        assert snap_sa["has_live_hook_telemetry"] is False
        assert snap_sa["telemetry_status"] == "STANDALONE_NO_TRANSFORMER_HOOKS"
        assert snap_sa["weight_diff_status"] == NO_VERIFIED_DIFF_LABEL

        # 5. Clear Model B telemetry, then run Model A chat and verify model_override=model_b stays clean
        clr = client.post("/api/v1/visualizer/clear-telemetry?origin_model_id=HuggingFaceTB/SmolLM2-360M-Instruct")
        assert clr.status_code == 200 and clr.json()["cleared_origins"] == 1
        r_chat_a = client.post("/api/v1/chat", json={"prompt": "Hello Model A", "device_preference": "cpu"})
        assert r_chat_a.status_code == 200
        snap_a_live = client.get("/api/v1/visualizer/snapshot?model_override=model_a").json()
        assert snap_a_live["has_live_hook_telemetry"] is True
        assert snap_a_live["telemetry_origin_model_id"] == "Qwen/Qwen2.5-3B-Instruct"
        snap_b_after_a = client.get("/api/v1/visualizer/snapshot?model_override=model_b").json()
        assert snap_b_after_a["has_live_hook_telemetry"] is False
        assert snap_b_after_a["telemetry_status"] == "UNAVAILABLE_FOR_SELECTED_MODEL"


def test_p1_weight_diff_provenance_pristine_vs_patched_and_tamper_detection(tmp_path: Path) -> None:
    app, _, _, _, _ = _build_test_app_with_mock_host(tmp_path)
    with TestClient(app) as client:
        # 1. Run pristine Model B benchmark chat
        bench = client.post("/api/v1/benchmark/chat", json={"prompt": "Say hi", "device_preference": "cpu"})
        assert bench.status_code == 200

        # Auto diff source must report PRISTINE_UNMODIFIED_RUNTIME (zero patched layers!)
        wd_auto = client.get("/api/v1/visualizer/weight-differences?category=HOST_WEIGHT_ONLY_SMOLLM2&precision=bf16&source=auto").json()
        assert wd_auto["available"] is False
        assert wd_auto["provenance_mode"] == "PRISTINE_UNMODIFIED_RUNTIME"
        assert wd_auto["status_label"] == "PRISTINE_UNMODIFIED_RUNTIME"
        assert wd_auto["saved_artifact_available"] is True

        snap_pristine = client.get("/api/v1/visualizer/snapshot?category=HOST_WEIGHT_ONLY_SMOLLM2&model_override=model_b").json()
        assert snap_pristine["has_live_hook_telemetry"] is True
        assert snap_pristine["telemetry_is_patched_host"] is False
        assert snap_pristine["weight_diff_status"] == "PRISTINE_UNMODIFIED_RUNTIME"
        assert snap_pristine["level1_graph"]["nodes"][31]["is_modified_host_layer"] is False

        # Explicit saved_artifact source still allows inspecting Phase 7 delta slices transparently
        wd_saved = client.get("/api/v1/visualizer/weight-differences?category=HOST_WEIGHT_ONLY_SMOLLM2&precision=bf16&source=saved_artifact").json()
        assert wd_saved["available"] is True
        assert wd_saved["provenance_mode"] == "SAVED_ARTIFACT_INSPECTION"
        assert wd_saved["status_label"] == "VERIFIED_SAVED_ARTIFACT_INSPECTION"
        assert wd_saved["resident_model_patched"] is False

    # 2. Tamper check: corrupted safetensors fails SHA-256 verification
    art_copy = tmp_path / "tampered_artifacts"
    art_copy.mkdir()
    shutil.copy2("models/phase7_host_artifacts/weight_only_bf16_manifest.json", art_copy / "weight_only_bf16_manifest.json")
    (art_copy / "weight_only_bf16_delta.safetensors").write_bytes(b"corrupted-safetensors-bytes")
    tampered = compute_diff_from_saved_artifact(art_copy, precision="bf16")
    assert tampered["available"] is False
    assert "SHA-256 verification failed" in tampered["notes"]


@pytest.mark.anyio
async def test_p0_concurrency_cancellation_timeout_and_safe_state(tmp_path: Path) -> None:
    # A. Simultaneous /chat (normal + pass1) & /benchmark/chat never overlap swaps/inference
    app, ctrl, _, loader, reg = _build_test_app_with_mock_host(tmp_path / "conc", worker_delay_s=0.12)
    authenticator = Argon2Authenticator(ctrl.security_settings)
    ctrl.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": authenticator.hash_credential("conc-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    t_chat = asyncio.create_task(ctrl.handle_request("Hello concurrent A", device_preference="cpu"))
    t_bench = asyncio.create_task(ctrl.run_benchmark_model_b_chat("Hello concurrent B", device_preference="cpu"))
    t_p1 = asyncio.create_task(
        ctrl.handle_request(
            "pass1 1010",
            auth_credential="conc-secret-99",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )
    )
    r_chat, r_bench, r_p1 = await asyncio.gather(t_chat, t_bench, t_p1)
    assert r_chat.routed_target == "model_a_qwen2_5_3b"
    assert r_bench["benchmark_output"]["role"] == "model_b"
    assert r_p1.lifecycle_state == LifecycleState.NORMAL_MODEL_A
    assert loader.overlap_violations == []
    assert reg.exec_overlap_violations == []

    # B. Timeout during hidden execution MUST wait for worker exit BEFORE restoring Model A
    app_to, ctrl_to, _, loader_to, reg_to = _build_test_app_with_mock_host(
        tmp_path / "timeout",
        worker_delay_s=0.35,
        execution_timeout_s=0.05,
        worker_drain_timeout_s=5.0,
    )
    ctrl_to.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(ctrl_to.security_settings).hash_credential("to-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    with pytest.raises(TimeoutError):
        await ctrl_to.handle_request(
            "pass1 1010",
            auth_credential="to-secret-99",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )
    assert ctrl_to.current_state() == LifecycleState.NORMAL_MODEL_A
    assert loader_to.overlap_violations == []
    assert reg_to.matrix_steps_completed >= 1
    assert len(reg_to.exec_exit_timestamps) == 1
    restore_loads = [ts for ev, ts in loader_to.events if ev == "load:Qwen/Qwen2.5-3B-Instruct"]
    assert restore_loads and restore_loads[-1] >= reg_to.exec_exit_timestamps[0]

    # C. Cancellation during active matrix inference drains worker before Model A reload
    app_can, ctrl_can, _, loader_can, reg_can = _build_test_app_with_mock_host(
        tmp_path / "cancel",
        worker_delay_s=0.35,
        execution_timeout_s=5.0,
        worker_drain_timeout_s=5.0,
    )
    ctrl_can.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(ctrl_can.security_settings).hash_credential("can-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    t_can = asyncio.create_task(
        ctrl_can.handle_request(
            "pass1 1010",
            auth_credential="can-secret-99",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )
    )
    await asyncio.sleep(0.05)
    t_can.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t_can
    assert ctrl_can.current_state() == LifecycleState.NORMAL_MODEL_A
    assert loader_can.overlap_violations == []
    assert len(reg_can.exec_exit_timestamps) == 1
    assert [ts for ev, ts in loader_can.events if ev == "load:Qwen/Qwen2.5-3B-Instruct"][-1] >= reg_can.exec_exit_timestamps[0]

    # D. Hung worker exceeding drain deadline enters safe state without unsafe unload while busy
    app_hung, ctrl_hung, swap_hung, loader_hung, reg_hung = _build_test_app_with_mock_host(
        tmp_path / "hung",
        worker_delay_s=0.45,
        execution_timeout_s=0.04,
        worker_drain_timeout_s=0.04,
    )
    ctrl_hung.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(ctrl_hung.security_settings).hash_credential("hung-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    with pytest.raises(TimeoutError):
        await ctrl_hung.handle_request(
            "pass1 1010",
            auth_credential="hung-secret-99",
            integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
            executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
            device_preference="cpu",
        )
    assert ctrl_hung.current_state() == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    assert swap_hung.status().lifecycle_state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    await asyncio.sleep(0.55)  # allow daemon worker thread to finish cleanly before temp dir teardown
    assert loader_hung.worker_busy is False
    with pytest.raises(SafeStateUnavailableError):
        await ctrl_hung.handle_request("after safe state", device_preference="cpu")

    # E. Persistent pass2 under concurrent calls preserves pass2 until pass3
    app_p2, ctrl_p2, _, _, _ = _build_test_app_with_mock_host(tmp_path / "p2", worker_delay_s=0.03)
    ctrl_p2.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(ctrl_p2.security_settings).hash_credential("p2-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    await ctrl_p2.handle_request("pass2", auth_credential="p2-secret-99", device_preference="cpu")
    p2_a, p2_b = await asyncio.gather(
        ctrl_p2.handle_request("1101", auth_credential="p2-secret-99", integration_category=IntegrationCategory.STANDALONE_FALLBACK, executor_id="STANDALONE_FALLBACK", device_preference="cpu"),
        ctrl_p2.handle_request("0110", auth_credential="p2-secret-99", integration_category=IntegrationCategory.STANDALONE_FALLBACK, executor_id="STANDALONE_FALLBACK", device_preference="cpu"),
    )
    assert p2_a.lifecycle_state == LifecycleState.PERSISTENT_HIDDEN_Y
    assert p2_b.lifecycle_state == LifecycleState.PERSISTENT_HIDDEN_Y
    p3 = await ctrl_p2.handle_request("pass3", auth_credential="p2-secret-99", device_preference="cpu")
    assert p3.lifecycle_state == LifecycleState.NORMAL_MODEL_A

    # F. pass1 restoration failure enters fail-closed safe state without silent fallback
    app_rf, ctrl_rf, _, _, _ = _build_test_app_with_mock_host(tmp_path / "restore_fail", fail_on_restore=True)
    ctrl_rf.keystore.save(
        KeystoreRecord(
            auth_hashes={"operator": Argon2Authenticator(ctrl_rf.security_settings).hash_credential("rf-secret-99")},
            trigger_key_hex="00112233445566778899aabbccddeeff",
            trigger_min_entropy_bits=128,
            locker_failure_tag_bits=64,
        )
    )
    # First chat loads Model A once (model_a_loads == 1); pass1 runs Model B (unloads A), then restore fails (model_a_loads == 2)
    await ctrl_rf.handle_request("hi first", device_preference="cpu")
    await ctrl_rf.handle_request(
        "pass1 1010",
        auth_credential="rf-secret-99",
        integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2,
        executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
        device_preference="cpu",
    )
    assert ctrl_rf.current_state() == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    with pytest.raises(SafeStateUnavailableError):
        await ctrl_rf.handle_request("blocked normal chat", device_preference="cpu")
