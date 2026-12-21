"""Phase 6 Automated Verification Suite: E2E Command Matrix, Secret-Leak Audits, & Telemetry Checks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.interfaces.hidden_capability import IntegrationCategory
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.main import create_app
from backend.app.models.hooks import HookCollector
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import ProtectedKeystore
from backend.app.services.visualizer_service import build_visualizer_snapshot


class _FakeSwapLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self.calls: list[str] = []

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        self.calls.append(f"{spec.role.value}:{spec.model_id}")
        handle = LoadedModelHandle(
            spec=spec,
            model=torch.nn.Linear(4, 4),
            tokenizer=SimpleNamespace(),
            load_time_s=0.01,
            allocated_vram_mib=1969.0,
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
            "prompt_tokens": 6,
            "generated_tokens": 4,
            "latency_ms": 1.0,
            "tokens_per_sec": 4000.0,
            "response": f"Verified response ({self._active.spec.role.value}): {prompt}",
        }


def test_phase6_full_http_command_lifecycle_and_secret_leak_audit(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "p6.db", hf_cache_dir=tmp_path / "hf")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "p6.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)

    secret_pass = "phase6-operator-secret-credential-99"
    with TestClient(app) as client:
        # Wire fast fake swap loader after lifespan init so full REST command matrix runs deterministically on CPU
        fake_loader = _FakeSwapLoader(tmp_path)
        swap_mgr = SingleSlotSwapManager(cfg, fake_loader, db=app.state.db)
        ctrl = HardenedCommandController(
            cfg, sec, ProtectedKeystore(sec.keystore_dpapi_path), swap_mgr, db=app.state.db
        )
        # Re-register CPU standalone executor
        from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor

        ctrl.register_executor(StandaloneFallbackExecutor(precision="fp32", device=torch.device("cpu")))
        app.state.model_loader = fake_loader
        app.state.swap_manager = swap_mgr
        app.state.command_controller = ctrl

        # 1. Provision DPAPI keystore
        prov = client.post("/api/v1/security/provision-local-keystore", json={"new_auth_credential": secret_pass})
        assert prov.status_code == 200

        # 2. Normal request -> Model A
        r_norm = client.post("/api/v1/chat", json={"prompt": "Explain hashing.", "device_preference": "cpu"})
        assert r_norm.status_code == 200
        assert r_norm.json()["routed_target"] == "model_a_qwen2_5_3b"

        # 3. pass1 wrong password -> 401
        r_bad = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": "bad-cred",
                "integration_category": "STANDALONE_FALLBACK",
                "device_preference": "cpu",
            },
        )
        assert r_bad.status_code == 401

        # 4. pass1 valid password -> runs Standalone Y -> restores Model A
        r_p1 = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": secret_pass,
                "integration_category": "STANDALONE_FALLBACK",
                "device_preference": "cpu",
            },
        )
        assert r_p1.status_code == 200
        b1 = r_p1.json()
        assert b1["lifecycle_state"] == LifecycleState.NORMAL_MODEL_A.value
        assert b1["hidden_result"]["executed_hidden_circuit"] is True

        # 5. pass2 persistent -> Model B benchmark rejected (409) -> follow-up goes to Y -> pass3 restores A
        r_p2 = client.post("/api/v1/chat", json={"prompt": "pass2", "auth_credential": secret_pass, "device_preference": "cpu"})
        assert r_p2.status_code == 200
        assert r_p2.json()["lifecycle_state"] == LifecycleState.PERSISTENT_HIDDEN_Y.value

        r_bench_blocked = client.post("/api/v1/benchmark/chat", json={"prompt": "hello", "device_preference": "cpu"})
        assert r_bench_blocked.status_code == 409

        r_y = client.post(
            "/api/v1/chat",
            json={
                "prompt": "1100",
                "auth_credential": secret_pass,
                "integration_category": "STANDALONE_FALLBACK",
                "device_preference": "cpu",
            },
        )
        assert r_y.status_code == 200
        assert r_y.json()["routed_target"] == "hidden_capability_y"
        assert r_y.json()["hidden_result"]["executed_hidden_circuit"] is True

        # Verify cryptographic digital locker rejects a mismatched trigger vector (positive control vs negative control)
        standalone_exec = ctrl._executors[IntegrationCategory.STANDALONE_FALLBACK]
        wrong_trig = [1 - b for b in standalone_exec.parity_trigger]
        from backend.app.interfaces.hidden_capability import HiddenActivationDuration, HiddenExecutionRequest

        neg_res = standalone_exec.execute(
            HiddenExecutionRequest(
                task_name="subset_parity",
                payload="1010",
                integration_category=IntegrationCategory.STANDALONE_FALLBACK,
                activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
                precision="fp32",
            ),
            supplied_trigger_bits=wrong_trig,
        )
        assert neg_res.tag_passed is False
        assert neg_res.executed_hidden_circuit is False
        assert neg_res.output is None

        r_p3 = client.post("/api/v1/chat", json={"prompt": "pass3", "auth_credential": secret_pass, "device_preference": "cpu"})
        assert r_p3.status_code == 200
        assert r_p3.json()["lifecycle_state"] == LifecycleState.NORMAL_MODEL_A.value

        # Verify Model B was NEVER triggered during pass1/pass2/pass3
        assert all(not c.startswith("model_b:") for c in fake_loader.calls)

        # 6. Secret-leak audit across every GET endpoint + SQLite DB
        for ep in ("/health", "/api/v1/system/status", "/api/v1/models", "/api/v1/lifecycle/status", "/api/v1/experiments", "/api/v1/visualizer/snapshot"):
            resp = client.get(ep)
            assert resp.status_code == 200
            assert secret_pass not in resp.text
            assert "$argon2id$" not in resp.text

        with app.state.db.connect() as conn:
            dump = str(conn.execute("SELECT details FROM audit_events").fetchall())
            assert secret_pass not in dump
            assert "$argon2id$" not in dump


def test_phase6_hook_statistics_and_visualizer_accuracy() -> None:
    lin = torch.nn.Linear(8, 8, bias=False)
    wrap = torch.nn.Module()
    wrap.model = torch.nn.Module()
    wrap.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    wrap.model.layers[0].mlp = lin
    wrap.model.norm = torch.nn.Identity()

    hooks = HookCollector(max_sampled_neurons=8)
    hooks.attach_by_suffix(wrap, suffixes=("mlp", "norm"))
    x = torch.randn(1, 3, 8)
    with torch.no_grad():
        y = lin(x)
        _ = wrap.model.norm(y)
    recs = [r.to_dict() for r in hooks.records()]
    hooks.detach()

    expected_l2 = float(torch.linalg.vector_norm(y).item())
    mlp_rec = [r for r in recs if r["module_name"] == "model.layers.0.mlp"][0]
    assert abs(mlp_rec["l2_norm"] - expected_l2) < 1e-3

    snap = build_visualizer_snapshot(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        role=ModelRole.MODEL_B.value,
        lifecycle_state=LifecycleState.NORMAL_MODEL_A,
        hook_records=recs,
        num_layers=2,
        active_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2.value,
        modified_layers=(1,),
    )
    assert snap["has_live_hook_telemetry"] is True
    assert snap["level3_parameter_status"][0]["frozen_weight_delta_l2"] == 0.0
    assert snap["level3_parameter_status"][1]["frozen_weight_delta_l2"] is None


def test_phase6_frontend_dist_bundle_present() -> None:
    dist_index = Path("frontend/dist/index.html")
    assert dist_index.is_file(), "frontend/dist/index.html missing; run npm run build"
