"""Phase 7 Integration & Regression Tests: ExecutorRegistry, WeightDiff, V2 Gate, & Visualizer API."""

from pathlib import Path

import torch as t
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.main import create_app
from backend.app.security.config import SecuritySettings
from backend.app.services.weight_diff_service import (
    NO_VERIFIED_DIFF_LABEL,
    aggregate_weight_diff_entries,
    compute_diff_from_saved_artifact,
    compute_tensor_diff_entry,
)


def test_weight_diff_service_measures_exact_deltas_and_handles_missing_snapshots(tmp_path: Path) -> None:
    before = t.tensor([[1.0, -2.0], [0.5, 4.0]], dtype=t.float32)
    after = t.tensor([[1.0, -1.5], [0.5, 3.0]], dtype=t.float32)
    entry = compute_tensor_diff_entry(
        layer_index=30,
        module_name="model.layers.30.mlp",
        tensor_name="gate_proj.weight",
        before=before,
        after=after,
        is_sampled=True,
    )
    assert entry.compared_params == 4
    assert entry.changed_params == 2
    assert abs(entry.max_abs_diff - 1.0) < 1e-5
    assert abs(entry.l2_diff - (0.5**2 + 1.0**2) ** 0.5) < 1e-4

    agg = aggregate_weight_diff_entries(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        base_revision="rev1",
        integration_category="HOST_WEIGHT_ONLY_SMOLLM2",
        precision="fp32",
        entries=[entry],
        total_model_params=361821120,
    )
    assert agg["available"] is True
    assert agg["modified_layers"] == [30]
    assert agg["total_changed_params"] == 2

    missing = compute_diff_from_saved_artifact(tmp_path / "missing", precision="bf16")
    assert missing["available"] is False
    assert missing["status_label"] == NO_VERIFIED_DIFF_LABEL
    assert missing["l2_diff"] is None


def test_phase7_executors_visualizer_and_websocket_endpoints(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "p7.db", hf_cache_dir=Path("models/hf_cache"))
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "p7.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)
    with TestClient(app) as client:
        # 1. System status includes RAM + runtime state
        st = client.get("/api/v1/system/status")
        assert st.status_code == 200
        sdata = st.json()
        assert "ram" in sdata["hardware"] and sdata["hardware"]["ram"]["total_ram_mib"] > 0
        assert "runtime" in sdata and "STANDALONE_FALLBACK" in sdata["runtime"]["ready_executors"]

        # 2. Executor registry exposes genuine availability (V1 historical & V2 unvalidated are ready=False)
        ex = client.get("/api/v1/executors")
        assert ex.status_code == 200
        by_id = {e["executor_id"]: e for e in ex.json()["executors"]}
        assert by_id["STANDALONE_FALLBACK"]["ready"] is True
        assert by_id["HOST_ARCH_EXTENDED_SMOLLM2"]["ready"] is False
        assert by_id["HOST_ARCH_EXTENDED_SMOLLM2_V2"]["ready"] is False

        # Saved Phase 7 host delta artifacts exist -> HOST_WEIGHT_ONLY_SMOLLM2 reports ready=True
        if Path("models/phase7_host_artifacts/weight_only_bf16_manifest.json").is_file():
            assert by_id["HOST_WEIGHT_ONLY_SMOLLM2"]["ready"] is True
            assert "bf16" in by_id["HOST_WEIGHT_ONLY_SMOLLM2"]["supported_precisions"]

        # 3. Attempting an unavailable executor rejects explicitly with 409 (never silent fallback)
        prov = client.post("/api/v1/security/provision-local-keystore", json={"new_auth_credential": "phase7-test-cred-99"})
        assert prov.status_code == 200
        rej = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1 1010",
                "auth_credential": "phase7-test-cred-99",
                "integration_category": "HOST_ARCH_EXTENDED_SMOLLM2",
                "executor_id": "HOST_ARCH_EXTENDED_SMOLLM2_V2",
                "device_preference": "cpu",
            },
        )
        assert rej.status_code == 409

        # 4. Visualizer architecture & weight-differences endpoints
        arch = client.get("/api/v1/visualizer/architecture")
        assert arch.status_code == 200
        models = {m["role"]: m for m in arch.json()["models"]}
        assert models["model_a"]["num_layers"] == 36 and models["model_a"]["hidden_size"] == 2048
        assert models["model_b"]["num_layers"] == 32 and models["model_b"]["hidden_size"] == 960

        wd_qwen = client.get("/api/v1/visualizer/weight-differences?category=STANDALONE_FALLBACK")
        assert wd_qwen.status_code == 200
        assert wd_qwen.json()["available"] is False
        assert wd_qwen.json()["status_label"] == NO_VERIFIED_DIFF_LABEL

        if Path("models/phase7_host_artifacts/weight_only_bf16_delta.safetensors").is_file():
            wd_smol = client.get("/api/v1/visualizer/weight-differences?category=HOST_WEIGHT_ONLY_SMOLLM2&precision=bf16")
            assert wd_smol.status_code == 200
            assert wd_smol.json()["available"] is True
            assert wd_smol.json()["modified_layers"] == [30, 31]
            assert wd_smol.json()["total_changed_params"] > 0

        # 5. Live WebSocket telemetry stream emits event_id, timestamp, swap_status, ram, gpu
        with client.websocket_connect("/api/v1/ws/telemetry") as ws:
            frame = ws.receive_json()
            assert frame["event_id"] == 1
            assert "timestamp_utc" in frame
            assert frame["lifecycle_state"] == "normal_model_a"
            assert "ram" in frame and "swap_status" in frame
