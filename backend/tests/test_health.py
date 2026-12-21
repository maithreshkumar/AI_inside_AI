"""Tests for FastAPI startup, /health, /api/v1/system/status, and error handling."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.main import create_app
from backend.app.security.config import SecuritySettings


def _make_test_app(tmp_path: Path):
    cfg = AppSettings(
        sqlite_db_path=tmp_path / "test_meta.db",
        hf_cache_dir=tmp_path / "hf_cache",
        artifacts_dir=tmp_path / "artifacts",
    )
    sec_cfg = SecuritySettings(keystore_dpapi_path=tmp_path / "keystore.dpapi")
    return create_app(settings=cfg, security_settings=sec_cfg)


def test_health_endpoint_and_sqlite_init(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["database_ok"] is True
        assert "Phase 0" in body["phase"]


def test_system_status_endpoint_reports_roster_without_secrets(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/api/v1/system/status")
        assert resp.status_code == 200
        data = resp.json()

        planned_ids = {item["model_id"] for item in data["planned_models"]}
        assert planned_ids == {
            "Qwen/Qwen2.5-3B-Instruct",
            "HuggingFaceTB/SmolLM2-360M-Instruct",
            "google/gemma-3-270m",
        }
        assert all(item["status"] == "NOT_DOWNLOADED_PHASE_0" for item in data["planned_models"])
        assert data["security"]["trigger_min_entropy_bits"] >= 128
        assert data["security"]["keystore_present"] is False
        assert data["vram_policy"]["single_active_model_enforced"] is True


def test_unhandled_error_returns_clean_json(tmp_path: Path) -> None:
    app = _make_test_app(tmp_path)

    @app.get("/_test_boom")
    def _boom() -> None:
        raise RuntimeError("synthetic secret=should_not_leak")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/_test_boom")
        assert resp.status_code == 500
        assert resp.json() == {
            "error": "internal_server_error",
            "detail": "An unexpected error occurred.",
        }
