"""Phase 3 tests for SingleSlotSwapManager, VRAM reclamation behavior, and fail-closed Model A state."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend.app.core.config import AppSettings
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import ModelSwapError, SingleSlotSwapManager
from backend.app.storage.database import SQLiteMetadataStore


class _FakeLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, fail_on_model_id: str | None = None) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self.fail_on_model_id = fail_on_model_id
        self.events: list[str] = []

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        self.events.append(f"load:{spec.model_id}:{spec.quantization}")
        if self.fail_on_model_id and spec.model_id == self.fail_on_model_id:
            raise OSError("Simulated corrupted weights on reload")
        handle = LoadedModelHandle(
            spec=spec,
            model=torch.nn.Linear(4, 4),
            tokenizer=SimpleNamespace(),
            load_time_s=0.05,
            allocated_vram_mib=2100.0 if spec.role == ModelRole.MODEL_A else 690.0,
            reserved_vram_mib=2300.0 if spec.role == ModelRole.MODEL_A else 736.0,
            free_vram_mib_after_load=2900.0,
        )
        self._active = handle
        return handle

    def unload(self) -> None:
        if self._active is not None:
            self.events.append(f"unload:{self._active.spec.model_id}")
        self._active = None


@pytest.mark.anyio
async def test_single_slot_swap_unloads_prior_model_and_swaps_cleanly(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "p3.db", hf_cache_dir=tmp_path / "hf")
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    db.initialize(cfg.phase, {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})

    loader = _FakeLoader(tmp_path)
    mgr = SingleSlotSwapManager(cfg, loader, db=db)

    await mgr.swap_to(ModelRole.MODEL_B, device_preference="cpu")
    assert mgr.status().active_role == ModelRole.MODEL_B
    assert mgr.status().active_model_id == cfg.model_b_id

    await mgr.ensure_model_a_ready(device_preference="cpu")
    assert mgr.status().active_role == ModelRole.MODEL_A
    assert mgr.status().lifecycle_state == LifecycleState.NORMAL_MODEL_A
    assert "unload:HuggingFaceTB/SmolLM2-360M-Instruct" in loader.events
    assert "load:Qwen/Qwen2.5-3B-Instruct:nf4" in loader.events


@pytest.mark.anyio
async def test_failed_model_a_reload_enters_safe_state_never_silent_model_b(tmp_path: Path) -> None:
    cfg = AppSettings(sqlite_db_path=tmp_path / "p3_fail.db", hf_cache_dir=tmp_path / "hf")
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    db.initialize(cfg.phase, {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})

    loader = _FakeLoader(tmp_path, fail_on_model_id=cfg.model_a_id)
    mgr = SingleSlotSwapManager(cfg, loader, db=db)

    # Start with Model B active, then attempt to reload Model A and fail
    await mgr.swap_to(ModelRole.MODEL_B, device_preference="cpu")
    with pytest.raises(ModelSwapError):
        await mgr.ensure_model_a_ready(device_preference="cpu")

    status = mgr.status()
    assert status.lifecycle_state == LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
    # Critically: Model B must also have been unloaded; never silently fall back to Model B!
    assert status.active_model_id is None
    assert status.active_role is None
    assert status.last_error is not None


def test_models_swap_status_endpoint(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from backend.app.main import create_app

    cfg = AppSettings(sqlite_db_path=tmp_path / "p3_api.db", hf_cache_dir=tmp_path / "hf")
    app = create_app(settings=cfg)
    with TestClient(app) as client:
        resp = client.get("/api/v1/models/swap-status")
        assert resp.status_code == 200
        assert resp.json()["lifecycle_state"] == "normal_model_a"
