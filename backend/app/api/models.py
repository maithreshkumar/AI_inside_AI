"""Phase 2 read-only model registry and architecture benchmark endpoints."""

import json
from typing import Any

from fastapi import APIRouter, Request

from backend.app.models.inspector import GEMMA3_270M_STRUCTURAL_SPEC

router = APIRouter(prefix="/api/v1/models", tags=["models"])


@router.get("/swap-status")
async def get_swap_status(request: Request) -> dict[str, Any]:
    """Return active VRAM slot and lifecycle health state without mutating loaded weights."""
    swap_mgr = getattr(request.app.state, "swap_manager", None)
    if swap_mgr is None:
        return {
            "lifecycle_state": "normal_model_a",
            "active_role": None,
            "active_model_id": None,
            "quantization": None,
            "allocated_vram_mib": 0.0,
            "last_swap_ms": None,
            "last_error": None,
        }
    return swap_mgr.status().to_dict()


@router.get("")
async def list_models(request: Request) -> dict[str, Any]:
    """Return registered model metadata, precision modes, and measured VRAM from SQLite."""
    with request.app.state.db.connect() as conn:
        rows = conn.execute(
            """
            SELECT model_id, role, status, precision_mode, measured_vram_mib, config_json, updated_at
            FROM models_registry
            ORDER BY role
            """
        ).fetchall()
    models = []
    for r in rows:
        item = dict(r)
        raw_cfg = item.pop("config_json", None)
        item["config"] = json.loads(raw_cfg) if raw_cfg else None
        models.append(item)
    return {
        "models": models,
        "gemma3_270m_benchmark_spec": GEMMA3_270M_STRUCTURAL_SPEC,
    }
