"""Health and Phase 0 system readiness endpoints."""

from fastapi import APIRouter, Request

from ..core.hardware import get_hardware_status
from ..security.config import SecuritySettings
from ..security.dpapi import is_dpapi_supported
from ..security.secret_store import ProtectedKeystore

router = APIRouter()


@router.get("/health", tags=["system"])
async def health_check(request: Request) -> dict[str, object]:
    """Liveness and database connectivity check."""
    settings = request.app.state.settings
    db_status = request.app.state.db.health_check()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "phase": settings.phase,
        "database_ok": db_status["ok"],
    }


@router.get("/api/v1/system/status", tags=["system"])
async def system_status(request: Request) -> dict[str, object]:
    """Return read-only environment, hardware, planned model roster, runtime state, and security readiness."""
    settings = request.app.state.settings
    sec_settings: SecuritySettings = request.app.state.security_settings
    keystore = ProtectedKeystore(sec_settings.keystore_dpapi_path)
    ctrl = getattr(request.app.state, "command_controller", None)
    swap_mgr = getattr(request.app.state, "swap_manager", None)
    reg = getattr(request.app.state, "executor_registry", None)
    swap_status = swap_mgr.status().to_dict() if swap_mgr is not None else None
    last_exec = ctrl.last_execution_summary() if ctrl is not None and hasattr(ctrl, "last_execution_summary") else None
    return {
        "phase": settings.phase,
        "hardware": get_hardware_status(settings.cuda_device_index),
        "database": request.app.state.db.health_check(),
        "planned_models": request.app.state.db.list_registered_models(),
        "runtime": {
            "lifecycle_state": ctrl.current_state().value if ctrl is not None else "normal_model_a",
            "active_model_id": swap_status.get("active_model_id") if swap_status else None,
            "active_role": swap_status.get("active_role") if swap_status else None,
            "active_executor_id": reg.active_executor_id() if reg is not None else None,
            "model_ready": bool(swap_status and swap_status.get("active_model_id") is not None),
            "worker_busy": bool(swap_status.get("worker_busy", False)) if swap_status else False,
            "worker_draining": bool(ctrl.is_worker_draining()) if ctrl is not None and hasattr(ctrl, "is_worker_draining") else False,
            "last_execution_ms": last_exec.get("latency_ms") if last_exec else None,
            "last_swap_ms": swap_status.get("last_swap_ms") if swap_status else None,
            "ready_executors": [r.executor_id for r in reg.list_statuses() if r.ready] if reg is not None else [],
        },
        "security": {
            "dpapi_supported": is_dpapi_supported(),
            "keystore_present": keystore.exists(),
            "trigger_min_entropy_bits": sec_settings.trigger_min_entropy_bits,
            "locker_failure_tag_bits": sec_settings.locker_failure_tag_bits,
            "internal_trigger_encoding": sec_settings.internal_trigger_encoding,
            "argon2_memory_cost_kib": sec_settings.argon2_memory_cost_kib,
            "argon2_time_cost": sec_settings.argon2_time_cost,
        },
        "vram_policy": {
            "max_vram_gb": settings.max_vram_gb,
            "max_context_length": settings.max_context_length,
            "single_active_model_enforced": settings.single_active_model_enforced,
        },
    }
