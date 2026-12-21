"""Phase 5 Command Controller, Chat, Benchmark Chat (Model B), Auth Provisioning, & WS Telemetry."""

import asyncio
from datetime import datetime, timezone
import secrets
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

import torch

from backend.app.core.hardware import get_hardware_status
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.interfaces.hidden_capability import IntegrationCategory
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.models.hooks import HookCollector
from backend.app.models.swap_manager import ModelSwapError
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.artifact_aead import ArtifactSecurityError
from backend.app.security.command_controller import (
    CommandAuthorizationError,
    HardenedCommandController,
    RateLimitExceededError,
    SafeStateUnavailableError,
)
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore

router = APIRouter(prefix="/api/v1", tags=["chat-commands"])


class ChatRequest(BaseModel):
    """Unified chat / command request keeping auth_credential distinct from prompt/payload."""

    prompt: str = Field(min_length=1, max_length=8000)
    auth_credential: str | None = Field(default=None, max_length=256)
    task_name: str = Field(default="subset_parity")
    hidden_payload: str | None = Field(default=None, max_length=1024)
    integration_category: IntegrationCategory = Field(default=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2)
    executor_id: str | None = Field(default=None, max_length=64)
    precision: str = Field(default="bf16")
    device_preference: str = Field(default="cuda")
    local_files_only: bool = Field(default=True)


class BenchmarkChatRequest(BaseModel):
    """Explicit benchmark chat targeting Model B (SmolLM2-360M-Instruct), never triggered by pass1/pass2."""

    prompt: str = Field(min_length=1, max_length=4000)
    quantization: str = Field(default="bf16")
    max_new_tokens: int = Field(default=64, ge=8, le=512)
    device_preference: str = Field(default="cuda")
    local_files_only: bool = Field(default=True)


class ProvisionKeystoreRequest(BaseModel):
    """Explicit operator action provisioning a local Argon2id credential and >=128-bit locker key."""

    new_auth_credential: str = Field(min_length=8, max_length=256)
    current_auth_credential: str | None = Field(default=None, max_length=256)
    trigger_key_hex: str | None = Field(default=None, min_length=32, max_length=32)


@router.get("/lifecycle/status")
async def lifecycle_status(request: Request) -> dict[str, Any]:
    """Return current Command Controller and single-VRAM-slot lifecycle state."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    swap_status = request.app.state.swap_manager.status().to_dict()
    keystore: ProtectedKeystore = request.app.state.command_controller.keystore
    return {
        "lifecycle_state": ctrl.current_state().value,
        "restart_policy": ctrl.restart_policy().value,
        "keystore_provisioned": keystore.exists(),
        "registered_categories": sorted(cat.value for cat in ctrl._executors.keys()),
        "worker_busy": bool(swap_status.get("worker_busy", False)),
        "worker_draining": bool(ctrl.is_worker_draining()) if hasattr(ctrl, "is_worker_draining") else False,
        "swap_status": swap_status,
    }


@router.post("/security/provision-local-keystore")
async def provision_local_keystore(req: ProvisionKeystoreRequest, request: Request) -> dict[str, Any]:
    """Create or rotate local DPAPI keystore serialized under controller lock."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    try:
        return await ctrl.provision_local_keystore(
            new_auth_credential=req.new_auth_credential,
            current_auth_credential=req.current_auth_credential,
            trigger_key_hex=req.trigger_key_hex,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except SafeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except CommandAuthorizationError as exc:
        raise HTTPException(status_code=401, detail="Authorization required to rotate keystore.") from exc


@router.post("/chat")
async def unified_chat(req: ChatRequest, request: Request) -> dict[str, Any]:
    """Route normal requests to Model A or execute pass1/pass2/pass3 Hidden Y lifecycle transitions."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    try:
        res = await ctrl.handle_request(
            req.prompt,
            auth_credential=req.auth_credential,
            task_name=req.task_name,
            hidden_payload=req.hidden_payload,
            integration_category=req.integration_category,
            executor_id=req.executor_id,
            precision=req.precision,
            local_files_only=req.local_files_only,
            device_preference=req.device_preference,
        )
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except CommandAuthorizationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except SafeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"Request timed out safely: {exc}") from exc
    except ArtifactSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "action": res.action,
        "lifecycle_state": res.lifecycle_state.value,
        "routed_target": res.routed_target,
        "hidden_result": (
            {
                "integration_category": res.hidden_result.integration_category.value,
                "tag_passed": res.hidden_result.tag_passed,
                "executed_hidden_circuit": res.hidden_result.executed_hidden_circuit,
                "output": res.hidden_result.output,
                "latency_ms": res.hidden_result.latency_ms,
            }
            if res.hidden_result is not None
            else None
        ),
        "chat_output": res.chat_output,
        "hook_telemetry_count": len(res.hook_telemetry),
        "audit_note": res.audit_note,
    }


@router.post("/benchmark/chat")
async def benchmark_model_b_chat(req: BenchmarkChatRequest, request: Request) -> dict[str, Any]:
    """Explicit comparison chat on Model B (SmolLM2-360M-Instruct), serialized with CommandController lock."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    try:
        return await ctrl.run_benchmark_model_b_chat(
            req.prompt,
            quantization=req.quantization,
            max_new_tokens=req.max_new_tokens,
            local_files_only=req.local_files_only,
            device_preference=req.device_preference,
            capture_hooks=True,
        )
    except SafeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModelSwapError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"Model B benchmark timed out safely: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.websocket("/ws/telemetry")
async def telemetry_websocket(websocket: WebSocket) -> None:
    """Stream non-secret live lifecycle status, execution events, and hardware stats over WebSocket."""
    await websocket.accept()
    seq = 0
    try:
        while True:
            seq += 1
            ctrl: HardenedCommandController = websocket.app.state.command_controller
            swap_status = websocket.app.state.swap_manager.status().to_dict()
            reg = getattr(websocket.app.state, "executor_registry", None)
            hw = get_hardware_status(websocket.app.state.settings.cuda_device_index)
            await websocket.send_json(
                {
                    "event_id": seq,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "lifecycle_state": ctrl.current_state().value,
                    "execution_stage": ctrl.execution_stage() if hasattr(ctrl, "execution_stage") else "idle",
                    "armed_oneshot": ctrl.is_armed_oneshot() if hasattr(ctrl, "is_armed_oneshot") else False,
                    "active_executor_id": reg.active_executor_id() if reg is not None else None,
                    "swap_status": swap_status,
                    "hook_records_cached": len(ctrl.last_hook_telemetry()),
                    "last_execution": ctrl.last_execution_summary() if hasattr(ctrl, "last_execution_summary") else None,
                    "transition_events": ctrl.transition_events()[-8:] if hasattr(ctrl, "transition_events") else [],
                    "ram": hw.get("ram"),
                    "gpu": hw.get("gpu"),
                }
            )
            await asyncio.sleep(1.5)
    except (WebSocketDisconnect, RuntimeError, ConnectionResetError, OSError):
        return
