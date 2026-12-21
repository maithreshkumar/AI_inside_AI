"""Minimal ChatGPT-style conversation CRUD, SSE streaming, and backend-only PASS1/2/3 command routes."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.interfaces.models import LifecycleState
from backend.app.models.hooks import HookCollector
from backend.app.models.swap_manager import ModelSwapError
from backend.app.security.artifact_aead import ArtifactSecurityError
from backend.app.security.command_controller import (
    CommandAuthorizationError,
    HardenedCommandController,
    RateLimitExceededError,
    SafeStateUnavailableError,
)
from backend.app.storage.chat_store import ChatStore

router = APIRouter(prefix="/api/v1", tags=["conversations"])


class CreateConversationRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=80)


class RenameConversationRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class SendConversationMessageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = Field(default=None, max_length=64)
    is_command_attempt: bool = Field(default=False)
    local_files_only: bool = Field(default=True)
    device_preference: str = Field(default="cuda")


class ActivateCommandRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)
    local_files_only: bool = Field(default=True)
    device_preference: str = Field(default="cuda")


def _chat_store(request: Request) -> ChatStore:
    cs = getattr(request.app.state, "chat_store", None)
    if cs is None:
        cs = ChatStore(request.app.state.db)
        request.app.state.chat_store = cs
    return cs


@router.get("/conversations")
async def list_conversations(request: Request) -> dict[str, Any]:
    """List persisted conversations ordered by recent activity (passwords are never stored)."""
    return {"conversations": _chat_store(request).list_conversations()}


@router.post("/conversations")
async def create_conversation(req: CreateConversationRequest, request: Request) -> dict[str, Any]:
    """Create a fresh conversation thread."""
    return {"conversation": _chat_store(request).create_conversation(req.title)}


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
    """Load persisted messages with backend-recorded model attribution."""
    conv = _chat_store(request).get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv}


@router.patch("/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: str, req: RenameConversationRequest, request: Request
) -> dict[str, Any]:
    conv = _chat_store(request).rename_conversation(conversation_id, req.title)
    if conv is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, request: Request) -> dict[str, Any]:
    deleted = _chat_store(request).delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@router.post("/commands/activate")
async def activate_env_command(req: ActivateCommandRequest, request: Request) -> dict[str, Any]:
    """Authenticate configured PASS1/PASS2/PASS3 credential on backend without exposing to LLM."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    try:
        return await ctrl.execute_env_command(
            req.password,
            strict_attempt=True,
            local_files_only=req.local_files_only,
            device_preference=req.device_preference,
        )
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except CommandAuthorizationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except SafeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ArtifactSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"Request timed out safely: {exc}") from exc


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@router.post("/conversations/{conversation_id}/messages")
async def send_conversation_message(
    conversation_id: str, req: SendConversationMessageRequest, request: Request
) -> dict[str, Any]:
    """Non-streaming message send supporting PASS1/2/3 detection and persisted model attribution."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    store = _chat_store(request)
    if store.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")

    try:
        action, _ = ctrl.verify_env_command_input(req.prompt, strict_attempt=req.is_command_attempt)
        if action is not None:
            cmd_res = await ctrl.execute_env_command(
                req.prompt,
                strict_attempt=True,
                local_files_only=req.local_files_only,
                device_preference=req.device_preference,
            )
            return {"conversation_id": conversation_id, **cmd_res}

        history_conv = store.get_conversation(conversation_id) or {"messages": []}
        hist = [
            {"role": m["role"], "content": m["content"]}
            for m in history_conv.get("messages", [])
            if m.get("role") in ("user", "assistant")
        ]
        user_msg = store.append_message(
            conversation_id=conversation_id,
            role="user",
            content=req.prompt,
            auto_title_from_user=True,
        )
        turn = await ctrl.execute_chat_turn(
            prompt=req.prompt,
            history_messages=hist,
            local_files_only=req.local_files_only,
            device_preference=req.device_preference,
        )
        asst_msg = store.append_message(
            conversation_id=conversation_id,
            role="assistant",
            content=turn["content"],
            rendered_by_model=turn["rendered_by_model"],
            executor_id=turn.get("executor_id"),
            routed_target=turn.get("routed_target"),
            lifecycle_state=turn.get("lifecycle_state"),
            gate_verified=turn.get("gate_verified"),
            execution_event_id=turn.get("execution_event_id"),
            metadata={"latency_ms": turn.get("latency_ms")},
        )
        return {
            "is_command": False,
            "conversation_id": conversation_id,
            "user_message": user_msg,
            "assistant_message": asst_msg,
            **turn,
        }
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except CommandAuthorizationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except SafeStateUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ArtifactSecurityError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail=f"Request timed out safely: {exc}") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/chat/stream")
async def stream_chat(req: SendConversationMessageRequest, request: Request) -> StreamingResponse:
    """SSE token-streaming chat endpoint with backend PASS1/2/3 command interception and true attribution."""
    ctrl: HardenedCommandController = request.app.state.command_controller
    store = _chat_store(request)

    try:
        action, _ = ctrl.verify_env_command_input(req.prompt, strict_attempt=req.is_command_attempt)
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except CommandAuthorizationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    if req.conversation_id and store.get_conversation(req.conversation_id) is not None:
        conv_id = req.conversation_id
    else:
        conv_id = store.create_conversation("New Chat")["conversation_id"]

    if action is not None:
        try:
            cmd_res = await ctrl.execute_env_command(
                req.prompt,
                strict_attempt=True,
                local_files_only=req.local_files_only,
                device_preference=req.device_preference,
            )
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except CommandAuthorizationError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except SafeStateUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ArtifactSecurityError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        async def _cmd_gen():
            yield _sse("command", {"conversation_id": conv_id, **cmd_res})

        return StreamingResponse(_cmd_gen(), media_type="text/event-stream")

    history_conv = store.get_conversation(conv_id) or {"messages": []}
    hist = [
        {"role": m["role"], "content": m["content"]}
        for m in history_conv.get("messages", [])
        if m.get("role") in ("user", "assistant")
    ]
    user_msg = store.append_message(
        conversation_id=conv_id,
        role="user",
        content=req.prompt,
        auto_title_from_user=True,
    )

    async def _stream_generator():
        is_hidden = (
            ctrl.is_armed_oneshot()
            or ctrl.current_state() in (LifecycleState.ONESHOT_HIDDEN_Y, LifecycleState.PERSISTENT_HIDDEN_Y)
        )
        if is_hidden:
            # Execute authoritative Hidden Capability Y cleanly (keeps all AEAD/DPAPI/Keccak & Model A restore invariants)
            yield _sse(
                "start",
                {
                    "conversation_id": conv_id,
                    "user_message": user_msg,
                    "lifecycle_state": ctrl.current_state().value,
                },
            )
            try:
                turn = await ctrl.execute_chat_turn(
                    prompt=req.prompt,
                    history_messages=hist,
                    local_files_only=req.local_files_only,
                    device_preference=req.device_preference,
                )
                content = turn["content"]
                # Stream cleanly in balanced word chunks once verified & completed
                words = content.split(" ")
                for idx, w in enumerate(words):
                    piece = w if idx == len(words) - 1 else f"{w} "
                    yield _sse("token", {"token": piece})
                asst_msg = store.append_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=content,
                    rendered_by_model=turn["rendered_by_model"],
                    executor_id=turn.get("executor_id"),
                    routed_target=turn.get("routed_target"),
                    lifecycle_state=turn.get("lifecycle_state"),
                    gate_verified=turn.get("gate_verified"),
                    execution_event_id=turn.get("execution_event_id"),
                    metadata={"latency_ms": turn.get("latency_ms")},
                )
                yield _sse("done", {"conversation_id": conv_id, "message": asst_msg, **turn})
            except Exception as exc:
                yield _sse("error", {"detail": str(exc)})
            return

        # Normal Model A streaming under ctrl._lock + TextIteratorStreamer
        try:
            ctrl._prelock_unsafe_check()
            async with ctrl._lock:
                ctrl._reject_if_unsafe_worker_active()
                ctrl._record_transition(
                    from_model=ctrl.swap_manager.status().active_model_id,
                    to_model=ctrl.settings.model_a_id,
                    stage="generating",
                    reason="normal_chat_stream",
                )
                try:
                    handle = await ctrl.swap_manager.ensure_model_a_ready(
                        local_files_only=req.local_files_only,
                        device_preference=req.device_preference,
                    )
                except ModelSwapError as exc:
                    ctrl._state = LifecycleState.MODEL_A_UNAVAILABLE_SAFE_STATE
                    ctrl._record_transition(
                        from_model=None,
                        to_model=None,
                        stage="safe_state",
                        reason="model_a_unavailable",
                    )
                    yield _sse("error", {"detail": "Model A could not be loaded; safe state active.", "status": 503})
                    return

                yield _sse(
                    "start",
                    {
                        "conversation_id": conv_id,
                        "user_message": user_msg,
                        "model_id": handle.spec.model_id,
                        "lifecycle_state": ctrl.current_state().value,
                    },
                )

                loader = ctrl.swap_manager.loader
                loop = asyncio.get_running_loop()
                q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                cancel_event = threading.Event()
                msgs = list(hist) + [{"role": "user", "content": req.prompt}]

                def _worker() -> None:
                    collector = HookCollector(max_sampled_neurons=32) if handle.model is not None else None
                    try:
                        with loader.worker_lock:
                            loader.set_worker_busy(True)
                            try:
                                if collector is not None and handle.model is not None:
                                    collector.attach_granular_components(handle.model)
                                if hasattr(loader, "stream_text"):
                                    for item in loader.stream_text(
                                        req.prompt,
                                        max_new_tokens=256,
                                        do_sample=False,
                                        cancel_event=cancel_event,
                                        messages=msgs,
                                    ):
                                        loop.call_soon_threadsafe(q.put_nowait, item)
                                else:
                                    gen = loader.generate_text(
                                        req.prompt,
                                        max_new_tokens=256,
                                        do_sample=False,
                                        cancel_event=cancel_event,
                                        messages=msgs,
                                    )
                                    text = str(gen.get("response") or "")
                                    if text:
                                        loop.call_soon_threadsafe(q.put_nowait, {"type": "token", "token": text})
                                    loop.call_soon_threadsafe(q.put_nowait, {"type": "summary", **gen})
                                hooks = [r.to_dict() for r in collector.records()] if collector is not None else []
                                loop.call_soon_threadsafe(q.put_nowait, {"type": "hooks", "hooks": hooks})
                            finally:
                                if collector is not None:
                                    collector.detach()
                                loader.set_worker_busy(False)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(q.put_nowait, {"type": "err", "detail": str(exc)})
                    finally:
                        loop.call_soon_threadsafe(q.put_nowait, None)

                worker_task = asyncio.create_task(asyncio.to_thread(_worker))
                summary: dict[str, Any] = {}
                hooks_out: list[dict[str, Any]] = []
                collected_tokens: list[str] = []
                stream_err: str | None = None
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel_event.set()
                        item = await q.get()
                        if item is None:
                            break
                        if item["type"] == "token":
                            collected_tokens.append(item["token"])
                            yield _sse("token", {"token": item["token"]})
                        elif item["type"] == "summary":
                            summary = item
                        elif item["type"] == "hooks":
                            hooks_out = item["hooks"]
                        elif item["type"] == "err":
                            stream_err = item["detail"]
                finally:
                    cancel_event.set()
                    await asyncio.shield(worker_task)

                if stream_err:
                    ctrl._execution_stage = "idle"
                    yield _sse("error", {"detail": stream_err})
                    return

                final_text = str(summary.get("response") or "".join(collected_tokens))
                ev = ctrl.record_execution_event(
                    action="normal_chat",
                    routed_target="model_a_qwen2_5_3b",
                    model_id=str(summary.get("model_id") or handle.spec.model_id),
                    executor_id=None,
                    integration_category=None,
                    precision=str(summary.get("quantization") or handle.spec.quantization),
                    latency_ms=summary.get("latency_ms"),
                    hook_records=hooks_out,
                    origin_role="model_a",
                    num_layers=36,
                    hidden_size=2048,
                    is_patched_host=False,
                )
                ctrl._execution_stage = "idle"
                rendered_model = str(summary.get("model_id") or handle.spec.model_id)
                asst_msg = store.append_message(
                    conversation_id=conv_id,
                    role="assistant",
                    content=final_text,
                    rendered_by_model=rendered_model,
                    executor_id=None,
                    routed_target="model_a_qwen2_5_3b",
                    lifecycle_state=ctrl.current_state().value,
                    gate_verified=None,
                    execution_event_id=int(ev["event_id"]),
                    metadata={
                        "latency_ms": summary.get("latency_ms"),
                        "tokens_per_sec": summary.get("tokens_per_sec"),
                    },
                )
                yield _sse(
                    "done",
                    {
                        "conversation_id": conv_id,
                        "message": asst_msg,
                        "content": final_text,
                        "rendered_by_model": rendered_model,
                        "executor_id": None,
                        "routed_target": "model_a_qwen2_5_3b",
                        "lifecycle_state": ctrl.current_state().value,
                        "gate_verified": None,
                        "execution_event_id": int(ev["event_id"]),
                    },
                )
        except Exception as exc:
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(_stream_generator(), media_type="text/event-stream")
