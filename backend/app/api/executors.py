"""Executor registry inspection endpoint returning genuine runtime availability & limitations."""

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/v1/executors", tags=["executors"])


class ExecutorDescriptorSchema(BaseModel):
    executor_id: str
    integration_category: str
    architecture_version: str
    ready: bool
    status: str
    model_identity: str
    base_revision: str | None
    supported_tasks: list[str]
    supported_precisions: list[str]
    trigger_bits_by_task: dict[str, int]
    is_reconstructed_artifact: bool
    artifact_sha256: str | None
    research_limitations: list[str]
    memory_report: dict[str, Any]


class ExecutorsListResponse(BaseModel):
    active_executor_id: str | None
    executors: list[ExecutorDescriptorSchema]


@router.get("", response_model=ExecutorsListResponse)
async def list_executors(request: Request) -> ExecutorsListResponse:
    """Return actual runtime initialization status, capabilities, and limitations of all executors."""
    reg = getattr(request.app.state, "executor_registry", None)
    if reg is None:
        return ExecutorsListResponse(active_executor_id=None, executors=[])
    items = [ExecutorDescriptorSchema(**rec.to_dict()) for rec in reg.list_statuses()]
    return ExecutorsListResponse(
        active_executor_id=reg.active_executor_id(),
        executors=items,
    )
