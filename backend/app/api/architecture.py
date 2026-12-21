"""Shared authoritative architecture & bounded neuron/connection REST endpoints."""

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from backend.app.services.architecture_extractor import ArchitectureExtractor

router = APIRouter(prefix="/api/v1/architecture", tags=["architecture"])


def _extractor(request: Request) -> ArchitectureExtractor:
    ex = getattr(request.app.state, "architecture_extractor", None)
    if ex is None:
        ex = ArchitectureExtractor(request.app.state.settings)
        request.app.state.architecture_extractor = ex
    return ex


@router.get("/models")
async def architecture_models_catalog(request: Request) -> dict[str, Any]:
    """Return authoritative extracted catalog + active runtime model & transition state."""
    ex = _extractor(request)
    loader = getattr(request.app.state, "model_loader", None)
    ctrl = getattr(request.app.state, "command_controller", None)
    swap_mgr = getattr(request.app.state, "swap_manager", None)
    reg = getattr(request.app.state, "executor_registry", None)

    models = []
    for key in ("model_a", "model_b"):
        try:
            ov = ex.extract_overview(key, loader=loader, ctrl=ctrl, swap_mgr=swap_mgr, reg=reg)
            models.append({k: v for k, v in ov.items() if k != "layers"})
        except FileNotFoundError:
            continue

    swap_status = swap_mgr.status().to_dict() if swap_mgr is not None else {}
    return {
        "schema_version": "arch_v1",
        "active_model_id": swap_status.get("active_model_id"),
        "active_role": swap_status.get("active_role"),
        "lifecycle_state": ctrl.current_state().value if ctrl is not None else "normal_model_a",
        "execution_stage": ctrl.execution_stage() if ctrl is not None and hasattr(ctrl, "execution_stage") else "idle",
        "active_executor_id": reg.active_executor_id() if reg is not None else None,
        "transition_events": ctrl.transition_events() if ctrl is not None and hasattr(ctrl, "transition_events") else [],
        "models": models,
    }


@router.get("/{model_key}")
async def get_model_architecture(model_key: str, request: Request) -> dict[str, Any]:
    """Return full versioned arch_v1 layer/component summary without bulk weights."""
    ex = _extractor(request)
    try:
        return ex.extract_overview(
            model_key,
            loader=getattr(request.app.state, "model_loader", None),
            ctrl=getattr(request.app.state, "command_controller", None),
            swap_mgr=getattr(request.app.state, "swap_manager", None),
            reg=getattr(request.app.state, "executor_registry", None),
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{model_key}/layers/{layer_idx}")
async def get_layer_architecture(model_key: str, layer_idx: int, request: Request) -> dict[str, Any]:
    """Return component shapes, counts, and internal dataflow graph for a single decoder layer."""
    ex = _extractor(request)
    try:
        return ex.extract_layer_detail(
            model_key,
            layer_idx,
            loader=getattr(request.app.state, "model_loader", None),
            ctrl=getattr(request.app.state, "command_controller", None),
            swap_mgr=getattr(request.app.state, "swap_manager", None),
            reg=getattr(request.app.state, "executor_registry", None),
        )
    except (KeyError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{model_key}/layers/{layer_idx}/neurons")
async def get_layer_neurons(
    model_key: str,
    layer_idx: int,
    request: Request,
    component: str = Query(default="mlp.gate_proj"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=64, ge=1, le=256),
) -> dict[str, Any]:
    """Return bounded page of real neurons and any captured activation values."""
    ex = _extractor(request)
    try:
        return ex.extract_neurons_page(
            model_key,
            layer_idx,
            component_id=component,
            offset=offset,
            limit=limit,
            loader=getattr(request.app.state, "model_loader", None),
            ctrl=getattr(request.app.state, "command_controller", None),
            swap_mgr=getattr(request.app.state, "swap_manager", None),
            reg=getattr(request.app.state, "executor_registry", None),
        )
    except (KeyError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{model_key}/layers/{layer_idx}/connections")
async def get_layer_connections(
    model_key: str,
    layer_idx: int,
    request: Request,
    component: str = Query(default="mlp.gate_proj"),
    target_neuron: int = Query(default=0, ge=0),
    src_offset: int = Query(default=0, ge=0),
    limit: int = Query(default=64, ge=1, le=256),
    include_weights: bool = Query(default=False),
) -> dict[str, Any]:
    """Return bounded connections and verified scalar weights (only when resident & unquantized)."""
    ex = _extractor(request)
    try:
        return ex.extract_connections_page(
            model_key,
            layer_idx,
            component_id=component,
            target_neuron=target_neuron,
            src_offset=src_offset,
            limit=limit,
            include_weights=include_weights,
            loader=getattr(request.app.state, "model_loader", None),
            ctrl=getattr(request.app.state, "command_controller", None),
            swap_mgr=getattr(request.app.state, "swap_manager", None),
            reg=getattr(request.app.state, "executor_registry", None),
        )
    except (KeyError, IndexError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
