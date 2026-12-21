"""Three-level Neural Network Visualizer API endpoints."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query, Request

from backend.app.interfaces.models import ModelRole
from backend.app.services.visualizer_service import (
    build_architecture_catalog,
    build_visualizer_snapshot,
)
from backend.app.services.weight_diff_service import (
    build_unavailable_weight_diff_report,
    compute_diff_from_saved_artifact,
)

router = APIRouter(prefix="/api/v1/visualizer", tags=["visualizer"])


@router.get("/architecture")
async def visualizer_architecture(request: Request) -> dict[str, Any]:
    """Return accurate transformer architectural specifications and active runtime identity."""
    ctrl = request.app.state.command_controller
    swap_status = request.app.state.swap_manager.status()
    reg = getattr(request.app.state, "executor_registry", None)
    return build_architecture_catalog(
        active_model_id=swap_status.active_model_id,
        active_role=swap_status.active_role.value if swap_status.active_role else None,
        lifecycle_state=ctrl.current_state(),
        active_executor_id=reg.active_executor_id() if reg is not None else None,
    )


def _resolve_weight_diff(
    request: Request,
    *,
    category: str,
    precision: str,
    source: str = "auto",
) -> dict[str, Any]:
    """Resolve Level 3 weight-diff provenance cleanly between runtime, pristine benchmark, and saved artifact."""
    ctrl = request.app.state.command_controller
    reg = getattr(request.app.state, "executor_registry", None)
    loader = getattr(request.app.state, "model_loader", None)
    settings = request.app.state.settings
    art_dir = reg.artifact_dir if reg is not None else Path("models/phase7_host_artifacts")
    has_saved = bool(reg.has_saved_weight_only_artifact(precision)) if reg is not None else False
    resident_patched = bool(loader.resident_patched) if loader is not None else False

    if category != "HOST_WEIGHT_ONLY_SMOLLM2":
        return build_unavailable_weight_diff_report(
            model_id=settings.model_b_id if "SMOLLM2" in category else settings.model_a_id,
            integration_category=category,
            precision=precision,
            saved_artifact_available=False,
        )

    if source == "saved_artifact":
        rep = compute_diff_from_saved_artifact(art_dir, precision=precision)
        if rep.get("available"):
            rep["resident_model_patched"] = resident_patched
        return rep

    model_b_rec = (
        ctrl.telemetry_record_for_origin(settings.model_b_id)
        if hasattr(ctrl, "telemetry_record_for_origin")
        else None
    )

    if source == "runtime":
        if model_b_rec is not None and model_b_rec.is_patched_host:
            rt = reg.latest_weight_diff() if reg is not None else None
            if rt is not None and rt.get("available"):
                out = dict(rt)
                out["execution_id"] = model_b_rec.execution_id
                out["resident_model_patched"] = resident_patched
                return out
        if model_b_rec is not None and not model_b_rec.is_patched_host:
            return build_unavailable_weight_diff_report(
                model_id=settings.model_b_id,
                integration_category=category,
                precision=precision,
                provenance_mode="PRISTINE_UNMODIFIED_RUNTIME",
                status_label="PRISTINE_UNMODIFIED_RUNTIME",
                resident_model_patched=False,
                saved_artifact_available=has_saved,
                reason=(
                    f"Model B execution #{model_b_rec.execution_id} ({model_b_rec.action}) ran on "
                    "unmodified pristine weights; zero parameters were patched."
                ),
            )
        return build_unavailable_weight_diff_report(
            model_id=settings.model_b_id,
            integration_category=category,
            precision=precision,
            saved_artifact_available=has_saved,
            reason="No live HOST_WEIGHT_ONLY_SMOLLM2 runtime execution has occurred in this session yet.",
        )

    # source == "auto": honor latest Model B runtime provenance first; never fake diff on pristine Model B chat
    if model_b_rec is not None:
        if model_b_rec.is_patched_host:
            rt = reg.latest_weight_diff() if reg is not None else None
            if rt is not None and rt.get("available") and rt.get("precision") == precision:
                out = dict(rt)
                out["execution_id"] = model_b_rec.execution_id
                out["resident_model_patched"] = resident_patched
                return out
        else:
            return build_unavailable_weight_diff_report(
                model_id=settings.model_b_id,
                integration_category=category,
                precision=precision,
                provenance_mode="PRISTINE_UNMODIFIED_RUNTIME",
                status_label="PRISTINE_UNMODIFIED_RUNTIME",
                resident_model_patched=False,
                saved_artifact_available=has_saved,
                reason=(
                    f"Latest Model B run (#{model_b_rec.execution_id}, {model_b_rec.action}) used unmodified "
                    "pristine benchmark weights. Switch to Saved Artifact inspection to view stored Phase 7 deltas."
                ),
            )

    rep = compute_diff_from_saved_artifact(art_dir, precision=precision)
    if rep.get("available"):
        rep["resident_model_patched"] = resident_patched
    return rep


@router.get("/weight-differences")
async def visualizer_weight_differences(
    request: Request,
    category: str = Query(default="HOST_WEIGHT_ONLY_SMOLLM2"),
    precision: str = Query(default="bf16"),
    source: str = Query(default="auto"),
) -> dict[str, Any]:
    """Return verified tensor-slice weight differences with explicit runtime vs saved-artifact provenance."""
    return _resolve_weight_diff(request, category=category, precision=precision, source=source)


@router.post("/clear-telemetry")
async def clear_visualizer_telemetry(
    request: Request,
    origin_model_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Explicitly invalidate cached forward-pass telemetry (all or per originating model)."""
    ctrl = request.app.state.command_controller
    cleared = ctrl.clear_telemetry(origin_model_id=origin_model_id) if hasattr(ctrl, "clear_telemetry") else 0
    return {"cleared_origins": cleared, "origin_model_id": origin_model_id}


@router.get("/snapshot")
async def visualizer_snapshot(
    request: Request,
    category: str = Query(default="HOST_WEIGHT_ONLY_SMOLLM2"),
    model_override: str | None = Query(default=None),
    precision: str = Query(default="bf16"),
    diff_source: str = Query(default="auto"),
) -> dict[str, Any]:
    """Return 3-level visualizer payload using originating-model HookCollector telemetry & weight-diff provenance."""
    ctrl = request.app.state.command_controller
    swap_status = request.app.state.swap_manager.status()
    reg = getattr(request.app.state, "executor_registry", None)
    loader = getattr(request.app.state, "model_loader", None)
    settings = request.app.state.settings

    latest_rec = ctrl.telemetry_record_for_origin(None) if hasattr(ctrl, "telemetry_record_for_origin") else None

    if model_override in ("model_a", "qwen"):
        inspected_model_id = settings.model_a_id
        inspected_role = ModelRole.MODEL_A.value
        matched_rec = ctrl.telemetry_record_for_origin(inspected_model_id)
    elif model_override in ("model_b", "smollm2"):
        inspected_model_id = settings.model_b_id
        inspected_role = ModelRole.MODEL_B.value
        matched_rec = ctrl.telemetry_record_for_origin(inspected_model_id)
    elif category == "STANDALONE_FALLBACK":
        st_rec = ctrl.telemetry_record_for_origin("STANDALONE_FALLBACK")
        inspected_model_id = settings.model_a_id
        inspected_role = ModelRole.MODEL_A.value
        matched_rec = st_rec
    else:
        if latest_rec is not None and latest_rec.origin_model_id in (settings.model_a_id, settings.model_b_id):
            inspected_model_id = latest_rec.origin_model_id
            inspected_role = latest_rec.origin_role or (
                ModelRole.MODEL_A.value if "Qwen" in inspected_model_id else ModelRole.MODEL_B.value
            )
            matched_rec = latest_rec
        else:
            default_idle_model = settings.model_b_id if "SMOLLM2" in category else settings.model_a_id
            default_idle_role = ModelRole.MODEL_B.value if "SMOLLM2" in category else ModelRole.MODEL_A.value
            inspected_model_id = swap_status.active_model_id or default_idle_model
            inspected_role = swap_status.active_role.value if swap_status.active_role else default_idle_role
            matched_rec = ctrl.telemetry_record_for_origin(inspected_model_id)

    is_qwen = "Qwen" in inspected_model_id
    num_layers = 36 if is_qwen else 32
    hidden_size = 2048 if is_qwen else 960
    intermediate_size = 11008 if is_qwen else 2560
    is_model_loaded = swap_status.active_model_id == inspected_model_id

    # Strict provenance check: NEVER attach hooks from any other origin_model_id
    if matched_rec is not None and matched_rec.origin_model_id == "STANDALONE_FALLBACK":
        hook_telemetry: list[dict[str, Any]] = []
        telemetry_status = "STANDALONE_NO_TRANSFORMER_HOOKS"
        prov_summary = matched_rec.to_summary_dict()
        ev_id = matched_rec.execution_id
        ev_ts = matched_rec.timestamp_utc
    elif matched_rec is not None and matched_rec.origin_model_id == inspected_model_id and len(matched_rec.hook_records) > 0:
        hook_telemetry = list(matched_rec.hook_records)
        telemetry_status = "LIVE_HOOKS_MATCHING_ORIGIN"
        prov_summary = matched_rec.to_summary_dict()
        ev_id = matched_rec.execution_id
        ev_ts = matched_rec.timestamp_utc
    else:
        hook_telemetry = []
        telemetry_status = (
            "UNAVAILABLE_FOR_SELECTED_MODEL"
            if (latest_rec is not None and model_override is not None)
            else "IDLE_NO_FORWARD_PASS_YET"
        )
        prov_summary = None
        ev_id = 0
        ev_ts = None

    weight_diff: dict[str, Any] | None = None
    if not is_qwen and category == "HOST_WEIGHT_ONLY_SMOLLM2":
        weight_diff = _resolve_weight_diff(
            request,
            category=category,
            precision=precision,
            source=diff_source,
        )
    else:
        weight_diff = build_unavailable_weight_diff_report(
            model_id=inspected_model_id,
            integration_category=category,
            precision=precision,
            saved_artifact_available=False,
        )

    modified_layers = (
        tuple(weight_diff.get("modified_layers", []))
        if weight_diff and weight_diff.get("available")
        else ()
    )
    resident_patched = bool(
        loader is not None and loader.resident_patched and is_model_loaded
    )

    expected_exec_id = (
        "HOST_CRYPTO_GATED_SMOLLM2"
        if category == "HOST_ARCH_EXTENDED_SMOLLM2"
        else category
    )
    gate_tel = (
        matched_rec.gate_telemetry
        if matched_rec is not None
        and matched_rec.gate_telemetry is not None
        and (
            matched_rec.executor_id == expected_exec_id
            or matched_rec.integration_category == category
        )
        else None
    )
    if category == "HOST_ARCH_EXTENDED_SMOLLM2" and reg is not None and hasattr(reg, "last_gate_telemetry"):
        reg_gt = reg.last_gate_telemetry()
        if isinstance(reg_gt, dict) and (
            reg_gt.get("executor_id") == "HOST_CRYPTO_GATED_SMOLLM2"
            or isinstance(reg_gt.get("artifact_security"), dict)
        ):
            reg_auth = (reg_gt.get("artifact_security") or {}).get("auth_status")
            if gate_tel is None or reg_auth in (
                "AUTH_IN_PROGRESS",
                "AUTH_FAILED",
                "KEY_UNAVAILABLE",
                "REPLAY_REJECTED",
                "REVOKED",
                "LEGACY_UNAUTHENTICATED",
            ):
                gate_tel = reg_gt

    return build_visualizer_snapshot(
        model_id=inspected_model_id,
        role=inspected_role,
        lifecycle_state=ctrl.current_state(),
        hook_records=hook_telemetry,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        active_category=category,
        modified_layers=modified_layers,
        weight_diff_report=weight_diff,
        execution_event_id=ev_id,
        execution_timestamp_utc=ev_ts,
        active_executor_id=reg.active_executor_id() if reg is not None else None,
        is_model_loaded=is_model_loaded,
        telemetry_status=telemetry_status,
        telemetry_provenance=prov_summary,
        resident_model_patched=resident_patched,
        gate_telemetry=gate_tel,
    )
