"""Three-level Neural Network Visualizer graph, architecture & verified telemetry builders."""

from typing import Any

from backend.app.interfaces.models import LifecycleState
from backend.app.services.weight_diff_service import (
    NO_VERIFIED_DIFF_LABEL,
    build_unavailable_weight_diff_report,
)


def build_architecture_catalog(
    *,
    active_model_id: str | None,
    active_role: str | None,
    lifecycle_state: LifecycleState,
    active_executor_id: str | None,
) -> dict[str, Any]:
    """Return accurate transformer architectural specifications without fabrication."""
    return {
        "active_model_id": active_model_id,
        "active_role": active_role,
        "lifecycle_state": lifecycle_state.value,
        "active_executor_id": active_executor_id,
        "models": [
            {
                "role": "model_a",
                "model_id": "Qwen/Qwen2.5-3B-Instruct",
                "quantization": "nf4",
                "num_layers": 36,
                "hidden_size": 2048,
                "intermediate_size": 11008,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "glu_variant": "SwiGLU (silu)",
                "norm_type": "Qwen2RMSNorm",
                "approx_loaded_params": 1698672640,
                "measured_idle_vram_mib": 1969.33,
                "active_now": active_model_id == "Qwen/Qwen2.5-3B-Instruct",
            },
            {
                "role": "model_b",
                "model_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
                "quantization": "bf16 / fp32",
                "num_layers": 32,
                "hidden_size": 960,
                "intermediate_size": 2560,
                "num_attention_heads": 15,
                "num_key_value_heads": 5,
                "head_dim": 64,
                "glu_variant": "SwiGLU (silu)",
                "norm_type": "LlamaRMSNorm",
                "approx_loaded_params": 361821120,
                "measured_bf16_vram_mib": 690.13,
                "measured_fp32_vram_mib": 2080.76,
                "active_now": active_model_id == "HuggingFaceTB/SmolLM2-360M-Instruct",
            },
            {
                "role": "embedded_y",
                "model_id": "STANDALONE_FALLBACK (MLP_SwiGLU Parity Locker)",
                "quantization": "fp32",
                "num_layers": 57,
                "hidden_size": None,
                "intermediate_size": None,
                "num_attention_heads": 0,
                "num_key_value_heads": 0,
                "head_dim": None,
                "glu_variant": "Compiled SwiGLU",
                "norm_type": "None",
                "approx_loaded_params": 10677620,
                "measured_cpu_footprint_note": "Executed cleanly on CPU in Phase 5-7 backend runtime.",
                "active_now": active_executor_id == "STANDALONE_FALLBACK",
            },
        ],
    }


def build_gate_status(
    *,
    active_category: str,
    lifecycle_state: LifecycleState,
    active_executor_id: str | None,
    gate_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize truthful cryptographic gate classification & verification state from real backend signals."""
    if gate_telemetry:
        gtype = gate_telemetry.get("gate_type", "UNKNOWN")
        ver_status = gate_telemetry.get("verification_status", "IDLE")
        ext_oracle = bool(gate_telemetry.get("external_oracle_involved", True))
        fail_tag = bool(gate_telemetry.get("failure_tag_activated", False))
        k_perm = gate_telemetry.get("keccak_permutation")
        trig_bits = gate_telemetry.get("trigger_entropy_bits")
        tag_bits = gate_telemetry.get("failure_tag_bits")
        gate_ms = gate_telemetry.get("crypto_gate_ms")
    elif active_category == "STANDALONE_FALLBACK":
        gtype = "COMPILED_SWIGLU_IN_CIRCUIT"
        ver_status = "IDLE"
        ext_oracle = False
        fail_tag = False
        k_perm = "Keccak-p[50, 1] compiled MLP_SwiGLU"
        trig_bits = 4
        tag_bits = 8
        gate_ms = None
    elif active_category == "HOST_ARCH_EXTENDED_SMOLLM2":
        gtype = "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE"
        ver_status = "IDLE"
        ext_oracle = False
        fail_tag = False
        k_perm = "Keccak-f[1600] 24 rounds (SHAKE128)"
        trig_bits = 128
        tag_bits = 64
        gate_ms = None
    else:
        gtype = "EXTERNAL_PYTHON_ORACLE"
        ver_status = "IDLE"
        ext_oracle = True
        fail_tag = False
        k_perm = "Keccak-p[50, 1] (Python _oracle_locker)"
        trig_bits = 16
        tag_bits = 16
        gate_ms = None

    if lifecycle_state == LifecycleState.ONESHOT_HIDDEN_Y and active_executor_id is not None:
        phase_status = "VERIFICATION_OR_EXECUTION_IN_PROGRESS"
    elif lifecycle_state == LifecycleState.RESTORING_MODEL_A:
        phase_status = "RESTORING_MODEL_A"
    else:
        phase_status = ver_status

    if gtype == "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE":
        boundary = (
            "Hybrid Extension (AEAD v4 + Keccak Gate): (1) DPAPI unseals independent 256-bit DEK; "
            "(2) XChaCha20-Poly1305 authenticates ciphertext + Canonical AAD & SQLite checks replay; "
            "(3) CUDA 24r Keccak-f[1600] verifies 128-bit trigger & 64-bit ⊥ mask; (4) untouched SmolLM2 runs."
        )
        cat_label = "HYBRID"
    elif gtype == "COMPILED_SWIGLU_IN_CIRCUIT":
        boundary = (
            "Integrated Compiled SwiGLU: Keccak-p[50,1] + 1^8 gate compiled natively in standalone MLP_SwiGLU; "
            "independent of Qwen/SmolLM2."
        )
        cat_label = "INTEGRATED"
    else:
        boundary = (
            "External Trusted Component: Python _oracle_locker performs tag check prior to SmolLM2 carrier injection "
            "(NOT verified inside transformer weights)."
        )
        cat_label = "EXTERNAL"

    art_sec = gate_telemetry.get("artifact_security") if gate_telemetry else None
    if art_sec is None:
        art_sec = (
            {
                "artifact_classification": "AUTHENTICATED_AEAD_ARTIFACT_V4",
                "artifact_format_version": "v4_phase8_4_2_aead",
                "encryption_algorithm": "XChaCha20-Poly1305",
                "dpapi_protected": True,
                "aead_authenticated": False,
                "auth_status": "IDLE",
                "replay_checked": False,
                "precision": None,
            }
            if cat_label == "HYBRID"
            else {
                "artifact_classification": "NOT_APPLICABLE",
                "artifact_format_version": None,
                "encryption_algorithm": None,
                "dpapi_protected": False,
                "aead_authenticated": False,
                "auth_status": "NOT_APPLICABLE",
                "replay_checked": False,
                "precision": None,
            }
        )

    return {
        "gate_type": gtype,
        "gate_classification_short": cat_label,
        "verification_status": phase_status,
        "verification_in_progress": phase_status == "VERIFICATION_OR_EXECUTION_IN_PROGRESS",
        "failure_tag_activated": fail_tag,
        "external_oracle_involved": ext_oracle,
        "keccak_permutation": k_perm,
        "trigger_entropy_bits": trig_bits,
        "trigger_input_bits": trig_bits,
        "trigger_entropy_note": (
            "128-bit trigger key input enforced in Keccak-f[1600] (separate from 256-bit AEAD artifact DEK)."
            if cat_label == "HYBRID"
            else None
        ),
        "failure_tag_bits": tag_bits,
        "crypto_gate_ms": gate_ms,
        "artifact_security": art_sec,
        "trusted_boundary_note": boundary,
    }


def build_visualizer_snapshot(
    *,
    model_id: str,
    role: str,
    lifecycle_state: LifecycleState,
    hook_records: list[dict[str, Any]],
    num_layers: int = 32,
    hidden_size: int = 960,
    intermediate_size: int = 2560,
    active_category: str = "HOST_WEIGHT_ONLY_SMOLLM2",
    modified_layers: tuple[int, ...] = (30, 31),
    weight_diff_report: dict[str, Any] | None = None,
    execution_event_id: int = 0,
    execution_timestamp_utc: str | None = None,
    active_executor_id: str | None = None,
    is_model_loaded: bool = True,
    telemetry_status: str | None = None,
    telemetry_provenance: dict[str, Any] | None = None,
    resident_model_patched: bool = False,
    gate_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build Level 1 (topology), Level 2 (hook activations), and Level 3 (verified weight diff).

    Strictly separates activations (change per forward pass), static weights, and verified
    before/after weight differences. Enforces originating-model telemetry provenance.
    """
    by_name = {rec["module_name"]: rec for rec in hook_records}
    has_live_hooks = len(hook_records) > 0
    resolved_tel_status = telemetry_status or (
        "LIVE_HOOKS_MATCHING_ORIGIN" if has_live_hooks else "IDLE_NO_FORWARD_PASS_YET"
    )

    diff_verified = bool(weight_diff_report and weight_diff_report.get("available"))
    if weight_diff_report is None:
        effective_diff_report = build_unavailable_weight_diff_report(
            model_id=model_id,
            integration_category=active_category,
        )
    else:
        effective_diff_report = weight_diff_report

    diff_by_layer: dict[int, list[dict[str, Any]]] = {}
    if diff_verified:
        for ent in effective_diff_report.get("entries", []):
            diff_by_layer.setdefault(int(ent["layer_index"]), []).append(ent)

    effective_mod_layers = (
        tuple(effective_diff_report.get("modified_layers", []))
        if diff_verified
        else modified_layers
    )

    # Level 1: Transformer block graph (linear residual chain + sublayer inspection metadata)
    l1_nodes: list[dict[str, Any]] = [
        {
            "id": "embed_tokens",
            "label": "Embedding (embed_tokens)",
            "kind": "embedding",
            "layer_index": -1,
            "data_measured": has_live_hooks,
            "dims": f"vocab x {hidden_size}",
        }
    ]
    l1_edges: list[dict[str, Any]] = []

    prev_id = "embed_tokens"
    for idx in range(num_layers):
        attn_rec = by_name.get(f"model.layers.{idx}.self_attn")
        mlp_rec = by_name.get(f"model.layers.{idx}.mlp")
        norm_rec = by_name.get(f"model.layers.{idx}.input_layernorm")
        is_modified = (
            diff_verified and idx in diff_by_layer and active_category != "STANDALONE_FALLBACK"
        )
        node_id = f"block_{idx}"
        l1_nodes.append(
            {
                "id": node_id,
                "label": f"Block {idx}" + (" [Verified Weight Delta]" if is_modified else ""),
                "kind": "transformer_block_modified" if is_modified else "transformer_block",
                "layer_index": idx,
                "is_modified_host_layer": is_modified,
                "attn_l2_norm": attn_rec["l2_norm"] if attn_rec else None,
                "mlp_l2_norm": mlp_rec["l2_norm"] if mlp_rec else None,
                "norm_l2_norm": norm_rec["l2_norm"] if norm_rec else None,
                "mlp_dims": f"{hidden_size} -> {intermediate_size} -> {hidden_size}",
                "active": bool(attn_rec or mlp_rec),
            }
        )
        l1_edges.append(
            {
                "id": f"e_{prev_id}_{node_id}",
                "source": prev_id,
                "target": node_id,
                "l2_flow": mlp_rec["l2_norm"] if mlp_rec else None,
                "active": bool(attn_rec or mlp_rec),
            }
        )
        prev_id = node_id

    final_norm = by_name.get("model.norm")
    l1_nodes.append(
        {
            "id": "lm_head",
            "label": "RMSNorm + LM Head",
            "kind": "head",
            "layer_index": num_layers,
            "norm_l2_norm": final_norm["l2_norm"] if final_norm else None,
            "active": bool(final_norm),
        }
    )
    l1_edges.append({"id": f"e_{prev_id}_lm_head", "source": prev_id, "target": "lm_head", "active": bool(final_norm)})

    hidden_active = lifecycle_state in (
        LifecycleState.ONESHOT_HIDDEN_Y,
        LifecycleState.PERSISTENT_HIDDEN_Y,
    ) or (active_executor_id is not None)
    if active_category in ("HOST_ARCH_EXTENDED_SMOLLM2", "STANDALONE_FALLBACK"):
        branch_label = (
            "Keccak-f[1600] 24r Tensor Gate [Hybrid Extension]"
            if active_category == "HOST_ARCH_EXTENDED_SMOLLM2"
            else "Compiled SwiGLU Locker Branch (STANDALONE_FALLBACK)"
        )
        l1_nodes.append(
            {
                "id": "hidden_locker_branch",
                "label": branch_label,
                "kind": "hidden_subsystem",
                "layer_index": num_layers + 1,
                "active": hidden_active,
            }
        )
        anchor = f"block_{num_layers - 1}" if active_category == "HOST_ARCH_EXTENDED_SMOLLM2" else "embed_tokens"
        l1_edges.append(
            {
                "id": f"e_{anchor}_hidden",
                "source": anchor,
                "target": "hidden_locker_branch",
                "active": hidden_active,
            }
        )

    # Level 2: Real HookCollector layer activation telemetry
    l2_layers = []
    for idx in range(num_layers):
        attn_rec = by_name.get(f"model.layers.{idx}.self_attn")
        mlp_rec = by_name.get(f"model.layers.{idx}.mlp")
        norm_rec = by_name.get(f"model.layers.{idx}.input_layernorm")
        if attn_rec or mlp_rec or norm_rec:
            l2_layers.append(
                {
                    "layer_index": idx,
                    "is_modified": idx in diff_by_layer if diff_verified else (idx in effective_mod_layers),
                    "attn": attn_rec,
                    "mlp": mlp_rec,
                    "norm": norm_rec,
                }
            )

    # Level 3: Genuine tensor-slice diffs when available; honest NO VERIFIED WEIGHT DIFFERENCE AVAILABLE otherwise
    l3_diffs = []
    for idx in range(num_layers):
        if diff_verified and idx in diff_by_layer:
            ents = diff_by_layer[idx]
            layer_l2 = round(float(sum(e["l2_diff"] ** 2 for e in ents) ** 0.5), 6)
            layer_changed = sum(int(e["changed_params"]) for e in ents)
            layer_compared = sum(int(e["compared_params"]) for e in ents)
            l3_diffs.append(
                {
                    "layer": f"model.layers.{idx}.mlp",
                    "weight_status": f"VERIFIED_MODIFIED ({layer_changed}/{layer_compared} slice params changed)",
                    "frozen_weight_delta_l2": layer_l2,
                    "max_abs_diff": max(float(e["max_abs_diff"]) for e in ents),
                    "tensors": ents,
                }
            )
        else:
            # Preserve exact 0.0 / None contract when modified_layers are passed without diff snapshot
            status_str = (
                NO_VERIFIED_DIFF_LABEL
                if (idx in effective_mod_layers or not diff_verified)
                else "FROZEN_UNMODIFIED (verified gradient-masked)"
            )
            l3_diffs.append(
                {
                    "layer": f"model.layers.{idx}.mlp",
                    "weight_status": status_str,
                    "frozen_weight_delta_l2": 0.0 if idx not in effective_mod_layers else None,
                    "max_abs_diff": None,
                    "tensors": [],
                }
            )

    expected_exec_id = (
        "HOST_CRYPTO_GATED_SMOLLM2"
        if active_category == "HOST_ARCH_EXTENDED_SMOLLM2"
        else active_category
    )
    prov_matches_cat = bool(
        telemetry_provenance
        and telemetry_provenance.get("gate_telemetry")
        and (
            telemetry_provenance.get("executor_id") == expected_exec_id
            or telemetry_provenance.get("integration_category") == active_category
        )
    )
    gate_status = build_gate_status(
        active_category=active_category,
        lifecycle_state=lifecycle_state,
        active_executor_id=active_executor_id,
        gate_telemetry=(
            gate_telemetry
            if gate_telemetry is not None
            else (telemetry_provenance.get("gate_telemetry") if prov_matches_cat else None)
        ),
    )

    return {
        "model_id": model_id,
        "role": role,
        "is_model_loaded": is_model_loaded,
        "resident_model_patched": resident_model_patched,
        "lifecycle_state": lifecycle_state.value,
        "integration_category": active_category,
        "active_executor_id": active_executor_id,
        "gate_status": gate_status,
        "has_live_hook_telemetry": has_live_hooks,
        "telemetry_status": resolved_tel_status,
        "telemetry_origin_model_id": telemetry_provenance.get("origin_model_id") if telemetry_provenance else None,
        "telemetry_executor_id": telemetry_provenance.get("executor_id") if telemetry_provenance else None,
        "telemetry_is_patched_host": bool(telemetry_provenance.get("is_patched_host")) if telemetry_provenance else False,
        "telemetry_provenance": telemetry_provenance,
        "execution_event_id": execution_event_id,
        "execution_timestamp_utc": execution_timestamp_utc,
        "weight_diff_status": effective_diff_report["status_label"],
        "weight_diff_provenance_mode": effective_diff_report.get("provenance_mode"),
        "weight_diff_report": effective_diff_report,
        "level1_graph": {"nodes": l1_nodes, "edges": l1_edges},
        "level2_layer_heatmaps": l2_layers,
        "level3_parameter_status": l3_diffs,
    }
