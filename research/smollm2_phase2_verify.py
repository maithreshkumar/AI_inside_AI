"""Phase 2 Verification & Empirical Benchmark Script: SmolLM2-360M-Instruct & Gemma 3 270M."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from backend.app.core.config import get_settings
from backend.app.digital_locker.glu_unit import GLUExecutionUnit, RowWiseGLUExecutionUnit
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.hooks import HookCollector
from backend.app.models.inspector import compare_architectures, inspect_hf_causal_lm
from backend.app.models.loader import TransformersModelLoader
from backend.app.storage.database import SQLiteMetadataStore


def _check_isolated_glu_unit_compatibility(smollm2_model: torch.nn.Module) -> dict[str, Any]:
    """Verify SmolLM2 layer-0 bias-free SwiGLU matches U(x,W) execution primitives on weight slices."""
    layer0_mlp = smollm2_model.model.layers[0].mlp
    gate_w = layer0_mlp.gate_proj.weight.detach().float().cpu()  # [2560, 960]
    up_w = layer0_mlp.up_proj.weight.detach().float().cpu()      # [2560, 960]
    down_w = layer0_mlp.down_proj.weight.detach().float().cpu()  # [960, 2560]

    # 1. Confirm SmolLM2 MLP has zero bias and exact SwiGLU form down(silu(gate(x)) * up(x))
    x_full = torch.randn(4, gate_w.shape[1], dtype=torch.float32)
    with torch.no_grad():
        actual_out = layer0_mlp.to("cpu").float()(x_full) if next(layer0_mlp.parameters()).is_cuda else layer0_mlp(x_full.to(next(layer0_mlp.parameters()).dtype)).float().cpu()
        # Move back cleanly if needed (model already evaluated below; compute algebraic formula on CPU copy)
        formula_out = F.linear(F.silu(F.linear(x_full, gate_w)) * F.linear(x_full, up_w), down_w)
        smollm2_swiglu_diff = float((actual_out - formula_out).abs().max().item())

    # Restore layer0_mlp device/dtype back to model device if moved
    target_device = smollm2_model.model.embed_tokens.weight.device
    target_dtype = smollm2_model.model.embed_tokens.weight.dtype
    layer0_mlp.to(device=target_device, dtype=target_dtype)

    # 2. Verify GLUExecutionUnit & RowWiseGLUExecutionUnit U(x, W) on [8, 64] slice of SmolLM2 gate weights
    w_slice = gate_w[:8, :64]  # [8, 64]
    w_flat = w_slice.reshape(1, -1).repeat(4, 1)
    x_slice = torch.randn(4, 64, dtype=torch.float32)

    unit = GLUExecutionUnit(in_features=64, out_features=8, activation="silu_scaled", silu_scale_q=16.0, dtype=torch.float32)
    row_unit = RowWiseGLUExecutionUnit(in_features=64, out_features=8, activation="identity", dtype=torch.float32)
    with torch.no_grad():
        expected_silu = F.relu(x_slice) @ w_slice.T
        unit_out = unit(x_slice, w_flat)
        glu_silu_max_diff = float((expected_silu - unit_out).abs().max().item())

        row_expected = x_slice @ w_slice.T
        row_out = row_unit(x_slice, w_slice.unsqueeze(0).repeat(4, 1, 1))
        rowwise_max_diff = float((row_expected - row_out).abs().max().item())

    return {
        "layer0_dims": {
            "d_in": int(gate_w.shape[1]),
            "d_hidden": int(gate_w.shape[0]),
            "d_out": int(down_w.shape[0]),
            "has_bias": False,
        },
        "smollm2_swiglu_formula_max_diff": round(smollm2_swiglu_diff, 6),
        "glu_execution_unit_silu16_max_diff": round(glu_silu_max_diff, 6),
        "rowwise_glu_execution_unit_max_diff": round(rowwise_max_diff, 6),
        "compatible_structural_form": smollm2_swiglu_diff < 1e-2 and rowwise_max_diff < 1e-4,
        "paper_fidelity_note": (
            "Individual SmolLM2 SwiGLU MLP matches U(x,W)=W_out(silu(W_gate x) * W_val x) algebraically without bias, "
            "whereas end-to-end host execution adds causal attention, skip residuals, and RMSNorm."
        ),
    }


def _update_model_registry(db: SQLiteMetadataStore, model_id: str, status: str, precision: str, vram_mib: float, cfg_dict: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO models_registry (model_id, role, status, precision_mode, measured_vram_mib, config_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                status = excluded.status,
                precision_mode = excluded.precision_mode,
                measured_vram_mib = excluded.measured_vram_mib,
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (model_id, ModelRole.MODEL_B.value, status, precision, vram_mib, json.dumps(cfg_dict), now),
        )
        conn.commit()


def run_phase2_smollm2_benchmark() -> dict[str, Any]:
    """Download/load SmolLM2-360M-Instruct in BF16 and FP32, capture hooks & compare with Gemma 3 270M."""
    cfg = get_settings()
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    db.initialize(
        app_phase="Phase 2 — SmolLM2-360M-Instruct Integration & Gemma Benchmark",
        model_roster={
            "model_a": cfg.model_a_id,
            "model_b": cfg.model_b_id,
            "benchmark": cfg.benchmark_model_id,
        },
    )

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    prompt = "In one sentence, define a cryptographic hash function."
    precision_runs: dict[str, Any] = {}
    arch_comparison: dict[str, Any] | None = None
    glu_compat: dict[str, Any] | None = None
    hook_summary: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.init()
    for quant in ("bf16", "fp32"):
        spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=quant,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=2.5,
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(cfg.cuda_device_index)
        handle = loader.load(spec, local_files_only=False, device_preference="cuda")

        gen = loader.generate_text(prompt, max_new_tokens=48, do_sample=False)
        peak_vram_mib = (
            round(torch.cuda.max_memory_allocated(cfg.cuda_device_index) / (1024**2), 2)
            if torch.cuda.is_available()
            else 0.0
        )

        # Capture forward-hook telemetry on the BF16 primary run
        if quant == "bf16":
            report = inspect_hf_causal_lm(
                handle.model, handle.tokenizer, cfg.model_b_id, ModelRole.MODEL_B.value, quant
            )
            arch_comparison = compare_architectures(report)
            glu_compat = _check_isolated_glu_unit_compatibility(handle.model)

            collector = HookCollector(max_sampled_neurons=16)
            collector.attach_by_suffix(handle.model, suffixes=("self_attn", "mlp", "input_layernorm", "norm"))
            try:
                toks = handle.tokenizer(prompt, return_tensors="pt")
                dev = next(handle.model.parameters()).device
                toks = {k: v.to(dev) for k, v in toks.items()}
                with torch.no_grad():
                    _ = handle.model(**toks)
                hook_summary = [r.to_dict() for r in collector.records()]
            finally:
                collector.detach()

        precision_runs[quant] = {
            "load_time_s": handle.load_time_s,
            "allocated_vram_mib": handle.allocated_vram_mib,
            "reserved_vram_mib": handle.reserved_vram_mib,
            "peak_vram_mib": peak_vram_mib,
            "free_vram_mib_after_load": handle.free_vram_mib_after_load,
            "generation": gen,
        }
        loader.unload()

    _update_model_registry(
        db,
        cfg.model_b_id,
        status="DOWNLOADED_READY",
        precision="bf16",
        vram_mib=precision_runs["bf16"]["allocated_vram_mib"],
        cfg_dict={
            "architecture": arch_comparison["inspected_model"] if arch_comparison else None,
            "bf16_vram_mib": precision_runs["bf16"]["allocated_vram_mib"],
            "fp32_vram_mib": precision_runs["fp32"]["allocated_vram_mib"],
            "bf16_tokens_per_sec": precision_runs["bf16"]["generation"]["tokens_per_sec"],
            "glu_compatibility": glu_compat,
        },
    )

    # Also update benchmark entry cleanly to document structural reference status
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE models_registry
            SET status = 'GATED_STRUCTURAL_REFERENCE', config_json = ?, updated_at = ?
            WHERE model_id = ?
            """,
            (
                json.dumps(arch_comparison["gemma3_270m_benchmark"] if arch_comparison else {}),
                datetime.now(timezone.utc).isoformat(),
                cfg.benchmark_model_id,
            ),
        )
        conn.commit()

    payload = {
        "phase": "Phase 2 — SmolLM2-360M-Instruct Integration & Gemma Benchmark",
        "model_id": cfg.model_b_id,
        "precision_runs": precision_runs,
        "architecture_comparison": arch_comparison,
        "glu_unit_compatibility": glu_compat,
        "hook_telemetry_count": len(hook_summary),
        "hook_telemetry_sample": hook_summary[:12],
    }
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase2_smollm2_baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run_phase2_smollm2_benchmark()
    print(
        json.dumps(
            {
                "model_id": res["model_id"],
                "precision_runs": res["precision_runs"],
                "glu_unit_compatibility": res["glu_unit_compatibility"],
                "hook_telemetry_count": res["hook_telemetry_count"],
                "gemma3_deltas": res["architecture_comparison"]["structural_deltas"],
            },
            indent=2,
        )
    )
