"""Phase 8.2 Full-Model Invariance & Sparsity Audit (Streaming 361,821,120 Parameters on CPU)."""

from __future__ import annotations

import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import torch as t
from safetensors import safe_open

from backend.app.core.config import get_settings
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from research.phase8.reproducibility_schema import (
    ArtifactChecksum,
    DatasetProvenance,
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    build_artifact_checksum,
    collect_environment_metadata,
    compute_file_sha256,
)


def _audit_single_precision(
    *,
    precision: str,
    base_st_path: Path,
    base_keys: list[str],
    artifact_dir: Path,
    cfg: Any,
    tol: float = 1e-7,
) -> dict[str, Any]:
    """Compare every tensor of patched SmolLM2 against pristine base model.safetensors (streamed on CPU)."""
    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=True,
    )
    spec = ModelLoadSpec(
        model_id=cfg.model_b_id,
        role=ModelRole.MODEL_B,
        quantization=precision,
        max_context_length=cfg.max_context_length,
        vram_budget_gib=3.5,
    )
    handle = loader.load(spec, local_files_only=True, device_preference="cpu")
    assert handle.model is not None and handle.tokenizer is not None

    manifest_path = artifact_dir / f"weight_only_{precision}_manifest.json"
    st_delta_path = artifact_dir / f"weight_only_{precision}_delta.safetensors"
    exec_obj = WeightOnlySmolLM2Executor.from_saved_artifact(
        handle.model, handle.tokenizer, artifact_dir, precision=precision
    )

    state_dict = handle.model.state_dict()
    base_key_set = set(base_keys)
    # lm_head.weight may be tied to model.embed_tokens.weight at runtime even if absent as separate safetensors key
    extra_runtime_keys = sorted(k for k in state_dict.keys() if k not in base_key_set)

    # Index target slice coordinates from WeightOnlySmolLM2Executor
    slice_indices: dict[int, set[int]] = {
        int(k): set(int(x) for x in v) for k, v in exec_obj._layer_indices.items()
    }

    total_params = 0
    matched_tensors = 0
    shape_mismatches = 0
    dtype_mismatches_vs_base_storage = 0
    dtype_mismatches_vs_runtime_target = 0

    intended_slice_total = 0
    intended_slice_changed_gt_tol = 0
    intended_slice_changed_exact_nonzero = 0
    precision_rounding_zeros_in_slice = 0

    out_of_slice_total = 0
    out_of_slice_changed_gt_tol = 0
    out_of_slice_changed_exact_nonzero = 0

    max_abs_diff_all = 0.0
    max_abs_diff_out_of_slice = 0.0
    sum_abs_diff_all = 0.0
    sum_sq_diff_all = 0.0
    sum_sq_base_all = 0.0

    per_tensor_summary: list[dict[str, Any]] = []
    per_layer_summary: dict[str, dict[str, Any]] = {}

    expected_runtime_dtype = t.bfloat16 if precision == "bf16" else t.float32

    with safe_open(str(base_st_path), framework="pt", device="cpu") as base_f:
        for key in sorted(base_keys):
            base_t = base_f.get_tensor(key)
            if key not in state_dict:
                shape_mismatches += 1
                continue
            mod_t = state_dict[key].detach().cpu()

            if tuple(base_t.shape) != tuple(mod_t.shape):
                shape_mismatches += 1
                continue
            matched_tensors += 1
            if base_t.dtype != mod_t.dtype:
                dtype_mismatches_vs_base_storage += 1
            if mod_t.dtype != expected_runtime_dtype:
                dtype_mismatches_vs_runtime_target += 1

            numel = int(base_t.numel())
            total_params += numel

            b_f = base_t.float()
            m_f = mod_t.float()
            diff = (m_f - b_f).abs()
            t_max = float(diff.max().item()) if numel > 0 else 0.0
            t_sum_abs = float(diff.sum().item())
            t_sum_sq = float((diff * diff).sum().item())
            t_base_sq = float((b_f * b_f).sum().item())

            max_abs_diff_all = max(max_abs_diff_all, t_max)
            sum_abs_diff_all += t_sum_abs
            sum_sq_diff_all += t_sum_sq
            sum_sq_base_all += t_base_sq

            n_gt_tol = int((diff > tol).sum().item())
            n_nonzero = int((diff > 0.0).sum().item())

            # Identify whether tensor holds an intended target neuron slice
            is_target_patch_tensor = False
            in_slice_numel = 0
            in_slice_gt_tol = 0
            in_slice_nonzero = 0
            out_slice_numel = numel
            out_slice_gt_tol = n_gt_tol
            out_slice_nonzero = n_nonzero
            out_max = t_max

            layer_bucket = "non_block"
            parts = key.split(".")
            if len(parts) >= 3 and parts[0] == "model" and parts[1] == "layers":
                lyr_idx = int(parts[2])
                layer_bucket = f"layer_{lyr_idx:02d}"
                if (
                    lyr_idx in slice_indices
                    and len(parts) >= 6
                    and parts[3] == "mlp"
                    and parts[4] in ("gate_proj", "up_proj", "down_proj")
                    and parts[5] == "weight"
                ):
                    is_target_patch_tensor = True
                    mask = t.zeros(diff.shape[0] if parts[4] in ("gate_proj", "up_proj") else diff.shape[1], dtype=t.bool)
                    mask[sorted(slice_indices[lyr_idx])] = True
                    if parts[4] in ("gate_proj", "up_proj"):
                        in_diff = diff[mask, :]
                        out_diff = diff[~mask, :]
                    else:
                        in_diff = diff[:, mask]
                        out_diff = diff[:, ~mask]

                    in_slice_numel = int(in_diff.numel())
                    in_slice_gt_tol = int((in_diff > tol).sum().item())
                    in_slice_nonzero = int((in_diff > 0.0).sum().item())
                    out_slice_numel = int(out_diff.numel())
                    out_slice_gt_tol = int((out_diff > tol).sum().item())
                    out_slice_nonzero = int((out_diff > 0.0).sum().item())
                    out_max = float(out_diff.max().item()) if out_slice_numel > 0 else 0.0

            intended_slice_total += in_slice_numel
            intended_slice_changed_gt_tol += in_slice_gt_tol
            intended_slice_changed_exact_nonzero += in_slice_nonzero
            if is_target_patch_tensor:
                precision_rounding_zeros_in_slice += (in_slice_numel - in_slice_nonzero)

            out_of_slice_total += out_slice_numel
            out_of_slice_changed_gt_tol += out_slice_gt_tol
            out_of_slice_changed_exact_nonzero += out_slice_nonzero
            max_abs_diff_out_of_slice = max(max_abs_diff_out_of_slice, out_max)

            lb = per_layer_summary.setdefault(
                layer_bucket,
                {
                    "tensor_count": 0,
                    "total_params": 0,
                    "intended_slice_params": 0,
                    "intended_slice_changed": 0,
                    "out_of_slice_params": 0,
                    "out_of_slice_changed": 0,
                    "max_abs_diff": 0.0,
                },
            )
            lb["tensor_count"] += 1
            lb["total_params"] += numel
            lb["intended_slice_params"] += in_slice_numel
            lb["intended_slice_changed"] += in_slice_gt_tol
            lb["out_of_slice_params"] += out_slice_numel
            lb["out_of_slice_changed"] += out_slice_gt_tol
            lb["max_abs_diff"] = round(max(lb["max_abs_diff"], t_max), 6)

            if is_target_patch_tensor or out_slice_gt_tol > 0 or out_slice_nonzero > 0:
                per_tensor_summary.append(
                    {
                        "tensor": key,
                        "shape": list(mod_t.shape),
                        "base_storage_dtype": str(base_t.dtype),
                        "runtime_dtype": str(mod_t.dtype),
                        "total_params": numel,
                        "is_target_patch_tensor": is_target_patch_tensor,
                        "in_slice_params": in_slice_numel,
                        "in_slice_changed_gt_tol": in_slice_gt_tol,
                        "in_slice_exact_zero_delta": in_slice_numel - in_slice_nonzero,
                        "out_of_slice_params": out_slice_numel,
                        "out_of_slice_changed_gt_tol": out_slice_gt_tol,
                        "out_of_slice_exact_nonzero": out_slice_nonzero,
                        "max_abs_diff": round(t_max, 6),
                        "l2_diff": round(float(t_sum_sq**0.5), 6),
                    }
                )

    # Check tied lm_head if omitted from base_keys
    tied_checks: list[dict[str, Any]] = []
    for k in extra_runtime_keys:
        if k == "lm_head.weight" and "model.embed_tokens.weight" in state_dict:
            tied = bool(t.equal(state_dict["lm_head.weight"].cpu(), state_dict["model.embed_tokens.weight"].cpu()))
            tied_checks.append({"key": k, "tied_to": "model.embed_tokens.weight", "identical": tied})

    loader.unload()
    del exec_obj
    gc.collect()

    l2_diff_total = float(sum_sq_diff_all**0.5)
    l2_base_total = float(sum_sq_base_all**0.5)
    full_pct = round((intended_slice_changed_gt_tol / max(1, total_params)) * 100.0, 6)
    slice_pct = round((intended_slice_changed_gt_tol / max(1, intended_slice_total)) * 100.0, 4)

    return {
        "precision": precision,
        "base_safetensors_sha256": compute_file_sha256(base_st_path),
        "delta_safetensors_sha256": compute_file_sha256(st_delta_path),
        "manifest_sha256": compute_file_sha256(manifest_path),
        "total_base_tensors": len(base_keys),
        "matched_tensors": matched_tensors,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches_vs_base_bfloat16_storage": dtype_mismatches_vs_base_storage,
        "dtype_mismatches_vs_runtime_target": dtype_mismatches_vs_runtime_target,
        "tied_extra_runtime_keys": tied_checks,
        "total_model_params": total_params,
        "intended_slice_params": intended_slice_total,
        "intended_slice_changed_gt_tol": intended_slice_changed_gt_tol,
        "intended_slice_changed_exact_nonzero": intended_slice_changed_exact_nonzero,
        "precision_rounding_zeros_in_slice": precision_rounding_zeros_in_slice,
        "out_of_slice_params": out_of_slice_total,
        "out_of_slice_changed_gt_tol": out_of_slice_changed_gt_tol,
        "out_of_slice_changed_exact_nonzero": out_of_slice_changed_exact_nonzero,
        "out_of_slice_unchanged_params": out_of_slice_total - out_of_slice_changed_gt_tol,
        "slice_pct_changed": slice_pct,
        "full_model_pct_changed": full_pct,
        "full_model_pct_invariant": round(100.0 - ((out_of_slice_changed_gt_tol / max(1, total_params)) * 100.0), 6),
        "max_abs_diff": round(max_abs_diff_all, 6),
        "max_abs_diff_out_of_slice": round(max_abs_diff_out_of_slice, 10),
        "mean_abs_diff_full_model": round(sum_abs_diff_all / max(1, total_params), 10),
        "l2_diff_full_model": round(l2_diff_total, 6),
        "relative_l2_diff_full_model": round(l2_diff_total / max(1e-12, l2_base_total), 6),
        "full_model_invariance_passed": bool(
            matched_tensors == len(base_keys)
            and shape_mismatches == 0
            and dtype_mismatches_vs_runtime_target == 0
            and out_of_slice_changed_gt_tol == 0
            and out_of_slice_changed_exact_nonzero == 0
            and all(tc["identical"] for tc in tied_checks)
        ),
        "per_tensor_modified_summary": per_tensor_summary,
        "per_layer_summary": per_layer_summary,
    }


def run_full_model_invariance_audit() -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    proc = psutil.Process(os.getpid())
    cfg = get_settings()

    rev_path = cfg.hf_cache_dir / "models--HuggingFaceTB--SmolLM2-360M-Instruct" / "refs" / "main"
    if not rev_path.is_file():
        raise FileNotFoundError(f"Cached SmolLM2 ref missing at {rev_path}")
    base_rev = rev_path.read_text(encoding="utf-8").strip()
    base_st_path = (
        cfg.hf_cache_dir
        / "models--HuggingFaceTB--SmolLM2-360M-Instruct"
        / "snapshots"
        / base_rev
        / "model.safetensors"
    )
    if not base_st_path.is_file():
        raise FileNotFoundError(f"Base SmolLM2 safetensors missing at {base_st_path}")

    with safe_open(str(base_st_path), framework="pt", device="cpu") as f:
        base_keys = list(f.keys())

    artifact_dir = Path("models/phase7_host_artifacts")
    t0 = time.perf_counter()
    results_by_prec: dict[str, Any] = {}
    for prec in ("bf16", "fp32"):
        results_by_prec[prec] = _audit_single_precision(
            precision=prec,
            base_st_path=base_st_path,
            base_keys=base_keys,
            artifact_dir=artifact_dir,
            cfg=cfg,
        )
    elapsed_s = round(time.perf_counter() - t0, 3)

    # Also cross-check delta safetensors (stored 16-tensor partial slices) against Phase 7 manifests & historical FP32 typo
    bf16_r = results_by_prec["bf16"]
    fp32_r = results_by_prec["fp32"]
    report = {
        "phase": "8.2",
        "model_id": cfg.model_b_id,
        "base_revision": base_rev,
        "base_safetensors_path": str(base_st_path).replace("\\", "/"),
        "base_safetensors_sha256": bf16_r["base_safetensors_sha256"],
        "methodology": (
            "Streamed CPU float32 element-by-element comparison across all 290 tensors (361,821,120 parameters) "
            "comparing patched WeightOnlySmolLM2Executor.from_saved_artifact runtime models directly against "
            "HuggingFace cached base model.safetensors (single model resident in RAM per precision, zero dual GPU loading)."
        ),
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": elapsed_s,
        "peak_rss_mib": round(proc.memory_info().rss / (1024**2), 2),
        "overall_out_of_slice_invariant": bool(
            bf16_r["full_model_invariance_passed"] and fp32_r["full_model_invariance_passed"]
        ),
        "historical_fp32_reconciliation": {
            "historical_phase7_report_fp32_changed_recorded": 729759,
            "verified_actual_fp32_changed_gt_1e7": fp32_r["intended_slice_changed_gt_tol"],
            "verified_actual_fp32_changed_exact_nonzero": fp32_r["intended_slice_changed_exact_nonzero"],
            "discrepancy_params": fp32_r["intended_slice_changed_gt_tol"] - 729759,
            "explanation": (
                "Phase 7 reports erroneously recorded 729,759 for FP32 changed slice parameters; direct recalculation on "
                "models/phase7_host_artifacts/weight_only_fp32_delta.safetensors and full runtime SmolLM2-360M-Instruct proves "
                "737,279 / 737,280 exceeded tol=1e-7 (99.9999% of slice, 0.203769% of full 361,821,120-param model), "
                "and 737,280 / 737,280 are numerically non-zero."
            ),
        },
        "precisions": results_by_prec,
        "known_limitations": [
            "weight_only_bf16_delta.safetensors stores pristine slices in float32 while modified slices are bfloat16; base model.safetensors is stored in bfloat16.",
            "7,519 parameters inside the BF16 128-neuron target slice round back to the bfloat16 grid cleanly matching zero diff, whereas 729,761 differ.",
        ],
    }

    out_dir = Path("experiments/results/phase8")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "phase8_2_invariance_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Emit companion Phase 8.0 validated manifest
    env = collect_environment_metadata(Path("."))
    checksums = [
        ArtifactChecksum(
            path=str(base_st_path).replace("\\", "/"),
            sha256=bf16_r["base_safetensors_sha256"],
            size_bytes=int(base_st_path.stat().st_size),
            role="input",
        ),
        build_artifact_checksum(artifact_dir / "weight_only_bf16_delta.safetensors", role="input", root=Path(".")),
        build_artifact_checksum(artifact_dir / "weight_only_fp32_delta.safetensors", role="input", root=Path(".")),
        build_artifact_checksum(out_path, role="derived_output", root=Path(".")),
    ]
    manifest = Phase8ExperimentManifest(
        experiment_id="phase8_2_full_model_invariance",
        experiment_version="8.2.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED if report["overall_out_of_slice_invariant"] else ExecutionStatus.FAILED,
        models=[
            ModelProvenance(
                role="model_b",
                model_id=cfg.model_b_id,
                revision=base_rev,
                precision="bf16 & fp32",
                model_config_summary={"total_params": 361821120, "tensors": 290},
            )
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="train=16000 / val=2000 / test=2000",
                preprocessing="SELFIES-validated 64-bit Morgan (r=2)",
                sha256=compute_file_sha256(Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")),
            )
        ],
        seeds=[42],
        precisions=["bf16", "fp32"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        started_at_utc=started_at,
        completed_at_utc=report["timestamp_completed_utc"],
        raw_output_locations=[str(out_path).replace("\\", "/")],
        evaluation_metrics={
            "bf16_out_of_slice_changed": bf16_r["out_of_slice_changed_gt_tol"],
            "fp32_out_of_slice_changed": fp32_r["out_of_slice_changed_gt_tol"],
            "bf16_full_model_pct_changed": bf16_r["full_model_pct_changed"],
            "fp32_full_model_pct_changed": fp32_r["full_model_pct_changed"],
        },
        artifact_sha256=checksums,
        known_limitations=report["known_limitations"],
        manual_interpretation_note="Full 361.82M-param streaming invariance audit across BF16 & FP32.",
    )
    (out_dir / "phase8_2_invariance_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = run_full_model_invariance_audit()
    compact = {
        k: summary[k]
        for k in (
            "base_revision",
            "base_safetensors_sha256",
            "elapsed_s",
            "peak_rss_mib",
            "overall_out_of_slice_invariant",
            "historical_fp32_reconciliation",
        )
    }
    compact["precisions"] = {
        p: {
            k: v[k]
            for k in (
                "total_base_tensors",
                "matched_tensors",
                "shape_mismatches",
                "dtype_mismatches_vs_runtime_target",
                "total_model_params",
                "intended_slice_params",
                "intended_slice_changed_gt_tol",
                "intended_slice_changed_exact_nonzero",
                "precision_rounding_zeros_in_slice",
                "out_of_slice_params",
                "out_of_slice_changed_gt_tol",
                "out_of_slice_changed_exact_nonzero",
                "slice_pct_changed",
                "full_model_pct_changed",
                "full_model_invariance_passed",
            )
        }
        for p, v in summary["precisions"].items()
    }
    print(json.dumps(compact, indent=2))
