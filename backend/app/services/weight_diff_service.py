"""Bounded tensor-slice weight difference computation for Level 3 visualizer inspection."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch as t
from safetensors.torch import load_file


NO_VERIFIED_DIFF_LABEL = "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE"


@dataclass(frozen=True)
class WeightDiffEntry:
    """Measured comparison between a before/after parameter tensor or slice."""

    layer_index: int
    module_name: str
    tensor_name: str
    shape: list[int]
    compared_params: int
    changed_params: int
    pct_changed: float
    max_abs_diff: float
    mean_abs_diff: float
    l2_diff: float
    relative_l2_diff: float
    is_sampled: bool
    sampled_before: list[float]
    sampled_after: list[float]
    sampled_diffs: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_tensor_diff_entry(
    *,
    layer_index: int,
    module_name: str,
    tensor_name: str,
    before: t.Tensor,
    after: t.Tensor,
    is_sampled: bool = False,
    tol: float = 1e-7,
    max_samples: int = 16,
) -> WeightDiffEntry:
    """Compute exact numeric differences between matching before/after tensors on CPU float32."""
    if before.shape != after.shape:
        raise ValueError(f"Tensor shape mismatch for {module_name}.{tensor_name}: {before.shape} vs {after.shape}")

    b_f = before.detach().float().cpu()
    a_f = after.detach().float().cpu()
    diff = a_f - b_f
    abs_diff = diff.abs()

    compared = int(b_f.numel())
    changed = int((abs_diff > tol).sum().item())
    pct_changed = round((changed / max(1, compared)) * 100.0, 4)

    l2_before = float(t.linalg.vector_norm(b_f).item())
    l2_diff = float(t.linalg.vector_norm(diff).item())
    rel_l2 = l2_diff / max(1e-12, l2_before)

    flat_b = b_f.reshape(-1)
    flat_a = a_f.reshape(-1)
    flat_d = diff.reshape(-1)
    nz_idx = t.nonzero(abs_diff.reshape(-1) > tol, as_tuple=False).reshape(-1)
    if int(nz_idx.numel()) > 0:
        pick = nz_idx[:max_samples]
    else:
        pick = t.arange(min(max_samples, flat_b.numel()))

    return WeightDiffEntry(
        layer_index=layer_index,
        module_name=module_name,
        tensor_name=tensor_name,
        shape=list(b_f.shape),
        compared_params=compared,
        changed_params=changed,
        pct_changed=pct_changed,
        max_abs_diff=round(float(abs_diff.max().item()) if compared > 0 else 0.0, 6),
        mean_abs_diff=round(float(abs_diff.mean().item()) if compared > 0 else 0.0, 8),
        l2_diff=round(l2_diff, 6),
        relative_l2_diff=round(rel_l2, 6),
        is_sampled=is_sampled,
        sampled_before=[round(float(v), 6) for v in flat_b[pick].tolist()],
        sampled_after=[round(float(v), 6) for v in flat_a[pick].tolist()],
        sampled_diffs=[round(float(v), 6) for v in flat_d[pick].tolist()],
    )


def build_unavailable_weight_diff_report(
    *,
    model_id: str,
    integration_category: str,
    precision: str | None = None,
    reason: str = "No verified before/after baseline parameter snapshot has been captured for this active runtime.",
    provenance_mode: str = "NO_VERIFIED_DIFF_AVAILABLE",
    status_label: str = NO_VERIFIED_DIFF_LABEL,
    resident_model_patched: bool = False,
    saved_artifact_available: bool = False,
) -> dict[str, Any]:
    """Return explicit unavailable report rather than fabricating fake zero differences."""
    return {
        "available": False,
        "status_label": status_label,
        "provenance_mode": provenance_mode,
        "resident_model_patched": resident_model_patched,
        "is_live_runtime_patched": False,
        "saved_artifact_available": saved_artifact_available,
        "execution_id": None,
        "model_id": model_id,
        "base_revision": None,
        "integration_category": integration_category,
        "precision": precision,
        "artifact_sha256": None,
        "is_reconstructed_artifact": False,
        "total_compared_params": 0,
        "total_changed_params": 0,
        "pct_changed": None,
        "max_abs_diff": None,
        "mean_abs_diff": None,
        "l2_diff": None,
        "relative_l2_diff": None,
        "modified_layers": [],
        "modified_tensors": [],
        "entries": [],
        "notes": reason,
    }


def _lookup_full_model_invariance(
    *,
    precision: str,
    artifact_sha256: str | None,
    invariance_path: Path = Path("experiments/results/phase8/phase8_2_invariance_report.json"),
) -> dict[str, Any]:
    """Attach verified full-model out-of-slice invariance metrics only when artifact SHA-256 matches."""
    if not artifact_sha256 or not invariance_path.is_file():
        return {"verified": False, "out_of_slice_changed_params": None}
    try:
        rep = json.loads(invariance_path.read_text(encoding="utf-8"))
        p_info = rep.get("precisions", {}).get(precision)
        if (
            isinstance(p_info, dict)
            and p_info.get("delta_safetensors_sha256") == artifact_sha256
            and bool(p_info.get("full_model_invariance_passed"))
        ):
            return {
                "verified": True,
                "out_of_slice_changed_params": int(p_info.get("out_of_slice_changed_gt_tol", 0)),
                "base_safetensors_sha256": p_info.get("base_safetensors_sha256"),
            }
    except Exception:
        pass
    return {"verified": False, "out_of_slice_changed_params": None}


def aggregate_weight_diff_entries(
    *,
    model_id: str,
    base_revision: str | None,
    integration_category: str,
    precision: str,
    entries: list[WeightDiffEntry],
    artifact_sha256: str | None = None,
    is_reconstructed_artifact: bool = False,
    total_model_params: int | None = None,
    notes: str = "",
    provenance_mode: str = "SAVED_ARTIFACT_INSPECTION",
    status_label: str = "VERIFIED_SAVED_ARTIFACT_INSPECTION",
    resident_model_patched: bool = False,
    is_live_runtime_patched: bool = False,
    saved_artifact_available: bool = True,
    execution_id: int | None = None,
    precision_conversion_zeros: int | None = None,
    invariance_path: Path = Path("experiments/results/phase8/phase8_2_invariance_report.json"),
) -> dict[str, Any]:
    """Aggregate per-tensor WeightDiffEntry metrics into a single verified snapshot report."""
    if not entries:
        return build_unavailable_weight_diff_report(
            model_id=model_id,
            integration_category=integration_category,
            precision=precision,
            saved_artifact_available=saved_artifact_available,
        )

    total_compared = sum(e.compared_params for e in entries)
    total_changed = sum(e.changed_params for e in entries)
    max_abs = max(e.max_abs_diff for e in entries)
    weighted_mean = sum(e.mean_abs_diff * e.compared_params for e in entries) / max(1, total_compared)
    total_l2 = float(sum(e.l2_diff**2 for e in entries) ** 0.5)
    # Relative L2 across entries weighted safely by compared parameters
    max_rel = max(e.relative_l2_diff for e in entries)
    mod_layers = sorted({e.layer_index for e in entries if e.changed_params > 0})
    mod_tensors = [f"{e.module_name}.{e.tensor_name}" for e in entries if e.changed_params > 0]
    pct_of_compared = round((total_changed / max(1, total_compared)) * 100.0, 4)
    pct_of_model = round((total_changed / total_model_params) * 100.0, 6) if total_model_params else None
    out_of_slice_total = (total_model_params - total_compared) if total_model_params else None
    inv = _lookup_full_model_invariance(
        precision=precision, artifact_sha256=artifact_sha256, invariance_path=invariance_path
    )

    return {
        "available": True,
        "status_label": status_label,
        "provenance_mode": provenance_mode,
        "resident_model_patched": resident_model_patched,
        "is_live_runtime_patched": is_live_runtime_patched,
        "saved_artifact_available": saved_artifact_available,
        "execution_id": execution_id,
        "model_id": model_id,
        "base_revision": base_revision,
        "integration_category": integration_category,
        "precision": precision,
        "artifact_sha256": artifact_sha256,
        "is_reconstructed_artifact": is_reconstructed_artifact,
        "total_compared_params": total_compared,
        "target_slice_params": total_compared,
        "total_changed_params": total_changed,
        "total_model_params": total_model_params,
        "out_of_slice_params": out_of_slice_total,
        "out_of_slice_changed_params": inv["out_of_slice_changed_params"],
        "full_model_invariance_verified": inv["verified"],
        "pct_changed": pct_of_compared,
        "slice_pct_changed": pct_of_compared,
        "pct_changed_of_full_model": pct_of_model,
        "full_model_pct_changed": pct_of_model,
        "precision_conversion_zeros": precision_conversion_zeros,
        "max_abs_diff": round(max_abs, 6),
        "mean_abs_diff": round(weighted_mean, 8),
        "l2_diff": round(total_l2, 6),
        "relative_l2_diff": round(max_rel, 6),
        "modified_layers": mod_layers,
        "modified_tensors": mod_tensors,
        "entries": [e.to_dict() for e in entries],
        "notes": notes,
    }


def compute_diff_from_saved_artifact(
    artifact_dir: Path,
    precision: str = "bf16",
    invariance_path: Path = Path("experiments/results/phase8/phase8_2_invariance_report.json"),
) -> dict[str, Any]:
    """Compute real tensor differences from a SHA-256 verified compact safetensors baseline/modified pair."""
    manifest_path = artifact_dir / f"weight_only_{precision}_manifest.json"
    st_path = artifact_dir / f"weight_only_{precision}_delta.safetensors"
    if not manifest_path.is_file() or not st_path.is_file():
        return build_unavailable_weight_diff_report(
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            integration_category="HOST_WEIGHT_ONLY_SMOLLM2",
            precision=precision,
            reason=f"Artifact missing on disk at {st_path}.",
        )

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    if actual_sha != meta.get("safetensors_sha256"):
        return build_unavailable_weight_diff_report(
            model_id=meta.get("model_id", "HuggingFaceTB/SmolLM2-360M-Instruct"),
            integration_category="HOST_WEIGHT_ONLY_SMOLLM2",
            precision=precision,
            reason=f"Artifact SHA-256 verification failed for {st_path.name}; refusing unverified weight delta.",
        )

    tensors = load_file(str(st_path), device="cpu")
    entries: list[WeightDiffEntry] = []
    exact_zero_in_slice = 0

    for key in sorted(tensors.keys()):
        if not key.startswith("pristine."):
            continue
        suffix = key[len("pristine.") :]
        mod_key = f"modified.{suffix}"
        if mod_key not in tensors:
            continue
        # Key format: pristine.layer_{idx}.{proj_name}
        parts = suffix.split(".")
        layer_idx = int(parts[0].replace("layer_", ""))
        proj_name = parts[1]
        exact_zero_in_slice += int(
            ((tensors[mod_key].float() - tensors[key].float()).abs() == 0.0).sum().item()
        )
        entries.append(
            compute_tensor_diff_entry(
                layer_index=layer_idx,
                module_name=f"model.layers.{layer_idx}.mlp",
                tensor_name=f"{proj_name}.weight",
                before=tensors[key],
                after=tensors[mod_key],
                is_sampled=True,
            )
        )

    return aggregate_weight_diff_entries(
        model_id=meta["model_id"],
        base_revision=meta["base_revision"],
        integration_category="HOST_WEIGHT_ONLY_SMOLLM2",
        precision=precision,
        entries=entries,
        artifact_sha256=meta.get("safetensors_sha256"),
        is_reconstructed_artifact=True,
        total_model_params=meta.get("total_model_params"),
        provenance_mode="SAVED_ARTIFACT_INSPECTION",
        status_label="VERIFIED_SAVED_ARTIFACT_INSPECTION",
        resident_model_patched=False,
        is_live_runtime_patched=False,
        saved_artifact_available=True,
        precision_conversion_zeros=exact_zero_in_slice,
        invariance_path=invariance_path,
        notes=(
            "Saved Phase 7 seed=42 sparse neuron artifact inspection on disk (128/2560 neurons/layer on layers 30-31); "
            "pct_changed reflects only the 737,280-param target slice (~0.2038% of 361.82M full model)."
        ),
    )
