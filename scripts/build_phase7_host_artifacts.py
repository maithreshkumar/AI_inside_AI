"""Build compact verified Phase 7 runtime delta artifacts from cached SmolLM2 + USPTO split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch as t

from backend.app.core.config import get_settings
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from backend.app.services.weight_diff_service import compute_diff_from_saved_artifact


def build_phase7_weight_only_artifacts(
    precisions: tuple[str, ...] = ("bf16", "fp32"),
    artifact_dir: Path = Path("models/phase7_host_artifacts"),
) -> dict[str, Any]:
    """Deterministically reconstruct seed=42 sparse weight-only slices matching Phase 4 config."""
    cfg = get_settings()
    ref_path = cfg.hf_cache_dir / "models--HuggingFaceTB--SmolLM2-360M-Instruct" / "refs" / "main"
    if not ref_path.is_file():
        raise FileNotFoundError(f"Cached SmolLM2 revision ref missing at {ref_path}")
    base_revision = ref_path.read_text(encoding="utf-8").strip()

    ds_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    if not ds_path.is_file():
        raise FileNotFoundError(f"USPTO dataset missing at {ds_path}")
    ds_sha256 = hashlib.sha256(ds_path.read_bytes()).hexdigest()
    data = np.load(ds_path)
    x_train, y_train, x_test, y_test = data["x_train"], data["y_train"], data["x_test"], data["y_test"]

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    built: dict[str, Any] = {}
    for prec in precisions:
        spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=3.5,
        )
        handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        assert handle.model is not None and handle.tokenizer is not None
        exec_wo = WeightOnlySmolLM2Executor(handle.model, handle.tokenizer, precision=prec, seed=42)
        embed_meta = exec_wo.embed_capabilities(x_train, y_train, parity_subset=(0, 2), steps=280, neuron_slice=128)

        manifest = exec_wo.export_sparse_artifact(
            artifact_dir,
            base_model_id=cfg.model_b_id,
            base_revision=base_revision,
            dataset_sha256=ds_sha256,
        )
        loader.unload()

        # Round-trip reload verification onto fresh unmodified cached SmolLM2 + real tensor diff check
        verify_handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        assert verify_handle.model is not None and verify_handle.tokenizer is not None
        reloaded = WeightOnlySmolLM2Executor.from_saved_artifact(
            verify_handle.model, verify_handle.tokenizer, artifact_dir, precision=prec
        )
        all_4 = np.array([[(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1] for m in range(16)], dtype=np.float32)
        y_p = ((all_4[:, 0] + all_4[:, 2]) % 2).astype(np.int64)
        p_out = reloaded.forward_host_batch("Evaluate parity:", "subset_parity", all_4)
        p_acc = float(np.mean(np.asarray(p_out["predictions"]) == y_p))

        c_out = reloaded.forward_host_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:256])
        c_acc = float(np.mean(np.asarray(c_out["predictions"]) == y_test[:256]))
        diff_report = compute_diff_from_saved_artifact(artifact_dir, precision=prec)
        loader.unload()

        built[prec] = {
            "embed_meta": embed_meta,
            "manifest": manifest,
            "roundtrip_parity_acc": p_acc,
            "roundtrip_chem_256_acc": c_acc,
            "weight_diff_summary": {
                "available": diff_report["available"],
                "total_compared_params": diff_report["total_compared_params"],
                "total_changed_params": diff_report["total_changed_params"],
                "l2_diff": diff_report["l2_diff"],
                "max_abs_diff": diff_report["max_abs_diff"],
            },
        }
    return built


if __name__ == "__main__":
    print(json.dumps(build_phase7_weight_only_artifacts(), indent=2))