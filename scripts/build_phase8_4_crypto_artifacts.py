"""Build Phase 8.4 encrypted capability bundles (HOST_CRYPTO_GATED_SMOLLM2) for bf16 & fp32."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import torch as t

from backend.app.core.config import get_settings
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader


def build_artifacts(key_hex: str | None = None, precisions: tuple[str, ...] = ("bf16", "fp32")) -> dict[str, dict]:
    """Train task heads on untouched SmolLM2-360M-Instruct and encrypt bundle under 128-bit Keccak-f[1600]."""
    cfg = get_settings()
    if key_hex is not None:
        key_bytes = bytes.fromhex(key_hex)
        if len(key_bytes) != 16:
            raise ValueError("--key-hex must decode to exactly 16 bytes (128 bits).")
    else:
        key_bytes = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]

    uspto_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    out_dir = Path("models/phase8_4_crypto_artifacts")
    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    manifests: dict[str, dict] = {}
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
        manifests[prec] = CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
            host_model=handle.model,
            tokenizer=handle.tokenizer,
            uspto_npz_path=uspto_path,
            output_dir=out_dir,
            secret_key_bytes=key_bytes,
            precision=prec,
            seed=42,
        )
        loader.unload()
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()

    return manifests


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-hex", type=str, default=None)
    args = parser.parse_args()
    print(json.dumps(build_artifacts(key_hex=args.key_hex), indent=2))
