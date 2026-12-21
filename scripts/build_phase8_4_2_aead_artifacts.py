"""Build Phase 8.4.2 authenticated v4 AEAD capability bundles (XChaCha20-Poly1305 + DPAPI DEKs + Replay Registry)."""

from __future__ import annotations

import argparse
import gc
import json
import secrets
from pathlib import Path
from typing import Any

import torch as t

from backend.app.core.config import get_settings
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.config import SecuritySettings
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore, zero_bytearray
from backend.app.storage.database import SCHEMA_SQL, SQLiteMetadataStore


def _smollm2_revision(hf_cache_dir: Path) -> str | None:
    ref = hf_cache_dir / "models--HuggingFaceTB--SmolLM2-360M-Instruct" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None


def build_v4_aead_artifacts(
    *,
    precisions: tuple[str, ...] = ("bf16", "fp32"),
    output_dir: Path = Path("models/phase8_4_2_crypto_artifacts"),
    keystore_path: Path | None = None,
    db_path: Path | None = None,
    operator_passphrase: str | None = None,
    trigger_key_bytes: bytes | None = None,
    artifact_version: int = 1,
) -> dict[str, Any]:
    """Generate CSPRNG trigger/DEK keys, seal DEKs in DPAPI, encrypt v4 AEAD bundles, and register in SQLite."""
    cfg = get_settings()
    sec_cfg = SecuritySettings()
    ks = ProtectedKeystore(keystore_path or sec_cfg.keystore_dpapi_path)
    db = SQLiteMetadataStore(db_path or cfg.sqlite_db_path)
    with db.connect() as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    replay_guard = ArtifactReplayGuard(db)

    # Obtain or provision a pure CSPRNG 128-bit trigger key in DPAPI (ZERO hardcoded default strings!)
    local_trig: bytearray | None = None
    try:
        if trigger_key_bytes is not None:
            if len(trigger_key_bytes) != 16:
                raise ValueError("trigger_key_bytes must be exactly 16 bytes (128 bits).")
            local_trig = bytearray(trigger_key_bytes)
        elif ks.exists():
            rec = ks.load()
            if rec.trigger_key_hex:
                local_trig = bytearray.fromhex(rec.trigger_key_hex)
            else:
                local_trig = bytearray(secrets.token_bytes(16))
                rec.trigger_key_hex = bytes(local_trig).hex()
                ks.save(rec)
        else:
            local_trig = bytearray(secrets.token_bytes(16))
            auth_cred = operator_passphrase or secrets.token_urlsafe(24)
            hashed = Argon2Authenticator(sec_cfg).hash_credential(auth_cred)
            ks.save(
                KeystoreRecord(
                    version=2,
                    auth_hashes={"operator": hashed},
                    trigger_key_hex=bytes(local_trig).hex(),
                    trigger_min_entropy_bits=128,
                    locker_failure_tag_bits=64,
                    internal_trigger_encoding="binary_bos_subspace_v1",
                    artifact_encryption_keys={},
                )
            )

        if not ks.exists():
            auth_cred = operator_passphrase or secrets.token_urlsafe(24)
            hashed = Argon2Authenticator(sec_cfg).hash_credential(auth_cred)
            ks.save(
                KeystoreRecord(
                    version=2,
                    auth_hashes={"operator": hashed},
                    trigger_key_hex=bytes(local_trig).hex(),
                    trigger_min_entropy_bits=128,
                    locker_failure_tag_bits=64,
                    internal_trigger_encoding="binary_bos_subspace_v1",
                    artifact_encryption_keys={},
                )
            )

        uspto_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
        model_rev = _smollm2_revision(cfg.hf_cache_dir)
        loader = TransformersModelLoader(
            hf_cache_dir=cfg.hf_cache_dir,
            cuda_device_index=cfg.cuda_device_index,
            max_vram_gb=cfg.max_vram_gb,
            single_active_model_enforced=cfg.single_active_model_enforced,
        )

        manifests: dict[str, dict[str, Any]] = {}
        for prec in precisions:
            # Independent 256-bit CSPRNG DEK per precision sealed cleanly in DPAPI
            dek_meta = ks.provision_artifact_dek(precision=prec, model_id=cfg.model_b_id)
            dek_buf = ks.get_artifact_dek(
                dek_meta["key_id"], expected_precision=prec, expected_model_id=cfg.model_b_id
            )
            try:
                spec = ModelLoadSpec(
                    model_id=cfg.model_b_id,
                    role=ModelRole.MODEL_B,
                    quantization=prec,
                    max_context_length=cfg.max_context_length,
                    vram_budget_gib=3.5,
                )
                handle = loader.load(spec, local_files_only=True, device_preference="cuda")
                assert handle.model is not None and handle.tokenizer is not None
                man = CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
                    host_model=handle.model,
                    tokenizer=handle.tokenizer,
                    uspto_npz_path=uspto_path,
                    output_dir=output_dir,
                    secret_key_bytes=bytes(local_trig),
                    precision=prec,
                    seed=42,
                    encryption_dek=dek_buf,
                    key_id=dek_meta["key_id"],
                    key_version=int(dek_meta["key_version"]),
                    artifact_version=artifact_version,
                    model_revision=model_rev,
                    use_aead=True,
                )
                from backend.app.security.artifact_aead import ArtifactMetadataContract

                contract = ArtifactMetadataContract.from_manifest_dict(man)
                replay_guard.register_bundle(contract, aad_sha256=man["aad_sha256"], activate=True)
                # Verify full authenticated decryption roundtrip immediately after build
                verified_exec = CryptoGatedSmolLM2Executor.from_saved_artifact(
                    handle.model,
                    handle.tokenizer,
                    output_dir,
                    precision=prec,
                    keystore=ks,
                    replay_guard=replay_guard,
                    expected_model_id=cfg.model_b_id,
                    expected_model_revision=model_rev,
                )
                verified_exec.clear_ephemeral_buffers()
                manifests[prec] = {
                    k: v
                    for k, v in man.items()
                    if k not in ("tensor_shapes",)
                }
            finally:
                zero_bytearray(dek_buf)
                loader.unload()
                gc.collect()
                if t.cuda.is_available():
                    t.cuda.empty_cache()

        return {
            "built": True,
            "output_dir": str(output_dir),
            "keystore_metadata": ks.load().to_sanitized_metadata(),
            "manifests": manifests,
        }
    finally:
        if local_trig is not None:
            zero_bytearray(local_trig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-version", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(build_v4_aead_artifacts(artifact_version=args.artifact_version), indent=2))
