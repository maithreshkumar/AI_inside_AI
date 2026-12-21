"""Explicit authorized migration utility: Legacy v3 (SHAKE128 XOR) -> Phase 8.4.2 v4 (XChaCha20-Poly1305 AEAD).

Preserves all original Phase 8.4 bundles untouched and logs source/destination digests + compromise disclosure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch as t
from safetensors.torch import load_file, save_file

from backend.app.hidden_capability.crypto_gated_executor import CRYPTO_TENSOR_ORDER
from backend.app.security.artifact_aead import (
    AEAD_ALGORITHM,
    ARTIFACT_FORMAT_VERSION,
    LEGACY_ARTIFACT_CLASSIFICATION,
    SCHEMA_VERSION,
    ArtifactMetadataContract,
    LegacyArtifactRejectedError,
    decrypt_and_verify_artifact_payload,
    encrypt_artifact_payload,
)
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import ProtectedKeystore, zero_bytearray
from backend.app.storage.database import SCHEMA_SQL, SQLiteMetadataStore

PUBLIC_LEGACY_DEMO_KEY_PREFIX = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]


def migrate_legacy_bundle_to_v4(
    *,
    legacy_dir: Path,
    target_dir: Path,
    precision: str,
    legacy_key_bytes: bytes,
    authorize_migration: bool,
    keystore: ProtectedKeystore,
    replay_guard: ArtifactReplayGuard | None = None,
    artifact_version: int = 1,
    model_revision: str | None = None,
    db: SQLiteMetadataStore | None = None,
) -> dict[str, Any]:
    """Migrate a verified legacy v3 bundle into an authenticated v4 bundle while preserving v3 intact."""
    if not authorize_migration:
        raise LegacyArtifactRejectedError(
            "Migration refused: explicit authorize_migration=True is required (never silently upgrade legacy artifacts)."
        )
    if len(legacy_key_bytes) != 16:
        raise ValueError("legacy_key_bytes must be 16 bytes (128 bits).")

    leg_man_path = legacy_dir / f"crypto_gated_{precision}_manifest.json"
    leg_st_path = legacy_dir / f"crypto_gated_{precision}_bundle.safetensors"
    if not leg_man_path.is_file() or not leg_st_path.is_file():
        raise FileNotFoundError(f"Legacy bundle not found for precision={precision} in {legacy_dir}")

    leg_manifest = json.loads(leg_man_path.read_text(encoding="utf-8"))
    leg_bytes = leg_st_path.read_bytes()
    leg_sha256 = hashlib.sha256(leg_bytes).hexdigest()
    if leg_sha256 != leg_manifest.get("safetensors_sha256"):
        raise RuntimeError(f"Legacy source SHA-256 mismatch for {leg_st_path.name}; refusing migration.")

    tensors = load_file(str(leg_st_path), device="cpu")
    c_payload = tensors["c_payload"]
    c_tag = tensors["c_tag"]

    # Verify legacy Keccak tag matches the supplied legacy key before migrating
    from backend.app.digital_locker.keccak_tensor import KeccakF1600TensorCore

    core = KeccakF1600TensorCore()
    k_u8 = t.tensor(list(legacy_key_bytes), dtype=t.uint8).unsqueeze(0)
    rec_tag = core.shake128_bytes(k_u8, 8)[0] ^ c_tag
    if not bool((rec_tag == 0xFF).all().item()):
        raise PermissionError("Supplied legacy_key_bytes rejected by legacy Keccak tag check.")

    exposed_public_demo_key = legacy_key_bytes == PUBLIC_LEGACY_DEMO_KEY_PREFIX
    compromise_notice = (
        "HISTORICAL_COMPROMISE_DISCLOSURE: Source legacy v3 artifact was encrypted with the public "
        "repository demo key; re-encrypting in AEAD v4 protects integrity and future local storage, "
        "but does NOT restore historical confidentiality against anyone who already extracted v3 plaintext."
        if exposed_public_demo_key
        else "Migrated from non-default legacy trigger key under fresh CSPRNG v4 AEAD DEK."
    )

    model_id = str(leg_manifest["model_id"])
    shapes_map = leg_manifest["tensor_shapes"]
    shape_tuple = tuple(tuple(int(d) for d in shapes_map[n]) for n in CRYPTO_TENSOR_ORDER)

    dek_meta = keystore.provision_artifact_dek(precision=precision, model_id=model_id)
    dek_buf = keystore.get_artifact_dek(dek_meta["key_id"], expected_precision=precision, expected_model_id=model_id)

    inner_buf = bytearray(c_payload.numpy().tobytes()) + bytearray(c_tag.numpy().tobytes())
    target_dir.mkdir(parents=True, exist_ok=True)
    bundle_id = str(uuid.uuid4())
    contract = ArtifactMetadataContract(
        schema_version=SCHEMA_VERSION,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        bundle_id=bundle_id,
        artifact_version=int(artifact_version),
        model_id=model_id,
        model_revision=model_revision,
        precision=precision,
        executor_id="HOST_CRYPTO_GATED_SMOLLM2",
        encryption_algorithm=AEAD_ALGORITHM,
        key_id=dek_meta["key_id"],
        key_version=int(dek_meta["key_version"]),
        tensor_names=CRYPTO_TENSOR_ORDER,
        tensor_shapes=shape_tuple,
        tensor_dtypes=("float32",) * len(CRYPTO_TENSOR_ORDER),
        payload_n_bytes=len(inner_buf),
    )

    try:
        env = encrypt_artifact_payload(inner_buf, dek=dek_buf, metadata=contract)
        out_st_path = target_dir / f"crypto_gated_{precision}_v4.safetensors"
        out_man_path = target_dir / f"crypto_gated_{precision}_v4_manifest.json"
        save_file(
            {
                "c_payload": t.frombuffer(bytearray(env.ciphertext), dtype=t.uint8).clone(),
                "aead_nonce": t.frombuffer(bytearray(env.nonce), dtype=t.uint8).clone(),
                "aead_tag": t.frombuffer(bytearray(env.auth_tag), dtype=t.uint8).clone(),
            },
            str(out_st_path),
        )
        out_sha256 = hashlib.sha256(out_st_path.read_bytes()).hexdigest()

        # Verify AEAD decrypt + verify roundtrip immediately
        loaded_out = load_file(str(out_st_path), device="cpu")
        dec_check = decrypt_and_verify_artifact_payload(
            ciphertext=bytes(loaded_out["c_payload"].numpy().tobytes()),
            nonce=bytes(loaded_out["aead_nonce"].numpy().tobytes()),
            auth_tag=bytes(loaded_out["aead_tag"].numpy().tobytes()),
            dek=dek_buf,
            metadata=contract,
        )
        assert bytes(dec_check) == bytes(inner_buf)
        zero_bytearray(dec_check)
    finally:
        zero_bytearray(inner_buf)
        zero_bytearray(dek_buf)

    now_utc = datetime.now(timezone.utc).isoformat()
    v4_manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "artifact_classification": "AUTHENTICATED_AEAD_ARTIFACT_V4",
        "bundle_id": bundle_id,
        "artifact_version": int(artifact_version),
        "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
        "architecture_version": ARTIFACT_FORMAT_VERSION,
        "integration_category": leg_manifest.get("integration_category", "HOST_ARCH_EXTENDED_SMOLLM2"),
        "classification": "Hybrid Architectural Extension (Migrated to XChaCha20-Poly1305 AEAD v4)",
        "model_id": model_id,
        "model_revision": model_revision,
        "precision": precision,
        "encryption_algorithm": AEAD_ALGORITHM,
        "nonce_bits": 192,
        "auth_tag_bits": 128,
        "key_id": dek_meta["key_id"],
        "key_version": int(dek_meta["key_version"]),
        "untouched_host_base_weights": True,
        "external_oracle_used": False,
        "trigger_input_bits": 128,
        "failure_tag_bits": 64,
        "keccak_permutation": "FIPS 202 Keccak-f[1600] 24 rounds (SHAKE128)",
        "tensor_names": list(contract.tensor_names),
        "tensor_shapes": shapes_map,
        "tensor_dtypes": list(contract.tensor_dtypes),
        "payload_n_bytes": contract.payload_n_bytes,
        "inner_float_bytes": int(c_payload.numel()),
        "tag_n_bytes": 8,
        "aad_sha256": env.aad_sha256,
        "safetensors_file": out_st_path.name,
        "safetensors_sha256": out_sha256,
        "parity_acc_valid": leg_manifest.get("parity_acc_valid"),
        "chem_test_acc_valid": leg_manifest.get("chem_test_acc_valid"),
        "created_at_utc": now_utc,
        "key_material_stored": False,
        "migrated_from": {
            "legacy_classification": LEGACY_ARTIFACT_CLASSIFICATION,
            "legacy_safetensors_sha256": leg_sha256,
            "source_exposed_public_demo_key": exposed_public_demo_key,
            "compromise_disclosure": compromise_notice,
            "migrated_at_utc": now_utc,
        },
    }
    out_man_path.write_text(json.dumps(v4_manifest, indent=2), encoding="utf-8")

    if replay_guard is not None:
        replay_guard.register_bundle(contract, aad_sha256=env.aad_sha256, activate=True)

    migration_record = {
        "migrated": True,
        "precision": precision,
        "source_safetensors_sha256": leg_sha256,
        "destination_safetensors_sha256": out_sha256,
        "bundle_id": bundle_id,
        "key_id": dek_meta["key_id"],
        "source_exposed_public_demo_key": exposed_public_demo_key,
        "compromise_disclosure": compromise_notice,
        "original_files_preserved": True,
    }
    if db is not None:
        with db.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                "INSERT INTO audit_events (event_type, outcome, details, created_at) VALUES (?, ?, ?, ?)",
                ("artifact_migration_v3_to_v4", "ok", json.dumps(migration_record), now_utc),
            )
            conn.commit()
    return migration_record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--authorize-migration", action="store_true")
    p.add_argument("--precision", choices=["bf16", "fp32"], required=True)
    p.add_argument("--legacy-key-hex", required=True)
    p.add_argument("--target-dir", default="models/phase8_4_2_crypto_artifacts")
    p.add_argument("--legacy-dir", default="models/phase8_4_crypto_artifacts")
    args = p.parse_args()

    from backend.app.core.config import get_settings
    from backend.app.security.config import SecuritySettings

    cfg = get_settings()
    ks = ProtectedKeystore(SecuritySettings().keystore_dpapi_path)
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    rg = ArtifactReplayGuard(db)
    print(
        json.dumps(
            migrate_legacy_bundle_to_v4(
                legacy_dir=Path(args.legacy_dir),
                target_dir=Path(args.target_dir),
                precision=args.precision,
                legacy_key_bytes=bytes.fromhex(args.legacy_key_hex),
                authorize_migration=args.authorize_migration,
                keystore=ks,
                replay_guard=rg,
                db=db,
            ),
            indent=2,
        )
    )
