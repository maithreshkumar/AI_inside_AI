"""Local protected keystore container combining Argon2id hashes and DPAPI sealing.

Phase 0 provides the serialization format and DPAPI storage contract only; no real
credentials or cryptographic locker keys are provisioned or shipped with the repo.
"""

import json
import secrets
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifact_aead import (
    DEK_KEY_BYTES,
    ArtifactKeyUnavailableError,
    RevokedKeyError,
)
from .dpapi import DEFAULT_ENTROPY, DPAPIError, dpapi_protect, dpapi_unprotect


def zero_bytearray(buf: bytearray) -> None:
    """Best-effort overwrite of mutable sensitive buffers in Python memory."""
    for idx in range(len(buf)):
        buf[idx] = 0


@dataclass
class KeystoreRecord:
    """Structured non-plaintext secret envelope protected by Windows DPAPI."""

    version: int = 1
    auth_hashes: dict[str, str] = field(default_factory=dict)
    trigger_key_hex: str | None = None
    trigger_min_entropy_bits: int = 128
    locker_failure_tag_bits: int = 64
    internal_trigger_encoding: str = "binary_bos_subspace_v1"
    artifact_encryption_keys: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"KeystoreRecord(version={self.version}, "
            f"auth_roles={list(self.auth_hashes.keys())}, "
            f"trigger_key_configured={self.trigger_key_hex is not None}, "
            f"artifact_deks={len(self.artifact_encryption_keys)}, "
            f"lambda={self.trigger_min_entropy_bits}, r={self.locker_failure_tag_bits})"
        )

    def to_sanitized_metadata(self) -> dict[str, Any]:
        """Return safe inspection metadata containing zero secret material or hashes."""
        return {
            "version": self.version,
            "configured_roles": sorted(self.auth_hashes.keys()),
            "trigger_key_configured": self.trigger_key_hex is not None,
            "trigger_min_entropy_bits": self.trigger_min_entropy_bits,
            "locker_failure_tag_bits": self.locker_failure_tag_bits,
            "internal_trigger_encoding": self.internal_trigger_encoding,
            "artifact_encryption_key_count": len(self.artifact_encryption_keys),
            "active_artifact_key_ids": sorted(
                kid
                for kid, meta in self.artifact_encryption_keys.items()
                if meta.get("status") == "active"
            ),
        }


class ProtectedKeystore:
    """Reads and writes DPAPI-encrypted KeystoreRecord payloads without plaintext JSON on disk."""

    def __init__(self, keystore_path: Path):
        self.keystore_path = keystore_path

    def exists(self) -> bool:
        """Return True if a DPAPI-protected keystore file exists on disk."""
        return self.keystore_path.is_file()

    def save(self, record: KeystoreRecord) -> None:
        """Serialize record into memory and seal directly into a Windows DPAPI file."""
        self.keystore_path.parent.mkdir(parents=True, exist_ok=True)
        persisted_version = 2 if (record.artifact_encryption_keys or record.version >= 2) else record.version
        payload_dict = {
            "version": persisted_version,
            "auth_hashes": record.auth_hashes,
            "trigger_key_hex": record.trigger_key_hex,
            "trigger_min_entropy_bits": record.trigger_min_entropy_bits,
            "locker_failure_tag_bits": record.locker_failure_tag_bits,
            "internal_trigger_encoding": record.internal_trigger_encoding,
            "artifact_encryption_keys": record.artifact_encryption_keys,
        }
        raw_buf = bytearray(json.dumps(payload_dict).encode("utf-8"))
        try:
            sealed = dpapi_protect(bytes(raw_buf))
            self.keystore_path.write_bytes(sealed)
        finally:
            zero_bytearray(raw_buf)

    def load(self) -> KeystoreRecord:
        """Decrypt and deserialize the DPAPI-protected keystore."""
        if not self.exists():
            raise FileNotFoundError(f"Protected keystore not found at {self.keystore_path}")
        sealed = self.keystore_path.read_bytes()
        plain_buf = bytearray(dpapi_unprotect(sealed))
        try:
            data = json.loads(plain_buf.decode("utf-8"))
            return KeystoreRecord(
                version=int(data["version"]),
                auth_hashes=dict(data.get("auth_hashes", {})),
                trigger_key_hex=data.get("trigger_key_hex"),
                trigger_min_entropy_bits=int(data["trigger_min_entropy_bits"]),
                locker_failure_tag_bits=int(data["locker_failure_tag_bits"]),
                internal_trigger_encoding=str(data["internal_trigger_encoding"]),
                artifact_encryption_keys=dict(data.get("artifact_encryption_keys", {})),
            )
        finally:
            zero_bytearray(plain_buf)

    def provision_artifact_dek(
        self,
        *,
        precision: str,
        model_id: str,
        key_id: str | None = None,
        key_version: int | None = None,
        dek_bytes: bytes | bytearray | None = None,
    ) -> dict[str, Any]:
        """Generate (or store) a 256-bit CSPRNG AEAD Data Encryption Key sealed cleanly inside DPAPI."""
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"Unsupported artifact precision {precision!r}.")
        record = self.load() if self.exists() else KeystoreRecord(version=2)

        raw_dek = bytearray(secrets.token_bytes(DEK_KEY_BYTES) if dek_bytes is None else bytes(dek_bytes))
        try:
            if len(raw_dek) != DEK_KEY_BYTES:
                raise ValueError(f"Artifact DEK must be {DEK_KEY_BYTES} bytes (256 bits).")
            # Enforce domain separation: never reuse Keccak trigger key or static DPAPI entropy
            if record.trigger_key_hex:
                trig_bytes = bytes.fromhex(record.trigger_key_hex)
                if bytes(raw_dek).startswith(trig_bytes) or bytes(raw_dek) == trig_bytes:
                    raise ValueError("Domain separation violation: DEK cannot reuse Keccak trigger key.")
            if bytes(raw_dek).startswith(DEFAULT_ENTROPY):
                raise ValueError("Domain separation violation: DEK cannot derive from DPAPI entropy.")

            prior_versions = [
                int(entry.get("key_version", 0))
                for entry in record.artifact_encryption_keys.values()
                if entry.get("precision") == precision and entry.get("model_id") == model_id
            ]
            resolved_ver = key_version if key_version is not None else (max(prior_versions, default=0) + 1)
            resolved_id = key_id or f"dek-{precision}-v{resolved_ver}-{uuid.uuid4().hex[:12]}"
            if resolved_id in record.artifact_encryption_keys:
                raise ValueError(f"Artifact key_id {resolved_id!r} already exists; refuse key overwrite.")

            now_utc = datetime.now(timezone.utc).isoformat()
            record.artifact_encryption_keys[resolved_id] = {
                "key_id": resolved_id,
                "key_version": int(resolved_ver),
                "precision": precision,
                "model_id": model_id,
                "algorithm": "XChaCha20-Poly1305",
                "key_bits": 256,
                "status": "active",
                "created_at_utc": now_utc,
                "key_hex": bytes(raw_dek).hex(),
            }
            record.version = 2
            self.save(record)
            return {
                "key_id": resolved_id,
                "key_version": int(resolved_ver),
                "precision": precision,
                "model_id": model_id,
                "status": "active",
                "created_at_utc": now_utc,
            }
        finally:
            zero_bytearray(raw_dek)

    def get_artifact_dek(
        self,
        key_id: str,
        *,
        expected_precision: str | None = None,
        expected_model_id: str | None = None,
        expected_key_version: int | None = None,
    ) -> bytearray:
        """Unseal and return a mutable 256-bit DEK for `key_id`, failing closed on missing/revoked/mismatched keys."""
        if not self.exists():
            raise ArtifactKeyUnavailableError(
                f"DPAPI keystore missing at {self.keystore_path}; cannot unseal artifact encryption key."
            )
        try:
            record = self.load()
        except (DPAPIError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise ArtifactKeyUnavailableError("Failed to unseal DPAPI keystore (corrupted or wrong user).") from exc

        entry = record.artifact_encryption_keys.get(key_id)
        if not isinstance(entry, dict):
            raise ArtifactKeyUnavailableError(f"Artifact encryption key_id {key_id!r} not found in DPAPI keystore.")
        if entry.get("status") != "active":
            raise RevokedKeyError(f"Artifact encryption key_id {key_id!r} is revoked/inactive ({entry.get('status')!r}).")
        if expected_precision is not None and entry.get("precision") != expected_precision:
            raise ArtifactKeyUnavailableError(
                f"DEK precision mismatch for {key_id!r}: expected {expected_precision!r}, got {entry.get('precision')!r}."
            )
        if expected_model_id is not None and entry.get("model_id") != expected_model_id:
            raise ArtifactKeyUnavailableError(
                f"DEK model_id mismatch for {key_id!r}: expected {expected_model_id!r}, got {entry.get('model_id')!r}."
            )
        if expected_key_version is not None and int(entry.get("key_version", -1)) != int(expected_key_version):
            raise ArtifactKeyUnavailableError(
                f"DEK key_version mismatch for {key_id!r}: expected {expected_key_version}, got {entry.get('key_version')}."
            )
        key_hex = entry.get("key_hex")
        if not isinstance(key_hex, str):
            raise ArtifactKeyUnavailableError(f"Missing key material inside entry {key_id!r}.")
        dek_buf = bytearray.fromhex(key_hex)
        if len(dek_buf) != DEK_KEY_BYTES:
            zero_bytearray(dek_buf)
            raise ArtifactKeyUnavailableError(f"Invalid DEK byte length inside {key_id!r}.")
        return dek_buf

    def rotate_artifact_dek(
        self,
        *,
        precision: str,
        model_id: str,
        old_key_id: str | None = None,
        revoke_old: bool = True,
    ) -> dict[str, Any]:
        """Rotate an artifact DEK cleanly, issuing a fresh 256-bit key_id and optionally revoking the prior key."""
        if old_key_id is not None and revoke_old and self.exists():
            self.revoke_artifact_key(old_key_id)
        return self.provision_artifact_dek(precision=precision, model_id=model_id)

    def revoke_artifact_key(self, key_id: str) -> dict[str, Any]:
        """Mark an artifact encryption key revoked in DPAPI so artifacts sealed to it fail closed."""
        if not self.exists():
            raise ArtifactKeyUnavailableError("Cannot revoke key: DPAPI keystore missing.")
        record = self.load()
        entry = record.artifact_encryption_keys.get(key_id)
        if not isinstance(entry, dict):
            raise ArtifactKeyUnavailableError(f"Unknown artifact key_id {key_id!r}.")
        entry["status"] = "revoked"
        entry["revoked_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.save(record)
        return {k: v for k, v in entry.items() if k != "key_hex"}

    def list_artifact_key_metadata(self) -> list[dict[str, Any]]:
        """Return sanitized metadata for all stored artifact encryption keys (never key_hex)."""
        if not self.exists():
            return []
        try:
            record = self.load()
        except Exception:
            return []
        return [
            {k: v for k, v in entry.items() if k != "key_hex"}
            for entry in record.artifact_encryption_keys.values()
            if isinstance(entry, dict)
        ]
