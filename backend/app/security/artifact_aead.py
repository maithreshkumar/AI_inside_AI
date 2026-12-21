"""Phase 8.4.2 Authenticated Encryption (XChaCha20-Poly1305) & Canonical AAD for Capability Artifacts.

Uses pycryptodomex (`Cryptodome.Cipher.ChaCha20_Poly1305`) with 256-bit CSPRNG DEKs,
192-bit CSPRNG nonces, 128-bit Poly1305 tags, and deterministic canonical UTF-8 AAD binding
all security-critical manifest & tensor metadata. Never implements custom AEAD primitives.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from typing import Any

from Cryptodome.Cipher import ChaCha20_Poly1305

SCHEMA_VERSION = 1
ARTIFACT_FORMAT_VERSION = "v4_phase8_4_2_aead"
LEGACY_FORMAT_VERSION = "v3_phase8_4_keccak_f1600_tensor_gated"
LEGACY_ARTIFACT_CLASSIFICATION = "LEGACY_UNAUTHENTICATED_ARTIFACT"

AEAD_ALGORITHM = "XChaCha20-Poly1305"
SUPPORTED_AEAD_ALGORITHMS = frozenset({AEAD_ALGORITHM})

DEK_KEY_BYTES = 32  # 256-bit independent CSPRNG Data Encryption Key
XCHACHA_NONCE_BYTES = 24  # 192-bit random nonce (2^96 birthday bound)
POLY1305_TAG_BYTES = 16  # 128-bit MAC tag
AAD_DOMAIN_PREFIX = b"AI_INSIDE_AI_PHASE8_4_2_AAD_V1\x00"


class ArtifactSecurityError(RuntimeError):
    """Base fail-closed exception for Phase 8.4.2 artifact security & verification."""


class ArtifactSchemaError(ArtifactSecurityError):
    """Raised on malformed, unsupported, or inconsistent artifact format/manifest metadata."""


class ArtifactAuthenticationError(ArtifactSecurityError):
    """Raised when AEAD tag, nonce, key, ciphertext, or AAD verification fails."""


class LegacyArtifactRejectedError(ArtifactSecurityError):
    """Raised when a legacy unauthenticated v3 artifact is rejected by strict v4 policy."""


class ArtifactKeyUnavailableError(ArtifactSecurityError):
    """Raised when the referenced DPAPI encryption key is absent or cannot be unsealed."""


class RevokedKeyError(ArtifactSecurityError):
    """Raised when the referenced key_id or bundle_id has been revoked."""


class ReplayOrSubstitutionError(ArtifactSecurityError):
    """Raised when replay, rollback, duplicate conflicting bundle_id, or substitution is detected."""


@dataclass(frozen=True)
class ArtifactMetadataContract:
    """Immutable security-critical artifact metadata bound directly into AEAD Associated Data."""

    schema_version: int
    artifact_format_version: str
    bundle_id: str
    artifact_version: int
    model_id: str
    model_revision: str | None
    precision: str
    executor_id: str
    encryption_algorithm: str
    key_id: str
    key_version: int
    tensor_names: tuple[str, ...]
    tensor_shapes: tuple[tuple[int, ...], ...]
    tensor_dtypes: tuple[str, ...]
    payload_n_bytes: int

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ArtifactSchemaError(
                f"Unsupported artifact schema_version: {self.schema_version!r} (expected {SCHEMA_VERSION})."
            )
        if self.artifact_format_version != ARTIFACT_FORMAT_VERSION:
            raise ArtifactSchemaError(
                f"Unsupported artifact_format_version: {self.artifact_format_version!r} "
                f"(expected {ARTIFACT_FORMAT_VERSION!r})."
            )
        if self.encryption_algorithm not in SUPPORTED_AEAD_ALGORITHMS:
            raise ArtifactSchemaError(
                f"Unsupported AEAD encryption_algorithm: {self.encryption_algorithm!r}."
            )
        if not self.bundle_id or not isinstance(self.bundle_id, str):
            raise ArtifactSchemaError("bundle_id must be a non-empty string.")
        if int(self.artifact_version) < 1:
            raise ArtifactSchemaError(f"artifact_version must be >= 1, got {self.artifact_version}.")
        if not self.model_id or not isinstance(self.model_id, str):
            raise ArtifactSchemaError("model_id must be a non-empty string.")
        if self.precision not in ("bf16", "fp32"):
            raise ArtifactSchemaError(f"Invalid precision {self.precision!r}; expected 'bf16' or 'fp32'.")
        if self.executor_id != "HOST_CRYPTO_GATED_SMOLLM2":
            raise ArtifactSchemaError(f"Invalid executor_id {self.executor_id!r}.")
        if not self.key_id or not isinstance(self.key_id, str):
            raise ArtifactSchemaError("key_id must be a non-empty string.")
        if int(self.key_version) < 1:
            raise ArtifactSchemaError(f"key_version must be >= 1, got {self.key_version}.")
        if (
            not self.tensor_names
            or len(self.tensor_names) != len(self.tensor_shapes)
            or len(self.tensor_names) != len(self.tensor_dtypes)
        ):
            raise ArtifactSchemaError("tensor_names, tensor_shapes, and tensor_dtypes lengths must match cleanly.")
        for shape in self.tensor_shapes:
            if not shape or any(int(d) <= 0 for d in shape):
                raise ArtifactSchemaError(f"Invalid tensor shape in metadata: {shape!r}.")
        if int(self.payload_n_bytes) <= 8:
            raise ArtifactSchemaError(f"Invalid payload_n_bytes={self.payload_n_bytes}.")

    def to_canonical_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "artifact_format_version": self.artifact_format_version,
            "artifact_version": int(self.artifact_version),
            "bundle_id": self.bundle_id,
            "encryption_algorithm": self.encryption_algorithm,
            "executor_id": self.executor_id,
            "key_id": self.key_id,
            "key_version": int(self.key_version),
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "payload_n_bytes": int(self.payload_n_bytes),
            "precision": self.precision,
            "schema_version": int(self.schema_version),
            "tensor_dtypes": list(self.tensor_dtypes),
            "tensor_names": list(self.tensor_names),
            "tensor_shapes": [[int(d) for d in shp] for shp in self.tensor_shapes],
        }

    @classmethod
    def from_manifest_dict(cls, manifest: dict[str, Any]) -> "ArtifactMetadataContract":
        if not isinstance(manifest, dict):
            raise ArtifactSchemaError("Artifact manifest must be a JSON object.")
        if manifest.get("artifact_format_version") == LEGACY_FORMAT_VERSION or (
            manifest.get("architecture_version") == LEGACY_FORMAT_VERSION and "artifact_format_version" not in manifest
        ):
            raise LegacyArtifactRejectedError(
                "Refusing to silently treat LEGACY_UNAUTHENTICATED_ARTIFACT (v3 XOR stream) as secure AEAD."
            )
        if manifest.get("key_material_stored") is not False:
            raise ArtifactSchemaError("Artifact manifest must assert key_material_stored=False.")

        try:
            shapes_raw = manifest["tensor_shapes"]
            if isinstance(shapes_raw, dict):
                names = tuple(manifest.get("tensor_names") or tuple(shapes_raw.keys()))
                shapes = tuple(tuple(int(d) for d in shapes_raw[name]) for name in names)
            else:
                names = tuple(str(n) for n in manifest["tensor_names"])
                shapes = tuple(tuple(int(d) for d in shp) for shp in shapes_raw)
            dtypes = tuple(str(dt) for dt in manifest["tensor_dtypes"])
            obj = cls(
                schema_version=int(manifest["schema_version"]),
                artifact_format_version=str(manifest["artifact_format_version"]),
                bundle_id=str(manifest["bundle_id"]),
                artifact_version=int(manifest["artifact_version"]),
                model_id=str(manifest["model_id"]),
                model_revision=manifest.get("model_revision"),
                precision=str(manifest["precision"]),
                executor_id=str(manifest["executor_id"]),
                encryption_algorithm=str(manifest["encryption_algorithm"]),
                key_id=str(manifest["key_id"]),
                key_version=int(manifest["key_version"]),
                tensor_names=names,
                tensor_shapes=shapes,
                tensor_dtypes=dtypes,
                payload_n_bytes=int(manifest["payload_n_bytes"]),
            )
        except KeyError as exc:
            raise ArtifactSchemaError(f"Missing required AEAD manifest field: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ArtifactSchemaError(f"Invalid AEAD manifest field type/value: {exc}") from exc
        obj.validate()
        return obj


@dataclass(frozen=True)
class EncryptedArtifactEnvelope:
    """Output container holding AEAD ciphertext, CSPRNG nonce, Poly1305 tag, and canonical AAD digest."""

    ciphertext: bytes
    nonce: bytes
    auth_tag: bytes
    aad_sha256: str


def generate_csprng_dek() -> bytearray:
    """Generate a fresh 256-bit Data Encryption Key using the OS CSPRNG."""
    return bytearray(secrets.token_bytes(DEK_KEY_BYTES))


def generate_csprng_nonce() -> bytes:
    """Generate a fresh 192-bit XChaCha20-Poly1305 nonce using the OS CSPRNG."""
    return secrets.token_bytes(XCHACHA_NONCE_BYTES)


def canonicalize_aad(metadata: ArtifactMetadataContract) -> bytes:
    """Serialize security-critical artifact metadata canonically for AEAD Associated Data binding."""
    canonical = json.dumps(
        metadata.to_canonical_dict(),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return AAD_DOMAIN_PREFIX + canonical


def compute_aad_sha256(metadata: ArtifactMetadataContract) -> str:
    """Return SHA-256 digest of Canonical_AAD for non-secret replay registry tracking."""
    return hashlib.sha256(canonicalize_aad(metadata)).hexdigest()


def encrypt_artifact_payload(
    plaintext_bytes: bytes | bytearray,
    *,
    dek: bytes | bytearray,
    metadata: ArtifactMetadataContract,
    nonce: bytes | None = None,
) -> EncryptedArtifactEnvelope:
    """Encrypt and authenticate artifact payload bytes using XChaCha20-Poly1305."""
    metadata.validate()
    if len(dek) != DEK_KEY_BYTES:
        raise ArtifactSchemaError(f"XChaCha20-Poly1305 requires a 32-byte (256-bit) DEK, got {len(dek)} bytes.")
    if len(plaintext_bytes) != metadata.payload_n_bytes:
        raise ArtifactSchemaError(
            f"Plaintext byte length {len(plaintext_bytes)} != metadata.payload_n_bytes {metadata.payload_n_bytes}."
        )
    nonce_bytes = generate_csprng_nonce() if nonce is None else bytes(nonce)
    if len(nonce_bytes) != XCHACHA_NONCE_BYTES:
        raise ArtifactSchemaError(
            f"XChaCha20-Poly1305 requires a 24-byte (192-bit) nonce, got {len(nonce_bytes)} bytes."
        )

    aad = canonicalize_aad(metadata)
    cipher = ChaCha20_Poly1305.new(key=bytes(dek), nonce=nonce_bytes)
    cipher.update(aad)
    ciphertext, auth_tag = cipher.encrypt_and_digest(bytes(plaintext_bytes))
    return EncryptedArtifactEnvelope(
        ciphertext=ciphertext,
        nonce=nonce_bytes,
        auth_tag=auth_tag,
        aad_sha256=hashlib.sha256(aad).hexdigest(),
    )


def decrypt_and_verify_artifact_payload(
    *,
    ciphertext: bytes,
    nonce: bytes,
    auth_tag: bytes,
    dek: bytes | bytearray,
    metadata: ArtifactMetadataContract,
) -> bytearray:
    """Authenticate AAD & tag and decrypt payload using XChaCha20-Poly1305; fail closed on any mismatch."""
    metadata.validate()
    if len(dek) != DEK_KEY_BYTES:
        raise ArtifactAuthenticationError("Invalid DEK length (expected 32 bytes for XChaCha20-Poly1305).")
    if len(nonce) != XCHACHA_NONCE_BYTES:
        raise ArtifactAuthenticationError(f"Invalid XChaCha20-Poly1305 nonce length: {len(nonce)} (expected 24).")
    if len(auth_tag) != POLY1305_TAG_BYTES:
        raise ArtifactAuthenticationError(f"Invalid Poly1305 tag length: {len(auth_tag)} (expected 16).")
    if len(ciphertext) != metadata.payload_n_bytes:
        raise ArtifactAuthenticationError(
            f"Ciphertext length mismatch: got {len(ciphertext)} bytes, expected {metadata.payload_n_bytes}."
        )

    aad = canonicalize_aad(metadata)
    try:
        cipher = ChaCha20_Poly1305.new(key=bytes(dek), nonce=bytes(nonce))
        cipher.update(aad)
        plaintext = cipher.decrypt_and_verify(bytes(ciphertext), bytes(auth_tag))
    except (ValueError, KeyError) as exc:
        raise ArtifactAuthenticationError(
            "Artifact AEAD authentication failed (modified ciphertext, wrong DEK/nonce, or altered metadata AAD)."
        ) from exc
    return bytearray(plaintext)
