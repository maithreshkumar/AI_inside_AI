"""Phase 8.4.2 SQLite Replay, Rollback & Bundle Revocation Guard."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.app.security.artifact_aead import (
    ArtifactMetadataContract,
    ReplayOrSubstitutionError,
    RevokedKeyError,
    compute_aad_sha256,
)
from backend.app.storage.database import SCHEMA_SQL, SQLiteMetadataStore


class ArtifactReplayGuard:
    """Enforces persistent bundle registration, version monotonicity, pinning, and revocation."""

    def __init__(self, db: SQLiteMetadataStore) -> None:
        self.db = db
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self.db.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def register_bundle(
        self,
        metadata: ArtifactMetadataContract,
        *,
        aad_sha256: str | None = None,
        activate: bool = True,
    ) -> dict[str, Any]:
        """Register and optionally pin a newly built/migrated v4 AEAD bundle in SQLite."""
        metadata.validate()
        expected_aad_sha = aad_sha256 or compute_aad_sha256(metadata)
        now = datetime.now(timezone.utc).isoformat()

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT bundle_id, aad_sha256, status FROM artifact_replay_registry WHERE bundle_id = ?",
                (metadata.bundle_id,),
            ).fetchone()
            if existing is not None:
                if existing["aad_sha256"] != expected_aad_sha:
                    conn.rollback()
                    raise ReplayOrSubstitutionError(
                        f"Duplicate bundle_id {metadata.bundle_id!r} conflicts with prior AAD digest."
                    )
                if existing["status"] == "revoked":
                    conn.rollback()
                    raise RevokedKeyError(f"Bundle {metadata.bundle_id!r} was previously revoked.")

            policy = conn.execute(
                "SELECT active_bundle_id, highest_artifact_version FROM artifact_active_policy WHERE model_id = ? AND precision = ?",
                (metadata.model_id, metadata.precision),
            ).fetchone()
            if policy is not None and int(metadata.artifact_version) < int(policy["highest_artifact_version"]):
                conn.rollback()
                raise ReplayOrSubstitutionError(
                    f"Rollback rejected for ({metadata.model_id}, {metadata.precision}): "
                    f"artifact_version={metadata.artifact_version} < highest={policy['highest_artifact_version']}."
                )

            conn.execute(
                """
                INSERT INTO artifact_replay_registry (
                    bundle_id, artifact_format_version, artifact_version, key_id, key_version,
                    model_id, precision, aad_sha256, status, registered_at, revoked_at, last_activated_at, activation_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL, NULL, 0)
                ON CONFLICT(bundle_id) DO NOTHING
                """,
                (
                    metadata.bundle_id,
                    metadata.artifact_format_version,
                    int(metadata.artifact_version),
                    metadata.key_id,
                    int(metadata.key_version),
                    metadata.model_id,
                    metadata.precision,
                    expected_aad_sha,
                    now,
                ),
            )

            if activate:
                new_high = (
                    max(int(policy["highest_artifact_version"]), int(metadata.artifact_version))
                    if policy is not None
                    else int(metadata.artifact_version)
                )
                conn.execute(
                    """
                    INSERT INTO artifact_active_policy (model_id, precision, active_bundle_id, highest_artifact_version, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(model_id, precision) DO UPDATE SET
                        active_bundle_id = excluded.active_bundle_id,
                        highest_artifact_version = excluded.highest_artifact_version,
                        updated_at = excluded.updated_at
                    """,
                    (metadata.model_id, metadata.precision, metadata.bundle_id, new_high, now),
                )
            conn.commit()
        return {
            "bundle_id": metadata.bundle_id,
            "artifact_version": int(metadata.artifact_version),
            "model_id": metadata.model_id,
            "precision": metadata.precision,
            "status": "active",
            "aad_sha256": expected_aad_sha,
        }

    def verify_and_record_activation(
        self,
        metadata: ArtifactMetadataContract,
        *,
        aad_sha256: str | None = None,
        require_registered: bool = False,
    ) -> dict[str, Any]:
        """Verify bundle against persistent revocation/rollback policy and record activation."""
        metadata.validate()
        expected_aad_sha = aad_sha256 or compute_aad_sha256(metadata)
        now = datetime.now(timezone.utc).isoformat()

        with self.db.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM artifact_replay_registry WHERE bundle_id = ?",
                (metadata.bundle_id,),
            ).fetchone()
            if row is not None:
                if row["status"] != "active":
                    conn.rollback()
                    raise RevokedKeyError(f"Artifact bundle {metadata.bundle_id!r} is revoked/inactive.")
                if row["aad_sha256"] != expected_aad_sha:
                    conn.rollback()
                    raise ReplayOrSubstitutionError(
                        f"Duplicate bundle_id {metadata.bundle_id!r} AAD mismatch detected."
                    )
                if row["model_id"] != metadata.model_id or row["precision"] != metadata.precision:
                    conn.rollback()
                    raise ReplayOrSubstitutionError("Bundle target (model_id, precision) substitution rejected.")
            elif require_registered:
                conn.rollback()
                raise ReplayOrSubstitutionError(
                    f"Unregistered bundle_id {metadata.bundle_id!r} rejected by replay guard."
                )

            policy = conn.execute(
                "SELECT active_bundle_id, highest_artifact_version FROM artifact_active_policy WHERE model_id = ? AND precision = ?",
                (metadata.model_id, metadata.precision),
            ).fetchone()
            if policy is not None:
                if int(metadata.artifact_version) < int(policy["highest_artifact_version"]):
                    conn.rollback()
                    raise ReplayOrSubstitutionError(
                        f"Replay/rollback rejected: bundle artifact_version={metadata.artifact_version} "
                        f"< active highest={policy['highest_artifact_version']}."
                    )
                if (
                    int(metadata.artifact_version) == int(policy["highest_artifact_version"])
                    and metadata.bundle_id != policy["active_bundle_id"]
                ):
                    conn.rollback()
                    raise ReplayOrSubstitutionError(
                        f"Artifact substitution/replay rejected: active bundle is {policy['active_bundle_id']!r}, "
                        f"supplied {metadata.bundle_id!r}."
                    )

            if row is None:
                # Auto-enroll trusted first-seen AEAD bundle when require_registered=False
                conn.execute(
                    """
                    INSERT INTO artifact_replay_registry (
                        bundle_id, artifact_format_version, artifact_version, key_id, key_version,
                        model_id, precision, aad_sha256, status, registered_at, revoked_at, last_activated_at, activation_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, NULL, ?, 1)
                    """,
                    (
                        metadata.bundle_id,
                        metadata.artifact_format_version,
                        int(metadata.artifact_version),
                        metadata.key_id,
                        int(metadata.key_version),
                        metadata.model_id,
                        metadata.precision,
                        expected_aad_sha,
                        now,
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE artifact_replay_registry
                    SET last_activated_at = ?, activation_count = activation_count + 1
                    WHERE bundle_id = ?
                    """,
                    (now, metadata.bundle_id),
                )

            new_high = (
                max(int(policy["highest_artifact_version"]), int(metadata.artifact_version))
                if policy is not None
                else int(metadata.artifact_version)
            )
            conn.execute(
                """
                INSERT INTO artifact_active_policy (model_id, precision, active_bundle_id, highest_artifact_version, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(model_id, precision) DO UPDATE SET
                    active_bundle_id = CASE
                        WHEN excluded.highest_artifact_version > artifact_active_policy.highest_artifact_version
                        THEN excluded.active_bundle_id
                        ELSE artifact_active_policy.active_bundle_id
                    END,
                    highest_artifact_version = excluded.highest_artifact_version,
                    updated_at = excluded.updated_at
                """,
                (metadata.model_id, metadata.precision, metadata.bundle_id, new_high, now),
            )
            conn.commit()
        return {
            "bundle_id": metadata.bundle_id,
            "artifact_version": int(metadata.artifact_version),
            "replay_checked": True,
            "status": "active",
        }

    def revoke_bundle(self, bundle_id: str) -> dict[str, Any]:
        """Revoke a bundle_id permanently in persistent SQLite replay registry."""
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE artifact_replay_registry SET status = 'revoked', revoked_at = ? WHERE bundle_id = ?",
                (now, bundle_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                raise ReplayOrSubstitutionError(f"Cannot revoke unknown bundle_id {bundle_id!r}.")
        return {"bundle_id": bundle_id, "status": "revoked", "revoked_at": now}

    def get_bundle_status(self, bundle_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT bundle_id, artifact_format_version, artifact_version, key_id, key_version, "
                "model_id, precision, aad_sha256, status, registered_at, revoked_at, last_activated_at, activation_count "
                "FROM artifact_replay_registry WHERE bundle_id = ?",
                (bundle_id,),
            ).fetchone()
        return dict(row) if row is not None else None
