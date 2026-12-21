"""SQLite metadata store for Phase 0 application and future experiment tracking."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS system_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models_registry (
    model_id TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    precision_mode TEXT,
    measured_vram_mib REAL,
    config_json TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    phase TEXT NOT NULL,
    experiment_type TEXT NOT NULL,
    integration_category TEXT,
    seed INTEGER,
    config_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    outcome TEXT NOT NULL,
    details TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS artifact_replay_registry (
    bundle_id TEXT PRIMARY KEY,
    artifact_format_version TEXT NOT NULL,
    artifact_version INTEGER NOT NULL,
    key_id TEXT NOT NULL,
    key_version INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    precision TEXT NOT NULL,
    aad_sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    revoked_at TEXT,
    last_activated_at TEXT,
    activation_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS artifact_active_policy (
    model_id TEXT NOT NULL,
    precision TEXT NOT NULL,
    active_bundle_id TEXT NOT NULL,
    highest_artifact_version INTEGER NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (model_id, precision)
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    rendered_by_model TEXT,
    executor_id TEXT,
    routed_target TEXT,
    lifecycle_state TEXT,
    gate_verified INTEGER,
    execution_event_id INTEGER,
    metadata_json TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
);
"""


class SQLiteMetadataStore:
    """Lightweight local SQLite database manager (no credentials or raw keys stored)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path

    def initialize(self, app_phase: str, model_roster: dict[str, str]) -> None:
        """Create schema and seed non-secret Phase 0 metadata records."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute(
                """
                INSERT INTO system_metadata (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                ("phase", app_phase, now),
            )
            for role, model_id in model_roster.items():
                conn.execute(
                    """
                    INSERT INTO models_registry (model_id, role, status, precision_mode, measured_vram_mib, config_json, updated_at)
                    VALUES (?, ?, 'NOT_DOWNLOADED_PHASE_0', NULL, NULL, ?, ?)
                    ON CONFLICT(model_id) DO UPDATE SET role = excluded.role, updated_at = excluded.updated_at
                    """,
                    (model_id, role, json.dumps({"phase_0_placeholder": True}), now),
                )
            conn.commit()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection."""
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def health_check(self) -> dict[str, Any]:
        """Verify database reachability and return row counts."""
        with self.connect() as conn:
            conn.execute("SELECT 1").fetchone()
            registered_models = conn.execute("SELECT COUNT(*) FROM models_registry").fetchone()[0]
            experiments_count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        return {
            "ok": True,
            "db_path": str(self.db_path),
            "registered_models": int(registered_models),
            "experiments_count": int(experiments_count),
        }

    def list_registered_models(self) -> list[dict[str, Any]]:
        """Return planned model roster metadata (no weights loaded in Phase 0)."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT model_id, role, status, precision_mode, measured_vram_mib FROM models_registry ORDER BY role"
            ).fetchall()
        return [dict(row) for row in rows]
