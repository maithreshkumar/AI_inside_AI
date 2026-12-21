"""SQLite persistence repository for Chat conversations, titles, and model-attributed messages."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from backend.app.storage.database import SCHEMA_SQL, SQLiteMetadataStore


class ChatStore:
    """Manages persisted conversations and model attribution without storing command passwords."""

    def __init__(self, db: SQLiteMetadataStore) -> None:
        self.db = db
        self.db.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self.db.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.executescript(SCHEMA_SQL)
            conn.commit()

    def create_conversation(self, title: str = "New Chat") -> dict[str, Any]:
        cid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        clean_title = (title.strip() or "New Chat")[:80]
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO conversations (conversation_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (cid, clean_title, now, now),
            )
            conn.commit()
        return {"conversation_id": cid, "title": clean_title, "created_at": now, "updated_at": now, "message_count": 0}

    def list_conversations(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.conversation_id, c.title, c.created_at, c.updated_at, COUNT(m.message_id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON c.conversation_id = m.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT conversation_id, title, created_at, updated_at FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            msgs = conn.execute(
                """
                SELECT message_id, conversation_id, role, content, rendered_by_model, executor_id,
                       routed_target, lifecycle_state, gate_verified, execution_event_id, metadata_json, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (conversation_id,),
            ).fetchall()
        msg_list = []
        for m in msgs:
            d = dict(m)
            raw_meta = d.pop("metadata_json", None)
            d["metadata"] = json.loads(raw_meta) if raw_meta else None
            d["gate_verified"] = bool(d["gate_verified"]) if d["gate_verified"] is not None else None
            msg_list.append(d)
        out = dict(row)
        out["messages"] = msg_list
        return out

    def rename_conversation(self, conversation_id: str, title: str) -> dict[str, Any] | None:
        now = datetime.now(timezone.utc).isoformat()
        clean_title = (title.strip() or "New Chat")[:80]
        with self.db.connect() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                (clean_title, now, conversation_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_conversation(conversation_id)

    def delete_conversation(self, conversation_id: str) -> bool:
        with self.db.connect() as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            cur = conn.execute("DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,))
            conn.commit()
            return cur.rowcount > 0

    def append_message(
        self,
        *,
        conversation_id: str,
        role: str,
        content: str,
        rendered_by_model: str | None = None,
        executor_id: str | None = None,
        routed_target: str | None = None,
        lifecycle_state: str | None = None,
        gate_verified: bool | None = None,
        execution_event_id: int | None = None,
        metadata: dict[str, Any] | None = None,
        auto_title_from_user: bool = False,
    ) -> dict[str, Any]:
        mid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self.db.connect() as conn:
            conv = conn.execute(
                "SELECT conversation_id, title FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if conv is None:
                title = (content.strip()[:48] or "New Chat") if auto_title_from_user else "New Chat"
                conn.execute(
                    "INSERT INTO conversations (conversation_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (conversation_id, title, now, now),
                )
            else:
                if auto_title_from_user and conv["title"] == "New Chat" and content.strip():
                    new_t = content.strip().splitlines()[0][:52]
                    conn.execute(
                        "UPDATE conversations SET title = ?, updated_at = ? WHERE conversation_id = ?",
                        (new_t, now, conversation_id),
                    )
                else:
                    conn.execute(
                        "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                        (now, conversation_id),
                    )
            conn.execute(
                """
                INSERT INTO messages (
                    message_id, conversation_id, role, content, rendered_by_model, executor_id,
                    routed_target, lifecycle_state, gate_verified, execution_event_id, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    rendered_by_model,
                    executor_id,
                    routed_target,
                    lifecycle_state,
                    (1 if gate_verified else 0) if gate_verified is not None else None,
                    execution_event_id,
                    json.dumps(metadata) if metadata else None,
                    now,
                ),
            )
            conn.commit()
        return {
            "message_id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "rendered_by_model": rendered_by_model,
            "executor_id": executor_id,
            "routed_target": routed_target,
            "lifecycle_state": lifecycle_state,
            "gate_verified": gate_verified,
            "execution_event_id": execution_event_id,
            "metadata": metadata,
            "created_at": now,
        }
