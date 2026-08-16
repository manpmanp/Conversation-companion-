"""Persistent conversation history: conversations and their messages.

This is short-term/contextual storage (what was said, in order) as opposed
to memory/memory_manager.py, which holds durable facts extracted from
conversations.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

VALID_ROLES = {"user", "assistant", "system", "tool"}


@dataclass(frozen=True)
class Conversation:
    id: int
    title: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Message:
    id: int
    conversation_id: int
    role: str
    content: str
    created_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_conversation(row: sqlite3.Row) -> Conversation:
    return Conversation(
        id=row["id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_message(row: sqlite3.Row) -> Message:
    return Message(
        id=row["id"],
        conversation_id=row["conversation_id"],
        role=row["role"],
        content=row["content"],
        created_at=row["created_at"],
    )


class ConversationManager:
    """CRUD over conversations and their messages."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def create_conversation(self, title: str = "New conversation") -> Conversation:
        title = title.strip() or "New conversation"
        now = _now()
        cursor = self._conn.execute(
            "INSERT INTO conversations (title, created_at, updated_at) VALUES (?, ?, ?)",
            (title, now, now),
        )
        self._conn.commit()
        return self.get_conversation(cursor.lastrowid)  # type: ignore[arg-type]

    def get_conversation(self, conversation_id: int) -> Conversation | None:
        row = self._conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
        return _row_to_conversation(row) if row else None

    def list_conversations(self) -> list[Conversation]:
        rows = self._conn.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
        return [_row_to_conversation(row) for row in rows]

    def get_or_create_current(self, default_title: str = "General") -> Conversation:
        """The most recently updated conversation, or a fresh one if none exist yet."""
        existing = self.list_conversations()
        if existing:
            return existing[0]
        return self.create_conversation(default_title)

    def add_message(self, conversation_id: int, role: str, content: str) -> Message:
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role '{role}'. Must be one of {sorted(VALID_ROLES)}.")
        if not content.strip():
            raise ValueError("Message content must not be empty.")
        if self.get_conversation(conversation_id) is None:
            raise ValueError(f"No conversation with id {conversation_id}.")

        now = _now()
        cursor = self._conn.execute(
            "INSERT INTO messages (conversation_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?)",
            (conversation_id, role, content, now),
        )
        self._conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        self._conn.commit()
        row = self._conn.execute(
            "SELECT * FROM messages WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
        return _row_to_message(row)

    def get_messages(self, conversation_id: int, limit: int | None = None) -> list[Message]:
        if limit is not None:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (conversation_id, limit),
            ).fetchall()
            rows = list(reversed(rows))
        else:
            rows = self._conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        return [_row_to_message(row) for row in rows]

    def clear_conversation(self, conversation_id: int) -> None:
        """Delete all messages in a conversation but keep the conversation itself."""
        if self.get_conversation(conversation_id) is None:
            raise ValueError(f"No conversation with id {conversation_id}.")
        self._conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
        )
        self._conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_now(), conversation_id),
        )
        self._conn.commit()
