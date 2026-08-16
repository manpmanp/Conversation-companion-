"""Persona management: named, swappable characters the companion can
embody (different voice/personality, same underlying agent).

A persona only supplies the "voice" layer of the system prompt - the
non-negotiable honesty rules in agent/personality.py always apply on top
of whichever persona is active, no matter what a persona's description
says.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

DEFAULT_PERSONA_NAME = "Default"
DEFAULT_PERSONA_DESCRIPTION = (
    "A natural, concise, warm conversation partner who's happy to talk about "
    "absolutely anything, day after day, and picks up prior threads naturally."
)


@dataclass(frozen=True)
class Persona:
    id: int
    name: str
    description: str
    is_active: bool
    created_at: str
    updated_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_persona(row: sqlite3.Row) -> Persona:
    return Persona(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        is_active=bool(row["is_active"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


class PersonaManager:
    """CRUD over personas, with exactly one active at a time.

    A default persona is seeded automatically the first time this is
    constructed against an empty personas table, so get_active_persona()
    always has something to return.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._ensure_default_persona()

    def _ensure_default_persona(self) -> None:
        row = self._conn.execute("SELECT COUNT(*) AS c FROM personas").fetchone()
        if row["c"] == 0:
            self.create_persona(DEFAULT_PERSONA_NAME, DEFAULT_PERSONA_DESCRIPTION, activate=True)

    def create_persona(self, name: str, description: str, activate: bool = False) -> Persona:
        name = name.strip()
        description = description.strip()
        if not name:
            raise ValueError("Persona name must not be empty.")
        if not description:
            raise ValueError("Persona description must not be empty.")
        if self.get_persona_by_name(name) is not None:
            raise ValueError(f"A persona named '{name}' already exists.")

        now = _now()
        cursor = self._conn.execute(
            "INSERT INTO personas (name, description, is_active, created_at, updated_at) "
            "VALUES (?, ?, 0, ?, ?)",
            (name, description, now, now),
        )
        self._conn.commit()
        persona_id = cursor.lastrowid

        if activate or self._active_count() == 0:
            return self.set_active_persona(persona_id)  # type: ignore[arg-type]
        return self.get_persona(persona_id)  # type: ignore[return-value]

    def _active_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) AS c FROM personas WHERE is_active = 1"
        ).fetchone()["c"]

    def get_persona(self, persona_id: int) -> Persona | None:
        row = self._conn.execute("SELECT * FROM personas WHERE id = ?", (persona_id,)).fetchone()
        return _row_to_persona(row) if row else None

    def get_persona_by_name(self, name: str) -> Persona | None:
        row = self._conn.execute(
            "SELECT * FROM personas WHERE name = ? COLLATE NOCASE", (name.strip(),)
        ).fetchone()
        return _row_to_persona(row) if row else None

    def list_personas(self) -> list[Persona]:
        rows = self._conn.execute("SELECT * FROM personas ORDER BY name ASC").fetchall()
        return [_row_to_persona(row) for row in rows]

    def get_active_persona(self) -> Persona:
        row = self._conn.execute("SELECT * FROM personas WHERE is_active = 1 LIMIT 1").fetchone()
        if row is None:
            # Shouldn't happen after _ensure_default_persona(), but never leave
            # the companion without a voice.
            return self.create_persona(DEFAULT_PERSONA_NAME, DEFAULT_PERSONA_DESCRIPTION, activate=True)
        return _row_to_persona(row)

    def set_active_persona(self, persona_id: int) -> Persona:
        if self.get_persona(persona_id) is None:
            raise ValueError(f"No persona with id {persona_id}.")
        self._conn.execute("UPDATE personas SET is_active = 0")
        self._conn.execute(
            "UPDATE personas SET is_active = 1, updated_at = ? WHERE id = ?",
            (_now(), persona_id),
        )
        self._conn.commit()
        return self.get_persona(persona_id)  # type: ignore[return-value]

    def update_persona(
        self, persona_id: int, name: str | None = None, description: str | None = None
    ) -> Persona:
        existing = self.get_persona(persona_id)
        if existing is None:
            raise ValueError(f"No persona with id {persona_id}.")

        new_name = name.strip() if name else existing.name
        new_description = description.strip() if description else existing.description
        if not new_name or not new_description:
            raise ValueError("Persona name and description must not be empty.")

        self._conn.execute(
            "UPDATE personas SET name = ?, description = ?, updated_at = ? WHERE id = ?",
            (new_name, new_description, _now(), persona_id),
        )
        self._conn.commit()
        return self.get_persona(persona_id)  # type: ignore[return-value]

    def delete_persona(self, persona_id: int) -> bool:
        persona = self.get_persona(persona_id)
        if persona is None:
            return False
        if persona.is_active:
            raise ValueError("Cannot delete the active persona; switch to another one first.")
        if len(self.list_personas()) <= 1:
            raise ValueError("Cannot delete the only remaining persona.")

        cursor = self._conn.execute("DELETE FROM personas WHERE id = ?", (persona_id,))
        self._conn.commit()
        return cursor.rowcount > 0
