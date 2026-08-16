"""Long-term memory: facts about the user/context that outlive a single
conversation. Distinct from conversation history, which lives in
conversation/manager.py.

v0.1 retrieval is plain keyword matching over SQLite text columns. The API
below is written so a future version can swap the ranking/search internals
for embeddings without changing callers.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "i",
    "if", "in", "into", "is", "it", "me", "my", "of", "on", "or", "our",
    "should", "that", "the", "to", "was", "we", "what", "when", "with",
    "you", "your",
}


@dataclass(frozen=True)
class Memory:
    id: int
    content: str
    category: str
    created_at: str
    updated_at: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_memory(row: sqlite3.Row) -> Memory:
    return Memory(
        id=row["id"],
        content=row["content"],
        category=row["category"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _keywords(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9']+", text.lower())
    return [w for w in words if w not in _STOPWORDS and len(w) > 2]


class MemoryManager:
    """CRUD + keyword search over long-term memories."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def save_memory(self, content: str, category: str = "general") -> Memory:
        content = content.strip()
        if not content:
            raise ValueError("Memory content must not be empty.")

        existing = self._conn.execute(
            "SELECT * FROM memories WHERE content = ? AND category = ?", (content, category)
        ).fetchone()
        if existing is not None:
            return _row_to_memory(existing)

        now = _now()
        cursor = self._conn.execute(
            "INSERT INTO memories (content, category, created_at, updated_at) "
            "VALUES (?, ?, ?, ?)",
            (content, category, now, now),
        )
        self._conn.commit()
        return self.get_memory(cursor.lastrowid)  # type: ignore[arg-type]

    def get_memory(self, memory_id: int) -> Memory | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        return _row_to_memory(row) if row else None

    def list_memories(self, category: str | None = None) -> list[Memory]:
        if category:
            rows = self._conn.execute(
                "SELECT * FROM memories WHERE category = ? ORDER BY updated_at DESC",
                (category,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memories ORDER BY updated_at DESC"
            ).fetchall()
        return [_row_to_memory(row) for row in rows]

    def search_memories(self, query: str, limit: int = 5) -> list[Memory]:
        """Return the memories most relevant to `query` via keyword overlap.

        Every memory whose content shares at least one keyword with the
        query is scored by how many keywords it matches, then returned in
        that order. This intentionally injects only a handful of relevant
        memories instead of the whole table.
        """
        terms = _keywords(query)
        if not terms:
            return []

        all_memories = self.list_memories()
        scored: list[tuple[int, Memory]] = []
        for memory in all_memories:
            memory_terms = _keywords(memory.content)
            score = sum(
                1
                for term in terms
                if any(term in mt or mt in term for mt in memory_terms)
            )
            if score > 0:
                scored.append((score, memory))

        scored.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [memory for _, memory in scored[:limit]]

    def update_memory(
        self,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
    ) -> Memory:
        existing = self.get_memory(memory_id)
        if existing is None:
            raise ValueError(f"No memory with id {memory_id}.")

        new_content = content.strip() if content is not None else existing.content
        new_category = category if category is not None else existing.category
        if not new_content:
            raise ValueError("Memory content must not be empty.")

        self._conn.execute(
            "UPDATE memories SET content = ?, category = ?, updated_at = ? WHERE id = ?",
            (new_content, new_category, _now(), memory_id),
        )
        self._conn.commit()
        return self.get_memory(memory_id)  # type: ignore[return-value]

    def delete_memory(self, memory_id: int) -> bool:
        cursor = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        self._conn.commit()
        return cursor.rowcount > 0
