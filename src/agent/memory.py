"""Small, user-scoped episodic memory backed by SQLite."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .native_ranker import NativeMemoryRanker

@dataclass(frozen=True)
class MemoryEntry:
    role: str
    content: str
    session_id: str
    created_at: str


class MemoryStore:
    """Persist conversations and retrieve matching memories per user."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.ranker = NativeMemoryRanker()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS memories_user_created
                ON memories (user_id, created_at DESC)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        return connection

    @staticmethod
    def _validate_user_id(user_id: str) -> None:
        if not user_id or not user_id.strip():
            raise ValueError("A non-empty authenticated user ID is required.")

    def add_exchange(
        self,
        user_id: str,
        session_id: str,
        user_content: str,
        assistant_content: str,
    ) -> None:
        self._validate_user_id(user_id)
        if not session_id or not session_id.strip():
            raise ValueError("A non-empty session ID is required.")
        if not user_content.strip() or not assistant_content.strip():
            raise ValueError("Both sides of an exchange must contain text.")

        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO memories
                    (user_id, session_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (user_id, session_id, "user", user_content, created_at),
                    (
                        user_id,
                        session_id,
                        "assistant",
                        assistant_content,
                        created_at,
                    ),
                ],
            )

    def search(self, user_id: str, query: str, limit: int = 5) -> list[MemoryEntry]:
        self._validate_user_id(user_id)
        if limit < 1:
            raise ValueError("Memory search limit must be positive.")

        if not re.search(r"\w", query, flags=re.UNICODE):
            return []

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, session_id, created_at
                FROM memories
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 1000
                """,
                (user_id,),
            ).fetchall()

        scores = self.ranker.scores(query, [row["content"] for row in rows])
        scored: list[tuple[int, int, MemoryEntry]] = []
        for recency, (row, score) in enumerate(zip(rows, scores)):
            if score:
                scored.append(
                    (
                        score,
                        -recency,
                        MemoryEntry(
                            role=row["role"],
                            content=row["content"],
                            session_id=row["session_id"],
                            created_at=row["created_at"],
                        ),
                    )
                )
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _, _, entry in scored[:limit]]
