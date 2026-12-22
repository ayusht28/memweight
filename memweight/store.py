"""SQLite storage for messages, memories, query logs and settings."""
from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import count_tokens

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL, text TEXT NOT NULL,
  tokens INTEGER NOT NULL, quarantined INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memories(
  id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER REFERENCES messages(id),
  text TEXT NOT NULL, embedding BLOB NOT NULL, tokens INTEGER NOT NULL,
  importance REAL NOT NULL, access_count INTEGER NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, last_accessed_at REAL,
  status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','quarantined')),
  shortened INTEGER NOT NULL DEFAULT 0, pii_kinds TEXT NOT NULL DEFAULT '[]',
  poison_score REAL NOT NULL DEFAULT 0, reasons TEXT NOT NULL DEFAULT '[]',
  replaced_by INTEGER);
CREATE TABLE IF NOT EXISTS queries(
  id INTEGER PRIMARY KEY AUTOINCREMENT, created_at REAL NOT NULL, strategy TEXT NOT NULL,
  context_tokens INTEGER NOT NULL, full_tokens INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass
class Message:
    id: int
    role: str
    text: str
    tokens: int
    quarantined: bool
    created_at: float


@dataclass
class Memory:
    id: int
    message_id: int | None
    text: str
    embedding: np.ndarray
    tokens: int
    importance: float
    access_count: int
    created_at: float
    last_accessed_at: float | None
    status: str
    shortened: bool
    pii_kinds: list[str]
    poison_score: float
    reasons: list[str]
    replaced_by: int | None = None


def _blob(embedding: np.ndarray) -> bytes:
    return np.asarray(embedding, dtype=np.float32).tobytes()


def _message(row: sqlite3.Row) -> Message:
    return Message(
        id=row["id"],
        role=row["role"],
        text=row["text"],
        tokens=row["tokens"],
        quarantined=bool(row["quarantined"]),
        created_at=row["created_at"],
    )


def _memory(row: sqlite3.Row) -> Memory:
    return Memory(
        id=row["id"],
        message_id=row["message_id"],
        text=row["text"],
        embedding=np.frombuffer(row["embedding"], dtype=np.float32).copy(),
        tokens=row["tokens"],
        importance=row["importance"],
        access_count=row["access_count"],
        created_at=row["created_at"],
        last_accessed_at=row["last_accessed_at"],
        # A replaced fact is inactive history, whatever its stored status says.
        status="superseded" if row["replaced_by"] is not None else row["status"],
        shortened=bool(row["shortened"]),
        pii_kinds=json.loads(row["pii_kinds"]),
        poison_score=row["poison_score"],
        reasons=json.loads(row["reasons"]),
        replaced_by=row["replaced_by"],
    )


class Store:
    """One SQLite connection shared between threads behind a lock."""

    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            # Overwrite deleted content so removed memories do not linger on disk.
            self._conn.execute("PRAGMA secure_delete = ON")
            self._conn.executescript(_SCHEMA)
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(memories)")}
            if "replaced_by" not in columns:  # database made by version 1
                self._conn.execute("ALTER TABLE memories ADD COLUMN replaced_by INTEGER")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _write(self, sql: str, params: Sequence[object] = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, params)

    def _read(self, sql: str, params: Sequence[object] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    # Messages

    def add_message(
        self, role: str, text: str, *, now: float, quarantined: bool = False
    ) -> int:
        cur = self._write(
            "INSERT INTO messages(role, text, tokens, quarantined, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (role, text, count_tokens(text), int(quarantined), now),
        )
        return int(cur.lastrowid)

    def list_messages(self, include_quarantined: bool = False) -> list[Message]:
        rows = self._read(
            "SELECT * FROM messages WHERE quarantined = 0 OR ? ORDER BY created_at, id",
            (int(include_quarantined),),
        )
        return [_message(row) for row in rows]

    def set_message_text(self, message_id: int, text: str) -> None:
        self._write("UPDATE messages SET text = ?, tokens = ? WHERE id = ?",
                    (text, count_tokens(text), message_id))

    def blank_message(self, message_id: int) -> None:
        self._write("UPDATE messages SET text = '', tokens = 0 WHERE id = ?", (message_id,))

    def history_tokens(self) -> int:
        rows = self._read(
            "SELECT COALESCE(SUM(tokens), 0) FROM messages WHERE quarantined = 0"
        )
        return int(rows[0][0])

    # Memories

    def add_memory(
        self,
        *,
        text: str,
        embedding: np.ndarray,
        importance: float,
        now: float,
        message_id: int | None = None,
        status: str = "active",
        pii_kinds: Sequence[str] = (),
        poison_score: float = 0.0,
        reasons: Sequence[str] = (),
    ) -> Memory:
        with self._lock:
            cur = self._write(
                "INSERT INTO memories(message_id, text, embedding, tokens, importance, "
                "created_at, status, pii_kinds, poison_score, reasons) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    message_id,
                    text,
                    _blob(embedding),
                    count_tokens(text),
                    float(importance),
                    now,
                    status,
                    json.dumps(list(pii_kinds)),
                    float(poison_score),
                    json.dumps(list(reasons)),
                ),
            )
            memory = self.get_memory(int(cur.lastrowid))
        assert memory is not None
        return memory

    def get_memory(self, memory_id: int) -> Memory | None:
        rows = self._read("SELECT * FROM memories WHERE id = ?", (memory_id,))
        return _memory(rows[0]) if rows else None

    def list_memories(self, status: str | None = "active") -> list[Memory]:
        """None returns everything, "superseded" the replaced history."""
        if status is None:
            rows = self._read("SELECT * FROM memories ORDER BY id")
        elif status == "superseded":
            rows = self._read(
                "SELECT * FROM memories WHERE replaced_by IS NOT NULL ORDER BY id"
            )
        else:
            rows = self._read(
                "SELECT * FROM memories WHERE status = ? AND replaced_by IS NULL ORDER BY id",
                (status,),
            )
        return [_memory(row) for row in rows]

    def set_replaced_by(self, memory_id: int, newer_id: int | None) -> None:
        self._write("UPDATE memories SET replaced_by = ? WHERE id = ?", (newer_id, memory_id))

    def update_text(self, memory_id: int, text: str, embedding: np.ndarray) -> None:
        self._write(
            "UPDATE memories SET text = ?, embedding = ?, tokens = ?, shortened = 1 "
            "WHERE id = ?",
            (text, _blob(embedding), count_tokens(text), memory_id),
        )

    def set_status(self, memory_id: int, status: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE memories SET status = ? WHERE id = ?", (status, memory_id)
            )
            if status == "active":
                self._conn.execute(
                    "UPDATE messages SET quarantined = 0 WHERE id = "
                    "(SELECT message_id FROM memories WHERE id = ?)",
                    (memory_id,),
                )

    def record_access(self, memory_ids: Sequence[int], *, now: float) -> None:
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE memories SET access_count = access_count + 1, "
                "last_accessed_at = ? WHERE id = ?",
                [(now, memory_id) for memory_id in memory_ids],
            )

    def delete_memory(self, memory_id: int) -> bool:
        cur = self._write("DELETE FROM memories WHERE id = ?", (memory_id,))
        return cur.rowcount > 0

    # Query log, settings, sizes

    def log_query(
        self, *, now: float, strategy: str, context_tokens: int, full_tokens: int
    ) -> None:
        self._write(
            "INSERT INTO queries(created_at, strategy, context_tokens, full_tokens) "
            "VALUES (?, ?, ?, ?)",
            (now, strategy, context_tokens, full_tokens),
        )

    def query_totals(self) -> dict:
        with self._lock:
            total = self._read(
                "SELECT COUNT(*), COALESCE(SUM(context_tokens), 0), "
                "COALESCE(SUM(full_tokens), 0) FROM queries"
            )[0]
            last = self._read(
                "SELECT context_tokens FROM queries ORDER BY id DESC LIMIT 1"
            )
        return {
            "queries": int(total[0]),
            "context_tokens": int(total[1]),
            "full_tokens": int(total[2]),
            "last_context_tokens": int(last[0][0]) if last else 0,
        }

    def get_setting(self, key: str) -> str | None:
        rows = self._read("SELECT value FROM settings WHERE key = ?", (key,))
        return rows[0][0] if rows else None

    def set_setting(self, key: str, value: str) -> None:
        self._write(
            "INSERT INTO settings(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def storage_bytes(self) -> dict:
        with self._lock:
            memory_bytes = self._read(
                "SELECT COALESCE(SUM(LENGTH(CAST(text AS BLOB)) + LENGTH(embedding)), 0) "
                "FROM memories"
            )[0][0]
            pages = self._read("PRAGMA page_count")[0][0]
            page_size = self._read("PRAGMA page_size")[0][0]
        return {"memory_bytes": int(memory_bytes), "db_bytes": int(pages * page_size)}
