"""Episodic-memory service: SQLite content store plus a pluggable index backend.

The agent talks to this class through four operations:

    remember(text)   -> memory id      (text to SQLite, index to the backend)
    sleep(n_blocks)                    (offline consolidation in the backend)
    recall(cue, k)   -> ranked records (backend ranks ids, SQLite returns text)
    forget(id)       -> found?         (delete from SQLite and the backend)

Every call is timed and logged to the ``calls`` table, so latency is measured
the same way for every backend (stub, CPU NEST, NEST GPU).
"""

from __future__ import annotations

import math
import sqlite3
import sys
import time
import uuid
from dataclasses import dataclass

from .backends.base import CapacityError, MemoryBackend

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    text        TEXT NOT NULL,
    session     TEXT,
    created_at  REAL NOT NULL,
    sleeps_at_creation INTEGER NOT NULL,
    importance  REAL
);
CREATE TABLE IF NOT EXISTS calls (
    op        TEXT NOT NULL,
    backend   TEXT NOT NULL,
    started   REAL NOT NULL,
    seconds   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class Recalled:
    memory_id: str
    text: str
    score: float


class MemoryService:
    def __init__(self, backend: MemoryBackend, db_path: str = ":memory:",
                 min_score: float | None = None) -> None:
        """min_score: hits below this confidence are dropped (the no-recall
        threshold; each backend needs its own, set from the benchmark).
        None uses the backend's own ``min_score`` (0.0 if it has none)."""
        self.backend = backend
        self.min_score = getattr(backend, "min_score", 0.0) if min_score is None else min_score
        self.db = sqlite3.connect(db_path)
        self.db.executescript(_SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO state VALUES ('sleep_blocks', 0)")
        if "importance" not in [c[1] for c in self.db.execute("PRAGMA table_info(memories)")]:      # a file from before 2026-12-29
            self.db.execute("ALTER TABLE memories ADD COLUMN importance REAL")
        self.db.commit()
        self._night = 0              # blocks of a sleep in the background that is not counted yet
        self._match()

    def _match(self) -> None:
        """At the start: the backend gets every memory of the store, and a backend that keeps its own file (``ids``) drops what the store no longer has.
        So a program that ended between the two files (see remember, forget) finishes the job now."""
        rows = self.db.execute("SELECT id, text, importance FROM memories ORDER BY rowid").fetchall()
        for mid in set(getattr(self.backend, "ids", list)()) - {r[0] for r in rows}:
            self.backend.forget(mid)
        for mid, text, importance in rows:
            try:
                self.backend.remember(mid, text, **self._extra(importance))
            except CapacityError:    # more texts than places (a changed or damaged file): the others must still work
                print(f"memory {mid} has no place in the model: all places are taken", file=sys.stderr)

    def _extra(self, importance: float | None) -> dict:
        """The importance as the backend wants it: 0-1, 0.5 for something that is not a number; nothing for a backend that does not use it."""
        if importance is None or not getattr(self.backend, "takes_importance", False):
            return {}
        x = float(importance)
        return {"importance": 0.5 if math.isnan(x) else min(max(x, 0.0), 1.0)}

    def _log(self, op: str, t0: float) -> None:
        self.db.execute("INSERT INTO calls VALUES (?, ?, ?, ?)",
                        (op, self.backend.name, t0, time.perf_counter() - t0))

    @property
    def sleep_blocks(self) -> int:
        """Finished ones: a night in the background counts when it is over, a night that failed never."""
        self._count_night()
        return self.db.execute("SELECT value FROM state WHERE key='sleep_blocks'").fetchone()[0]

    def remember(self, text: str, session: str | None = None,
                 memory_id: str | None = None, importance: float | None = None) -> str:
        """importance 0-1: how often sleep replays the fact; only a backend that sleeps (``takes_importance``) uses it."""
        mid = memory_id or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        extra = self._extra(importance)
        # the text first: after a crash in between, the next start gives it a place again (a place without a text could never be freed)
        self.db.execute("INSERT INTO memories (id, text, session, created_at, sleeps_at_creation, importance) VALUES (?, ?, ?, ?, ?, ?)",
                        (mid, text, session, time.time(), self.sleep_blocks, extra.get("importance")))
        self.db.commit()
        try:
            self.backend.remember(mid, text, **extra)
        except Exception:
            self.db.execute("DELETE FROM memories WHERE id=?", (mid,))
            self.db.commit()
            raise
        self._log("remember", t0)
        self.db.commit()
        return mid

    def sleep(self, n_blocks: int = 1) -> None:
        if n_blocks < 1:
            raise ValueError("n_blocks must be >= 1")
        self._count_night()
        t0 = time.perf_counter()
        self.backend.sleep(n_blocks)
        self._night = n_blocks
        self._count_night()
        self._log("sleep", t0)
        self.db.commit()

    def _count_night(self) -> None:
        if self._night and not getattr(self.backend, "sleeping", False):
            n, self._night = self._night, 0
            if not getattr(self.backend, "night_failed", False):
                self.db.execute("UPDATE state SET value = value + ? WHERE key='sleep_blocks'", (n,))
                self.db.commit()

    def forget(self, memory_id: str) -> bool:
        """Drop one memory from the store and the backend; False if the id is unknown."""
        t0 = time.perf_counter()
        row = self.db.execute("SELECT rowid, * FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row is None:
            return False
        # the text first: after a crash in between, the next start frees the place too (the other way round the fact would come back)
        self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self.db.commit()
        try:
            self.backend.forget(memory_id)
        except Exception:
            self.db.execute("INSERT INTO memories (rowid, id, text, session, created_at, sleeps_at_creation, importance) VALUES (?, ?, ?, ?, ?, ?, ?)", row)
            self.db.commit()
            raise
        self._log("forget", t0)
        self.db.commit()
        return True

    def recall(self, cue: str, k: int = 3) -> list[Recalled]:
        t0 = time.perf_counter()
        hits = [h for h in self.backend.recall(cue, k) if h.score >= self.min_score]
        self._log("recall", t0)
        self.db.commit()
        out = []
        for h in hits:
            row = self.db.execute("SELECT text FROM memories WHERE id=?", (h.memory_id,)).fetchone()
            if row is not None:
                out.append(Recalled(h.memory_id, row[0], h.score))
        return out

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def latencies(self, op: str) -> list[float]:
        return [r[0] for r in self.db.execute("SELECT seconds FROM calls WHERE op=?", (op,))]

    def close(self) -> None:
        if self._night:              # the program waits for a night in the background anyway; so it is counted
            wait_for = getattr(self.backend, "wait", None)
            wait_for and wait_for()
            self._count_night()
        self.db.close()
