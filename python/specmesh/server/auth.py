"""API keys and rate limits.

Keys are random ``sm-...`` strings; only their SHA-256 is stored (SQLite by default, so a
single file is the whole control-plane database for small deployments). Rate limiting is a
per-key token bucket on requests per minute.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass


@dataclass
class KeyInfo:
    name: str
    rpm: int


class KeyStore:
    def __init__(self, path: str = "specmesh.db") -> None:
        self.path = path
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        # a key database mounted read-only (a Kubernetes Secret) already has its table
        have = self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='api_keys'"
        ).fetchone()
        if not have:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS api_keys ("
                " hash TEXT PRIMARY KEY, name TEXT NOT NULL, rpm INTEGER NOT NULL,"
                " created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)"
            )
            self._db.commit()
        self._buckets: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _hash(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def create(self, name: str, rpm: int = 600) -> str:
        if rpm < 1:
            raise ValueError("rpm must be at least 1")
        key = "sm-" + secrets.token_urlsafe(32)
        with self._lock:
            self._db.execute(
                "INSERT INTO api_keys(hash, name, rpm, created) VALUES (?,?,?,?)",
                (self._hash(key), name, rpm, time.time()),
            )
            self._db.commit()
        return key

    def revoke(self, name: str) -> int:
        with self._lock:
            cur = self._db.execute(
                "UPDATE api_keys SET revoked=1 WHERE name=? AND revoked=0", (name,)
            )
            self._db.commit()
            return cur.rowcount

    def list(self) -> list[tuple[str, int, float, bool]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT name, rpm, created, revoked FROM api_keys ORDER BY created"
            ).fetchall()
        return [(r[0], r[1], r[2], bool(r[3])) for r in rows]

    def check(self, key: str | None) -> KeyInfo | None:
        if not key:
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT name, rpm FROM api_keys WHERE hash=? AND revoked=0", (self._hash(key),)
            ).fetchone()
        return KeyInfo(row[0], row[1]) if row else None

    def allow(self, info: KeyInfo) -> bool:
        """Token bucket: ``rpm`` requests per minute with bursts up to ``rpm``."""
        now = time.monotonic()
        tokens, last = self._buckets.get(info.name, (float(info.rpm), now))
        tokens = min(float(info.rpm), tokens + (now - last) * info.rpm / 60.0)
        if tokens < 1.0:
            self._buckets[info.name] = (tokens, now)
            return False
        self._buckets[info.name] = (tokens - 1.0, now)
        return True
