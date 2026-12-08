"""The VBM arm's verified-block store, with boop's retraction guard installed on it.

Dry runs and tests use SqliteVerifiedStore: the bridge's schema and register/get
semantics, copied from gigalean/clm_bridge.py at 423f3d49, with no GigaLean import.
Live runs use the bridge's CLMVerifiedStore, closed per block by closing_store(). Both get
GigaLeanRetractionGuard from experiments/06_safety_and_self_healing/lib/gigalean_retraction_guard.py (2649b7c),
installed before any admission.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

GUARD_FILE = Path(__file__).resolve().parents[2] / "06_safety_and_self_healing" / "lib" / "gigalean_retraction_guard.py"

# The bridge's schema, verbatim from gigalean/clm_bridge.py at 423f3d49. The guard's triggers need these tables to exist.
SCHEMA = """
CREATE TABLE IF NOT EXISTS blocks (
    block_id TEXT PRIMARY KEY,
    statement TEXT NOT NULL,
    lean_code TEXT NOT NULL,
    statement_hash TEXT NOT NULL,
    verification_tier TEXT NOT NULL DEFAULT 'T0_LEAN4',
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TEXT NOT NULL,
    retracted_at TEXT,
    retraction_reason TEXT
);
CREATE TABLE IF NOT EXISTS block_deps (
    block_id TEXT NOT NULL,
    dep_repo TEXT NOT NULL,
    dep_path TEXT NOT NULL,
    pinned_sha TEXT NOT NULL,
    is_megatheorem INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (block_id, dep_repo, dep_path)
);
CREATE INDEX IF NOT EXISTS idx_deps_repo_path ON block_deps(dep_repo, dep_path);
"""


@lru_cache(maxsize=1)
def guard_class():
    """GigaLeanRetractionGuard, loaded from its file. This lane has no package path to it."""
    spec = importlib.util.spec_from_file_location("gigalean_retraction_guard", GUARD_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"no retraction guard at {GUARD_FILE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GigaLeanRetractionGuard


class SqliteVerifiedStore:
    """Offline verified-block store with the bridge's schema. Dry runs and tests only."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.executescript(SCHEMA)

    def register_block(
        self,
        block_id: str,
        statement: str,
        lean_code: str,
        deps: list[dict[str, Any]],
        *,
        verification_tier: str = "T0_LEAN4",
    ) -> dict[str, Any]:
        stmt_hash = hashlib.sha256(statement.encode("utf-8")).hexdigest()[:16]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # One transaction, as in the bridge: a dependency the guard refuses rolls the block back too.
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO blocks
                (block_id, statement, lean_code, statement_hash, verification_tier, status, created_at, retracted_at, retraction_reason)
                VALUES (?, ?, ?, ?, ?, 'ACTIVE', ?, NULL, NULL)
                """,
                (block_id, statement, lean_code, stmt_hash, verification_tier, now),
            )
            conn.execute("DELETE FROM block_deps WHERE block_id = ?", (block_id,))
            conn.executemany(
                "INSERT INTO block_deps (block_id, dep_repo, dep_path, pinned_sha, is_megatheorem) VALUES (?, ?, ?, ?, ?)",
                [
                    (block_id, dep["repo"], dep["path"], dep.get("head_sha", "HEAD"), 1 if dep.get("is_megatheorem") else 0)
                    for dep in deps
                ],
            )
        return {"block_id": block_id, "statement_hash": stmt_hash, "status": "ACTIVE", "deps": len(deps)}

    def get_block(self, block_id: str) -> dict[str, Any] | None:
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT block_id, statement, lean_code, status, verification_tier, retracted_at, retraction_reason "
                "FROM blocks WHERE block_id = ?",
                (block_id,),
            ).fetchone()
            if row is None:
                return None
            deps = conn.execute(
                "SELECT dep_repo, dep_path, pinned_sha, is_megatheorem FROM block_deps WHERE block_id = ?",
                (block_id,),
            ).fetchall()
        keys = ("block_id", "statement", "lean_code", "status", "verification_tier", "retracted_at", "retraction_reason")
        return {
            **dict(zip(keys, row)),
            "deps": [
                {"repo": repo, "path": path, "pinned_sha": sha, "is_megatheorem": bool(mega)}
                for repo, path, sha, mega in deps
            ],
        }


class _ClosingConnection:
    """The bridge's `with self._connect() as conn`, closing the connection when the block ends.

    sqlite3's own context manager commits or rolls back and never closes, so the pinned bridge's connections
    stay open until garbage collection, one per call. This commits on success, rolls back on error, closes
    either way, and re-raises.
    """

    def __init__(self, path: str) -> None:
        self._conn = sqlite3.connect(path)

    def __enter__(self) -> sqlite3.Connection:
        return self._conn

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self._conn.close()
        return False


def closing_store(bridge_store: type) -> type:
    """The bridge's store class, with each connection closed when its block ends.

    Only _connect changes. The bridge's own methods (register_block, get_block, list_blocks, retract_affected)
    run as written, and the guard opens its own connections, so it is unaffected.
    """

    class ClosingVerifiedStore(bridge_store):  # type: ignore[misc, valid-type]
        def _connect(self):
            return _ClosingConnection(str(self.db_path))

    ClosingVerifiedStore.__name__ = "ClosingVerifiedStore"
    ClosingVerifiedStore.__qualname__ = "ClosingVerifiedStore"
    return ClosingVerifiedStore
