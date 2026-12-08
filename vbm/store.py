"""SQLite-backed content-addressed block library, dependency DAG, and committer."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vbm.cache import MemoCache
from vbm.dag import BlockDAG
from vbm.schema import (
    Block,
    BlockDraft,
    Evidence,
    NodeKey,
    Status,
    Tier,
    compute_content_hash,
    make_block_id,
)


@dataclass(frozen=True)
class CommitResult:
    """Outcome of Algorithm 6.3 VERIFY_AND_COMMIT."""

    accepted: bool
    block: Block | None
    is_duplicate: bool = False
    reason: str = ""
    feedback: str = ""


class SQLiteBlockStore:
    """Persistent SQLite metadata store paired with content-addressed artifact files."""

    def __init__(self, db_path: str | Path = ":memory:", artifact_dir: str | Path | None = None):
        self.db_path = str(db_path)
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.dag = BlockDAG()
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS blocks (
                id TEXT NOT NULL,
                version INTEGER NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                nl_claim TEXT NOT NULL,
                formal_statement TEXT,
                interface_json TEXT NOT NULL,
                artifact_uri TEXT NOT NULL,
                artifact_text TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                evidence_json TEXT NOT NULL,
                depends_on_json TEXT NOT NULL,
                provenance_json TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                status TEXT NOT NULL,
                usage_count INTEGER NOT NULL DEFAULT 0,
                tags_json TEXT NOT NULL,
                alignment_json TEXT,
                effective_tier INTEGER NOT NULL,
                created_at_step INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (id, version)
            );
            CREATE TABLE IF NOT EXISTS edges (
                dep_id TEXT NOT NULL,
                dep_version INTEGER NOT NULL,
                child_id TEXT NOT NULL,
                child_version INTEGER NOT NULL,
                PRIMARY KEY (dep_id, dep_version, child_id, child_version)
            );
            CREATE TABLE IF NOT EXISTS alt_proofs (
                block_id TEXT NOT NULL,
                block_version INTEGER NOT NULL,
                proof_idx INTEGER NOT NULL,
                deps_json TEXT NOT NULL,
                PRIMARY KEY (block_id, block_version, proof_idx)
            );
            CREATE TABLE IF NOT EXISTS aliases (
                alias_hash TEXT PRIMARY KEY,
                canonical_id TEXT NOT NULL,
                canonical_version INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS training_rows (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                episode_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                block_version INTEGER NOT NULL,
                excluded INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS usage_log (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                step INTEGER NOT NULL,
                block_id TEXT NOT NULL,
                block_version INTEGER NOT NULL,
                success INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()

    def _row_to_block(self, row: sqlite3.Row) -> Block:
        evidence = tuple(
            Evidence(
                tier=Tier(ev["tier"]),
                checker=ev["checker"],
                checker_version=ev["checker_version"],
                log_uri=ev["log_uri"],
                checked_at=ev["checked_at"],
                reproducible_cmd=ev["reproducible_cmd"],
                axioms_used=tuple(ev.get("axioms_used", [])),
            )
            for ev in json.loads(row["evidence_json"])
        )
        deps = tuple((d[0], int(d[1])) for d in json.loads(row["depends_on_json"]))
        return Block(
            id=row["id"],
            name=row["name"],
            version=int(row["version"]),
            kind=row["kind"],
            nl_claim=row["nl_claim"],
            formal_statement=row["formal_statement"],
            interface=json.loads(row["interface_json"]),
            artifact_uri=row["artifact_uri"],
            content_hash=row["content_hash"],
            evidence=evidence,
            depends_on=deps,
            provenance=json.loads(row["provenance_json"]),
            embedding=tuple(float(x) for x in json.loads(row["embedding_json"])),
            status=row["status"],
            usage_count=int(row["usage_count"]),
            tags=tuple(json.loads(row["tags_json"])),
            alignment_check=json.loads(row["alignment_json"]) if row["alignment_json"] else None,
            effective_tier=Tier(int(row["effective_tier"])),
        )

    def get_block(self, block_id: str, version: int | None = None) -> Block | None:
        cur = self.conn.cursor()
        if version is None:
            row = cur.execute(
                "SELECT * FROM blocks WHERE id = ? ORDER BY version DESC LIMIT 1", (block_id,)
            ).fetchone()
        else:
            row = cur.execute(
                "SELECT * FROM blocks WHERE id = ? AND version = ?", (block_id, version)
            ).fetchone()
        return self._row_to_block(row) if row is not None else None

    def get_by_hash(self, content_hash: str) -> Block | None:
        cur = self.conn.cursor()
        alias = cur.execute(
            "SELECT canonical_id, canonical_version FROM aliases WHERE alias_hash = ?",
            (content_hash,),
        ).fetchone()
        if alias is not None:
            return self.get_block(alias["canonical_id"], int(alias["canonical_version"]))
        row = cur.execute(
            "SELECT * FROM blocks WHERE content_hash = ?", (content_hash,)
        ).fetchone()
        if row is not None:
            return self._row_to_block(row)
        return None

    def list_blocks(self, active_only: bool = False) -> list[Block]:
        sql = "SELECT * FROM blocks" + (" WHERE status = 'active'" if active_only else "")
        rows = self.conn.execute(sql).fetchall()
        return [self._row_to_block(r) for r in rows]

    def set_status(self, node: NodeKey, status: Status) -> None:
        self.conn.execute(
            "UPDATE blocks SET status = ? WHERE id = ? AND version = ?",
            (status, node[0], node[1]),
        )
        if node in self.dag.graph:
            self.dag.graph.nodes[node]["status"] = status
        self.conn.commit()

    def get_alt_proofs(self, node: NodeKey) -> list[list[NodeKey]]:
        rows = self.conn.execute(
            "SELECT deps_json FROM alt_proofs WHERE block_id = ? AND block_version = ? ORDER BY proof_idx",
            (node[0], node[1]),
        ).fetchall()
        return [[(d[0], int(d[1])) for d in json.loads(r["deps_json"])] for r in rows]

    def update_active_deps(self, node: NodeKey, new_deps: list[NodeKey], new_eff: Tier) -> None:
        with self.conn:
            self.conn.execute(
                "DELETE FROM edges WHERE child_id = ? AND child_version = ?",
                (node[0], node[1]),
            )
            for dep in new_deps:
                self.conn.execute(
                    "INSERT INTO edges (dep_id, dep_version, child_id, child_version) VALUES (?, ?, ?, ?)",
                    (dep[0], dep[1], node[0], node[1]),
                )
            self.conn.execute(
                "UPDATE blocks SET depends_on_json = ?, effective_tier = ?, status = 'active' WHERE id = ? AND version = ?",
                (
                    json.dumps([[d[0], d[1]] for d in new_deps]),
                    int(new_eff),
                    node[0],
                    node[1],
                ),
            )

    def record_usage(self, step: int, node: NodeKey, success: bool = True) -> None:
        with self.conn:
            self.conn.execute(
                "UPDATE blocks SET usage_count = usage_count + 1 WHERE id = ? AND version = ?",
                (node[0], node[1]),
            )
            self.conn.execute(
                "INSERT INTO usage_log (step, block_id, block_version, success) VALUES (?, ?, ?, ?)",
                (step, node[0], node[1], 1 if success else 0),
            )

    def add_training_row(self, episode_id: str, node: NodeKey) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO training_rows (episode_id, block_id, block_version, excluded) VALUES (?, ?, ?, 0)",
                (episode_id, node[0], node[1]),
            )

    def exclude_training_rows(self, nodes: set[NodeKey] | list[NodeKey]) -> int:
        total = 0
        with self.conn:
            for bid, ver in nodes:
                cur = self.conn.execute(
                    "UPDATE training_rows SET excluded = 1 WHERE block_id = ? AND block_version = ? AND excluded = 0",
                    (bid, ver),
                )
                total += cur.rowcount
        return total

    def active_training_episode_count(self) -> int:
        row = self.conn.execute(
            "SELECT COUNT(DISTINCT episode_id) AS n FROM training_rows WHERE excluded = 0"
        ).fetchone()
        return int(row["n"]) if row else 0

    def register_alias(self, alias_hash: str, canonical: NodeKey) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR IGNORE INTO aliases (alias_hash, canonical_id, canonical_version) VALUES (?, ?, ?)",
                (alias_hash, canonical[0], canonical[1]),
            )

    def insert_block_atomic(
        self,
        block: Block,
        artifact_text: str,
        alt_proof_deps: list[list[NodeKey]] | None = None,
        created_at_step: int = 0,
    ) -> None:
        """Atomically insert block, edges, optional alt proofs, and DAG node."""
        if self.artifact_dir is not None:
            path = self.artifact_dir / f"{block.id}_v{block.version}.txt"
            path.write_text(artifact_text, encoding="utf-8")

        ev_json = json.dumps(
            [
                {
                    "tier": int(e.tier),
                    "checker": e.checker,
                    "checker_version": e.checker_version,
                    "log_uri": e.log_uri,
                    "checked_at": e.checked_at,
                    "reproducible_cmd": e.reproducible_cmd,
                    "axioms_used": list(e.axioms_used),
                }
                for e in block.evidence
            ]
        )
        eff = self.dag.add_node(
            block.key, own_tier=block.tier, deps=block.depends_on, status=block.status
        )
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO blocks (
                    id, version, name, kind, nl_claim, formal_statement, interface_json,
                    artifact_uri, artifact_text, content_hash, evidence_json, depends_on_json,
                    provenance_json, embedding_json, status, usage_count, tags_json,
                    alignment_json, effective_tier, created_at_step
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    block.id,
                    block.version,
                    block.name,
                    block.kind,
                    block.nl_claim,
                    block.formal_statement,
                    json.dumps(block.interface),
                    block.artifact_uri,
                    artifact_text,
                    block.content_hash,
                    ev_json,
                    json.dumps([[d[0], d[1]] for d in block.depends_on]),
                    json.dumps(block.provenance),
                    json.dumps(list(block.embedding)),
                    block.status,
                    block.usage_count,
                    json.dumps(list(block.tags)),
                    json.dumps(block.alignment_check) if block.alignment_check is not None else None,
                    int(eff),
                    created_at_step,
                ),
            )
            for dep_id, dep_ver in block.depends_on:
                self.conn.execute(
                    "INSERT INTO edges (dep_id, dep_version, child_id, child_version) VALUES (?, ?, ?, ?)",
                    (dep_id, dep_ver, block.id, block.version),
                )
            for idx, alt_deps in enumerate(alt_proof_deps or []):
                self.conn.execute(
                    "INSERT INTO alt_proofs (block_id, block_version, proof_idx, deps_json) VALUES (?, ?, ?, ?)",
                    (block.id, block.version, idx, json.dumps([[d[0], d[1]] for d in alt_deps])),
                )


class Committer:
    """Implements Algorithm 6.3: dependency check, tier verification, alignment, idempotency."""

    def __init__(self, store: SQLiteBlockStore, cache: MemoCache | None = None):
        self.store = store
        self.cache = cache

    def commit(
        self,
        draft: BlockDraft,
        verifiers: list[Any],
        alignment_guard: Any | None = None,
        step: int = 0,
        episode_id: str | None = None,
    ) -> CommitResult:
        """Verify `draft` across configured tier checkers and commit atomically."""
        dep_blocks: list[Block] = []
        for dep_id, dep_ver in draft.depends_on:
            dep_blk = self.store.get_block(dep_id, dep_ver)
            if dep_blk is None or dep_blk.status != "active":
                return CommitResult(
                    accepted=False,
                    block=None,
                    reason="stale_dependency",
                    feedback=f"Dependency {dep_id}@v{dep_ver} missing or not active",
                )
            dep_blocks.append(dep_blk)

        content_hash = compute_content_hash(
            draft.formal_statement, draft.artifact_text, draft.depends_on
        )
        existing = self.store.get_by_hash(content_hash)
        if existing is not None:
            return CommitResult(
                accepted=True,
                block=existing,
                is_duplicate=True,
                reason="idempotent_duplicate",
            )

        evidence: list[Evidence] = []
        last_feedback = "no verifier matched"
        for verifier in verifiers:
            ok, ev_or_msg = verifier.check(draft, dep_blocks)
            if ok:
                evidence.append(ev_or_msg)
                break
            last_feedback = str(ev_or_msg)

        if not evidence:
            return CommitResult(
                accepted=False,
                block=None,
                reason="verification_failed",
                feedback=last_feedback,
            )

        alignment_info: dict[str, Any] | None = None
        if alignment_guard is not None and draft.kind in ("theorem", "computation", "function"):
            aligned, alignment_info = alignment_guard.check(draft)
            if not aligned:
                return CommitResult(
                    accepted=False,
                    block=None,
                    reason="alignment_rejected",
                    feedback=json.dumps(alignment_info),
                )

        block_id = make_block_id(content_hash)
        own_tier = min(e.tier for e in evidence)
        eff_tier = Tier(
            max([int(own_tier)] + [int(b.effective_tier) for b in dep_blocks])
        )
        status: Status = "active" if eff_tier <= Tier.T4_CORROBORATED else "candidate"
        artifact_uri = (
            f"blobs/{block_id}_v{draft.version}.txt"
            if self.store.artifact_dir is None
            else str(self.store.artifact_dir / f"{block_id}_v{draft.version}.txt")
        )
        block = Block(
            id=block_id,
            name=draft.name,
            version=draft.version,
            kind=draft.kind,
            nl_claim=draft.nl_claim,
            formal_statement=draft.formal_statement,
            interface=draft.interface,
            artifact_uri=artifact_uri,
            content_hash=content_hash,
            evidence=tuple(evidence),
            depends_on=tuple(draft.depends_on),
            provenance=draft.provenance,
            embedding=tuple(draft.embedding),
            status=status,
            usage_count=0,
            tags=tuple(draft.tags),
            alignment_check=alignment_info,
            effective_tier=eff_tier,
        )
        self.store.insert_block_atomic(
            block,
            draft.artifact_text,
            alt_proof_deps=draft.alt_proof_deps,
            created_at_step=step,
        )
        if episode_id is not None:
            self.store.add_training_row(episode_id, block.key)
        return CommitResult(accepted=True, block=block, is_duplicate=False, reason="committed")
