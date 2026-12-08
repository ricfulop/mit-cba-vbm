"""Core data schema and content-addressing utilities for CLM blocks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Literal


class Tier(IntEnum):
    """Verification tier lattice (lower values denote stronger guarantees)."""

    T0_LEAN_KERNEL = 0
    T1_EXACT_NUMERIC = 1
    T2_CODE_TESTED = 2
    T3_PHYSICAL_CHECKED = 3
    T4_CORROBORATED = 4
    T5_UNVERIFIED = 5


Status = Literal["candidate", "active", "deprecated", "retracted", "suspect"]
BlockKind = Literal["theorem", "definition", "function", "computation", "constant", "procedure"]
NodeKey = tuple[str, int]


@dataclass(frozen=True)
class Evidence:
    """Reproducible verification record attached to a block."""

    tier: Tier
    checker: str
    checker_version: str
    log_uri: str
    checked_at: str
    reproducible_cmd: str
    axioms_used: tuple[str, ...] = ()


@dataclass(frozen=True)
class Block:
    """Immutable, content-addressed, dependency-tracked knowledge unit."""

    id: str
    name: str
    version: int
    kind: BlockKind
    nl_claim: str
    formal_statement: str | None
    interface: dict[str, Any]
    artifact_uri: str
    content_hash: str
    evidence: tuple[Evidence, ...]
    depends_on: tuple[NodeKey, ...]
    provenance: dict[str, Any]
    embedding: tuple[float, ...]
    status: Status = "active"
    usage_count: int = 0
    tags: tuple[str, ...] = ()
    alignment_check: dict[str, Any] | None = None
    effective_tier: Tier = Tier.T5_UNVERIFIED

    @property
    def tier(self) -> Tier:
        """Strongest (minimum) directly verified tier across evidence items."""
        if not self.evidence:
            return Tier.T5_UNVERIFIED
        return min(ev.tier for ev in self.evidence)

    @property
    def key(self) -> NodeKey:
        """Unique (block_id, version) DAG node identifier."""
        return (self.id, self.version)


@dataclass
class BlockDraft:
    """Uncommitted proposal emitted by the root model in the RLM REPL."""

    name: str
    kind: BlockKind
    nl_claim: str
    formal_statement: str | None
    interface: dict[str, Any]
    artifact_text: str
    depends_on: list[NodeKey] = field(default_factory=list)
    alt_proof_deps: list[list[NodeKey]] = field(default_factory=list)
    version: int = 1
    tags: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)
    spec: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetractReport:
    """Outcome summary of Algorithm 6.4 topological retraction cascade."""

    root_block_id: str
    reason: str
    retracted_nodes: tuple[NodeKey, ...]
    suspect_nodes: tuple[NodeKey, ...]
    survived_via_alt: tuple[NodeKey, ...]
    evicted_cache_entries: int
    excluded_training_rows: int

    @property
    def blast_radius(self) -> int:
        """Total nodes invalidated (retracted or marked suspect)."""
        return len(self.retracted_nodes) + len(self.suspect_nodes)


def compute_content_hash(
    formal_statement: str | None,
    artifact_text: str,
    depends_on: list[NodeKey] | tuple[NodeKey, ...],
) -> str:
    """Compute canonical SHA-256 over statement, artifact body, and dependency versions."""
    canonical_deps = sorted([bid, int(ver)] for bid, ver in depends_on)
    payload = json.dumps(
        {
            "formal_statement": formal_statement or "",
            "artifact": artifact_text,
            "depends_on": canonical_deps,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_block_id(content_hash: str) -> str:
    """Format canonical content-addressed block identifier."""
    return f"blk_{content_hash[:16]}"
