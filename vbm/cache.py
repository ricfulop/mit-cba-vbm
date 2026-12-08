"""Deterministic memoization cache restricted to verification tiers T0-T2."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from vbm.schema import NodeKey, Tier


def hash_inputs(*args: Any, **kwargs: Any) -> str:
    """Stable SHA-256 fingerprint for deterministic block call inputs."""
    payload = json.dumps({"args": args, "kwargs": kwargs}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


@dataclass
class MemoCache:
    """In-memory memoization table keyed by (block_id, version, input_hash)."""

    _entries: dict[tuple[str, int, str], Any] = field(default_factory=dict)
    _by_node: dict[NodeKey, set[tuple[str, int, str]]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    rejected_non_deterministic: int = 0
    saved_latency_s: float = 0.0
    saved_tokens: int = 0

    def get(self, block_id: str, version: int, input_hash: str) -> tuple[bool, Any]:
        """Look up cached deterministic output without risking stale non-T0..T2 reads."""
        key = (block_id, version, input_hash)
        if key in self._entries:
            self.hits += 1
            entry = self._entries[key]
            self.saved_latency_s += entry["latency_s"]
            self.saved_tokens += entry["tokens"]
            return True, entry["value"]
        self.misses += 1
        return False, None

    def put(
        self,
        block_id: str,
        version: int,
        input_hash: str,
        eff_tier: Tier,
        value: Any,
        latency_s: float = 0.0,
        tokens: int = 0,
    ) -> bool:
        """Store result only when effective tier is deterministic (T0, T1, or T2)."""
        if eff_tier > Tier.T2_CODE_TESTED:
            self.rejected_non_deterministic += 1
            return False
        key = (block_id, version, input_hash)
        self._entries[key] = {"value": value, "latency_s": latency_s, "tokens": tokens}
        self._by_node.setdefault((block_id, version), set()).add(key)
        return True

    def evict_nodes(self, nodes: set[NodeKey] | list[NodeKey]) -> int:
        """Evict all cached outputs for retracted or suspect DAG nodes."""
        removed = 0
        for node in nodes:
            keys = self._by_node.pop(node, set())
            for key in keys:
                if key in self._entries:
                    del self._entries[key]
                    removed += 1
        self.evictions += removed
        return removed

    @property
    def hit_rate(self) -> float:
        """Observed cache hit fraction across all queries."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
