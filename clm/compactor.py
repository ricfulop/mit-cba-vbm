"""Sleep-phase semantic clustering, duplicate compaction, and library pruning."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from clm.retriever import HybridRetriever
from clm.schema import NodeKey
from clm.store import SQLiteBlockStore


@dataclass(frozen=True)
class CompactionReport:
    """Summary of one sleep compaction pass over active blocks."""

    before_active: int
    after_active: int
    merged_duplicates: int
    pruned_unused: int
    canonical_map: dict[NodeKey, NodeKey]


class SleepCompactor:
    """DreamProver/LILO-style sleep consolidation over the persistent block library."""

    def __init__(self, cosine_threshold: float = 0.90, min_age_for_prune: int = 40):
        self.cosine_threshold = cosine_threshold
        self.min_age_for_prune = min_age_for_prune

    def compact(
        self,
        store: SQLiteBlockStore,
        retriever: HybridRetriever | None = None,
        current_step: int = 0,
    ) -> CompactionReport:
        """Cluster near-duplicate blocks by signature + embedding, keeping highest-tier canon."""
        blocks = store.list_blocks(active_only=True)
        before_active = len(blocks)
        if before_active <= 1:
            return CompactionReport(before_active, before_active, 0, 0, {})

        by_sig: dict[str, list[int]] = defaultdict(list)
        for idx, blk in enumerate(blocks):
            by_sig[blk.formal_statement or blk.kind].append(idx)

        merged = 0
        pruned = 0
        canonical_map: dict[NodeKey, NodeKey] = {}
        deprecated_keys: set[NodeKey] = set()

        for _sig, idxs in by_sig.items():
            if len(idxs) < 2:
                continue
            # Sort strongest tier first, then highest usage, then oldest version.
            ordered = sorted(
                idxs,
                key=lambda i: (int(blocks[i].effective_tier), -blocks[i].usage_count, blocks[i].version),
            )
            kept: list[int] = []
            for cand_i in ordered:
                cand = blocks[cand_i]
                cand_vec = np.asarray(cand.embedding, dtype=np.float32)
                c_norm = float(np.linalg.norm(cand_vec))
                if c_norm > 0:
                    cand_vec = cand_vec / c_norm

                matched_canon: int | None = None
                for k_i in kept:
                    k_blk = blocks[k_i]
                    k_vec = np.asarray(k_blk.embedding, dtype=np.float32)
                    k_norm = float(np.linalg.norm(k_vec))
                    if k_norm > 0 and c_norm > 0:
                        cos = float(np.dot(cand_vec, k_vec / k_norm))
                    else:
                        cos = 1.0 if cand.nl_claim == k_blk.nl_claim else 0.0
                    if cos >= self.cosine_threshold:
                        matched_canon = k_i
                        break

                if matched_canon is not None:
                    canon_blk = blocks[matched_canon]
                    store.set_status(cand.key, "deprecated")
                    store.register_alias(cand.content_hash, canon_blk.key)
                    if retriever is not None:
                        retriever.set_status(cand.key, False)
                    canonical_map[cand.key] = canon_blk.key
                    deprecated_keys.add(cand.key)
                    merged += 1
                else:
                    kept.append(cand_i)

        # Prune stale unused blocks that are old enough and have no active downstream dependants.
        for blk in blocks:
            if blk.key in deprecated_keys:
                continue
            age = current_step - int(blk.provenance.get("step", current_step))
            has_dependants = (
                blk.key in store.dag.graph and store.dag.graph.out_degree(blk.key) > 0
            )
            if (
                age >= self.min_age_for_prune
                and blk.usage_count == 0
                and not has_dependants
                and int(blk.effective_tier) >= 3
            ):
                store.set_status(blk.key, "deprecated")
                if retriever is not None:
                    retriever.set_status(blk.key, False)
                pruned += 1

        after_active = len(store.list_blocks(active_only=True))
        return CompactionReport(
            before_active=before_active,
            after_active=after_active,
            merged_duplicates=merged,
            pruned_unused=pruned,
            canonical_map=canonical_map,
        )
