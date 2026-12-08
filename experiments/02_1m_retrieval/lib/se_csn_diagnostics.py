"""Aligned source counts and target coverage for SE+CSN shortlist cutoffs."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib

import numpy as np


class CandidateCutoffDiagnostics:
    """Record candidate IDs after timing, in the frozen test-query order.

    Each cutoff accepts corpus row IDs and optional -1 padding. Supply hit8
    when the cutoff is the actual input to a top-8 ranker. The output retains
    query order, so separate cutoff reports can be paired by row.
    """

    def __init__(self, corpus_is_csn: np.ndarray, targets: Sequence[int]) -> None:
        self._corpus_is_csn = np.asarray(corpus_is_csn, dtype=np.bool_)
        self._targets = np.asarray(targets, dtype=np.intp)
        if self._corpus_is_csn.ndim != 1 or self._targets.ndim != 1 or not self._targets.size:
            raise ValueError("expected one-dimensional corpus sources and nonempty targets")
        if np.any(self._targets < 0) or np.any(self._targets >= self._corpus_is_csn.size):
            raise ValueError("target lies outside the frozen corpus")
        self._rows: dict[str, list[tuple[bool, int, int]]] = {}

    def record(
        self, cutoff: str, query_index: int, candidate_ids: Sequence[int], *, hit8: bool = False,
    ) -> None:
        rows = self._rows.setdefault(cutoff, [])
        if query_index != len(rows) or query_index >= self._targets.size:
            raise ValueError(f"{cutoff}: expected aligned query row {len(rows)}, got {query_index}")

        ids = np.asarray(candidate_ids, dtype=np.intp)
        if ids.ndim != 1 or np.any(ids < -1) or np.any(ids >= self._corpus_is_csn.size):
            raise ValueError(f"{cutoff}: invalid corpus row ID for query {query_index}")
        ids = ids[ids != -1]
        if np.unique(ids).size != ids.size:
            raise ValueError(f"{cutoff}: repeated candidate ID for query {query_index}")
        hit = bool(np.any(ids == self._targets[query_index]))
        if hit8 and not hit:
            raise ValueError(f"{cutoff}: top-8 target absent from candidates for query {query_index}")
        csn = int(np.count_nonzero(self._corpus_is_csn[ids]))
        rows.append((hit, ids.size - csn, csn))

    def summary(self) -> dict:
        cutoffs = {}
        for name, rows in self._rows.items():
            if len(rows) != self._targets.size:
                raise ValueError(f"{name}: recorded {len(rows)} of {self._targets.size} queries")
            counts = [[se, csn] for _, se, csn in rows]
            sizes = [sum(row) for row in counts]
            cutoffs[name] = {
                "hits_target_bitmask": "".join("1" if hit else "0" for hit, _, _ in rows),
                "target_recall": sum(hit for hit, _, _ in rows) / len(rows),
                "pool_size_min": min(sizes),
                "pool_size_max": max(sizes),
                "per_query_source_counts": counts,
            }
        return {
            "ordered_corpus_is_csn_sha256": hashlib.sha256(self._corpus_is_csn.tobytes()).hexdigest(),
            "source_columns": ["stackexchange", "codesearchnet"],
            "cutoffs": cutoffs,
        }
