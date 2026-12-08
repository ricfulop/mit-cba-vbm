"""Verified Block Models (VBM) core library and scaling benchmark."""

from vbm.cache import MemoCache
from vbm.compactor import CompactionReport, SleepCompactor
from vbm.dag import BlockDAG
from vbm.retriever import HybridRetriever, RetrievalHit
from vbm.schema import (
    Block,
    BlockDraft,
    Evidence,
    RetractReport,
    Status,
    Tier,
    compute_content_hash,
    make_block_id,
)
from vbm.store import CommitResult, Committer, SQLiteBlockStore

__all__ = [
    "Block",
    "BlockDAG",
    "BlockDraft",
    "CommitResult",
    "Committer",
    "CompactionReport",
    "Evidence",
    "HybridRetriever",
    "MemoCache",
    "RetractReport",
    "RetrievalHit",
    "SQLiteBlockStore",
    "SleepCompactor",
    "Status",
    "Tier",
    "compute_content_hash",
    "make_block_id",
]
