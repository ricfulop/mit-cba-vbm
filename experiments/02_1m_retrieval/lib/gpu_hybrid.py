"""Batch-one dense shortlisting, sparse rank fusion, and candidate reranking."""

from __future__ import annotations

from typing import Callable, NamedTuple

import torch


class HybridResult(NamedTuple):
    dense_ids: torch.Tensor
    fused_ids: torch.Tensor
    fused_scores: torch.Tensor
    top_ids: torch.Tensor


# Receives the query, fused candidate vectors, FP32 dot products, and RRF scores.
# Returns one final score per fused candidate.
VectorScorer = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def shortlist_rescore(index, reduced, query, shortlist=512, pool=128):
    """Retrieve by FP16 dot product and rescore the shortlist in FP32."""
    coarse = torch.mm(reduced, query.half().unsqueeze(1)).flatten()
    shortlist_ids = coarse.topk(shortlist, sorted=False).indices
    rescored = torch.mv(index[shortlist_ids], query)
    return shortlist_ids[rescored.topk(pool).indices]


def _rank_by_score(ids, scores, count):
    # Stable ID order supplies a deterministic tie break for fusion and reranking.
    by_id = ids.argsort(stable=True)
    by_score = scores[by_id].argsort(descending=True, stable=True)
    return by_id[by_score[:count]]


def _fuse(dense_ids, sparse_ids, dense_weights, sparse_weights):
    matches = dense_ids[:, None] == sparse_ids[None, :]
    dense_scores = dense_weights + (matches * sparse_weights).sum(dim=1)
    sparse_kept = (sparse_ids >= 0) & ~matches.any(dim=0)
    sparse_only = sparse_weights.masked_fill(~sparse_kept, -torch.inf)
    ids = torch.cat((dense_ids, sparse_ids))
    scores = torch.cat((dense_scores, sparse_only))
    top = _rank_by_score(ids, scores, dense_ids.numel())
    return ids[top], scores[top]


class HybridPostEncode:
    """Fuse ranked sparse IDs already produced by the caller with dense search.

    The index is a contiguous FP32 tensor whose row position is the corpus ID.
    The sparse input contains unique valid corpus IDs in rank order, padded at
    the end with -1. Graph mode accepts only same-device inputs. Create a
    capture per serving stream, and copy results before another replay if
    retaining them.
    """

    @torch.inference_mode()
    def __init__(
        self,
        index: torch.Tensor,
        *,
        shortlist: int = 512,
        pool: int = 128,
        sparse_count: int = 128,
        k: int = 8,
        rrf_k: int = 60,
        sparse_weight: float = 1.0,
        reranker: VectorScorer | None = None,
    ) -> None:
        if index.ndim != 2 or index.dtype != torch.float32 or not index.is_contiguous():
            raise ValueError("index must be a contiguous two-dimensional FP32 tensor")
        if not 1 <= k <= pool <= shortlist <= index.shape[0] or sparse_count < 1:
            raise ValueError("require 1 <= k <= pool <= shortlist <= index size and a nonempty sparse input")
        if rrf_k < 0 or sparse_weight <= 0:
            raise ValueError("rrf_k must be nonnegative and sparse_weight must be positive")
        self.index = index
        self.reduced = index.half()
        self.shortlist = shortlist
        self.pool = pool
        self.sparse_count = sparse_count
        self.k = k
        self.reranker = reranker
        dense_ranks = torch.arange(1, pool + 1, device=index.device, dtype=torch.float32)
        sparse_ranks = torch.arange(1, sparse_count + 1, device=index.device, dtype=torch.float32)
        self.dense_weights = (rrf_k + dense_ranks).reciprocal()
        self.sparse_weights = (rrf_k + sparse_ranks).reciprocal() * sparse_weight

    def _check_inputs(self, query, sparse_ids):
        if query.shape != self.index.shape[1:] or query.dtype != torch.float32:
            raise ValueError("query must be a one-dimensional FP32 vector aligned to the index")
        if sparse_ids.shape != (self.sparse_count,) or sparse_ids.dtype != torch.long:
            raise ValueError("sparse_ids must be a fixed-length one-dimensional int64 tensor")
        if query.device != self.index.device or sparse_ids.device != self.index.device:
            raise ValueError("query and sparse_ids must share the index device")

    def _search(self, query, sparse_ids):
        dense_ids = shortlist_rescore(self.index, self.reduced, query, self.shortlist, self.pool)
        fused_ids, fused_scores = _fuse(dense_ids, sparse_ids, self.dense_weights, self.sparse_weights)
        if self.reranker is None:
            top_ids = fused_ids[:self.k]
        else:
            candidates = self.index[fused_ids]
            scores = self.reranker(query, candidates, torch.mv(candidates, query), fused_scores)
            top_ids = fused_ids[_rank_by_score(fused_ids, scores, self.k)]
        return HybridResult(dense_ids, fused_ids, fused_scores, top_ids)

    @torch.inference_mode()
    def __call__(self, query, sparse_ids) -> HybridResult:
        self._check_inputs(query, sparse_ids)
        return self._search(query, sparse_ids)

    def capture(self) -> CapturedHybridSearch:
        return CapturedHybridSearch(self)


class CapturedHybridSearch:
    """CUDA replay of the same search, fusion, and optional reranking work."""

    # Replay writes the static buffers even when callers leave inference mode.
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, search: HybridPostEncode) -> None:
        if search.index.device.type != "cuda":
            raise ValueError("CUDA graph capture requires a CUDA index")
        self.search = search
        device = search.index.device
        self.query = torch.zeros_like(search.index[0])
        self.sparse_ids = torch.full((search.sparse_count,), -1, device=device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(device):
            current = torch.cuda.current_stream(device)
            side = torch.cuda.Stream(device=device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    search._search(self.query, self.sparse_ids)
            current.wait_stream(side)
            with torch.cuda.graph(self.graph, stream=side):
                self.output = search._search(self.query, self.sparse_ids)

    @torch.no_grad()
    def __call__(self, query, sparse_ids) -> HybridResult:
        self.search._check_inputs(query, sparse_ids)
        self.query.copy_(query)
        self.sparse_ids.copy_(sparse_ids)
        self.graph.replay()
        return self.output
