"""Hybrid dense + Okapi BM25 + exact signature + 1-hop DAG retriever."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from clm.schema import Block, NodeKey, Tier

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/underscore tokenizer for block names and claims."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievalHit:
    """Ranked candidate returned as an interface summary (never full implementation body)."""

    key: NodeKey
    name: str
    signature: str
    nl_claim: str
    effective_tier: Tier
    score: float
    cosine: float
    bm25: float
    type_match: float
    is_one_hop_dep: bool = False
    is_distractor: bool = False


class HybridRetriever:
    """Implements Algorithm 6.2 with vectorized cosine, inverted-index BM25, and signature match."""

    def __init__(
        self,
        alpha: float = 0.50,
        beta: float = 0.25,
        gamma: float = 0.20,
        delta: float = 0.04,
        eps: float = 0.03,
        use_applicability_filter: bool = False,
        applicability_precision: float = 0.88,
        applicability_recall: float = 0.94,
    ):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.eps = eps
        self.use_applicability_filter = use_applicability_filter
        self.applicability_precision = applicability_precision
        self.applicability_recall = applicability_recall

        self.keys: list[NodeKey] = []
        self.key_to_idx: dict[NodeKey, int] = {}
        self.names: list[str] = []
        self.claims: list[str] = []
        self.signatures: list[str] = []
        self.eff_tiers: list[int] = []
        self.active: list[bool] = []
        self.usage_counts: list[int] = []
        self.deps: list[tuple[NodeKey, ...]] = []
        self.is_distractor: list[bool] = []

        self._emb_chunks: list[np.ndarray] = []
        self._emb_matrix: np.ndarray | None = None

        self._postings: dict[str, dict[int, int]] = defaultdict(dict)
        self._doc_lens: list[int] = []
        self._total_doc_len: int = 0
        self._sig_index: dict[str, list[int]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self.keys)

    def add_block(self, block: Block, is_distractor: bool = False) -> None:
        """Index one block and mark matrix dirty for lazy contiguous stack."""
        if block.key in self.key_to_idx:
            idx = self.key_to_idx[block.key]
            self.active[idx] = block.status == "active"
            self.usage_counts[idx] = block.usage_count
            self.eff_tiers[idx] = int(block.effective_tier)
            return

        idx = len(self.keys)
        self.key_to_idx[block.key] = idx
        self.keys.append(block.key)
        self.names.append(block.name)
        self.claims.append(block.nl_claim)
        sig = block.formal_statement or ""
        self.signatures.append(sig)
        self.eff_tiers.append(int(block.effective_tier))
        self.active.append(block.status == "active")
        self.usage_counts.append(block.usage_count)
        self.deps.append(block.depends_on)
        self.is_distractor.append(is_distractor)

        vec = np.asarray(block.embedding, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        self._emb_chunks.append(vec)

        tokens = tokenize(f"{block.name} {block.nl_claim} {sig}")
        counts = Counter(tokens)
        for tok, tf in counts.items():
            self._postings[tok][idx] = tf
        self._doc_lens.append(len(tokens))
        self._total_doc_len += len(tokens)
        if sig:
            self._sig_index[sig].append(idx)

    def add_bulk_arrays(
        self,
        keys: list[NodeKey],
        names: list[str],
        claims: list[str],
        signatures: list[str],
        embeddings: np.ndarray,
        eff_tiers: np.ndarray,
        usage_counts: np.ndarray,
        is_distractor: np.ndarray,
    ) -> None:
        """Fast batch indexing for N up to 10^5+ blocks."""
        n_new = len(keys)
        start = len(self.keys)
        emb = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        emb = emb / norms

        self.keys.extend(keys)
        self.names.extend(names)
        self.claims.extend(claims)
        self.signatures.extend(signatures)
        self.eff_tiers.extend(eff_tiers.astype(int).tolist())
        self.active.extend([True] * n_new)
        self.usage_counts.extend(usage_counts.astype(int).tolist())
        self.deps.extend([() for _ in range(n_new)])
        self.is_distractor.extend(is_distractor.astype(bool).tolist())

        for offset in range(n_new):
            idx = start + offset
            self.key_to_idx[keys[offset]] = idx
            sig = signatures[offset]
            if sig:
                self._sig_index[sig].append(idx)
            toks = tokenize(f"{names[offset]} {claims[offset]}")
            counts = Counter(toks)
            for tok, tf in counts.items():
                self._postings[tok][idx] = tf
            self._doc_lens.append(len(toks))
            self._total_doc_len += len(toks)

        if self._emb_matrix is not None and not self._emb_chunks:
            self._emb_matrix = np.vstack([self._emb_matrix, emb])
        else:
            existing = self._get_matrix()
            self._emb_matrix = emb if existing is None else np.vstack([existing, emb])
            self._emb_chunks = []

    def set_status(self, key: NodeKey, is_active: bool) -> None:
        idx = self.key_to_idx.get(key)
        if idx is not None:
            self.active[idx] = is_active

    def increment_usage(self, key: NodeKey) -> None:
        idx = self.key_to_idx.get(key)
        if idx is not None:
            self.usage_counts[idx] += 1

    def _get_matrix(self) -> np.ndarray | None:
        if self._emb_chunks:
            new_rows = np.vstack(self._emb_chunks)
            self._emb_matrix = (
                new_rows if self._emb_matrix is None else np.vstack([self._emb_matrix, new_rows])
            )
            self._emb_chunks = []
        return self._emb_matrix

    def _bm25_scores(self, query_tokens: list[str], top_m: int) -> dict[int, float]:
        n_docs = len(self.keys)
        if n_docs == 0 or not query_tokens:
            return {}
        avgdl = max(1.0, self._total_doc_len / n_docs)
        k1, b = 1.5, 0.75
        scores: dict[int, float] = defaultdict(float)
        for tok in set(query_tokens):
            postings = self._postings.get(tok)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf in postings.items():
                if not self.active[idx]:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[idx] += idf * (tf * (k1 + 1.0)) / denom
        if not scores:
            return {}
        top_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_m]
        max_score = top_items[0][1] if top_items and top_items[0][1] > 0 else 1.0
        return {idx: val / max_score for idx, val in top_items}

    def retrieve(
        self,
        query_text: str,
        query_embedding: Iterable[float],
        query_signature: str | None = None,
        k: int = 8,
        tier_min: Tier = Tier.T4_CORROBORATED,
        rng: np.random.Generator | None = None,
    ) -> list[RetrievalHit]:
        """Execute Algorithm 6.2 hybrid retrieval with optional applicability filter."""
        matrix = self._get_matrix()
        n_docs = len(self.keys)
        if matrix is None or n_docs == 0:
            return []

        q_vec = np.asarray(list(query_embedding), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm

        pool_sz = min(n_docs, 4 * k)
        cos_all = matrix @ q_vec
        if n_docs > pool_sz:
            ann_idx = np.argpartition(cos_all, -pool_sz)[-pool_sz:]
        else:
            ann_idx = np.arange(n_docs)

        bm25_map = self._bm25_scores(tokenize(query_text), pool_sz)
        sig_idx = self._sig_index.get(query_signature, []) if query_signature else []

        candidates = set(int(i) for i in ann_idx) | set(bm25_map.keys()) | set(sig_idx[:pool_sz])
        filtered = [
            idx
            for idx in candidates
            if self.active[idx] and self.eff_tiers[idx] <= int(tier_min)
        ]

        scored: list[tuple[float, int, float, float, float]] = []
        for idx in filtered:
            cos_val = float(cos_all[idx])
            bm25_val = float(bm25_map.get(idx, 0.0))
            tmatch = 1.0 if (query_signature and self.signatures[idx] == query_signature) else 0.0
            if self.use_applicability_filter and self.is_distractor[idx]:
                # Applicability filter drops confidently inapplicable near-miss distractors.
                if rng is None or rng.random() < self.applicability_precision:
                    continue
            u_term = math.log1p(self.usage_counts[idx])
            score = (
                self.alpha * cos_val
                + self.beta * bm25_val
                + self.gamma * tmatch
                + self.delta * u_term
                - self.eps * self.eff_tiers[idx]
            )
            scored.append((score, idx, cos_val, bm25_val, tmatch))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_primary = scored[:k]
        selected_indices = {item[1] for item in top_primary}

        hits = [
            RetrievalHit(
                key=self.keys[idx],
                name=self.names[idx],
                signature=self.signatures[idx],
                nl_claim=self.claims[idx],
                effective_tier=Tier(self.eff_tiers[idx]),
                score=sc,
                cosine=c_val,
                bm25=b_val,
                type_match=tm,
                is_one_hop_dep=False,
                is_distractor=self.is_distractor[idx],
            )
            for sc, idx, c_val, b_val, tm in top_primary
        ]

        # 1-hop DAG dependency expansion of the top-k hits.
        for _, idx, _, _, _ in top_primary:
            for dep_key in self.deps[idx]:
                dep_idx = self.key_to_idx.get(dep_key)
                if (
                    dep_idx is not None
                    and dep_idx not in selected_indices
                    and self.active[dep_idx]
                    and self.eff_tiers[dep_idx] <= int(tier_min)
                ):
                    selected_indices.add(dep_idx)
                    hits.append(
                        RetrievalHit(
                            key=self.keys[dep_idx],
                            name=self.names[dep_idx],
                            signature=self.signatures[dep_idx],
                            nl_claim=self.claims[dep_idx],
                            effective_tier=Tier(self.eff_tiers[dep_idx]),
                            score=0.0,
                            cosine=float(cos_all[dep_idx]),
                            bm25=0.0,
                            type_match=0.0,
                            is_one_hop_dep=True,
                            is_distractor=self.is_distractor[dep_idx],
                        )
                    )
        return hits
