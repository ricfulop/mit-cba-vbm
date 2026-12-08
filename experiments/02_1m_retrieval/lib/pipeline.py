"""Zero-leakage Lane A retrieval and unsupervised compaction pipeline.

Pure function of observable record fields (`id`, `text`, `embedding`, `meta`) and query
fields (`id`, `text`, `embedding`). Never accesses synthetic label keys and breaks all
ties deterministically by canonical `record["id"]` (strictly insertion-order invariant).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from clm.applicability import NonOracleApplicabilityClassifier, build_corpus_idf, extract_pair_features
from clm.compactor import SleepCompactor


def _safe_norm_matrix(rows: Sequence[Sequence[float]]) -> np.ndarray:
    mat = np.asarray(rows, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return np.ascontiguousarray(mat / np.where(norms > 0.0, norms, 1.0), dtype=np.float32)


def run_pipeline(
    records: Sequence[dict[str, Any]],
    queries: Sequence[dict[str, Any]],
    *,
    verify: Callable[[str, str], bool],
    k: int = 8,
    cosine_threshold: float = 0.94,
    max_per_cluster: int = 8,
    classifier: NonOracleApplicabilityClassifier | None = None,
    rerank_pool: int = 64,
) -> dict[str, Any]:
    """Run signature-free unsupervised compaction + neural retrieval with strict order invariance.

    Args:
        records: Sequence of dicts containing observable fields `id`, `text`, `embedding`, `meta`.
        queries: Sequence of dicts containing observable fields `id`, `text`, `embedding`.
        verify: Label-blind outcome verification callback `verify(query_id, record_id) -> bool`.
        k: Number of top hits returned per query.
        cosine_threshold: Cosine merge threshold for unsupervised connected-component compaction.
        max_per_cluster: Maximum retained representatives per discovered cosine component.
        classifier: Optional offline-trained `NonOracleApplicabilityClassifier` (never trained here).
        rerank_pool: Candidate pool size passed to the optional offline applicability classifier.
    """
    if not records:
        return {"topk": {q["id"]: [] for q in queries}, "survivors": []}

    # Canonical order by record id guarantees strict invariance to record arrival order.
    ordered_records = sorted(records, key=lambda rec: str(rec["id"]))
    rec_ids = [str(r["id"]) for r in ordered_records]
    rec_texts = [str(r["text"]) for r in ordered_records]
    embs = _safe_norm_matrix([r["embedding"] for r in ordered_records])

    # Extract only observable scalar metadata with neutral defaults.
    eff_tiers = np.fromiter(
        (int(r.get("meta", {}).get("tier", 2)) for r in ordered_records),
        dtype=np.int32,
        count=len(ordered_records),
    )
    usage_counts = np.fromiter(
        (int(r.get("meta", {}).get("usage", 0)) for r in ordered_records),
        dtype=np.int32,
        count=len(ordered_records),
    )

    compactor = SleepCompactor(cosine_threshold=cosine_threshold, max_cluster_size=max_per_cluster)
    kept_idx, proto_embs = compactor.compact_unsupervised_embeddings(
        embeddings=embs,
        eff_tiers=eff_tiers,
        usage_counts=usage_counts,
        content_hashes=rec_ids,
        method="connected_components",
        cosine_threshold=cosine_threshold,
        max_per_cluster=max_per_cluster,
        proto_shrink=0.0,
        seed=0,
        return_prototypes=True,
    )

    survivor_ids = [rec_ids[int(i)] for i in kept_idx.tolist()]
    survivor_texts = [rec_texts[int(i)] for i in kept_idx.tolist()]
    surv_mat = np.ascontiguousarray(proto_embs, dtype=np.float32)

    idf_map = build_corpus_idf(survivor_texts) if classifier is not None else None
    n_surv = len(survivor_ids)
    k_eff = min(k, n_surv)
    pool_m = min(max(k_eff, rerank_pool), n_surv)

    # Sort queries canonically by query id so execution order never affects outputs.
    ordered_queries = sorted(queries, key=lambda q: str(q["id"]))
    topk: dict[str, list[str]] = {}
    for q in ordered_queries:
        qid = str(q["id"])
        q_vec = np.asarray(q["embedding"], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0.0:
            q_vec = q_vec / q_norm
        cos_scores = surv_mat @ q_vec

        if classifier is not None and n_surv > 0:
            # Deterministic candidate pool selection breaking cosine ties by record id
            cand_order = sorted(
                range(n_surv),
                key=lambda pos: (-round(float(cos_scores[pos]), 7), survivor_ids[pos]),
            )[:pool_m]
            cand_embs = surv_mat[cand_order]
            cand_txts = [survivor_texts[pos] for pos in cand_order]
            feats = extract_pair_features(q_vec, cand_embs, str(q["text"]), cand_txts, idf_map=idf_map)
            rerank_scores = classifier.score_features(feats)
            ranked_local = sorted(
                range(len(cand_order)),
                key=lambda j: (-round(float(rerank_scores[j]), 7), survivor_ids[cand_order[j]]),
            )[:k_eff]
            chosen = [survivor_ids[cand_order[j]] for j in ranked_local]
        else:
            ranked_pos = sorted(
                range(n_surv),
                key=lambda pos: (-round(float(cos_scores[pos]), 7), survivor_ids[pos]),
            )[:k_eff]
            chosen = [survivor_ids[pos] for pos in ranked_pos]

        # Invoke label-blind verifier on retrieved candidates (stateless across queries)
        for rid in chosen:
            verify(qid, rid)
        topk[qid] = chosen

    return {"topk": topk, "survivors": sorted(survivor_ids)}
