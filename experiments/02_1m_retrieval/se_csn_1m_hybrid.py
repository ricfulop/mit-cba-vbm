"""Phase 3 Lane 2 (SE+CSN 1M): Component-Disjoint 2-Stage Contrastive BGE-small +
Sub-Millisecond Exact GPU BM25 Hybrid + OOD Natural-Pool Vector-Interaction Reranker +
CUDA-Graph FP16 Batch-1 End-to-End (<5ms) Evaluation.

Strict zero-leakage & audit compliance:
- Full Union-Find connected-component isolation over StackExchange duplicates:
  1. test_comp (1,000 components -> 5 seeds x 200 queries, targets in 1M eval index)
  2. val_comp (500 components -> val-only hyperparameter tuning for fusion & reranker blend)
  3. rerank_train_comp (2,500 components -> OOD natural-pool reranker training, unseen by bi-encoder)
  4. bienc_train_comp (35,000 components -> 2-stage MNR fine-tuning; ZERO nodes in 1M eval index)
  5. eval_bg_comp (all remaining SE components -> unseen SE background in 1M eval index)
  + CodeSearchNet background to reach exact N = 1,000,000 unique texts.
- Explicit test-target & test-component negative masking (verified_zero_test_neg_overlap=True).
- Natural-pool-only reranker training (force_appended_outliers=0, asserted).
- Paired per-query hit bitmasks + exact two-sided McNemar p-values + 5-seed Student-t 95% CIs (df=4).
- Separate reporting of pre-embedded vs true end-to-end batch-1 (raw string -> top-8 CPU IDs) p95.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import orx_run as orx
except Exception:
    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx


_TOKEN_RE = re.compile(r"[a-z0-9_+#]+")
_STOPWORDS = frozenset(
    {
        "the", "to", "in", "of", "is", "for", "and", "or", "how", "it", "on", "with",
        "an", "be", "by", "at", "as", "from", "this", "that", "are", "do", "can", "my",
        "using", "use", "not", "if", "when", "what", "why", "get", "have", "has", "was",
        "does", "into", "make", "way", "you", "your", "we", "me", "so", "but", "no", "up",
    }
)


def _fix_httpx2_brotli_compat() -> str:
    """Subprocess-probe brotli before in-process import and upgrade to Brotli>=1.2.1 if needed."""
    probe_code = "import brotli; brotli.Decompressor().process(b'', output_buffer_limit=1024)"
    probe = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    if probe.returncode == 0:
        return "brotli_ok"

    print(f"[setup] Upgrading Brotli>=1.2.1 for httpx2 output_buffer_limit compatibility...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "brotlipy"], capture_output=True, text=True)
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--ignore-installed", "Brotli>=1.2.1"]
    )
    probe2 = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True)
    if probe2.returncode != 0:
        raise RuntimeError(f"Brotli>=1.2.1 upgrade still failed probe: {probe2.stderr}")
    return "upgraded_brotli>=1.2.1"


def _ensure_dependencies() -> dict[str, str]:
    brotli_status = _fix_httpx2_brotli_compat()
    required = {
        "transformers": "transformers>=4.44.0",
        "datasets": "datasets>=2.20.0",
        "pytest": "pytest>=8.0.0",
        "scipy": "scipy>=1.11.0",
        "networkx": "networkx>=3.0",
        "sympy": "sympy>=1.12",
        "mpmath": "mpmath>=1.3",
        "z3": "z3-solver>=4.12.0",
    }
    missing = []
    for mod, spec in required.items():
        try:
            __import__(mod)
        except Exception:
            missing.append(spec)
    if missing:
        print(f"[setup] Installing missing packages: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    out: dict[str, str] = {"brotli_compat": brotli_status}
    for mod in ("torch", "numpy", "transformers", "datasets", "pytest", "scipy"):
        try:
            out[mod] = str(getattr(__import__(mod), "__version__", "ok"))
        except Exception as exc:
            out[mod] = f"ERR:{exc}"
    return out


def _norm_text(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _clean_text(s: Any, max_chars: int = 200) -> str:
    if not isinstance(s, str):
        return ""
    out = " ".join(s.strip().split())
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] or out[:max_chars]
    return out


def _tokenize_bm25(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    return [t for t in toks if (len(t) >= 2 or t in ("c", "r")) and t not in _STOPWORDS]


def _mean_std_student_t_ci95(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    t_crit_table = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445, 6: 2.570582, 10: 2.262157}
    if n in t_crit_table:
        t_crit = t_crit_table[n]
    elif n > 1:
        from scipy.stats import t as _student_t

        t_crit = float(_student_t.ppf(0.975, df=n - 1))
    else:
        t_crit = 0.0
    half = t_crit * std / max(1.0, float(np.sqrt(n)))
    return {
        "mean": round(mean, 5),
        "std": round(std, 5),
        "ci95_lo": round(mean - half, 5),
        "ci95_hi": round(mean + half, 5),
        "ci_method": f"student_t_df{max(0, n - 1)}",
        "min": round(float(arr.min()), 5),
        "max": round(float(arr.max()), 5),
        "per_seed": [round(float(v), 5) for v in vals],
    }


def _exact_mcnemar(hits_a: list[bool], hits_b: list[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test for paired binary hit vectors (b = A wins, c = B wins)."""
    from scipy.stats import binomtest

    assert len(hits_a) == len(hits_b)
    n = len(hits_a)
    both_hit = 0
    a_only = 0
    b_only = 0
    both_miss = 0
    for ha, hb in zip(hits_a, hits_b):
        if ha and hb:
            both_hit += 1
        elif ha and not hb:
            a_only += 1
        elif not ha and hb:
            b_only += 1
        else:
            both_miss += 1
    disc = a_only + b_only
    p_val = float(binomtest(a_only, disc, 0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0
    return {
        "n": n,
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_hit": both_hit,
        "both_miss": both_miss,
        "delta_pp": round(100.0 * (a_only - b_only) / max(1, n), 3),
        "mcnemar_exact_p": p_val,
    }


def _pack_hits(hits: list[bool]) -> str:
    return "".join("1" if h else "0" for h in hits)


def _ordered_texts_sha256(texts: list[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        b = t.encode("utf-8")
        h.update(len(b).to_bytes(4, "big"))
        h.update(b)
    return h.hexdigest()


def _ordered_ints_sha256(vals: np.ndarray) -> str:
    arr = np.ascontiguousarray(vals, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _build_component_disjoint_1m_se_csn(
    target_n: int = 1_000_000,
    n_seeds: int = 5,
    q_per_seed: int = 200,
    n_val: int = 500,
    n_rerank_train: int = 2500,
    n_bienc_comps: int = 35_000,
    max_bienc_pairs: int = 65_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build exact N=1,000,000 real SE+CSN corpus with full Union-Find connected-component isolation."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    n_test = n_seeds * q_per_seed
    rng = np.random.default_rng(seed)

    print("[corpus] Loading sentence-transformers/stackexchange-duplicates (title-title-pair)...", flush=True)
    se_ds = load_dataset("sentence-transformers/stackexchange-duplicates", "title-title-pair", split="train")

    raw_pairs: list[tuple[str, str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    norm_to_orig: dict[str, str] = {}
    for row in se_ds:
        t1 = _clean_text(row.get("title1", ""), max_chars=200)
        t2 = _clean_text(row.get("title2", ""), max_chars=200)
        if len(t1) < 20 or len(t2) < 20:
            continue
        n1, n2 = _norm_text(t1), _norm_text(t2)
        if n1 == n2:
            continue
        key = (n1, n2) if n1 < n2 else (n2, n1)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        if n1 not in norm_to_orig:
            norm_to_orig[n1] = t1
        if n2 not in norm_to_orig:
            norm_to_orig[n2] = t2
        raw_pairs.append((t1, t2, n1, n2))

    # Full Union-Find connected components across ALL duplicate pairs
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        root = x
        while parent.get(root, root) != root:
            root = parent[root]
        while parent.get(x, x) != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for _, _, n1, n2 in raw_pairs:
        if n1 not in parent:
            parent[n1] = n1
        if n2 not in parent:
            parent[n2] = n2
        union(n1, n2)

    comp_edges: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
    comp_nodes: dict[str, set[str]] = defaultdict(set)
    for t1, t2, n1, n2 in raw_pairs:
        root = find(n1)
        comp_edges[root].append((t1, t2, n1, n2))
        comp_nodes[root].add(n1)
        comp_nodes[root].add(n2)

    all_comp_roots = sorted(comp_edges.keys())
    n_total_comps = len(all_comp_roots)
    perm_comps = [all_comp_roots[int(i)] for i in rng.permutation(n_total_comps)]

    need_comps = n_test + n_val + n_rerank_train + n_bienc_comps
    assert n_total_comps > need_comps + 20_000, f"Not enough components: {n_total_comps} vs {need_comps}"

    c_test = perm_comps[:n_test]
    c_val = perm_comps[n_test : n_test + n_val]
    c_rerank = perm_comps[n_test + n_val : n_test + n_val + n_rerank_train]
    c_bienc = perm_comps[n_test + n_val + n_rerank_train : need_comps]
    c_eval_bg = perm_comps[need_comps:]

    # Strict pairwise disjointness of component partitions
    part_sets = [set(c_test), set(c_val), set(c_rerank), set(c_bienc), set(c_eval_bg)]
    for i in range(len(part_sets)):
        for j in range(i + 1, len(part_sets)):
            assert part_sets[i].isdisjoint(part_sets[j]), "Connected-component partition overlap!"

    def _pick_single_pair(comp_list: list[str]) -> tuple[list[str], list[str], set[str]]:
        qs, ts = [], []
        all_n: set[str] = set()
        for r in comp_list:
            edges = comp_edges[r]
            e = edges[int(rng.integers(0, len(edges)))]
            qs.append(e[0])
            ts.append(e[1])
            all_n.update(comp_nodes[r])
        return qs, ts, all_n

    test_q, test_t, test_comp_norms = _pick_single_pair(c_test)
    val_q, val_t, val_comp_norms = _pick_single_pair(c_val)
    rerank_q, rerank_t, rerank_comp_norms = _pick_single_pair(c_rerank)

    # Bi-encoder training pairs (with component integer ID for false-negative masking in InfoNCE)
    bienc_pairs: list[tuple[str, str, int]] = []
    bienc_comp_norms: set[str] = set()
    for comp_idx, r in enumerate(c_bienc):
        bienc_comp_norms.update(comp_nodes[r])
        edges = comp_edges[r]
        # Cap edges per huge component to avoid overweighting giant hubs
        if len(edges) > 6:
            chosen_idx = rng.choice(len(edges), size=6, replace=False)
            edges_use = [edges[int(k)] for k in chosen_idx]
        else:
            edges_use = edges
        for e in edges_use:
            bienc_pairs.append((e[0], e[1], comp_idx))

    if len(bienc_pairs) > max_bienc_pairs:
        idx_sub = rng.permutation(len(bienc_pairs))[:max_bienc_pairs]
        bienc_pairs = [bienc_pairs[int(k)] for k in idx_sub]

    # Nodes strictly excluded from background (ALL test/val/rerank/bienc component nodes)
    excluded_bg_norms = test_comp_norms | val_comp_norms | rerank_comp_norms | bienc_comp_norms

    # 1M corpus: test_t + val_t + rerank_t + unseen eval_bg SE titles + CodeSearchNet
    corpus_texts: list[str] = list(test_t) + list(val_t) + list(rerank_t)
    corpus_norms: set[str] = {_norm_text(x) for x in corpus_texts}

    se_bg = 0
    for r in c_eval_bg:
        if len(corpus_texts) >= target_n:
            break
        for n_txt in sorted(comp_nodes[r]):
            if n_txt in excluded_bg_norms or n_txt in corpus_norms:
                continue
            corpus_norms.add(n_txt)
            corpus_texts.append(norm_to_orig[n_txt])
            se_bg += 1
            if len(corpus_texts) >= target_n:
                break

    print(
        f"[corpus] Components={n_total_comps:,} | bienc_pairs={len(bienc_pairs):,} "
        f"| unseen_se_bg={se_bg:,}. Loading CodeSearchNet...",
        flush=True,
    )
    csn_ds = load_dataset("sentence-transformers/codesearchnet", "pair", split="train")
    csn_bg = 0
    for row in csn_ds:
        if len(corpus_texts) >= target_n:
            break
        txt = _clean_text(row.get("comment", ""), max_chars=200)
        if len(txt) < 16:
            continue
        nt = _norm_text(txt)
        if nt in excluded_bg_norms or nt in corpus_norms:
            continue
        corpus_norms.add(nt)
        corpus_texts.append(txt)
        csn_bg += 1

    if len(corpus_texts) < target_n:
        for row in csn_ds:
            if len(corpus_texts) >= target_n:
                break
            txt = _clean_text(str(row.get("code", "")).split("\n")[0], max_chars=200)
            if len(txt) < 16:
                continue
            nt = _norm_text(txt)
            if nt in excluded_bg_norms or nt in corpus_norms:
                continue
            corpus_norms.add(nt)
            corpus_texts.append(txt)
            csn_bg += 1

    assert len(corpus_texts) == target_n, f"Expected {target_n}, got {len(corpus_texts)}"

    # Hard zero-leakage audits
    all_q_norms = {_norm_text(x) for x in test_q + val_q + rerank_q}
    assert all_q_norms.isdisjoint(corpus_norms), "Query leaked into 1M corpus!"
    assert bienc_comp_norms.isdisjoint(corpus_norms), "Bi-encoder train node leaked into 1M eval corpus!"
    assert bienc_comp_norms.isdisjoint(test_comp_norms), "Bi-encoder train overlaps test component!"
    assert rerank_comp_norms.isdisjoint(test_comp_norms), "Reranker train overlaps test component!"
    assert val_comp_norms.isdisjoint(test_comp_norms), "Val overlaps test component!"

    # Uniform shuffle of 1M corpus (eliminates any position shortcut)
    shuf = rng.permutation(target_n)
    inv_shuf = np.empty(target_n, dtype=np.int32)
    inv_shuf[shuf] = np.arange(target_n, dtype=np.int32)

    shuf_texts = [corpus_texts[int(i)] for i in shuf]
    # CodeSearchNet rows were appended after all StackExchange rows.
    corpus_is_csn = shuf >= target_n - csn_bg
    test_targets = np.asarray([int(inv_shuf[i]) for i in range(n_test)], dtype=np.int32)
    val_targets = np.asarray([int(inv_shuf[n_test + i]) for i in range(n_val)], dtype=np.int32)
    rerank_targets = np.asarray([int(inv_shuf[n_test + n_val + i]) for i in range(n_rerank_train)], dtype=np.int32)

    build_s = round(time.perf_counter() - t0, 2)
    counts = {
        "total": target_n,
        "total_se_components": n_total_comps,
        "test_queries": n_test,
        "val_queries": n_val,
        "rerank_train_queries": n_rerank_train,
        "bienc_train_components": len(c_bienc),
        "bienc_train_pairs": len(bienc_pairs),
        "bienc_train_unique_nodes": len(bienc_comp_norms),
        "unseen_se_bg": se_bg,
        "csn_bg": csn_bg,
        "verified_zero_component_overlap": True,
        "verified_zero_biencoder_train_in_eval_corpus": True,
        "verified_zero_query_in_corpus": True,
    }
    print(f"[corpus] Built exact N={target_n:,} component-disjoint corpus in {build_s:.1f}s | {counts}", flush=True)
    return {
        "corpus_texts": shuf_texts,
        "corpus_is_csn": corpus_is_csn,
        "test_q_texts": test_q,
        "test_targets": test_targets,
        "val_q_texts": val_q,
        "val_targets": val_targets,
        "rerank_q_texts": rerank_q,
        "rerank_targets": rerank_targets,
        "bienc_pairs": bienc_pairs,
        "counts": counts,
        "build_s": build_s,
    }


class FastGPUBM25:
    """Exact Lucene BM25 inverted index stored contiguously on GPU (or CPU) for sub-ms batch-1 scoring.

    Pure function of raw observable corpus texts (zero labels, deterministic doc-id tie-breaking).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = 0
        self.term_to_slice: dict[str, tuple[int, int]] = {}
        self.idf_map: dict[str, float] = {}
        self.gpu_doc_ids = None
        self.gpu_weights = None
        self.score_buf = None
        self.device = None
        self.build_s = 0.0
        self.nnz = 0
        self.vocab_size = 0

    def fit(self, texts: list[str], device=None) -> "FastGPUBM25":
        import torch

        t0 = time.perf_counter()
        n = len(texts)
        self.n_docs = n
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

        vocab: dict[str, int] = {}
        doc_lens = np.empty(n, dtype=np.float32)
        term_arr = array.array("I")
        doc_arr = array.array("I")
        tf_arr = array.array("H")

        for doc_id, txt in enumerate(texts):
            toks = _tokenize_bm25(txt)
            doc_lens[doc_id] = float(len(toks))
            if not toks:
                continue
            counts = Counter(toks)
            for tok, tf in counts.items():
                tid = vocab.get(tok)
                if tid is None:
                    tid = len(vocab)
                    vocab[tok] = tid
                term_arr.append(tid)
                doc_arr.append(doc_id)
                tf_arr.append(min(tf, 65535))

        avgdl = float(doc_lens.mean()) if n > 0 else 1.0
        avgdl = max(avgdl, 1.0)

        t_np = np.frombuffer(term_arr, dtype=np.uint32)
        d_np = np.frombuffer(doc_arr, dtype=np.uint32)
        f_np = np.frombuffer(tf_arr, dtype=np.uint16).astype(np.float32)
        del term_arr, doc_arr, tf_arr

        v_size = len(vocab)
        df = np.bincount(t_np, minlength=v_size).astype(np.float64)
        idf = np.log(1.0 + (float(n) - df + 0.5) / (df + 0.5)).astype(np.float32)

        # Precompute exact Lucene BM25 posting weights
        dl = doc_lens[d_np]
        denom = f_np + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
        w_np = idf[t_np] * (f_np * (self.k1 + 1.0)) / np.maximum(denom, 1e-6)
        del f_np, dl, denom

        # Group postings contiguously by term_id (lexicographic tie-break by doc_id)
        order = np.argsort(t_np, kind="mergesort")
        t_sorted = t_np[order]
        d_sorted = d_np[order].astype(np.int32)
        w_sorted = w_np[order].astype(np.float32)
        del t_np, d_np, w_np, order

        counts_per_term = np.bincount(t_sorted, minlength=v_size)
        ptrs = np.zeros(v_size + 1, dtype=np.int64)
        np.cumsum(counts_per_term, out=ptrs[1:])
        del t_sorted, counts_per_term

        self.term_to_slice = {}
        self.idf_map = {}
        for tok, tid in vocab.items():
            st, en = int(ptrs[tid]), int(ptrs[tid + 1])
            if en > st:
                self.term_to_slice[tok] = (st, en)
                self.idf_map[tok] = float(idf[tid])

        self.nnz = int(len(d_sorted))
        self.vocab_size = v_size
        self.gpu_doc_ids = torch.from_numpy(d_sorted).to(device=self.device, dtype=torch.int64)
        self.gpu_weights = torch.from_numpy(w_sorted).to(device=self.device, dtype=torch.float32)
        self.score_buf = torch.zeros(n, device=self.device, dtype=torch.float32)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.build_s = round(time.perf_counter() - t0, 2)
        print(
            f"[bm25] Built exact GPU BM25 over {n:,} docs | vocab={v_size:,} | nnz={self.nnz:,} "
            f"| avgdl={avgdl:.2f} | {self.build_s:.1f}s",
            flush=True,
        )
        return self

    def score_query_into_buf(self, q_text: str):
        """Fill and return self.score_buf (N,) float32 on device with exact BM25 scores."""
        self.score_buf.zero_()
        for tok in dict.fromkeys(_tokenize_bm25(q_text)):
            sl = self.term_to_slice.get(tok)
            if sl is not None:
                st, en = sl
                self.score_buf.index_add_(0, self.gpu_doc_ids[st:en], self.gpu_weights[st:en])
        return self.score_buf

    def topk(self, q_text: str, k: int = 128) -> tuple[np.ndarray, np.ndarray]:
        import torch

        buf = self.score_query_into_buf(q_text)
        vals, idx = torch.topk(buf, min(k, self.n_docs))
        return idx.cpu().numpy().astype(np.int32), vals.cpu().numpy().astype(np.float32)


def _fit_unsupervised_whitening(embs: np.ndarray, n_remove_pcs: int = 8, sample_n: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    sub = embs[rng.choice(len(embs), size=min(len(embs), sample_n), replace=False)] if len(embs) > sample_n else embs
    mu = sub.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = sub - mu[None, :]
    cov = (centered.T @ centered) / float(max(1, len(centered)))
    _, evecs = np.linalg.eigh(cov.astype(np.float64))
    return mu, np.ascontiguousarray(evecs[:, -n_remove_pcs:].astype(np.float32))


def _apply_whitening(embs: np.ndarray, mu: np.ndarray, pcs: np.ndarray) -> np.ndarray:
    out = np.empty_like(embs, dtype=np.float32)
    for st in range(0, len(embs), 100_000):
        en = min(len(embs), st + 100_000)
        c = embs[st:en] - mu[None, :]
        w = c - (c @ pcs) @ pcs.T
        norms = np.linalg.norm(w, axis=1, keepdims=True)
        out[st:en] = w / np.where(norms > 1e-8, norms, 1.0)
    return out


def _encode_texts_model(
    model,
    tokenizer,
    texts: list[str],
    prefix: str = "",
    use_cls: bool = True,
    batch_size: int = 1024,
    max_length: int = 48,
    device=None,
) -> tuple[np.ndarray, float]:
    import torch

    t0 = time.perf_counter()
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    proc = [prefix + t for t in texts] if prefix else texts
    order = np.argsort([len(t) for t in proc], kind="mergesort")
    dim = int(model.config.hidden_size)
    out = np.empty((len(texts), dim), dtype=np.float32)

    with torch.inference_mode():
        for st in range(0, len(texts), batch_size):
            en = min(len(texts), st + batch_size)
            b_idx = order[st:en]
            enc = tokenizer(
                [proc[int(i)] for i in b_idx],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
            outputs = model(**enc)
            if use_cls:
                emb = outputs.last_hidden_state[:, 0].float()
            else:
                m = enc["attention_mask"].unsqueeze(-1).float()
                emb = (outputs.last_hidden_state.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
            emb = torch.nn.functional.normalize(emb, p=2, dim=1)
            out[b_idx] = emb.cpu().numpy().astype(np.float32)
            if (st // batch_size) % 250 == 0 and len(texts) >= 100_000:
                dt = time.perf_counter() - t0
                print(f"[encode] {en:,}/{len(texts):,} ({100.0 * en / len(texts):.1f}%) @ {en / max(dt, 1e-6):,.0f} txt/s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    return out, round(time.perf_counter() - t0, 2)


def _finetune_bge_small_two_stage(
    bienc_pairs: list[tuple[str, str, int]],
    model_name: str = "BAAI/bge-small-en-v1.5",
    max_length: int = 48,
    stage1_epochs: int = 2,
    stage1_bs: int = 256,
    stage1_lr: float = 4e-5,
    stage2_epochs: int = 1,
    stage2_bs: int = 128,
    stage2_lr: float = 1.5e-5,
    n_hard_negs: int = 3,
    seed: int = 42,
) -> tuple[Any, Any, dict[str, Any]]:
    """2-stage component-disjoint contrastive MNR fine-tuning:
    Stage 1: Symmetric in-batch InfoNCE with same-component false-negative masking.
    Stage 2: In-train-only hard-negative mining + InfoNCE with hard negatives + in-batch negatives.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name).to(device=device, dtype=torch.float32)

    def _encode_batch_grad(texts_b: list[str]):
        enc = tokenizer(
            texts_b,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        out = model(**enc).last_hidden_state[:, 0]
        return F.normalize(out.float(), p=2, dim=1)

    # ---- Stage 1: Symmetric In-Batch MNR ----
    n_pairs = len(bienc_pairs)
    steps_s1 = (n_pairs // stage1_bs) * stage1_epochs
    opt1 = torch.optim.AdamW(model.parameters(), lr=stage1_lr, weight_decay=0.01)
    scale = 20.0
    s1_losses: list[float] = []
    step = 0
    warmup1 = max(1, int(0.1 * steps_s1))

    print(
        f"[train:s1] Fine-tuning {model_name} on {n_pairs:,} component-disjoint pairs "
        f"({stage1_epochs} ep, bs={stage1_bs}, lr={stage1_lr})",
        flush=True,
    )
    model.train()
    for ep in range(stage1_epochs):
        perm = rng.permutation(n_pairs)
        ep_loss = 0.0
        ep_steps = 0
        for st in range(0, n_pairs - stage1_bs + 1, stage1_bs):
            batch_idx = perm[st : st + stage1_bs]
            q_b = [bienc_pairs[int(i)][0] for i in batch_idx]
            p_b = [bienc_pairs[int(i)][1] for i in batch_idx]
            c_b = torch.tensor([bienc_pairs[int(i)][2] for i in batch_idx], device=device, dtype=torch.long)

            step += 1
            if step <= warmup1:
                lr_now = stage1_lr * (step / warmup1)
            else:
                prog = (step - warmup1) / max(1, steps_s1 - warmup1)
                lr_now = stage1_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt1.param_groups:
                pg["lr"] = lr_now

            opt1.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                eq = _encode_batch_grad(q_b)
                ep_vec = _encode_batch_grad(p_b)
                logits = (eq @ ep_vec.T) * scale
                # Mask off-diagonal same-component pairs to prevent false negatives
                same_comp = c_b.unsqueeze(1) == c_b.unsqueeze(0)
                eye = torch.eye(stage1_bs, device=device, dtype=torch.bool)
                fn_mask = same_comp & (~eye)
                logits_q2p = logits.masked_fill(fn_mask, -1e4)
                logits_p2q = logits.T.masked_fill(fn_mask, -1e4)
                labels = torch.arange(stage1_bs, device=device, dtype=torch.long)
                loss = 0.5 * (F.cross_entropy(logits_q2p, labels) + F.cross_entropy(logits_p2q, labels))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
            lv = float(loss.item())
            ep_loss += lv
            ep_steps += 1
        avg_l = ep_loss / max(1, ep_steps)
        s1_losses.append(round(avg_l, 4))
        print(f"[train:s1] Epoch {ep + 1}/{stage1_epochs} avg_loss={avg_l:.4f} elapsed={time.perf_counter() - t0:.1f}s", flush=True)

    s1_time = round(time.perf_counter() - t0, 2)

    # ---- Stage 2: In-Train-Only Hard-Negative Mining + MNR ----
    t_mine = time.perf_counter()
    unique_train_texts: list[str] = []
    unique_train_comps: list[int] = []
    text_to_uid: dict[str, int] = {}
    for t1, t2, comp_val in bienc_pairs:
        for txt in (t1, t2):
            if txt not in text_to_uid:
                text_to_uid[txt] = len(unique_train_texts)
                unique_train_texts.append(txt)
                unique_train_comps.append(comp_val)

    model.eval()
    model_fp16 = model.to(dtype=torch.float16 if device.type == "cuda" else torch.float32)
    train_embs, _ = _encode_texts_model(
        model_fp16, tokenizer, unique_train_texts, prefix="", use_cls=True, batch_size=1024, max_length=max_length, device=device
    )
    model = model.to(dtype=torch.float32)

    u_gpu = torch.from_numpy(train_embs).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    u_comps = np.asarray(unique_train_comps, dtype=np.int32)
    hard_negs_per_pair: list[list[str]] = []
    k_mine = 24
    with torch.inference_mode():
        q_uids = np.asarray([text_to_uid[p[0]] for p in bienc_pairs], dtype=np.int32)
        for st in range(0, n_pairs, 512):
            en = min(n_pairs, st + 512)
            qb = u_gpu[q_uids[st:en]]
            sims = qb @ u_gpu.T
            _, top_i = torch.topk(sims, k_mine, dim=1)
            top_np = top_i.cpu().numpy()
            for loc, pi in enumerate(range(st, en)):
                own_c = bienc_pairs[pi][2]
                negs: list[str] = []
                for uid in top_np[loc]:
                    if int(u_comps[int(uid)]) != own_c:
                        negs.append(unique_train_texts[int(uid)])
                        if len(negs) >= n_hard_negs:
                            break
                while len(negs) < n_hard_negs:
                    rand_u = int(rng.integers(0, len(unique_train_texts)))
                    if int(u_comps[rand_u]) != own_c:
                        negs.append(unique_train_texts[rand_u])
                hard_negs_per_pair.append(negs)
    del u_gpu, train_embs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mine_s = round(time.perf_counter() - t_mine, 2)
    print(f"[train:s2] Mined {n_hard_negs} in-train cross-component hard negs for {n_pairs:,} pairs in {mine_s:.1f}s", flush=True)

    # Train Stage 2 with explicit hard negatives + in-batch positives
    t_s2 = time.perf_counter()
    steps_s2 = (n_pairs // stage2_bs) * stage2_epochs
    opt2 = torch.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=0.01)
    s2_losses: list[float] = []
    step2 = 0
    warmup2 = max(1, int(0.1 * steps_s2))

    model.train()
    for ep in range(stage2_epochs):
        perm = rng.permutation(n_pairs)
        ep_loss = 0.0
        ep_steps = 0
        for st in range(0, n_pairs - stage2_bs + 1, stage2_bs):
            batch_idx = perm[st : st + stage2_bs]
            # Randomly swap direction 50% of the time for symmetric generalization
            q_b, p_b, c_list, neg_flat, neg_c_list = [], [], [], [], []
            for idx_p in batch_idx:
                t1, t2, comp_val = bienc_pairs[int(idx_p)]
                if rng.random() < 0.5:
                    q_b.append(t1)
                    p_b.append(t2)
                else:
                    q_b.append(t2)
                    p_b.append(t1)
                c_list.append(comp_val)
                for n_txt in hard_negs_per_pair[int(idx_p)]:
                    neg_flat.append(n_txt)
                    neg_c_list.append(unique_train_comps[text_to_uid[n_txt]])

            c_q = torch.tensor(c_list, device=device, dtype=torch.long)
            c_all_d = torch.tensor(c_list + neg_c_list, device=device, dtype=torch.long)

            step2 += 1
            if step2 <= warmup2:
                lr_now = stage2_lr * (step2 / warmup2)
            else:
                prog = (step2 - warmup2) / max(1, steps_s2 - warmup2)
                lr_now = stage2_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt2.param_groups:
                pg["lr"] = lr_now

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                eq = _encode_batch_grad(q_b)
                ed = _encode_batch_grad(p_b + neg_flat)
                logits = (eq @ ed.T) * scale
                same_comp = c_q.unsqueeze(1) == c_all_d.unsqueeze(0)
                pos_mask = torch.zeros_like(same_comp)
                pos_mask[torch.arange(stage2_bs, device=device), torch.arange(stage2_bs, device=device)] = True
                fn_mask = same_comp & (~pos_mask)
                logits = logits.masked_fill(fn_mask, -1e4)
                labels = torch.arange(stage2_bs, device=device, dtype=torch.long)
                loss = F.cross_entropy(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            ep_loss += float(loss.item())
            ep_steps += 1
        avg_l = ep_loss / max(1, ep_steps)
        s2_losses.append(round(avg_l, 4))
        print(f"[train:s2] Epoch {ep + 1}/{stage2_epochs} avg_loss={avg_l:.4f} elapsed={time.perf_counter() - t_s2:.1f}s", flush=True)

    model.eval()
    model = model.to(dtype=torch.float16 if device.type == "cuda" else torch.float32)
    stats = {
        "model_name": model_name,
        "n_pairs": n_pairs,
        "unique_train_texts": len(unique_train_texts),
        "stage1_losses": s1_losses,
        "stage1_s": s1_time,
        "hard_neg_mine_s": mine_s,
        "stage2_losses": s2_losses,
        "stage2_s": round(time.perf_counter() - t_s2, 2),
        "total_finetune_s": round(time.perf_counter() - t0, 2),
    }
    return model, tokenizer, stats


class CudaGraphQueryEncoder:
    """Fixed-shape FP16 CUDA-graph batch-1 encoder returning L2-normalized embedding directly on GPU."""

    def __init__(self, model, tokenizer, max_length: int = 48, use_cls: bool = True) -> None:
        import torch
        import torch.nn.functional as F

        self.device = next(model.parameters()).device
        self.max_length = int(max_length)
        self.use_cls = bool(use_cls)
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.fast_tok = tokenizer._tokenizer
        self.pad_id = int(tokenizer.pad_token_id or 0)
        self.sep_id = int(tokenizer.sep_token_id) if tokenizer.sep_token_id is not None else None

        with torch.inference_mode(False), torch.no_grad():
            self.use_graph = False
            self.graph = None
            self.static_ids = torch.zeros((1, self.max_length), device=self.device, dtype=torch.long)
            self.static_mask = torch.ones((1, self.max_length), device=self.device, dtype=torch.long)
            self.static_types = torch.zeros((1, self.max_length), device=self.device, dtype=torch.long)
            self.static_out = None
            self.cpu_ids = torch.zeros((1, self.max_length), dtype=torch.long, pin_memory=(self.device.type == "cuda"))
            self.cpu_mask = torch.zeros((1, self.max_length), dtype=torch.long, pin_memory=(self.device.type == "cuda"))
            self.cpu_ids_np = self.cpu_ids.numpy()
            self.cpu_mask_np = self.cpu_mask.numpy()

            if self.device.type == "cuda":
                self.model = self.model.to(dtype=torch.float16)
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(5):
                        out = self.model(
                            input_ids=self.static_ids,
                            attention_mask=self.static_mask,
                            token_type_ids=self.static_types,
                        ).last_hidden_state
                        if self.use_cls:
                            e = out[:, 0].float()
                        else:
                            m = self.static_mask.unsqueeze(-1).float()
                            e = (out.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
                        _ = F.normalize(e, p=2, dim=1).half()
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()

                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    out = self.model(
                        input_ids=self.static_ids,
                        attention_mask=self.static_mask,
                        token_type_ids=self.static_types,
                    ).last_hidden_state
                    if self.use_cls:
                        e = out[:, 0].float()
                    else:
                        m = self.static_mask.unsqueeze(-1).float()
                        e = (out.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
                    self.static_out = F.normalize(e, p=2, dim=1).half()
                torch.cuda.synchronize()
                self.use_graph = True

    def encode_gpu_fp16(self, q_text: str):
        """Return (1, D) FP16 normalized tensor on GPU (or FP32 on CPU)."""
        import torch
        import torch.nn.functional as F

        with torch.inference_mode(False), torch.no_grad():
            enc = self.fast_tok.encode(q_text)
            ids = enc.ids
            if len(ids) > self.max_length:
                ids = ids[: self.max_length]
                if self.sep_id is not None:
                    ids[-1] = self.sep_id
            n_tok = len(ids)
            self.cpu_ids_np.fill(self.pad_id)
            self.cpu_mask_np.fill(0)
            self.cpu_ids_np[0, :n_tok] = ids
            self.cpu_mask_np[0, :n_tok] = 1
            self.static_ids.copy_(self.cpu_ids, non_blocking=True)
            self.static_mask.copy_(self.cpu_mask, non_blocking=True)
            if self.use_graph:
                self.graph.replay()
                return self.static_out
            out = self.model(
                input_ids=self.static_ids,
                attention_mask=self.static_mask,
                token_type_ids=self.static_types,
            ).last_hidden_state
            if self.use_cls:
                e = out[:, 0].float()
            else:
                m = self.static_mask.unsqueeze(-1).float()
                e = (out.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)
            return F.normalize(e, p=2, dim=1)

    def benchmark_vs_eager(self, sample_queries: list[str]) -> dict[str, float]:
        import torch
        import torch.nn.functional as F

        # Eager timing
        eager_vecs = []
        with torch.inference_mode():
            for q in sample_queries[:10]:
                e = {
                    k: v.to(self.device)
                    for k, v in self.tokenizer([q], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").items()
                }
                _ = F.normalize(self.model(**e).last_hidden_state[:, 0].float(), p=2, dim=1)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            eager_lats = []
            for q in sample_queries[10:60]:
                ts = time.perf_counter()
                e = {
                    k: v.to(self.device)
                    for k, v in self.tokenizer([q], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").items()
                }
                vec = F.normalize(self.model(**e).last_hidden_state[:, 0].float(), p=2, dim=1)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                eager_lats.append((time.perf_counter() - ts) * 1000.0)
                eager_vecs.append(vec.cpu().numpy()[0])

        # CUDA-graph timing
        for q in sample_queries[:10]:
            _ = self.encode_gpu_fp16(q)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        graph_lats = []
        graph_vecs = []
        for q in sample_queries[10:60]:
            ts = time.perf_counter()
            gvec = self.encode_gpu_fp16(q)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            graph_lats.append((time.perf_counter() - ts) * 1000.0)
            graph_vecs.append(gvec.float().cpu().numpy()[0])

        cos_fids = [float(np.dot(a, b)) for a, b in zip(eager_vecs, graph_vecs)]
        return {
            "eager_batch1_p50_ms": round(float(np.percentile(eager_lats, 50)), 4),
            "eager_batch1_p95_ms": round(float(np.percentile(eager_lats, 95)), 4),
            "cudagraph_batch1_p50_ms": round(float(np.percentile(graph_lats, 50)), 4),
            "cudagraph_batch1_p95_ms": round(float(np.percentile(graph_lats, 95)), 4),
            "cudagraph_used": bool(self.use_graph),
            "min_cosine_fidelity_vs_eager": round(float(min(cos_fids)), 6),
            "mean_cosine_fidelity_vs_eager": round(float(np.mean(cos_fids)), 6),
        }


class NaturalPoolHybridReranker:
    """Fast GPU/CPU listwise MLP reranker over strictly observable dense + BM25 + lexical features.

    Trained ONLY on natural pools (force_appended_outliers = 0) with explicit test-target masking.
    """

    N_FEATS = 18

    def __init__(self, hidden: int = 64, seed: int = 0, device=None) -> None:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = nn.Sequential(
            nn.Linear(self.N_FEATS, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        ).to(self.device)
        self.feat_mean = None
        self.feat_std = None
        self.blend_alpha = 0.5

    @staticmethod
    def extract_features_gpu(
        q_emb_gpu,
        cand_embs_gpu,
        dense_scores_gpu,
        bm25_scores_gpu,
        q_text: str,
        cand_texts: list[str],
        idf_map: dict[str, float],
    ):
        """Extract 18 strictly observable features for M candidates. Runs in <0.4ms for M=64."""
        import torch

        m = int(cand_embs_gpu.shape[0])
        device = cand_embs_gpu.device
        feats = torch.zeros((m, NaturalPoolHybridReranker.N_FEATS), device=device, dtype=torch.float32)
        if m == 0:
            return feats

        # Dense geometry (GPU vectorized)
        cos = dense_scores_gpu.float()
        top1_c = torch.max(cos)
        top8_c = torch.topk(cos, min(8, m)).values[-1]
        c_mean = cos.mean()
        c_std = cos.std(unbiased=False) + 1e-6

        q_f = q_emb_gpu.float().view(1, -1)
        c_f = cand_embs_gpu.float()
        had = c_f * q_f
        l1 = torch.mean(torch.abs(c_f - q_f), dim=1)
        had_max = torch.max(had, dim=1).values
        had_top8 = torch.topk(had, min(8, had.shape[1]), dim=1).values.mean(dim=1)
        had_neg = torch.clamp(had, max=0.0).sum(dim=1)

        # BM25 interaction geometry (GPU vectorized, already computed!)
        bm = bm25_scores_gpu.float()
        bm_max = torch.max(bm).clamp_min(1e-6)
        bm_norm = bm / bm_max
        bm_mean = bm.mean()
        bm_std = bm.std(unbiased=False) + 1e-6
        bm_has = (bm > 0.0).float()

        # Ranks inside the pool (dense & BM25 RRF terms)
        d_order = torch.argsort(cos, descending=True)
        d_ranks = torch.empty(m, device=device, dtype=torch.float32)
        d_ranks[d_order] = torch.arange(1, m + 1, device=device, dtype=torch.float32)
        b_order = torch.argsort(bm, descending=True)
        b_ranks = torch.empty(m, device=device, dtype=torch.float32)
        b_ranks[b_order] = torch.arange(1, m + 1, device=device, dtype=torch.float32)

        feats[:, 0] = cos
        feats[:, 1] = cos - top1_c
        feats[:, 2] = cos - top8_c
        feats[:, 3] = (cos - c_mean) / c_std
        feats[:, 4] = l1
        feats[:, 5] = had_max
        feats[:, 6] = had_top8
        feats[:, 7] = had_neg
        feats[:, 8] = torch.log1p(bm)
        feats[:, 9] = bm_norm
        feats[:, 10] = (bm - bm_mean) / bm_std
        feats[:, 11] = bm_has
        feats[:, 12] = 1.0 / (20.0 + d_ranks)
        feats[:, 13] = 1.0 / (20.0 + b_ranks)

        # 4 lightweight observable lexical features over just M candidates
        q_toks = set(_tokenize_bm25(q_text))
        q_len = max(1, len(q_toks))
        q_idf_w = {t: idf_map.get(t, 12.0) for t in q_toks}
        q_idf_sum = sum(q_idf_w.values()) + 1e-6
        q_char_len = max(1, len(q_text))

        lex = np.zeros((m, 4), dtype=np.float32)
        for i, dt in enumerate(cand_texts):
            d_toks = set(_tokenize_bm25(dt))
            if q_toks and d_toks:
                inter = q_toks & d_toks
                if inter:
                    ni = len(inter)
                    lex[i, 0] = ni / float(len(q_toks) + len(d_toks) - ni)
                    lex[i, 1] = ni / float(q_len)
                    lex[i, 2] = sum(q_idf_w[t] for t in inter) / q_idf_sum
            lex[i, 3] = math.log((len(dt) + 1.0) / float(q_char_len + 1.0))

        feats[:, 14:18] = torch.from_numpy(lex).to(device=device, dtype=torch.float32)
        return feats

    def fit_listwise(
        self,
        train_feats: list[Any],
        train_pos_idx: list[int],
        val_feats: list[Any],
        val_base_scores: list[Any],
        val_pos_idx: list[int],
        epochs: int = 35,
        lr: float = 3e-3,
    ) -> dict[str, Any]:
        import torch
        import torch.nn.functional as F

        all_x = torch.cat(train_feats, dim=0)
        self.feat_mean = all_x.mean(dim=0, keepdim=True)
        self.feat_std = all_x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)

        norm_train = [(x - self.feat_mean) / self.feat_std for x in train_feats]
        norm_val = [(x - self.feat_mean) / self.feat_std for x in val_feats]
        X_tr = torch.stack(norm_train, dim=0)  # (Q, M, F)
        y_tr = torch.tensor(train_pos_idx, device=self.device, dtype=torch.long)

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=2e-2)
        best_state = None
        best_val_r8 = -1.0

        bs = 128
        n_q = X_tr.shape[0]
        rng = np.random.default_rng(0)

        for ep in range(epochs):
            self.net.train()
            perm = rng.permutation(n_q)
            for st in range(0, n_q, bs):
                idx = perm[st : st + bs]
                xb = X_tr[idx]
                yb = y_tr[idx]
                opt.zero_grad(set_to_none=True)
                logits = self.net(xb).squeeze(-1)
                loss = F.cross_entropy(logits, yb)
                loss.backward()
                opt.step()

            # Check val R@8 every epoch
            self.net.eval()
            with torch.inference_mode():
                hits8 = 0
                for xv, pi in zip(norm_val, val_pos_idx):
                    if pi < 0:
                        continue
                    sc = self.net(xv).squeeze(-1)
                    top8 = torch.topk(sc, min(8, sc.shape[0])).indices.tolist()
                    if pi in top8:
                        hits8 += 1
                val_r8 = hits8 / max(1, len(val_pos_idx))
                if val_r8 >= best_val_r8:
                    best_val_r8 = val_r8
                    best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.net.eval()

        # Tune residual blend alpha strictly on val split
        best_alpha = 1.0
        best_blend_r8 = -1.0
        with torch.inference_mode():
            val_mlp = [self.net(xv).squeeze(-1) for xv in norm_val]
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                hits8 = 0
                for mlps, base_s, pi in zip(val_mlp, val_base_scores, val_pos_idx):
                    if pi < 0:
                        continue
                    z_mlp = (mlps - mlps.mean()) / (mlps.std(unbiased=False) + 1e-6)
                    z_base = (base_s - base_s.mean()) / (base_s.std(unbiased=False) + 1e-6)
                    comb = alpha * z_mlp + (1.0 - alpha) * z_base
                    top8 = torch.topk(comb, min(8, comb.shape[0])).indices.tolist()
                    if pi in top8:
                        hits8 += 1
                r8 = hits8 / max(1, len(val_pos_idx))
                if r8 > best_blend_r8:
                    best_blend_r8 = r8
                    best_alpha = alpha
        self.blend_alpha = float(best_alpha)
        with torch.no_grad():
            tr_logits = self.net(X_tr).squeeze(-1)
            tr_top8 = torch.topk(tr_logits, min(8, tr_logits.shape[1]), dim=1).indices
            train_r8 = float((tr_top8 == y_tr.unsqueeze(1)).any(dim=1).float().mean().item())
        return {
            "natural_train_queries": int(n_q),
            "force_appended_outliers": 0,
            "train_pure_mlp_r8": round(train_r8, 5),
            "val_pure_mlp_r8": round(best_val_r8, 5),
            "val_blend_alpha": self.blend_alpha,
            "val_blend_r8": round(best_blend_r8, 5),
        }

    def score_candidates(self, feats_gpu, base_scores_gpu):
        import torch

        with torch.inference_mode():
            x = (feats_gpu - self.feat_mean) / self.feat_std
            mlps = self.net(x).squeeze(-1)
            z_mlp = (mlps - mlps.mean()) / (mlps.std(unbiased=False) + 1e-6)
            z_base = (base_scores_gpu - base_scores_gpu.mean()) / (base_scores_gpu.std(unbiased=False) + 1e-6)
            return self.blend_alpha * z_mlp + (1.0 - self.blend_alpha) * z_base


def _eval_arm(
    retrieve_fn,
    q_texts: list[str],
    q_embs: np.ndarray,
    targets: np.ndarray,
    n_seeds: int,
    q_per_seed: int,
    sync_cuda: bool = False,
    *,
    record_candidates=None,
) -> dict[str, Any]:
    """Evaluate single-query retrieval with 5-seed Student-t 95% CIs, paired hits, and latency."""
    import torch

    for w in range(min(25, len(q_texts))):
        _ = retrieve_fn(w, q_texts[w], q_embs[w])
    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

    seed_r1, seed_r8, seed_mrr, seed_pool = [], [], [], []
    all_lats: list[float] = []
    hits_r1: list[bool] = []
    hits_r8: list[bool] = []
    hits_pool: list[bool] = []
    target_ranks: list[int] = []
    top8_lists: list[list[int]] = []

    for s in range(n_seeds):
        lo = s * q_per_seed
        hi = lo + q_per_seed
        r1 = r8 = rp = 0
        mrr_s = 0.0
        for qi in range(lo, hi):
            t0 = time.perf_counter()
            top8_ids, pool_ids = retrieve_fn(qi, q_texts[qi], q_embs[qi])
            if sync_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            all_lats.append((time.perf_counter() - t0) * 1000.0)
            top8_lists.append([int(x) for x in top8_ids[:8]])

            tgt = int(targets[qi])
            in_pool = tgt in pool_ids
            hits_pool.append(in_pool)
            if in_pool:
                rp += 1

            hit_rank = -1
            for rank, doc_id in enumerate(top8_ids[:8], start=1):
                if int(doc_id) == tgt:
                    hit_rank = rank
                    break
            target_ranks.append(hit_rank)
            if hit_rank > 0:
                hits_r8.append(True)
                r8 += 1
                mrr_s += 1.0 / float(hit_rank)
                if hit_rank == 1:
                    hits_r1.append(True)
                    r1 += 1
                else:
                    hits_r1.append(False)
            else:
                hits_r8.append(False)
                hits_r1.append(False)
            if record_candidates is not None:
                record_candidates(qi, pool_ids, hit8=(hit_rank > 0))

        seed_r1.append(r1 / float(q_per_seed))
        seed_r8.append(r8 / float(q_per_seed))
        seed_mrr.append(mrr_s / float(q_per_seed))
        seed_pool.append(rp / float(q_per_seed))

    lat_arr = np.asarray(all_lats, dtype=np.float64)
    return {
        "recall_at_1": _mean_std_student_t_ci95(seed_r1),
        "recall_at_8": _mean_std_student_t_ci95(seed_r8),
        "mrr": _mean_std_student_t_ci95(seed_mrr),
        "pool_recall": _mean_std_student_t_ci95(seed_pool),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "mean_ms": round(float(lat_arr.mean()), 4),
        "hits_r8": hits_r8,
        "hits_pool": hits_pool,
        "target_ranks": target_ranks,
        "top8_lists": top8_lists,
    }


def _top8_flip_rates(base_top8: list[list[int]], new_top8: list[list[int]]) -> dict[str, Any]:
    """Compute fraction of queries whose top-8 set or top-8 ordering changed (per @caret #13952)."""
    assert len(base_top8) == len(new_top8)
    n = max(1, len(base_top8))
    set_changed = sum(1 for a, b in zip(base_top8, new_top8) if set(a) != set(b))
    order_changed = sum(1 for a, b in zip(base_top8, new_top8) if a != b)
    return {
        "n_queries": len(base_top8),
        "top8_set_changed_count": set_changed,
        "top8_set_changed_frac": round(set_changed / float(n), 4),
        "top8_order_changed_count": order_changed,
        "top8_order_changed_frac": round(order_changed / float(n), 4),
    }


def _preflight_cuda_graphs(device, *, require_cuda: bool = False) -> dict[str, Any]:
    """Fail-fast (<2s) preflight verifying no_grad CUDA-graph capture/replay across caller modes."""
    import torch

    if device.type != "cuda":
        if require_cuda:
            raise RuntimeError("CUDA GPU required for 1M benchmark preflight; aborting before 1M corpus build")
        return {
            "device": "cpu",
            "cuda_preflight_executed": False,
            "cuda_preflight_skipped": True,
            "preflight_passed": False,
        }

    with torch.inference_mode():
        # Deliberately invoke capture from inside an inference_mode caller to verify hardening
        with torch.inference_mode(False), torch.no_grad():
            x = torch.zeros(1, 32, device=device, dtype=torch.float16)
            w = torch.eye(32, device=device, dtype=torch.float16)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = x @ w
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                y = (x @ w) + 1.0
            torch.cuda.synchronize()

    # Replay outside inference_mode AND inside inference_mode
    with torch.no_grad():
        x.fill_(2.0)
        g.replay()
        torch.cuda.synchronize()
        assert torch.allclose(y.float(), torch.full((1, 32), 3.0, device=device)), "no_grad replay mismatch"
    with torch.inference_mode():
        with torch.inference_mode(False), torch.no_grad():
            x.fill_(5.0)
            g.replay()
            torch.cuda.synchronize()
            assert torch.allclose(y.float(), torch.full((1, 32), 6.0, device=device)), "inference_mode caller replay mismatch"
    return {"device": "cuda", "cuda_preflight_executed": True, "cuda_preflight_skipped": False, "preflight_passed": True}


def _run_guardrail_suites(root: Path, run) -> dict[str, int]:
    """Run both guardrail test suites and dynamically parse passed/skipped counts."""
    total_passed = 0
    total_skipped = 0
    for step_i, test_path in enumerate(("tests/test_clm.py", "tests/test_zero_leakage_guard.py"), start=1):
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", test_path],
            capture_output=True,
            text=True,
            cwd=str(root),
        )
        print(proc.stdout, flush=True)
        m_pass = re.search(r"(\d+)\s+passed", proc.stdout)
        m_skip = re.search(r"(\d+)\s+skipped", proc.stdout)
        n_pass = int(m_pass.group(1)) if m_pass else 0
        n_skip = int(m_skip.group(1)) if m_skip else 0
        if proc.returncode != 0 or n_pass == 0 or n_skip > 0:
            print(proc.stderr, flush=True)
            raise RuntimeError(f"Guardrail {test_path} failed/skipped (rc={proc.returncode}, passed={n_pass}, skipped={n_skip})")
        total_passed += n_pass
        total_skipped += n_skip
        run.step(step_i, **{f"guard_{step_i}_passed": n_pass})
    assert total_passed == 53 and total_skipped == 0, f"Expected 53 passed / 0 skipped, got {total_passed}/{total_skipped}"
    return {"guard_passed": total_passed, "guard_skipped": total_skipped}


def _slice_diagnostics(
    q_texts: list[str],
    corpus_texts: list[str],
    targets: np.ndarray,
    arm_hits: dict[str, list[bool]],
) -> dict[str, Any]:
    """Slice Recall@8 by observable query-target lexical Jaccard bucket to expose worst-case failures."""
    buckets: dict[str, list[int]] = {
        "zero_lex_overlap": [],
        "low_lex_0_to_02": [],
        "mid_lex_02_to_05": [],
        "high_lex_gt_05": [],
    }
    for qi, qt in enumerate(q_texts):
        dt = corpus_texts[int(targets[qi])]
        q_set = set(_tokenize_bm25(qt))
        d_set = set(_tokenize_bm25(dt))
        union = len(q_set | d_set)
        jac = (len(q_set & d_set) / float(union)) if union > 0 else 0.0
        if jac == 0.0:
            buckets["zero_lex_overlap"].append(qi)
        elif jac <= 0.2:
            buckets["low_lex_0_to_02"].append(qi)
        elif jac <= 0.5:
            buckets["mid_lex_02_to_05"].append(qi)
        else:
            buckets["high_lex_gt_05"].append(qi)

    out: dict[str, Any] = {}
    for bname, idxs in buckets.items():
        row: dict[str, Any] = {"count": len(idxs)}
        for aname, hits in arm_hits.items():
            row[aname] = round(float(np.mean([hits[i] for i in idxs])), 4) if idxs else 0.0
        out[bname] = row
    return out


def run_benchmark() -> dict[str, Any]:
    t_total = time.perf_counter()
    versions = _ensure_dependencies()

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hw = {
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cpu_count": os.cpu_count(),
        "versions": versions,
    }
    print(f"[hw] {json.dumps(hw)}", flush=True)

    orx.plan(
        [
            {"phase": "guardrails_53_tests", "of": 2, "unit": "suites"},
            {"phase": "corpus_and_bm25_1m", "of": 2, "unit": "steps"},
            {"phase": "frozen_e5_control", "of": 1, "unit": "arm"},
            {"phase": "finetune_bge_small_2stage", "of": 2, "unit": "steps"},
            {"phase": "train_natural_pool_reranker", "of": 1, "unit": "model"},
            {"phase": "eval_1m_hybrid_and_e2e", "of": 6, "unit": "arms"},
        ]
    )

    # Phase 1: Guardrails (53 tests, fail-not-skip, dynamically parsed counts) + <2s CUDA-graph preflight
    run = orx.progress(total=2, unit="suites", phase="guardrails_53_tests", interval=0.0)
    guard_summary = _run_guardrail_suites(ROOT, run)
    preflight_info = _preflight_cuda_graphs(device, require_cuda=True)
    print(f"[preflight] {json.dumps(preflight_info)}", flush=True)

    # Phase 2: Build exact 1M component-disjoint corpus + exact GPU BM25
    run.phase("corpus_and_bm25_1m", total=2, unit="steps")
    n_seeds = 5
    q_per_seed = 200
    corpus = _build_component_disjoint_1m_se_csn(
        target_n=1_000_000,
        n_seeds=n_seeds,
        q_per_seed=q_per_seed,
        n_val=500,
        n_rerank_train=2500,
        n_bienc_comps=35_000,
        max_bienc_pairs=65_000,
        seed=42,
    )
    run.step(1, corpus_build_s=corpus["build_s"])

    corpus_texts = corpus["corpus_texts"]
    test_q = corpus["test_q_texts"]
    test_targets = corpus["test_targets"]
    val_q = corpus["val_q_texts"]
    val_targets = corpus["val_targets"]
    rerank_q = corpus["rerank_q_texts"]
    rerank_targets = corpus["rerank_targets"]

    bm25 = FastGPUBM25(k1=1.5, b=0.75).fit(corpus_texts, device=device)
    run.step(2, bm25_build_s=bm25.build_s, bm25_nnz=bm25.nnz)

    # Phase 3: Paired Frozen E5-small-v2 (PC=8 whitened) Control on IDENTICAL 1M corpus
    run.phase("frozen_e5_control", total=1, unit="arm")
    e5_name = "intfloat/e5-small-v2"
    e5_tok = AutoTokenizer.from_pretrained(e5_name, use_fast=True)
    e5_mod = AutoModel.from_pretrained(e5_name).eval().to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    e5_corpus_emb, e5_enc_s = _encode_texts_model(e5_mod, e5_tok, corpus_texts, prefix="passage: ", use_cls=False, batch_size=1024, max_length=48, device=device)
    e5_test_q_emb, _ = _encode_texts_model(e5_mod, e5_tok, test_q, prefix="query: ", use_cls=False, batch_size=256, max_length=48, device=device)
    del e5_mod, e5_tok
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mu_e5, pcs_e5 = _fit_unsupervised_whitening(e5_corpus_emb, n_remove_pcs=8)
    e5_corpus_w = _apply_whitening(e5_corpus_emb, mu_e5, pcs_e5)
    e5_test_q_w = _apply_whitening(e5_test_q_emb, mu_e5, pcs_e5)
    del e5_corpus_emb, e5_test_q_emb

    e5_mat_gpu = torch.from_numpy(e5_corpus_w).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)

    def _search_e5_exact_m128(_qi: int, _qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode():
            qg = torch.from_numpy(qv).to(device=device, dtype=e5_mat_gpu.dtype)
            sims = e5_mat_gpu @ qg
            _, idx = torch.topk(sims, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    res_e5_ctrl = _eval_arm(_search_e5_exact_m128, test_q, e5_test_q_w, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    print(
        f"[control:frozen_e5_white_exact_m128] R@1={res_e5_ctrl['recall_at_1']['mean']:.4f} "
        f"R@8={res_e5_ctrl['recall_at_8']['mean']:.4f} pool@128={res_e5_ctrl['pool_recall']['mean']:.4f} "
        f"p95={res_e5_ctrl['p95_ms']:.3f}ms",
        flush=True,
    )
    del e5_mat_gpu, e5_corpus_w, e5_test_q_w
    if device.type == "cuda":
        torch.cuda.empty_cache()
    run.step(1, ctrl_e5_r8=res_e5_ctrl["recall_at_8"]["mean"], ctrl_e5_pool128=res_e5_ctrl["pool_recall"]["mean"])

    # Phase 4: 2-stage Component-Disjoint Fine-Tuning of BGE-small + 1M Encode + CUDA-Graph Bench
    run.phase("finetune_bge_small_2stage", total=2, unit="steps")
    ft_model, ft_tok, ft_stats = _finetune_bge_small_two_stage(
        corpus["bienc_pairs"],
        model_name="BAAI/bge-small-en-v1.5",
        max_length=48,
        stage1_epochs=2,
        stage1_bs=256,
        stage1_lr=4e-5,
        stage2_epochs=1,
        stage2_bs=128,
        stage2_lr=1.5e-5,
        n_hard_negs=3,
        seed=42,
    )
    run.step(1, ft_total_s=ft_stats["total_finetune_s"])

    ft_corpus_emb, ft_enc_s = _encode_texts_model(ft_model, ft_tok, corpus_texts, prefix="", use_cls=True, batch_size=1024, max_length=48, device=device)
    ft_test_q_emb, _ = _encode_texts_model(ft_model, ft_tok, test_q, prefix="", use_cls=True, batch_size=256, max_length=48, device=device)
    ft_val_q_emb, _ = _encode_texts_model(ft_model, ft_tok, val_q, prefix="", use_cls=True, batch_size=256, max_length=48, device=device)
    ft_rerank_q_emb, _ = _encode_texts_model(ft_model, ft_tok, rerank_q, prefix="", use_cls=True, batch_size=256, max_length=48, device=device)

    cg_encoder = CudaGraphQueryEncoder(ft_model, ft_tok, max_length=48, use_cls=True)
    encode_bench = cg_encoder.benchmark_vs_eager(test_q[:80])
    print(f"[encode_bench] {json.dumps(encode_bench)}", flush=True)
    run.step(
        2,
        ft_encode_1m_s=ft_enc_s,
        eager_b1_p95_ms=encode_bench["eager_batch1_p95_ms"],
        cudagraph_b1_p95_ms=encode_bench["cudagraph_batch1_p95_ms"],
    )

    # Move 1M fine-tuned embeddings to GPU FP16 (768 MB VRAM on L40S)
    ft_mat_gpu = torch.from_numpy(ft_corpus_emb).to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)

    # Tune hybrid linear fusion weight (alpha_bm25) and RRF parameters STRICTLY on val_500
    print("[tune:val] Tuning hybrid linear alpha_bm25 & RRF weights strictly on val_500...", flush=True)
    val_q_gpu = torch.from_numpy(ft_val_q_emb).to(device=device, dtype=ft_mat_gpu.dtype)
    val_dense_scores_cache = []
    val_bm25_top_cache = []
    alpha_grid = (0.0, 0.08, 0.14, 0.20, 0.28, 0.36, 0.48)
    alpha_hits8 = {a: 0 for a in alpha_grid}
    alpha_pool64 = {a: 0 for a in alpha_grid}
    alpha_pool128 = {a: 0 for a in alpha_grid}

    with torch.inference_mode():
        for vi in range(len(val_q)):
            d_sc = (ft_mat_gpu @ val_q_gpu[vi]).float()
            b_sc = bm25.score_query_into_buf(val_q[vi])
            b_max = float(b_sc.max().item())
            b_norm = b_sc / max(b_max, 1e-6) if b_max > 0.0 else b_sc
            tgt = int(val_targets[vi])
            for a in alpha_grid:
                fused = d_sc if a == 0.0 else (d_sc + a * b_norm)
                _, idx = torch.topk(fused, 128)
                ids = idx.cpu().tolist()
                if tgt in ids[:8]:
                    alpha_hits8[a] += 1
                if tgt in ids[:64]:
                    alpha_pool64[a] += 1
                if tgt in ids:
                    alpha_pool128[a] += 1

    best_alpha_bm25 = max(alpha_grid, key=lambda a: (alpha_hits8[a], alpha_pool128[a]))
    val_fusion_tuning = {
        "alpha_grid_val_r8": {str(a): round(alpha_hits8[a] / float(len(val_q)), 4) for a in alpha_grid},
        "alpha_grid_val_pool64": {str(a): round(alpha_pool64[a] / float(len(val_q)), 4) for a in alpha_grid},
        "alpha_grid_val_pool128": {str(a): round(alpha_pool128[a] / float(len(val_q)), 4) for a in alpha_grid},
        "selected_alpha_bm25": best_alpha_bm25,
    }
    print(f"[tune:val] {json.dumps(val_fusion_tuning)}", flush=True)

    # Also tune RRF (k_rrf, w_bm25) on val_500
    rrf_grid = [(20, 0.5), (20, 0.8), (20, 1.0), (40, 0.6), (40, 1.0), (60, 0.8)]
    rrf_hits8 = {cfg: 0 for cfg in rrf_grid}
    with torch.inference_mode():
        for vi in range(len(val_q)):
            d_sc = (ft_mat_gpu @ val_q_gpu[vi]).float()
            _, d_idx = torch.topk(d_sc, 128)
            b_sc = bm25.score_query_into_buf(val_q[vi])
            _, b_idx = torch.topk(b_sc, 128)
            d_list = d_idx.cpu().tolist()
            b_list = b_idx.cpu().tolist()
            tgt = int(val_targets[vi])
            for k_r, w_b in rrf_grid:
                sc_map: dict[int, float] = {}
                for r, doc_id in enumerate(d_list, start=1):
                    sc_map[doc_id] = sc_map.get(doc_id, 0.0) + 1.0 / (k_r + r)
                for r, doc_id in enumerate(b_list, start=1):
                    sc_map[doc_id] = sc_map.get(doc_id, 0.0) + w_b / (k_r + r)
                top8 = [doc_id for doc_id, _ in sorted(sc_map.items(), key=lambda kv: (-kv[1], kv[0]))[:8]]
                if tgt in top8:
                    rrf_hits8[(k_r, w_b)] += 1
    best_rrf_k, best_rrf_wb = max(rrf_grid, key=lambda cfg: rrf_hits8[cfg])
    val_fusion_tuning["selected_rrf"] = {"k": best_rrf_k, "w_bm25": best_rrf_wb, "val_r8": round(rrf_hits8[(best_rrf_k, best_rrf_wb)] / float(len(val_q)), 4)}
    del val_q_gpu

    # Phase 5: Train OOD Natural-Pool Vector-Interaction + BM25 + Lexical Reranker (M=64)
    # STRICT ZERO-LEAKAGE: mask ALL test_targets & val_targets out of reranker negative mining,
    # and strictly force_appended_outliers = 0 (drop queries whose target is outside natural top-M).
    run.phase("train_natural_pool_reranker", total=1, unit="model")
    rerank_m = 64
    test_target_set = set(int(x) for x in test_targets.tolist())
    masked_idx_tensor = torch.tensor(sorted(test_target_set | set(int(x) for x in val_targets.tolist())), device=device, dtype=torch.long)

    rr_q_gpu = torch.from_numpy(ft_rerank_q_emb).to(device=device, dtype=ft_mat_gpu.dtype)
    tr_feats_list = []
    tr_pos_list: list[int] = []
    neg_overlap_count = 0
    forced_outliers_count = 0
    skipped_misses = 0

    with torch.inference_mode():
        for ri in range(len(rerank_q)):
            d_sc = (ft_mat_gpu @ rr_q_gpu[ri]).float()
            b_sc = bm25.score_query_into_buf(rerank_q[ri])
            b_max = float(b_sc.max().item())
            b_norm = b_sc / max(b_max, 1e-6) if b_max > 0.0 else b_sc
            fused = d_sc + best_alpha_bm25 * b_norm
            # Explicitly mask ALL test & val targets from entering negative pools
            fused[masked_idx_tensor] = -1e9
            _, idx = torch.topk(fused, rerank_m)
            cand_ids = idx.cpu().tolist()
            tgt = int(rerank_targets[ri])
            if tgt not in cand_ids:
                skipped_misses += 1
                continue
            for doc_cand in cand_ids:
                if doc_cand in test_target_set:
                    neg_overlap_count += 1
            pos_local = cand_ids.index(tgt)
            c_texts = [corpus_texts[c] for c in cand_ids]
            feats = NaturalPoolHybridReranker.extract_features_gpu(
                rr_q_gpu[ri], ft_mat_gpu[idx], d_sc[idx], b_sc[idx], rerank_q[ri], c_texts, bm25.idf_map
            )
            tr_feats_list.append(feats)
            tr_pos_list.append(pos_local)

    assert neg_overlap_count == 0, f"Test target leaked into reranker negatives: {neg_overlap_count}"
    assert forced_outliers_count == 0, f"Unexpected forced outliers: {forced_outliers_count}"
    verified_zero_test_neg_overlap = bool(neg_overlap_count == 0)

    # Extract val features for early stopping & blend tuning (only val_500, never test!)
    val_q_gpu = torch.from_numpy(ft_val_q_emb).to(device=device, dtype=ft_mat_gpu.dtype)
    val_feats_list, val_base_list, val_pos_list = [], [], []
    with torch.inference_mode():
        for vi in range(len(val_q)):
            d_sc = (ft_mat_gpu @ val_q_gpu[vi]).float()
            b_sc = bm25.score_query_into_buf(val_q[vi])
            b_max = float(b_sc.max().item())
            b_norm = b_sc / max(b_max, 1e-6) if b_max > 0.0 else b_sc
            fused = d_sc + best_alpha_bm25 * b_norm
            top_v, idx = torch.topk(fused, rerank_m)
            cand_ids = idx.cpu().tolist()
            tgt = int(val_targets[vi])
            pos_local = cand_ids.index(tgt) if tgt in cand_ids else -1
            c_texts = [corpus_texts[c] for c in cand_ids]
            feats = NaturalPoolHybridReranker.extract_features_gpu(
                val_q_gpu[vi], ft_mat_gpu[idx], d_sc[idx], b_sc[idx], val_q[vi], c_texts, bm25.idf_map
            )
            val_feats_list.append(feats)
            val_base_list.append(top_v.float())
            val_pos_list.append(pos_local)
    del rr_q_gpu, val_q_gpu

    reranker = NaturalPoolHybridReranker(hidden=64, seed=0, device=device)
    rerank_stats = reranker.fit_listwise(
        tr_feats_list, tr_pos_list, val_feats_list, val_base_list, val_pos_list, epochs=35, lr=3e-3
    )
    rerank_stats["skipped_natural_misses"] = skipped_misses
    rerank_stats["force_appended_outliers"] = int(forced_outliers_count)
    rerank_stats["test_neg_overlap_count"] = int(neg_overlap_count)
    rerank_stats["verified_zero_test_neg_overlap"] = verified_zero_test_neg_overlap
    print(f"[reranker] {json.dumps(rerank_stats)}", flush=True)
    del tr_feats_list, val_feats_list, val_base_list
    run.step(1, rerank_nat_train_q=rerank_stats["natural_train_queries"], rerank_val_r8=rerank_stats["val_blend_r8"])

    # Phase 6: Evaluate ALL 1M Arms (Pre-embedded AND True End-to-End Batch-1!)
    run.phase("eval_1m_hybrid_and_e2e", total=6, unit="arms")
    arms_summary: dict[str, Any] = {}
    arm_hits_r8: dict[str, list[bool]] = {"frozen_e5_white_exact_m128": res_e5_ctrl["hits_r8"]}
    arm_hits_pool: dict[str, list[bool]] = {"frozen_e5_white_exact_m128": res_e5_ctrl["hits_pool"]}

    def _pack_arm(name: str, res: dict[str, Any], timing_scope: str, pool_m: int) -> None:
        arm_hits_r8[name] = res["hits_r8"]
        arm_hits_pool[name] = res["hits_pool"]
        arms_summary[name] = {
            "timing_scope": timing_scope,
            "ci_scope": "partition_5x200_single_corpus_student_t_df4",
            "pool_m": pool_m,
            "recall_at_1": res["recall_at_1"],
            "recall_at_8": res["recall_at_8"],
            "mrr": res["mrr"],
            "pool_recall": res["pool_recall"],
            "p50_ms": res["p50_ms"],
            "p95_ms": res["p95_ms"],
            "p99_ms": res["p99_ms"],
            "mean_ms": res["mean_ms"],
            "mcnemar_vs_frozen_e5": _exact_mcnemar(res["hits_r8"], res_e5_ctrl["hits_r8"]),
            "hits_r8_bitmask": _pack_hits(res["hits_r8"]),
        }
        print(
            f"[arm:{name}] R@1={res['recall_at_1']['mean']:.4f} R@8={res['recall_at_8']['mean']:.4f} "
            f"(CI95=[{res['recall_at_8']['ci95_lo']:.4f},{res['recall_at_8']['ci95_hi']:.4f}]) "
            f"pool@{pool_m}={res['pool_recall']['mean']:.4f} p95={res['p95_ms']:.3f}ms ({timing_scope})",
            flush=True,
        )

    _pack_arm("frozen_e5_white_exact_m128", res_e5_ctrl, "pre_embedded_exact_gpu_fp16", 128)

    # Arm 1: Exact GPU BM25 only (1M)
    def _arm_bm25_m128(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        ids, _ = bm25.topk(qt, k=128)
        lst = ids.tolist()
        return lst[:8], lst

    res_bm25 = _eval_arm(_arm_bm25_m128, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("bm25_only_m128", res_bm25, "e2e_raw_text_gpu_bm25", 128)
    run.step(1, bm25_r8=res_bm25["recall_at_8"]["mean"], bm25_p95_ms=res_bm25["p95_ms"])

    # Arm 2: Fine-tuned BGE-small Dense Exact GPU (pre-embedded & true E2E CUDA-graph)
    def _arm_ft_dense_pre(_qi: int, _qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode():
            qg = torch.from_numpy(qv).to(device=device, dtype=ft_mat_gpu.dtype)
            sims = ft_mat_gpu @ qg
            _, idx = torch.topk(sims, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    def _arm_ft_dense_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = cg_encoder.encode_gpu_fp16(qt).squeeze(0)
            sims = ft_mat_gpu @ qg
            _, idx = torch.topk(sims, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    res_ft_dense_pre = _eval_arm(_arm_ft_dense_pre, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("ft_bge_small_dense_exact_m128_pre", res_ft_dense_pre, "pre_embedded_exact_gpu_fp16", 128)
    res_ft_dense_e2e = _eval_arm(_arm_ft_dense_e2e, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("ft_bge_small_dense_exact_m128_e2e", res_ft_dense_e2e, "e2e_batch1_cudagraph_encode_plus_exact_gpu", 128)
    run.step(2, ft_dense_r8=res_ft_dense_e2e["recall_at_8"]["mean"], ft_dense_e2e_p95_ms=res_ft_dense_e2e["p95_ms"])

    # Arm 3: Hybrid RRF (top-128 dense + top-128 BM25, true E2E)
    def _arm_hybrid_rrf_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = cg_encoder.encode_gpu_fp16(qt).squeeze(0)
            d_sc = ft_mat_gpu @ qg
            _, d_idx = torch.topk(d_sc, 128)
            b_sc = bm25.score_query_into_buf(qt)
            _, b_idx = torch.topk(b_sc, 128)
            d_list = d_idx.cpu().tolist()
            b_list = b_idx.cpu().tolist()
            sc_map: dict[int, float] = {}
            for r, doc_id in enumerate(d_list, start=1):
                sc_map[doc_id] = sc_map.get(doc_id, 0.0) + 1.0 / (best_rrf_k + r)
            for r, doc_id in enumerate(b_list, start=1):
                sc_map[doc_id] = sc_map.get(doc_id, 0.0) + best_rrf_wb / (best_rrf_k + r)
            ranked = [doc_id for doc_id, _ in sorted(sc_map.items(), key=lambda kv: (-kv[1], kv[0]))]
            return ranked[:8], ranked[:128]

    res_rrf_e2e = _eval_arm(_arm_hybrid_rrf_e2e, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_rrf_m128_e2e", res_rrf_e2e, "e2e_batch1_cudagraph_encode_plus_dense_bm25_rrf", 128)
    run.step(3, hybrid_rrf_r8=res_rrf_e2e["recall_at_8"]["mean"], hybrid_rrf_e2e_p95_ms=res_rrf_e2e["p95_ms"])

    # Arm 4: Direct 1M GPU Linear Hybrid (dense + alpha * bm25_norm), pre-embedded & true E2E
    def _arm_hybrid_linear_pre(_qi: int, qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode():
            qg = torch.from_numpy(qv).to(device=device, dtype=ft_mat_gpu.dtype)
            d_sc = (ft_mat_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            b_max = b_sc.max().clamp_min(1e-6)
            fused = d_sc + best_alpha_bm25 * (b_sc / b_max)
            _, idx = torch.topk(fused, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    def _arm_hybrid_linear_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = cg_encoder.encode_gpu_fp16(qt).squeeze(0)
            d_sc = (ft_mat_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            b_max = b_sc.max().clamp_min(1e-6)
            fused = d_sc + best_alpha_bm25 * (b_sc / b_max)
            _, idx = torch.topk(fused, 128)
            ids = idx.cpu().tolist()
            return ids[:8], ids

    res_lin_pre = _eval_arm(_arm_hybrid_linear_pre, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_linear_m128_pre", res_lin_pre, "pre_embedded_exact_gpu_dense_plus_gpu_bm25", 128)
    res_lin_e2e = _eval_arm(_arm_hybrid_linear_e2e, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_linear_m128_e2e", res_lin_e2e, "e2e_batch1_cudagraph_encode_plus_dense_bm25_linear", 128)
    run.step(4, hybrid_lin_r8=res_lin_e2e["recall_at_8"]["mean"], hybrid_lin_pool128=res_lin_e2e["pool_recall"]["mean"], hybrid_lin_e2e_p95_ms=res_lin_e2e["p95_ms"])

    # Arm 5: Direct 1M GPU Linear Hybrid + Natural-Pool Reranker (M=64), pre-embedded & true E2E
    def _arm_hybrid_rerank_pre(_qi: int, qt: str, qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.inference_mode():
            qg = torch.from_numpy(qv).to(device=device, dtype=ft_mat_gpu.dtype)
            d_sc = (ft_mat_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            b_max = b_sc.max().clamp_min(1e-6)
            fused = d_sc + best_alpha_bm25 * (b_sc / b_max)
            top_v, idx = torch.topk(fused, rerank_m)
            cand_ids = idx.cpu().tolist()
            c_texts = [corpus_texts[c] for c in cand_ids]
            feats = NaturalPoolHybridReranker.extract_features_gpu(
                qg, ft_mat_gpu[idx], d_sc[idx], b_sc[idx], qt, c_texts, bm25.idf_map
            )
            r_sc = reranker.score_candidates(feats, top_v.float())
            _, loc = torch.topk(r_sc, 8)
            top8 = [cand_ids[int(j)] for j in loc.cpu().tolist()]
            return top8, cand_ids

    def _arm_hybrid_rerank_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = cg_encoder.encode_gpu_fp16(qt).squeeze(0)
            d_sc = (ft_mat_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            b_max = b_sc.max().clamp_min(1e-6)
            fused = d_sc + best_alpha_bm25 * (b_sc / b_max)
            top_v, idx = torch.topk(fused, rerank_m)
            cand_ids = idx.cpu().tolist()
            c_texts = [corpus_texts[c] for c in cand_ids]
            feats = NaturalPoolHybridReranker.extract_features_gpu(
                qg, ft_mat_gpu[idx], d_sc[idx], b_sc[idx], qt, c_texts, bm25.idf_map
            )
            r_sc = reranker.score_candidates(feats, top_v.float())
            _, loc = torch.topk(r_sc, 8)
            top8 = [cand_ids[int(j)] for j in loc.cpu().tolist()]
            return top8, cand_ids

    res_rr_pre = _eval_arm(_arm_hybrid_rerank_pre, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_linear_rerank_m64_pre", res_rr_pre, "pre_embedded_exact_gpu_hybrid_plus_rerank_m64", rerank_m)
    res_rr_e2e = _eval_arm(_arm_hybrid_rerank_e2e, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_linear_rerank_m64_e2e", res_rr_e2e, "e2e_batch1_cudagraph_encode_plus_hybrid_rerank_m64", rerank_m)
    run.step(5, headline_e2e_r8=res_rr_e2e["recall_at_8"]["mean"], headline_e2e_p95_ms=res_rr_e2e["p95_ms"])

    # Arm 6: Direct 1M GPU Linear Hybrid + Natural-Pool Reranker (M=128) (replaces slow lossy CPU HNSW per #13939)
    def _arm_hybrid_rerank_m128_e2e(_qi: int, qt: str, _qv: np.ndarray) -> tuple[list[int], list[int]]:
        with torch.no_grad():
            qg = cg_encoder.encode_gpu_fp16(qt).squeeze(0)
            d_sc = (ft_mat_gpu @ qg).float()
            b_sc = bm25.score_query_into_buf(qt)
            b_max = b_sc.max().clamp_min(1e-6)
            fused = d_sc + best_alpha_bm25 * (b_sc / b_max)
            top_v, idx = torch.topk(fused, 128)
            cand_ids = idx.cpu().tolist()
            c_texts = [corpus_texts[c] for c in cand_ids]
            feats = NaturalPoolHybridReranker.extract_features_gpu(
                qg, ft_mat_gpu[idx], d_sc[idx], b_sc[idx], qt, c_texts, bm25.idf_map
            )
            r_sc = reranker.score_candidates(feats, top_v.float())
            _, loc = torch.topk(r_sc, 8)
            top8 = [cand_ids[int(j)] for j in loc.cpu().tolist()]
            return top8, cand_ids

    res_rr128_e2e = _eval_arm(_arm_hybrid_rerank_m128_e2e, test_q, ft_test_q_emb, test_targets, n_seeds, q_per_seed, sync_cuda=(device.type == "cuda"))
    _pack_arm("hybrid_linear_rerank_m128_e2e", res_rr128_e2e, "e2e_batch1_cudagraph_encode_plus_hybrid_rerank_m128", 128)
    hnsw_build_s = 0.0
    corpus_hashes = {
        "ordered_corpus_sha256": _ordered_texts_sha256(corpus_texts),
        "ordered_test_q_sha256": _ordered_texts_sha256(test_q),
        "ordered_test_targets_sha256": _ordered_ints_sha256(test_targets),
    }
    print(f"[corpus_hashes] {json.dumps(corpus_hashes)}", flush=True)
    top8_flip_audit = {
        "rerank_m64_vs_hybrid_linear": _top8_flip_rates(res_lin_e2e["top8_lists"], res_rr_e2e["top8_lists"]),
        "rerank_m128_vs_hybrid_linear": _top8_flip_rates(res_lin_e2e["top8_lists"], res_rr128_e2e["top8_lists"]),
    }
    print(f"[top8_flip_audit] {json.dumps(top8_flip_audit)}", flush=True)
    run.step(6, headline_m128_r8=res_rr128_e2e["recall_at_8"]["mean"], headline_m128_e2e_p95_ms=res_rr128_e2e["p95_ms"])

    # Additional pairwise McNemar comparisons (hybrid & reranker vs fine-tuned dense)
    pairwise_mcnemar = {
        "hybrid_linear_vs_ft_dense": _exact_mcnemar(res_lin_e2e["hits_r8"], res_ft_dense_e2e["hits_r8"]),
        "hybrid_rerank_vs_hybrid_linear": _exact_mcnemar(res_rr_e2e["hits_r8"], res_lin_e2e["hits_r8"]),
        "hybrid_rerank_vs_ft_dense": _exact_mcnemar(res_rr_e2e["hits_r8"], res_ft_dense_e2e["hits_r8"]),
        "hybrid_rerank_vs_frozen_e5": _exact_mcnemar(res_rr_e2e["hits_r8"], res_e5_ctrl["hits_r8"]),
        "ft_dense_vs_frozen_e5": _exact_mcnemar(res_ft_dense_e2e["hits_r8"], res_e5_ctrl["hits_r8"]),
    }

    # Slice diagnostics & worst-case failure examples
    slice_diag = _slice_diagnostics(
        test_q,
        corpus_texts,
        test_targets,
        {
            "frozen_e5": res_e5_ctrl["hits_r8"],
            "bm25_only": res_bm25["hits_r8"],
            "ft_dense": res_ft_dense_e2e["hits_r8"],
            "hybrid_linear": res_lin_e2e["hits_r8"],
            "hybrid_rerank_m64": res_rr_e2e["hits_r8"],
        },
    )
    sample_misses = []
    for qi, hit in enumerate(res_rr_e2e["hits_r8"]):
        if not hit and len(sample_misses) < 10:
            sample_misses.append(
                {
                    "qi": qi,
                    "in_pool64": bool(res_rr_e2e["hits_pool"][qi]),
                    "in_pool128": bool(res_lin_e2e["hits_pool"][qi]),
                    "query": test_q[qi][:120],
                    "target": corpus_texts[int(test_targets[qi])][:120],
                }
            )

    run.flush()

    payload = {
        "hardware": hw,
        "guardrails": guard_summary,
        "corpus_hashes": corpus_hashes,
        "corpus_counts": corpus["counts"],
        "bm25_stats": {"build_s": bm25.build_s, "nnz": bm25.nnz, "vocab_size": bm25.vocab_size},
        "finetune_stats": ft_stats,
        "encode_latency_bench": encode_bench,
        "val_fusion_tuning": val_fusion_tuning,
        "reranker_stats": rerank_stats,
        "top8_flip_audit": top8_flip_audit,
        "hnsw_build_s": hnsw_build_s,
        "arms": arms_summary,
        "pairwise_mcnemar": pairwise_mcnemar,
        "slice_diagnostics": slice_diag,
        "sample_misses": sample_misses,
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
    }

    os.makedirs("results", exist_ok=True)
    out_path = Path("results/lane2_se_csn_1m_hybrid.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== LANE2_SE_CSN_1M_HYBRID_JSON_START ===", flush=True)
    print(json.dumps(payload, separators=(",", ":")), flush=True)
    print("=== LANE2_SE_CSN_1M_HYBRID_JSON_END ===", flush=True)
    return payload


def main() -> None:
    run_benchmark()


if __name__ == "__main__":
    main()
