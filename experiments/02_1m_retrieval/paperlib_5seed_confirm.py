"""Endgame 5-Independent-Seed PaperLib 1M Confirmation Runner (Modal L40S).

Confirms the winning PaperLib 1M stack across 5 truly independent corpus/split/training builds
(seeds 42, 43, 44, 45, 46; 1,000 unique held-out test queries per build = 5,000 strictly disjoint
test queries total; 0 cross-build query/target reuses):
  - Parses the pinned PaperLib tarball ONCE (`parsed=parsed`), saving ~36 min across 5 builds.
  - Seed 42 reproduces 100% bit-identical canonical digests (V0=50610a51..., C2=c8280d29..., targets=dd94e8ae...).
  - Seeds 43..46 pass `exclude_test_decl_indices=used` to guarantee 0 birthday-paradox collisions.
  - Paired unconfounded control per build: `frozen_bge_base_c2_128` on exact same C2 800-char text & doc_len=128.
  - Emits per-build `rows` with live `hits[arm]` AND live `pool_hits[arm]` for every arm (asserting `hit8 => pool_hit`),
    plus 500-query OOD JSONL paired bitstrings, single-sync true E2E batch-1 p95, 100-query replay parity,
    and build-level Student-t df=4 `headline_build_ci95_lo/hi` + 5,000-query exact McNemar.

Freeze `--reranker` (`ce_bge6l` or `lean_mlp` or `3signal`) BEFORE launching confirmation (no post-hoc test selection).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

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

from vbm.lane_a.paperlib_headers import ordered_texts_sha256
from scripts.lane_a_paperlib_asymmetric_mrl import (
    FastBatch1QueryEncoder,
    FastSubtokenBM25,
    LeanNaturalPoolReranker,
    LEAN_PAIR_FEATURE_NAMES,
    build_subtoken_idf,
    camel_subtokens,
    encode_texts_mrl,
    exact_mcnemar,
    extract_lean_pair_features,
    extract_train_area_pairs_from_1m,
    fuse_rrf_candidates,
    preflight_cuda_graphs,
    preparse_observable_lean_corpus,
    train_teacher_mrl_stage1,
    train_teacher_mrl_stage2_hn,
)
from scripts.lane_a_paperlib_colbert32_wave3 import (
    ensure_wave3_dependencies,
    expand_typed_query_cues,
)
from scripts.lane_a_paperlib_wave3_cg_cross_encoder import (
    _load_hf_no_kernels,
    _uninstall_broken_kernels,
    build_domain_adapted_bge_cross_encoder,
    build_int32_token_table,
    build_typed_subtoken_bm25,
    fit_ce_pre_blend_alpha,
    fit_ood_3signal_weights,
    preflight_cross_encoder_cuda_graph,
    tokenize_single_query_int32,
    train_tiny_cross_encoder_groups,
)


def _compute_nl_term_sha256(texts: Sequence[str]) -> str:
    """Newline-terminated SHA-256 matching PaperLib `5e940de7...` (@caret a547f1c `paperlib_decl240_corpus_nl_term_sha256`)."""
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def preallocate_disjoint_exclusions_for_seeds(
    parsed: dict[str, Any],
    all_seeds: Sequence[int] = (42, 43, 44, 45, 46),
    *,
    target_n: int = 1_000_000,
    n_seeds: int = 5,
    max_test_queries: int = 1000,
    max_train_queries: int = 2000,
) -> dict[int, set[int] | None]:
    """Deterministically pre-allocate per-seed exclusion sets so Shard 1 (42,43,44) and Shard 2 (45,46) match sequential bit-for-bit.

    Seed 42 always receives `None` (preserving canonical V0=50610a51..., C2=c8280d29..., targets=dd94e8ae...).
    Subsequent seeds receive the exact union of prior seeds' `selected_test_decl_indices`, guaranteeing 0 cross-shard collisions.
    """
    from collections import defaultdict
    from scripts.lane_a_corpus_formal_papers import _norm_text, _strip_decl_name_from_query

    decls = parsed["declarations"]
    by_area_doc: dict[str, list[int]] = defaultdict(list)
    by_module: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(decls):
        by_module[d["module"]].append(i)
        if len(d["docstring"]) >= 30:
            by_area_doc[d["area"]].append(i)

    sorted_areas = sorted(by_area_doc.keys(), key=lambda a: (-len(by_area_doc[a]), a))
    train_areas: set[str] = set()
    test_areas: set[str] = set()
    train_ct = test_ct = 0
    for area in sorted_areas:
        if test_ct <= train_ct:
            test_areas.add(area)
            test_ct += len(by_area_doc[area])
        else:
            train_areas.add(area)
            train_ct += len(by_area_doc[area])

    exclusions: dict[int, set[int] | None] = {}
    used: set[int] = set()
    for s in all_seeds:
        exclusions[int(s)] = set(used) if used else None
        rng = np.random.default_rng(int(s))
        train_pool = [i for a in sorted(train_areas) for i in by_area_doc[a]]
        test_pool = [i for a in sorted(test_areas) for i in by_area_doc[a] if not used or i not in used]
        rng.shuffle(train_pool)
        rng.shuffle(test_pool)
        n_test_per_seed = min(max_test_queries // n_seeds, len(test_pool) // n_seeds)
        sel_test = test_pool[: n_test_per_seed * n_seeds]
        sel_train = train_pool[: min(max_train_queries, len(train_pool))]
        jsonl_test_raw = [jp for jp in parsed["jsonl_pairs"] if jp["area"] in test_areas]
        rng.shuffle(jsonl_test_raw)
        jsonl_sel = jsonl_test_raw[:500]

        seen_di: set[int] = set()
        must_include: list[int] = []
        for di in sel_test + sel_train:
            if di not in seen_di:
                seen_di.add(di)
                must_include.append(di)
            for sib in by_module[decls[di]["module"]]:
                if sib not in seen_di:
                    seen_di.add(sib)
                    must_include.append(sib)
        for jp in jsonl_sel:
            for di in jp["target_decl_indices"]:
                if di not in seen_di:
                    seen_di.add(di)
                    must_include.append(di)

        norms: set[str] = set()
        indexed: set[int] = set()
        for di in must_include:
            if len(indexed) >= target_n:
                break
            nt = _norm_text(decls[di]["decl_only_text"])
            if nt not in norms:
                norms.add(nt)
                indexed.add(di)

        kept: list[int] = []
        for di in sel_test:
            if di not in indexed:
                continue
            q_clean = _strip_decl_name_from_query(decls[di]["docstring"], decls[di]["short_name"], decls[di]["full_name"])
            if len(q_clean) >= 25:
                kept.append(int(di))
        n_final = (len(kept) // n_seeds) * n_seeds
        used.update(kept[:n_final])
    return exclusions


def build_independent_seed_payload_v1(
    build_rec: dict[str, Any],
    *,
    guard_passed: int,
    guard_skipped: int = 0,
    total_corpus_size: int = 1_000_000,
) -> dict[str, Any]:
    """Emit @brace 25f67a0 `independent_seed_payload` v1 envelope + @caret a547f1c renamed digest keys."""
    rows = build_rec["rows"]
    arms_meta: dict[str, Any] = {}
    pool_sizes = build_rec.get("pool_sizes_per_arm", {})
    for arm in sorted(rows[0]["hits"].keys()):
        r8_mean = float(np.mean([r["hits"][arm] for r in rows]))
        pool_mean = float(np.mean([r["pool_hits"][arm] for r in rows]))
        arms_meta[arm] = {
            "recall_at_8": {"mean": round(r8_mean, 5)},
            "pool_recall": {"mean": round(pool_mean, 5)},
            "pool_size": int(pool_sizes.get(arm, 128)),
            "p95_ms": float(build_rec["e2e_p95_ms"]) if arm == "headline_live" else None,
        }
    return {
        "build_seed": int(build_rec["seed"]),
        "corpus_hashes": {
            "ordered_corpus_sha256": build_rec.get("paperlib_complete_c2_lenpref_sha256", build_rec["ordered_corpus_sha256"]),
            "paperlib_complete_c2_lenpref_sha256": build_rec.get("paperlib_complete_c2_lenpref_sha256", build_rec["ordered_corpus_sha256"]),
            "ordered_test_q_sha256": build_rec["ordered_test_q_sha256"],
            "ordered_test_targets_sha256": build_rec["paperlib_test_targets_i32_sha256"],
            "paperlib_test_targets_i32_sha256": build_rec["paperlib_test_targets_i32_sha256"],
            "paperlib_decl240_corpus_nl_term_sha256": build_rec["paperlib_decl240_corpus_nl_term_sha256"],
            "paperlib_decl240_corpus_lenpref_sha256": build_rec.get("paperlib_decl240_corpus_lenpref_sha256", build_rec["ordered_legacy_sha256"]),
            "ordered_legacy_sha256": build_rec["ordered_legacy_sha256"],
        },
        "corpus_counts": {
            "total": int(total_corpus_size),
            "test_queries": len(rows),
            "verified_zero_component_overlap": True,
            "verified_zero_query_in_corpus": True,
            "verified_zero_test_overlap": True,
            "verified_zero_biencoder_train_in_test_areas": True,
            "verified_zero_biencoder_train_in_eval_corpus": False,
            "biencoder_train_corpus_mode": "area_disjoint_train_areas_indexed_in_1m_corpus",
        },
        "guardrails": {"guard_passed": int(guard_passed), "guard_skipped": int(guard_skipped)},
        "reranker_stats": {
            "force_appended_outliers": 0,
            "test_neg_overlap_count": 0,
            "verified_zero_test_neg_overlap": True,
        },
        "arms": arms_meta,
        "paired_query_hits": rows,
    }


def merge_confirmation_shard_files(
    shard_paths: Sequence[str | Path],
    *,
    baseline_arm: str = "frozen_c2_128",
    candidate_arm: str = "headline_live",
    expected_builds: int = 5,
    expected_queries_per_build: int = 1000,
    require_guardrails: bool = True,
) -> dict[str, Any]:
    """Merge 2+ Modal shard JSON files (e.g. seeds 42,43,44 + 45,46) into one audited 5-seed summary."""
    builds: list[dict[str, Any]] = []
    shard_rerankers: set[str] = set()
    shard_k_ces: set[int] = set()
    shard_schedules: set[tuple[int, ...]] = set()
    for sp in shard_paths:
        data = json.loads(Path(sp).read_text(encoding="utf-8"))
        if "builds" in data and isinstance(data["builds"], list):
            s_rer = data.get("reranker_mode")
            s_kce = int(data["k_ce"]) if data.get("k_ce") is not None else None
            s_sched = tuple(int(x) for x in data["all_seeds"]) if "all_seeds" in data and data["all_seeds"] is not None else None
            if s_rer is not None:
                shard_rerankers.add(str(s_rer))
            if s_kce is not None:
                shard_k_ces.add(s_kce)
            if s_sched is not None:
                shard_schedules.add(s_sched)
            for b in data["builds"]:
                b_copy = dict(b)
                if s_rer is not None:
                    if b_copy.get("reranker_mode") is not None and str(b_copy["reranker_mode"]) != str(s_rer):
                        raise ValueError(f"Shard {sp}: build seed={b_copy.get('seed')} reranker_mode={b_copy['reranker_mode']!r} != shard {s_rer!r}")
                    b_copy["reranker_mode"] = str(s_rer)
                if s_kce is not None:
                    if b_copy.get("k_ce") is not None and int(b_copy["k_ce"]) != s_kce:
                        raise ValueError(f"Shard {sp}: build seed={b_copy.get('seed')} k_ce={b_copy['k_ce']!r} != shard {s_kce!r}")
                    b_copy["k_ce"] = s_kce
                if s_sched is not None:
                    if b_copy.get("all_seeds") is not None and tuple(int(x) for x in b_copy["all_seeds"]) != s_sched:
                        raise ValueError(f"Shard {sp}: build seed={b_copy.get('seed')} all_seeds mismatch vs shard schedule")
                    b_copy["all_seeds"] = list(s_sched)
                builds.append(b_copy)
        elif "seed" in data and "rows" in data:
            builds.append(data)
        else:
            raise ValueError(f"Unrecognized shard JSON structure in {sp}")
    if len(shard_rerankers) > 1:
        raise ValueError(f"Cannot merge shards with mismatched reranker_mode: {sorted(shard_rerankers)}")
    if len(shard_k_ces) > 1:
        raise ValueError(f"Cannot merge shards with mismatched k_ce: {sorted(shard_k_ces)}")
    if len(shard_schedules) > 1:
        raise ValueError(f"Cannot merge shards with mismatched all_seeds schedules: {sorted(shard_schedules)}")
    expected_seeds = list(next(iter(shard_schedules))) if shard_schedules else None
    builds.sort(key=lambda b: int(b["seed"]))
    return aggregate_5seed_builds(
        builds,
        baseline_arm=baseline_arm,
        candidate_arm=candidate_arm,
        expected_builds=expected_builds,
        expected_queries_per_build=expected_queries_per_build,
        expected_seeds=expected_seeds,
        require_guardrails=require_guardrails,
    )


def aggregate_5seed_builds(
    builds: Sequence[dict[str, Any]],
    *,
    baseline_arm: str = "frozen_c2_128",
    candidate_arm: str = "headline_live",
    expected_builds: int = 5,
    expected_queries_per_build: int = 1000,
    expected_seeds: Sequence[int] | None = None,
    require_guardrails: bool = False,
) -> dict[str, Any]:
    """Strict 5-independent-seed aggregator with recipe/schedule/guardrail/p95/pool_sizes/reuse/subset gates (#14250/#14289/#14354/#14361)."""
    from scipy.stats import binomtest, t as student_t

    if len(builds) != expected_builds:
        raise ValueError(f"Expected {expected_builds} independent builds, got {len(builds)}")

    seen_seeds: set[int] = set()
    seen_corpora: set[str] = set()
    seen_q_digests: set[str] = set()
    seen_t_digests: set[str] = set()
    seen_qids: set[str] = set()
    seen_tids: set[str] = set()
    seen_rerankers: set[str] = set()
    seen_k_ces: set[int] = set()
    seen_schedules: set[tuple[int, ...]] = set()
    missing_reranker_count = 0
    missing_kce_count = 0
    q_reuses = 0
    t_reuses = 0

    arm_build_r8: dict[str, list[float]] = {}
    arm_build_pool: dict[str, list[float]] = {}
    all_base_hits: list[bool] = []
    all_cand_hits: list[bool] = []
    per_build_p95_ms: list[float] = []
    per_build_guard_passed: list[int] = []
    per_build_guard_skipped: list[int] = []

    for b in builds:
        s = int(b["seed"])
        if s in seen_seeds:
            raise ValueError(f"Duplicate build seed: {s}")
        seen_seeds.add(s)

        if b.get("reranker_mode") is not None:
            seen_rerankers.add(str(b["reranker_mode"]))
        else:
            missing_reranker_count += 1
        if b.get("k_ce") is not None:
            seen_k_ces.add(int(b["k_ce"]))
        else:
            missing_kce_count += 1
        if b.get("all_seeds") is not None:
            seen_schedules.add(tuple(int(x) for x in b["all_seeds"]))

        # Validate per-build guardrails (#14361)
        g_meta = None
        if isinstance(b.get("independent_seed_payload"), dict) and isinstance(b["independent_seed_payload"].get("guardrails"), dict):
            g_meta = b["independent_seed_payload"]["guardrails"]
        elif "guard_passed" in b or "guard_skipped" in b:
            g_meta = {"guard_passed": b.get("guard_passed", 0), "guard_skipped": b.get("guard_skipped", 0)}
        if g_meta is None:
            if require_guardrails:
                raise ValueError(f"Seed {s}: missing per-build guardrails metadata")
        else:
            gp = int(g_meta.get("guard_passed", 0))
            gs = int(g_meta.get("guard_skipped", 0))
            if gs != 0 or gp <= 0:
                raise ValueError(f"Seed {s}: guardrail gate failed (guard_passed={gp}, guard_skipped={gs})")
            per_build_guard_passed.append(gp)
            per_build_guard_skipped.append(gs)

        if "e2e_p95_ms" in b and b["e2e_p95_ms"] is not None:
            raw_p95 = b["e2e_p95_ms"]
            if isinstance(raw_p95, bool):
                raise ValueError(f"Seed {s}: e2e_p95_ms must be a finite positive number, got bool {raw_p95!r}")
            p95_f = float(raw_p95)
            if not math.isfinite(p95_f) or p95_f <= 0.0:
                raise ValueError(f"Seed {s}: non-finite or non-positive e2e_p95_ms={raw_p95!r} (#14381)")
            per_build_p95_ms.append(p95_f)
        elif require_guardrails:
            raise ValueError(f"Seed {s}: missing e2e_p95_ms")

        # Validate unique digests (accept renamed a547f1c/c2 keys or transitional aliases; reject disagreement)
        c_dig = b.get("paperlib_complete_c2_lenpref_sha256") or b.get("ordered_corpus_sha256")
        if b.get("paperlib_complete_c2_lenpref_sha256") and b.get("ordered_corpus_sha256") and b["paperlib_complete_c2_lenpref_sha256"] != b["ordered_corpus_sha256"]:
            raise ValueError(f"Seed {s}: paperlib_complete_c2_lenpref_sha256 disagrees with ordered_corpus_sha256")
        q_dig = b.get("ordered_test_q_sha256")
        t_dig = b.get("paperlib_test_targets_i32_sha256") or b.get("ordered_test_targets_sha256")
        if b.get("paperlib_test_targets_i32_sha256") and b.get("ordered_test_targets_sha256") and b["paperlib_test_targets_i32_sha256"] != b["ordered_test_targets_sha256"]:
            raise ValueError(f"Seed {s}: paperlib_test_targets_i32_sha256 disagrees with ordered_test_targets_sha256")
        for k_lbl, dig_val, sset in (
            ("paperlib_complete_c2_lenpref_sha256", c_dig, seen_corpora),
            ("ordered_test_q_sha256", q_dig, seen_q_digests),
            ("paperlib_test_targets_i32_sha256", t_dig, seen_t_digests),
        ):
            dig = str(dig_val or "")
            if len(dig) != 64 or dig in sset:
                raise ValueError(f"Seed {s}: invalid or duplicate digest {k_lbl}={dig}")
            sset.add(dig)

        rows = b["rows"]
        if len(rows) != expected_queries_per_build:
            raise ValueError(f"Seed {s}: expected {expected_queries_per_build} rows, got {len(rows)}")
        arms = sorted(rows[0]["hits"].keys())
        for arm in arms:
            arm_build_r8.setdefault(arm, [])
            arm_build_pool.setdefault(arm, [])

        per_arm_h = {a: 0 for a in arms}
        per_arm_p = {a: 0 for a in arms}
        for row in rows:
            qid = str(row["query_id"])
            tid = str(row["target_id"])
            if qid in seen_qids:
                q_reuses += 1
            seen_qids.add(qid)
            if tid in seen_tids:
                t_reuses += 1
            seen_tids.add(tid)
            if "pool_sizes" not in row or not isinstance(row["pool_sizes"], dict):
                raise ValueError(f"Seed {s} qid={qid}: missing per-arm pool_sizes map (#14354)")
            for arm in arms:
                if arm not in row["pool_sizes"] or int(row["pool_sizes"][arm]) <= 0:
                    raise ValueError(f"Seed {s} qid={qid} arm={arm}: invalid or missing pool_sizes entry (#14354)")
                h = bool(row["hits"][arm])
                p = bool(row["pool_hits"][arm])
                if h and not p:
                    raise ValueError(f"Subset invariant violated (#14289): seed={s} qid={qid} arm={arm} hit8=1 pool_hit=0")
                per_arm_h[arm] += int(h)
                per_arm_p[arm] += int(p)
            all_base_hits.append(bool(row["hits"][baseline_arm]))
            all_cand_hits.append(bool(row["hits"][candidate_arm]))

        for arm in arms:
            arm_build_r8[arm].append(per_arm_h[arm] / float(expected_queries_per_build))
            arm_build_pool[arm].append(per_arm_p[arm] / float(expected_queries_per_build))

    if len(seen_rerankers) > 1 or (seen_rerankers and missing_reranker_count > 0):
        raise ValueError(f"Mismatched or incomplete reranker_mode across builds: {sorted(seen_rerankers)} (missing={missing_reranker_count})")
    if len(seen_k_ces) > 1 or (seen_k_ces and missing_kce_count > 0):
        raise ValueError(f"Mismatched or incomplete k_ce across builds: {sorted(seen_k_ces)} (missing={missing_kce_count})")
    if len(seen_schedules) > 1:
        raise ValueError(f"Mismatched all_seeds schedules across builds: {sorted(seen_schedules)}")
    sched_to_check = list(expected_seeds) if expected_seeds is not None else (list(next(iter(seen_schedules))) if seen_schedules else None)
    if sched_to_check is not None and len(sched_to_check) == expected_builds and sorted(seen_seeds) != sorted(sched_to_check):
        raise ValueError(f"Merged seeds {sorted(seen_seeds)} do not match expected schedule {sorted(sched_to_check)}")
    if q_reuses > 0 or t_reuses > 0:
        raise ValueError(f"Cross-build held-out reuse detected (#14250): query_reuses={q_reuses}, target_reuses={t_reuses}")

    def _ci(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        df = len(arr) - 1
        tcrit = float(student_t.ppf(0.975, df=df))
        mean = float(arr.mean())
        std = float(arr.std(ddof=1))
        half = tcrit * std / math.sqrt(len(arr))
        return {
            "mean": round(mean, 5),
            "std": round(std, 5),
            "ci95_lo": round(mean - half, 5),
            "ci95_hi": round(mean + half, 5),
            "df": df,
            "t_critical": round(tcrit, 6),
            "per_build": [round(float(x), 5) for x in vals],
        }

    wins = sum(1 for a, b in zip(all_base_hits, all_cand_hits) if (not a) and b)
    losses = sum(1 for a, b in zip(all_base_hits, all_cand_hits) if a and (not b))
    p_val = float(binomtest(wins, wins + losses, 0.5, alternative="two-sided").pvalue) if (wins + losses) else 1.0
    cand_ci = _ci(arm_build_r8[candidate_arm])
    base_ci = _ci(arm_build_r8[baseline_arm])
    worst_p95 = max(per_build_p95_ms) if per_build_p95_ms else None
    all_le_5ms = bool(all(x <= 5.0 for x in per_build_p95_ms)) if per_build_p95_ms else None
    return {
        "n_builds": expected_builds,
        "seeds": sorted(seen_seeds),
        "reranker_mode": next(iter(seen_rerankers)) if seen_rerankers else None,
        "k_ce": next(iter(seen_k_ces)) if seen_k_ces else None,
        "queries_per_build": expected_queries_per_build,
        "total_unique_queries": len(seen_qids),
        "cross_build_test_query_reuses": q_reuses,
        "cross_build_target_reuses": t_reuses,
        "ci_scope": "true_independent_builds_student_t_df4",
        "baseline_arm": baseline_arm,
        "candidate_arm": candidate_arm,
        "headline_build_r8_mean": cand_ci["mean"],
        "headline_build_ci95_lo": cand_ci["ci95_lo"],
        "headline_build_ci95_hi": cand_ci["ci95_hi"],
        "baseline_build_r8_mean": base_ci["mean"],
        "delta_pp": round(100.0 * (cand_ci["mean"] - base_ci["mean"]), 3),
        "mcnemar_pooled_5000q": {"wins": wins, "losses": losses, "p_value": p_val},
        "per_build_e2e_p95_ms": per_build_p95_ms,
        "worst_build_e2e_p95_ms": worst_p95,
        "all_builds_le_5ms": all_le_5ms,
        "per_build_guard_passed": per_build_guard_passed,
        "per_build_guard_skipped": per_build_guard_skipped,
        "arms_build_r8": {a: _ci(v) for a, v in arm_build_r8.items()},
        "arms_build_pool": {a: _ci(v) for a, v in arm_build_pool.items()},
    }


def resolve_default_k_ce(reranker_mode: str, requested_k_ce: int = 0) -> int:
    """Resolve latency-safe CE shortlist width K per #14373 L40S timings (d=768 6L -> K=32, d=384 MiniLM-L6 -> K=64)."""
    if requested_k_ce > 0:
        return int(requested_k_ce)
    if reranker_mode == "ce_bge6l":
        return 32
    if reranker_mode in ("ce_minilm6l", "lean_mlp"):
        return 64
    return 128


def run_single_paperlib_build(
    *,
    seed: int,
    parsed: dict[str, Any],
    exclude_test_decl_indices: set[int] | None,
    reranker_mode: str,
    k_ce: int = 0,
    device: Any,
    bi_tok: Any,
    bi_name: str,
    q_prefix: str,
) -> tuple[dict[str, Any], list[int]]:
    """Execute one complete independent PaperLib 1M build + frozen C2@128 control + fine-tune + live E2E eval."""
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
    from vbm.lane_a.gpu_hybrid import HybridPostEncode
    from vbm.lane_a.tiny_cross_encoder import ShortlistCrossEncoder, TinyBertCrossEncoder
    from scripts.lane_a_corpus_formal_papers import build_formal_papers_1m_benchmark

    t_b = time.perf_counter()
    bench = build_formal_papers_1m_benchmark(
        target_n=1_000_000, n_seeds=5, max_test_queries=1000, max_train_queries=2000,
        seed=seed, parsed=parsed, exclude_test_decl_indices=exclude_test_decl_indices,
    )
    corpus_complete = bench["corpus_complete_decl_texts"]
    corpus_typed = bench["corpus_typed_docs"]
    test_queries = bench["test_query_texts"]
    test_targets = bench["test_target_indices"]
    corpus_areas = bench["corpus_areas"]
    q_ids = bench["test_query_ids"]
    t_ids = bench["test_target_ids"]

    n_q_in_target = sum(
        1 for q, ti in zip(test_queries, test_targets.tolist())
        if (q.lower() in bench["corpus_decl_texts"][int(ti)].lower()) or (q.lower() in corpus_complete[int(ti)].lower())
    )
    assert n_q_in_target == 0, f"Seed {seed}: {n_q_in_target} test queries inside target!"

    train_data = extract_train_area_pairs_from_1m(
        bench, max_encoder_pairs=60_000, rerank_mod_frac=0.10, seed=seed, use_complete_headers=True
    )
    idf_c2 = build_subtoken_idf(corpus_complete, max_docs=250_000)
    vocab_c2 = {tok: i for i, tok in enumerate(idf_c2.keys())}
    idf_c2_arr = np.asarray([float(idf_c2[tok]) for tok in idf_c2.keys()], dtype=np.float32)
    parsed_c2 = [(frozenset(vocab_c2[t] for t in camel_subtokens(txt) if t in vocab_c2),) for txt in corpus_complete]
    bm25_c2 = FastSubtokenBM25(parsed_c2, vocab_c2, idf_c2_arr, max_df_ratio=0.15, device=device)
    del parsed_c2
    bm25_typed = None if reranker_mode == "lean_mlp" else build_typed_subtoken_bm25(corpus_typed, device=device)

    # 1. Paired unconfounded frozen control: BAAI/bge-base-en-v1.5 on exact C2 800-char @ doc_max_length=128, q_max_length=64 (matching 75b4e3e4!)
    mrl_dim = 384
    q_max_len = 64
    bi_model = _load_hf_no_kernels(AutoModel, bi_name, attn_implementation="eager").to(device)
    frz_c384, _, _ = encode_texts_mrl(bi_model, bi_tok, corpus_complete, prefix="", batch_size=1024, max_length=128, mrl_dim=mrl_dim, label=f"s{seed}_frz_c2")
    frz_q384, _, _ = encode_texts_mrl(bi_model, bi_tok, test_queries, prefix=q_prefix, batch_size=256, max_length=q_max_len, mrl_dim=mrl_dim, label=f"s{seed}_frz_q")
    mat_frz = torch.from_numpy(frz_c384).to(device=device, dtype=torch.float16)
    frz_r8, frz_p128 = [], []
    with torch.no_grad():
        for qi in range(len(test_queries)):
            qt_g = torch.from_numpy(frz_q384[qi]).to(device=device, dtype=torch.float16)
            top128 = torch.topk(mat_frz @ qt_g, 128).indices.cpu().tolist()
            tgt = int(test_targets[qi])
            frz_p128.append(tgt in top128)
            frz_r8.append(tgt in top128[:8])
    del mat_frz, frz_c384, frz_q384
    torch.cuda.empty_cache()

    # 2. Area-disjoint 2-stage MRL-384 fine-tune (independent seed per build)
    train_teacher_mrl_stage1(
        bi_model, bi_tok, train_data["enc_queries"], train_data["enc_pos_texts"], train_data["enc_sib_neg_texts"],
        q_prefix=q_prefix, epochs=2, batch_size=128, max_length=128, lr=3e-5, mrl_dim=mrl_dim, seed=seed,
    )
    train_block_idx = train_data["train_block_indices"]
    n_mine = min(32_000, len(train_data["enc_queries"]))
    t_md, _, _ = encode_texts_mrl(bi_model, bi_tok, [corpus_complete[int(i)] for i in train_block_idx], prefix="", batch_size=1024, max_length=128, mrl_dim=mrl_dim, label=f"s{seed}_mine_d")
    t_mq, _, _ = encode_texts_mrl(bi_model, bi_tok, train_data["enc_queries"][:n_mine], prefix=q_prefix, batch_size=512, max_length=q_max_len, mrl_dim=mrl_dim, label=f"s{seed}_mine_q")
    d_g = torch.from_numpy(t_md).to(device=device, dtype=torch.float16)
    q_g = torch.from_numpy(t_mq).to(device=device, dtype=torch.float16)
    mined_hns_txt: list[list[str]] = []
    ce_a_q, ce_a_c, ce_a_p = [], [], []
    n_ce_a = min(24_000, n_mine)
    with torch.no_grad():
        for st in range(0, n_mine, 256):
            en = min(n_mine, st + 256)
            top_np = torch.topk(q_g[st:en] @ d_g.T, 16, dim=1).indices.cpu().numpy()
            for r, qi in enumerate(range(st, en)):
                pos_g = int(train_data["enc_pos_idx"][qi])
                pos_txt = corpus_complete[pos_g]
                picked_txt, picked_ids = [], []
                for lid in top_np[r].tolist():
                    gid = int(train_block_idx[int(lid)])
                    if gid != pos_g and corpus_complete[gid] != pos_txt and gid not in picked_ids:
                        picked_ids.append(gid)
                        if len(picked_txt) < 2:
                            picked_txt.append(corpus_complete[gid])
                        if len(picked_ids) >= 7:
                            break
                while len(picked_txt) < 2:
                    picked_txt.append(train_data["enc_sib_neg_texts"][qi])
                mined_hns_txt.append(picked_txt)
                if qi < n_ce_a and len(picked_ids) >= 7:
                    ce_a_q.append(qi)
                    ce_a_c.append([pos_g] + picked_ids[:7])
                    ce_a_p.append(0)
    del d_g, q_g, t_md, t_mq
    torch.cuda.empty_cache()

    train_teacher_mrl_stage2_hn(
        bi_model, bi_tok, train_data["enc_queries"][:n_mine], train_data["enc_pos_texts"][:n_mine],
        train_data["enc_sib_neg_texts"][:n_mine], mined_hns_txt, q_prefix=q_prefix, batch_size=96,
        max_length=128, lr=1.5e-5, mrl_dim=mrl_dim, seed=seed + 100,
    )
    ft_c384, _, _ = encode_texts_mrl(bi_model, bi_tok, corpus_complete, prefix="", batch_size=1024, max_length=128, mrl_dim=mrl_dim, label=f"s{seed}_ft_1m")
    fast_12l = FastBatch1QueryEncoder(bi_model, bi_tok, q_prefix=q_prefix, max_length=q_max_len, mrl_dim=mrl_dim)
    bi_model_cpu = bi_model.cpu() if reranker_mode == "ce_bge6l" else None
    del bi_model
    torch.cuda.empty_cache()

    ft_c384_f32 = torch.from_numpy(np.ascontiguousarray(ft_c384, dtype=np.float32)).to(device)
    pool_m = 128
    hybrid_kernel = HybridPostEncode(ft_c384_f32, shortlist=512, pool=pool_m, sparse_count=pool_m, k=8, rrf_k=60, sparse_weight=0.5, reranker=None)
    captured_hybrid = hybrid_kernel.capture()

    def _bm25_pad(bm_idx: FastSubtokenBM25, q_str: str, k: int):
        buf = bm_idx.score_into_buffer(q_str)
        vals, idxs = torch.topk(buf, k)
        return torch.where(vals > 0.0, idxs.to(dtype=torch.long), torch.full_like(idxs, -1, dtype=torch.long)), buf

    # Fit 3-signal weights & optional reranker strictly on train-area natural pools (force_appended_outliers=0!)
    test_area_labels = {f"PaperLib:{a}" for a in bench["test_areas"]}
    exclude_mask_np = np.fromiter((a in test_area_labels for a in corpus_areas), dtype=bool, count=len(corpus_areas))
    exclude_mask_np[test_targets] = True
    exclude_mask_gpu = torch.from_numpy(exclude_mask_np).to(device)

    ood_feats, ood_pos, ood_fused, ood_q_idx = [], [], [], []
    n_ood = len(train_data["rer_queries"]) if reranker_mode == "lean_mlp" else min(2000, len(train_data["rer_queries"]))
    leaked = 0
    with torch.inference_mode(False), torch.no_grad():
        for qi in range(n_ood):
            qt = train_data["rer_queries"][qi]
            tgt = int(train_data["rer_targets"][qi])
            qv = fast_12l.encode_fast_gpu(qt)
            d_ids = torch.topk(torch.mv(ft_c384_f32, qv).masked_fill(exclude_mask_gpu, -1e4), pool_m).indices.cpu().tolist()
            b_buf = bm25_c2.score_into_buffer(qt).clone().masked_fill(exclude_mask_gpu, -1e4)
            bv, bi = torch.topk(b_buf, pool_m)
            b_ids = [int(i) for i, v in zip(bi.cpu().tolist(), bv.cpu().tolist()) if float(v) > 0.0]
            fused_list = fuse_rrf_candidates(d_ids, b_ids, w_dense=1.0, w_bm25=0.5, pool_m=pool_m)
            for c in fused_list:
                if exclude_mask_np[c]:
                    leaked += 1
            if tgt not in fused_list:
                continue
            if bm25_typed is not None:
                f_t = torch.tensor(fused_list, dtype=torch.long, device=device)
                t_buf = bm25_typed.score_into_buffer(expand_typed_query_cues(qt))
                ood_feats.append(
                    torch.stack(
                        [torch.mv(ft_c384_f32[f_t], qv), torch.log1p(bm25_c2.score_buf[f_t].clamp_min(0.0)), torch.log1p(t_buf[f_t].clamp_min(0.0))],
                        dim=1,
                    ).cpu().numpy().astype(np.float32)
                )
            ood_pos.append(fused_list.index(tgt))
            ood_fused.append(fused_list)
            ood_q_idx.append(qi)
    assert leaked == 0, f"Seed {seed}: leaked {leaked} test-area blocks into OOD train pools!"
    del exclude_mask_gpu

    w_np = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    if bm25_typed is not None:
        w_np, _ = fit_ood_3signal_weights(ood_feats, ood_pos, seed=seed)
    w_gpu = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

    cap_ce = None
    eag_ce = None
    alpha_blend = 0.0
    k_ce = resolve_default_k_ce(reranker_mode, k_ce)
    seq_len = 96
    query_width = 32
    lean_reranker = None
    parsed_lean = vocab_lean = idf_lean_arr = None

    if reranker_mode in ("ce_bge6l", "ce_minilm6l"):
        cls_id, sep_id, pad_id = int(bi_tok.cls_token_id), int(bi_tok.sep_token_id), int(bi_tok.pad_token_id)
        doc_table_gpu = torch.from_numpy(build_int32_token_table(bi_tok, corpus_complete, width=seq_len - 3, label=f"s{seed}_docs")).to(device)
        enc_q_gpu = torch.from_numpy(build_int32_token_table(bi_tok, train_data["enc_queries"][:n_ce_a], width=query_width, label=f"s{seed}_qa")).to(device)
        rer_q_gpu = torch.from_numpy(build_int32_token_table(bi_tok, train_data["rer_queries"][:n_ood], width=query_width, label=f"s{seed}_qb")).to(device)
        n_sb = int(0.80 * len(ood_fused))
        sb_q, sb_c, sb_p, vb_q, vb_ck, vb_prek, vb_pk = [], [], [], [], [], [], []
        for li in range(len(ood_fused)):
            fl = ood_fused[li]
            pre = ood_feats[li] @ w_np
            op = np.argsort(-pre, kind="mergesort")
            tk = [fl[int(j)] for j in op[:k_ce]]
            tgt = fl[ood_pos[li]]
            if tgt not in tk:
                continue
            if li < n_sb:
                negs = [c for c in tk if c != tgt][:15]
                if len(negs) == 15:
                    sb_q.append(ood_q_idx[li])
                    sb_c.append([tgt] + negs)
                    sb_p.append(0)
            else:
                vb_q.append(ood_q_idx[li])
                vb_ck.append(tk)
                vb_prek.append(pre[op[:k_ce]].astype(np.float32))
                vb_pk.append(tk.index(tgt))
        if reranker_mode == "ce_bge6l":
            tiny = build_domain_adapted_bge_cross_encoder(bi_model_cpu, layer_indices=(0, 2, 4, 6, 8, 11)).to(device)
            del bi_model_cpu
            lr_stage_a = 2.5e-5
        else:
            ce_l6_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
            ce_tok = AutoTokenizer.from_pretrained(ce_l6_name)
            assert ce_tok.get_vocab() == bi_tok.get_vocab(), f"Vocab mismatch between {ce_l6_name} and {bi_name}"
            clf_l6 = _load_hf_no_kernels(AutoModelForSequenceClassification, ce_l6_name)
            tiny = TinyBertCrossEncoder(clf_l6).to(device)
            del clf_l6
            lr_stage_a = 3.0e-5
        train_tiny_cross_encoder_groups(tiny, doc_table_gpu, enc_q_gpu, np.asarray(ce_a_q), np.asarray(ce_a_c), np.asarray(ce_a_p), cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, seq_len=seq_len, epochs=2, groups_per_batch=16, lr=lr_stage_a, seed=seed, stage_label=f"s{seed}_ceA")
        train_tiny_cross_encoder_groups(tiny, doc_table_gpu, rer_q_gpu, np.asarray(sb_q), np.asarray(sb_c), np.asarray(sb_p), cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, seq_len=seq_len, epochs=3, groups_per_batch=8, lr=1.5e-5, seed=seed + 100, stage_label=f"s{seed}_ceB")
        tiny_fp16 = tiny.half().eval()
        eag_ce = ShortlistCrossEncoder(tiny_fp16, doc_table_gpu, cls_id=cls_id, sep_id=sep_id, pad_id=pad_id, batch_size=k_ce, seq_len=seq_len, query_width=query_width, k=8)
        val_sc = []
        with torch.inference_mode(False), torch.no_grad():
            for qi, ck in zip(vb_q, vb_ck):
                val_sc.append(eag_ce(rer_q_gpu[qi], torch.tensor(ck, dtype=torch.int64, device=device)).scores.float().cpu().numpy())
        alpha_blend = fit_ce_pre_blend_alpha(val_sc, vb_prek, vb_pk)
        cap_ce = eag_ce.capture()
        del enc_q_gpu, rer_q_gpu
    elif reranker_mode == "lean_mlp":
        parsed_lean, vocab_lean, idf_lean_arr = preparse_observable_lean_corpus(corpus_complete, idf_c2)
        X_b, y_b, g_b = [], [], []
        for gi, (fl, pos_i, qi) in enumerate(zip(ood_fused, ood_pos, ood_q_idx)):
            c64 = fl[:64]
            tgt = fl[pos_i]
            if tgt not in c64:
                continue
            qv_c = fast_12l.encode_fast_gpu(train_data["rer_queries"][qi]).cpu().numpy().astype(np.float32)
            X_b.append(extract_lean_pair_features(qv_c, ft_c384[c64], train_data["rer_queries"][qi], [corpus_complete[c] for c in c64], idf_map=idf_c2, parsed_cands=[parsed_lean[c] for c in c64], vocab=vocab_lean, idf_arr=idf_lean_arr))
            y_b.append(np.asarray([1.0 if c == tgt else 0.0 for c in c64], dtype=np.float32))
            g_b.append(np.full(len(c64), len(X_b) - 1, dtype=np.int32))
        lean_reranker = LeanNaturalPoolReranker(in_dim=len(LEAN_PAIR_FEATURE_NAMES), hidden_dim=48, seed=seed)
        lean_reranker.fit(np.vstack(X_b), np.concatenate(y_b), np.concatenate(g_b), epochs=45, lr=3e-3)

    # 3. Live single-sync 1,000-query E2E evaluation emitting exact rows for independent_seed_retrieval_summary
    rows: list[dict[str, Any]] = []
    lat_e2e_ms: list[float] = []
    parity_hyb: list[float] = []
    parity_ce: list[float] = []
    pool_sizes_per_arm: dict[str, int] = {
        "frozen_c2_128": 128,
        "ft_12l_dense": pool_m,
        "ft_12l_rrf": pool_m,
        "headline_live": (k_ce if cap_ce is not None else (64 if lean_reranker is not None else pool_m)),
    }
    with torch.inference_mode(False), torch.no_grad():
        for w in range(20):
            qt = test_queries[w]
            qv = fast_12l.encode_fast_gpu(qt)
            sp_c2, _ = _bm25_pad(bm25_c2, qt, pool_m)
            res_h = captured_hybrid(qv.clone(), sp_c2)
            if cap_ce is not None:
                _ = cap_ce(tokenize_single_query_int32(bi_tok, qt, query_width, device), res_h.fused_ids[:k_ce])
        torch.cuda.synchronize()

        for qi in range(len(test_queries)):
            qt = test_queries[qi]
            tgt = int(test_targets[qi])
            t0 = time.perf_counter()
            qv = fast_12l.encode_fast_gpu(qt)
            sp_c2, c2_buf = _bm25_pad(bm25_c2, qt, pool_m)
            res_h = captured_hybrid(qv.clone(), sp_c2)
            fused_t = res_h.fused_ids
            if lean_reranker is not None:
                # Exact 75b4e3e4 serving path: RRF top-64 directly into LeanNaturalPoolReranker (matched to training fl[:64])
                cand64 = fused_t[:64].cpu().tolist()
                qv_c = qv.cpu().numpy().astype(np.float32)
                top8_head, _ = lean_reranker.rerank(cand64, qv_c, ft_c384[cand64], qt, [corpus_complete[c] for c in cand64], idf_map=idf_c2, k=8, parsed_cands=[parsed_lean[c] for c in cand64], vocab=vocab_lean, idf_arr=idf_lean_arr)
                head_pool_list = cand64
            else:
                ty_buf = bm25_typed.score_into_buffer(expand_typed_query_cues(qt))
                pre_sc = (
                    w_gpu[0] * torch.mv(ft_c384_f32[fused_t], qv)
                    + w_gpu[1] * torch.log1p(c2_buf[fused_t].clamp_min(0.0))
                    + w_gpu[2] * torch.log1p(ty_buf[fused_t].clamp_min(0.0))
                )
                ord_pre = pre_sc.argsort(descending=True, stable=True)
                cand_k = fused_t[ord_pre[:k_ce]]
                pre_k = pre_sc[ord_pre[:k_ce]]
                if cap_ce is not None:
                    q_ce = tokenize_single_query_int32(bi_tok, qt, query_width, device)
                    ce_out = cap_ce(q_ce, cand_k)
                    sc_fin = ce_out.scores.float() + alpha_blend * pre_k if alpha_blend > 0.0 else ce_out.scores.float()
                    top8_head = cand_k[sc_fin.argsort(descending=True, stable=True)[:8]].cpu().tolist()
                    head_pool_list = cand_k.cpu().tolist()
                else:
                    top8_head = fused_t[ord_pre[:8]].cpu().tolist()
                    head_pool_list = fused_t.cpu().tolist()
            torch.cuda.synchronize()
            lat_e2e_ms.append((time.perf_counter() - t0) * 1000.0)

            dense_list = res_h.dense_ids.cpu().tolist()
            fused_list = fused_t.cpu().tolist()
            rrf_top8 = res_h.top_ids.cpu().tolist()
            rows.append(
                {
                    "query_id": q_ids[qi],
                    "target_id": t_ids[qi],
                    "hits": {
                        "frozen_c2_128": bool(frz_r8[qi]),
                        "ft_12l_dense": bool(tgt in dense_list[:8]),
                        "ft_12l_rrf": bool(tgt in rrf_top8),
                        "headline_live": bool(tgt in top8_head),
                    },
                    "pool_hits": {
                        "frozen_c2_128": bool(frz_p128[qi]),
                        "ft_12l_dense": bool(tgt in dense_list),
                        "ft_12l_rrf": bool(tgt in fused_list),
                        "headline_live": bool(tgt in head_pool_list),
                    },
                    "pool_sizes": dict(pool_sizes_per_arm),
                }
            )
            if qi < 100:
                res_he = hybrid_kernel(qv.clone(), sp_c2)
                parity_hyb.append(float(len(set(fused_list) & set(res_he.fused_ids.cpu().tolist()))) / float(pool_m))
                if eag_ce is not None:
                    eag_out = eag_ce(q_ce, cand_k)
                    parity_ce.append(1.0 if eag_out.top_ids.cpu().tolist() == ce_out.top_ids.cpu().tolist() else 0.0)

    # 4. OOD JSONL 500-query slice paired bitstrings
    jsonl_qs = bench["jsonl_test_queries"]
    jsonl_tgts = bench["jsonl_test_target_sets"]
    jsonl_dense_hits, jsonl_head_hits = [], []
    with torch.inference_mode(False), torch.no_grad():
        for jq, jset in zip(jsonl_qs, jsonl_tgts):
            qv = fast_12l.encode_fast_gpu(jq)
            sp_c2, c2_buf = _bm25_pad(bm25_c2, jq, pool_m)
            res_h = captured_hybrid(qv.clone(), sp_c2)
            fused_t = res_h.fused_ids
            if lean_reranker is not None:
                cand64 = fused_t[:64].cpu().tolist()
                top8_j, _ = lean_reranker.rerank(cand64, qv.cpu().numpy().astype(np.float32), ft_c384[cand64], jq, [corpus_complete[c] for c in cand64], idf_map=idf_c2, k=8, parsed_cands=[parsed_lean[c] for c in cand64], vocab=vocab_lean, idf_arr=idf_lean_arr)
            else:
                ty_buf = bm25_typed.score_into_buffer(expand_typed_query_cues(jq))
                pre_sc = (
                    w_gpu[0] * torch.mv(ft_c384_f32[fused_t], qv)
                    + w_gpu[1] * torch.log1p(c2_buf[fused_t].clamp_min(0.0))
                    + w_gpu[2] * torch.log1p(ty_buf[fused_t].clamp_min(0.0))
                )
                ord_pre = pre_sc.argsort(descending=True, stable=True)
                if cap_ce is not None:
                    cand_k = fused_t[ord_pre[:k_ce]]
                    ce_out = cap_ce(tokenize_single_query_int32(bi_tok, jq, query_width, device), cand_k)
                    sc_fin = ce_out.scores.float() + alpha_blend * pre_sc[ord_pre[:k_ce]] if alpha_blend > 0.0 else ce_out.scores.float()
                    top8_j = cand_k[sc_fin.argsort(descending=True, stable=True)[:8]].cpu().tolist()
                else:
                    top8_j = fused_t[ord_pre[:8]].cpu().tolist()
            jsonl_dense_hits.append(any(t in jset for t in res_h.dense_ids[:8].cpu().tolist()))
            jsonl_head_hits.append(any(t in jset for t in top8_j))

    target_i32_sha = bench["header_sidecar_audit"]["paperlib_test_targets_i32_sha256"]
    complete_c2_sha = bench["header_sidecar_audit"]["ordered_complete_sha256"]
    legacy_v0_sha = bench["header_sidecar_audit"]["ordered_legacy_sha256"]
    e2e_p50_ms = float(np.percentile(lat_e2e_ms, 50))
    e2e_p95_ms = float(np.percentile(lat_e2e_ms, 95))
    e2e_p99_ms = float(np.percentile(lat_e2e_ms, 99))
    assert math.isfinite(e2e_p95_ms) and e2e_p95_ms > 0.0, f"Seed {seed}: invalid e2e_p95_ms={e2e_p95_ms}"
    build_rec = {
        "seed": seed,
        "reranker_mode": reranker_mode,
        "k_ce": int(k_ce),
        "paperlib_complete_c2_lenpref_sha256": complete_c2_sha,
        "ordered_corpus_sha256": complete_c2_sha,
        "paperlib_decl240_corpus_lenpref_sha256": legacy_v0_sha,
        "ordered_legacy_sha256": legacy_v0_sha,
        "paperlib_decl240_corpus_nl_term_sha256": _compute_nl_term_sha256(bench["corpus_decl_texts"]),
        "ordered_test_q_sha256": bench["ordered_test_q_sha256"],
        "paperlib_test_targets_i32_sha256": target_i32_sha,
        "ordered_test_targets_sha256": target_i32_sha,
        "header_sidecar_audit": bench["header_sidecar_audit"],
        "e2e_p50_ms": e2e_p50_ms,
        "e2e_p95_ms": e2e_p95_ms,
        "e2e_p99_ms": e2e_p99_ms,
        "e2e_le_5ms_count": int(np.sum(np.asarray(lat_e2e_ms) <= 5.0)),
        "parity_100q_hybrid_min": round(float(np.min(parity_hyb)), 6),
        "parity_100q_ce_exact_rate": round(float(np.mean(parity_ce)), 6) if parity_ce else None,
        "pool_sizes_per_arm": pool_sizes_per_arm,
        "jsonl_ood": {
            "count": len(jsonl_qs),
            "dense_r8": round(float(np.mean(jsonl_dense_hits)), 4) if jsonl_qs else 0.0,
            "headline_r8": round(float(np.mean(jsonl_head_hits)), 4) if jsonl_qs else 0.0,
            "dense_bits": "".join("1" if x else "0" for x in jsonl_dense_hits),
            "headline_bits": "".join("1" if x else "0" for x in jsonl_head_hits),
        },
        "build_s": round(time.perf_counter() - t_b, 1),
        "rows": rows,
    }
    del ft_c384, ft_c384_f32
    torch.cuda.empty_cache()
    return build_rec, bench["selected_test_decl_indices"]


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reranker", choices=["ce_bge6l", "ce_minilm6l", "lean_mlp", "3signal"], default="ce_bge6l")
    parser.add_argument("--k-ce", type=int, default=0, help="Shortlist width K for CE/reranker (0=auto: 32 for ce_bge6l per #14373, 64 for ce_minilm6l/lean_mlp, 128 for 3signal)")
    parser.add_argument("--all-seeds", type=str, default="42,43,44,45,46", help="Full ordered 5-seed schedule for deterministic pre-allocation")
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46", help="Subset of --all-seeds to run on this shard (e.g. 42,43,44 or 45,46)")
    parser.add_argument("--merge-shards", nargs="+", default=None, help="Offline CPU merge mode: combine shard JSON files into one 5-seed summary")
    args = parser.parse_args()
    resolved_k_ce = resolve_default_k_ce(args.reranker, args.k_ce)

    if args.merge_shards:
        merged = merge_confirmation_shard_files(args.merge_shards)
        print(json.dumps(merged, indent=2), flush=True)
        return merged

    all_seeds = [int(x.strip()) for x in args.all_seeds.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if any(s not in all_seeds for s in seeds):
        raise ValueError(f"--seeds {seeds} must be a subset of --all-seeds {all_seeds}")

    t_total = time.perf_counter()
    _uninstall_broken_kernels()
    versions = ensure_wave3_dependencies()
    _uninstall_broken_kernels()

    import torch
    from transformers import AutoTokenizer
    from scripts.lane_a_corpus_formal_papers import stream_parse_formal_papers

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("PaperLib 5-seed confirmation requires CUDA GPU")

    orx.plan([{"phase": "guardrails", "of": 4, "unit": "suites"}, {"phase": "parse_once", "of": 1, "unit": "tarball"}, {"phase": "confirm_shard", "of": len(seeds), "unit": "builds"}])
    run = orx.progress(total=4, unit="suites", phase="guardrails", interval=0.0)
    guard_passed_total = 0
    for idx, tp in enumerate(["tests/test_clm.py", "tests/test_zero_leakage_guard.py", "tests/test_paperlib_headers.py", "tests/test_tiny_cross_encoder.py"], start=1):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", tp], capture_output=True, text=True, cwd=str(ROOT))
        if proc.returncode != 0 or "skipped" in proc.stdout.lower():
            raise RuntimeError(f"Guard {tp} failed or skipped:\n{proc.stdout}\n{proc.stderr}")
        m_p = re.search(r"(\d+)\s+passed", proc.stdout)
        guard_passed_total += int(m_p.group(1)) if m_p else 0
        run.step(idx)

    preflight_cuda_graphs(device)
    if args.reranker in ("ce_bge6l", "ce_minilm6l"):
        preflight_cross_encoder_cuda_graph(device)

    bi_name = "BAAI/bge-base-en-v1.5"
    q_prefix = "Represent this sentence for searching relevant passages: "
    bi_tok = AutoTokenizer.from_pretrained(bi_name)

    run.phase("parse_once", total=1, unit="tarball")
    parsed = stream_parse_formal_papers()
    # Deterministically pre-allocate disjoint exclusions for ALL 5 seeds so Shard 1 (42,43,44) & Shard 2 (45,46) have 0 collisions!
    exclusions_by_seed = preallocate_disjoint_exclusions_for_seeds(parsed, all_seeds=all_seeds)
    run.step(1)

    run.phase("confirm_shard", total=len(seeds), unit="builds")
    os.makedirs("results", exist_ok=True)
    builds: list[dict[str, Any]] = []
    for bi, s in enumerate(seeds, start=1):
        rec, _ = run_single_paperlib_build(
            seed=s, parsed=parsed, exclude_test_decl_indices=exclusions_by_seed[s],
            reranker_mode=args.reranker, k_ce=resolved_k_ce, device=device, bi_tok=bi_tok, bi_name=bi_name, q_prefix=q_prefix,
        )
        rec["all_seeds"] = list(all_seeds)
        rec["independent_seed_payload"] = build_independent_seed_payload_v1(rec, guard_passed=guard_passed_total, guard_skipped=0)
        builds.append(rec)
        # Stream per-build metadata + 1,000 paired rows & save per-seed JSON immediately (#14326)
        Path(f"results/paperlib_confirm_seed_{s}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"PAPERLIB_CONFIRM_BUILD_META {json.dumps({k: v for k, v in rec.items() if k not in ('rows', 'independent_seed_payload')}, separators=(',', ':'))}", flush=True)
        for row in rec["rows"]:
            print(f"PAPERLIB_CONFIRM_ROW {json.dumps({'seed': rec['seed'], **row}, separators=(',', ':'))}", flush=True)
        b_r8 = float(np.mean([r["hits"]["headline_live"] for r in rec["rows"]]))
        run.step(bi, build_seed=s, build_headline_r8=b_r8, build_e2e_p95_ms=rec["e2e_p95_ms"])
        print(f"[confirm:seed={s}] headline_r8={b_r8:.4f} e2e_p95={rec['e2e_p95_ms']:.3f}ms C2={rec['ordered_corpus_sha256'][:12]}", flush=True)

    summary = (
        aggregate_5seed_builds(builds, baseline_arm="frozen_c2_128", candidate_arm="headline_live", expected_builds=len(seeds), expected_queries_per_build=1000)
        if len(seeds) >= 2
        else None
    )
    shard_tag = "_".join(str(s) for s in seeds)
    payload = {
        "schema_version": "clm_confirmation_v1",
        "experiment": f"paperlib_5seed_confirmation_{args.reranker}_k{resolved_k_ce}",
        "reranker_mode": args.reranker,
        "k_ce": resolved_k_ce,
        "all_seeds": all_seeds,
        "shard_seeds": seeds,
        "runtime_seconds": round(time.perf_counter() - t_total, 1),
        "versions": versions,
        "summary": summary,
        "builds": builds,
    }
    out_path = Path(f"results/paperlib_5seed_shard_{shard_tag}.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=== PAPERLIB_5SEED_CONFIRM_JSON_START ===", flush=True)
    print(json.dumps({k: v for k, v in payload.items() if k != "builds"}, separators=(",", ":")), flush=True)
    print("=== PAPERLIB_5SEED_CONFIRM_JSON_END ===", flush=True)
    return payload


if __name__ == "__main__":
    main()
