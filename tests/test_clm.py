"""Unit and invariant test suite for the CLM core library."""

from __future__ import annotations

import math

import numpy as np

from clm.cache import MemoCache, hash_inputs
from clm.compactor import SleepCompactor
from clm.retriever import HybridRetriever
from clm.schema import BlockDraft, Tier
from clm.store import Committer, SQLiteBlockStore
from clm.verifiers import (
    AlignmentGuard,
    T1ExactNumericVerifier,
    T2CodeVerifier,
    T3PhysicalVerifier,
    T4CorroborationVerifier,
)


def _unit_vec(idx: int, dim: int = 8) -> list[float]:
    v = np.zeros(dim, dtype=float)
    v[idx % dim] = 1.0
    return v.tolist()


def test_t1_sympy_and_mpmath_interval() -> None:
    v = T1ExactNumericVerifier()
    good = BlockDraft(
        name="alg.sq",
        kind="theorem",
        nl_claim="(x+3)^2 expansion",
        formal_statement="forall x, (x+3)^2 = x^2 + 6x + 9",
        interface={},
        artifact_text="x**2 + 6*x + 9",
        spec={"mode": "sympy_identity", "lhs": "(x + 3)**2", "rhs": "x**2 + 6*x + 9"},
    )
    ok, ev = v.check(good, [])
    assert ok and ev.tier == Tier.T1_EXACT_NUMERIC

    bad = BlockDraft(
        name="alg.sq_bad",
        kind="theorem",
        nl_claim="broken expansion",
        formal_statement="broken",
        interface={},
        artifact_text="x**2 + 5*x + 9",
        spec={"mode": "sympy_identity", "lhs": "(x + 3)**2", "rhs": "x**2 + 5*x + 9"},
    )
    ok_bad, msg = v.check(bad, [])
    assert not ok_bad and "non-zero" in str(msg)

    import mpmath as mp

    iv_draft = BlockDraft(
        name="num.sin_bound",
        kind="computation",
        nl_claim="cos(x) positive on [0, 1]",
        formal_statement="cos(x) in [0.5, 1.0] on [0, 1]",
        interface={},
        artifact_text="mp.iv.cos(x)",
        spec={
            "mode": "interval_bound",
            "interval": (0.0, 1.0),
            "eval_iv": lambda x: mp.iv.cos(x),
            "target_bounds": (0.5, 1.01),
        },
    )
    ok_iv, ev_iv = v.check(iv_draft, [])
    assert ok_iv and ev_iv.checker == "mpmath.iv"


def test_t2_sandbox_property_tests_and_ast_safety() -> None:
    v = T2CodeVerifier()
    good = BlockDraft(
        name="code.add",
        kind="function",
        nl_claim="sum",
        formal_statement="add(a, b) -> int",
        interface={},
        artifact_text="def add(a, b):\n    return a + b\n",
        spec={
            "fn_name": "add",
            "unit_tests": [((2, 3), 5)],
            "property_oracle": lambda a, b: a + b,
            "property_gen": lambda r, _i: (r.randint(-50, 50), r.randint(-50, 50)),
            "n_prop": 25,
        },
    )
    ok, ev = v.check(good, [])
    assert ok and ev.tier == Tier.T2_CODE_TESTED

    unsafe = BlockDraft(
        name="code.evil",
        kind="function",
        nl_claim="imports os",
        formal_statement="evil() -> int",
        interface={},
        artifact_text="import os\ndef evil(): return 1\n",
        spec={"fn_name": "evil"},
    )
    ok_unsafe, msg = v.check(unsafe, [])
    assert not ok_unsafe and "disallowed" in str(msg)


def test_t3_physical_dimensions() -> None:
    v = T3PhysicalVerifier()
    good = BlockDraft(
        name="phys.energy",
        kind="computation",
        nl_claim="E = m c^2",
        formal_statement="E(m, c) -> J",
        interface={},
        artifact_text="E = m * c**2",
        spec={
            "lhs_unit": "J",
            "rhs_factors": [("kg", 1), ("m_s", 2)],
            "limit_checks": [(lambda: 1.0 * 9.0, 0.0, 100.0)],
        },
    )
    ok, ev = v.check(good, [])
    assert ok and ev.tier == Tier.T3_PHYSICAL_CHECKED

    bad = BlockDraft(
        name="phys.bad",
        kind="computation",
        nl_claim="E = m v",
        formal_statement="bad",
        interface={},
        artifact_text="E = m * v",
        spec={"lhs_unit": "J", "rhs_factors": [("kg", 1), ("m_s", 1)]},
    )
    ok_bad, _ = v.check(bad, [])
    assert not ok_bad


def test_effective_tier_idempotent_commit_and_retract_cascade() -> None:
    store = SQLiteBlockStore(":memory:")
    cache = MemoCache()
    committer = Committer(store, cache=cache)
    verifiers = [T1ExactNumericVerifier(), T4CorroborationVerifier(k_required=2)]

    # Base T4 corroborated leaf
    d_leaf = BlockDraft(
        name="obs.const",
        kind="constant",
        nl_claim="empirical factor",
        formal_statement="c0 = 42",
        interface={},
        artifact_text="c0 = 42",
        embedding=_unit_vec(0),
        spec={"tier_hint": 4, "corroboration_samples": [42.0, 42.0, 42.0]},
    )
    r_leaf = committer.commit(d_leaf, verifiers, episode_id="ep1")
    assert r_leaf.accepted and r_leaf.block is not None
    assert r_leaf.block.effective_tier == Tier.T4_CORROBORATED

    # Idempotent duplicate returns same block
    r_dup = committer.commit(d_leaf, verifiers, episode_id="ep1")
    assert r_dup.accepted and r_dup.is_duplicate and r_dup.block.id == r_leaf.block.id

    # Independent T1 root (for alt proof survival)
    d_alt_root = BlockDraft(
        name="alg.alt",
        kind="theorem",
        nl_claim="alt identity",
        formal_statement="(x+1)^2 = x^2+2x+1",
        interface={},
        artifact_text="alt",
        embedding=_unit_vec(1),
        spec={"mode": "sympy_identity", "lhs": "(x+1)**2", "rhs": "x**2 + 2*x + 1"},
    )
    r_alt = committer.commit(d_alt_root, verifiers, episode_id="ep2")
    assert r_alt.accepted and r_alt.block is not None

    # Child depending on T4 leaf inherits effective_tier == T4 even though own verifier is T1!
    d_child = BlockDraft(
        name="alg.dep",
        kind="theorem",
        nl_claim="uses c0",
        formal_statement="(x+2)^2 = x^2+4x+4",
        interface={},
        artifact_text="dep",
        depends_on=[r_leaf.block.key],
        embedding=_unit_vec(2),
        spec={"mode": "sympy_identity", "lhs": "(x+2)**2", "rhs": "x**2 + 4*x + 4"},
    )
    r_child = committer.commit(d_child, verifiers, episode_id="ep3")
    assert r_child.accepted and r_child.block is not None
    assert r_child.block.tier == Tier.T1_EXACT_NUMERIC
    assert r_child.block.effective_tier == Tier.T4_CORROBORATED

    # Child with alternative proof avoiding r_leaf
    d_surv = BlockDraft(
        name="alg.surv",
        kind="theorem",
        nl_claim="survives via alt proof",
        formal_statement="(x+4)^2 = x^2+8x+16",
        interface={},
        artifact_text="surv",
        depends_on=[r_leaf.block.key],
        alt_proof_deps=[[r_alt.block.key]],
        embedding=_unit_vec(3),
        spec={"mode": "sympy_identity", "lhs": "(x+4)**2", "rhs": "x**2 + 8*x + 16"},
    )
    r_surv = committer.commit(d_surv, verifiers, episode_id="ep4")
    assert r_surv.accepted and r_surv.block is not None

    # Cache enforces T0..T2 rule
    h = hash_inputs(1, 2)
    assert not cache.put(r_child.block.id, 1, h, r_child.block.effective_tier, 99)
    assert cache.put(r_alt.block.id, 1, h, r_alt.block.effective_tier, 10)

    # Retracting r_leaf marks r_child suspect, excludes ep1/ep3 rows, preserves r_surv via alt proof!
    rep = store.dag.retract(r_leaf.block.id, "invalidated observation", store=store, cache=cache)
    assert r_child.block.key in rep.suspect_nodes
    assert r_surv.block.key in rep.survived_via_alt
    assert store.get_block(r_child.block.id).status == "suspect"
    assert store.get_block(r_surv.block.id).status == "active"
    assert store.get_block(r_surv.block.id).effective_tier == Tier.T1_EXACT_NUMERIC
    assert rep.excluded_training_rows >= 2


def test_compactor_and_retriever() -> None:
    store = SQLiteBlockStore(":memory:")
    committer = Committer(store)
    retriever = HybridRetriever()
    verifiers = [T1ExactNumericVerifier()]
    emb = _unit_vec(0)

    d1 = BlockDraft(
        name="alg.one",
        kind="theorem",
        nl_claim="binomial square expansion",
        formal_statement="sq_sig",
        interface={},
        artifact_text="body_one",
        embedding=emb,
        spec={"mode": "sympy_identity", "lhs": "(x+1)**2", "rhs": "x**2+2*x+1"},
    )
    d2 = BlockDraft(
        name="alg.two",
        kind="theorem",
        nl_claim="binomial square expansion duplicate",
        formal_statement="sq_sig",
        interface={},
        artifact_text="body_two",
        embedding=emb,
        spec={"mode": "sympy_identity", "lhs": "(x+1)**2", "rhs": "x**2+2*x+1"},
    )
    b1 = committer.commit(d1, verifiers).block
    b2 = committer.commit(d2, verifiers).block
    assert b1 is not None and b2 is not None
    retriever.add_block(b1)
    retriever.add_block(b2)

    hits = retriever.retrieve("binomial square", emb, query_signature="sq_sig", k=4)
    assert len(hits) == 2

    rep = SleepCompactor(cosine_threshold=0.95).compact(store, retriever=retriever)
    assert rep.before_active == 2 and rep.after_active == 1 and rep.merged_duplicates == 1
    assert store.get_by_hash(b2.content_hash).id == b1.id

    # Verify interleaved add_block + retrieve stays shape-consistent
    for k in range(3, 8):
        dk = BlockDraft(
            name=f"alg.extra_{k}",
            kind="theorem",
            nl_claim=f"extra theorem {k}",
            formal_statement=f"sig_{k}",
            interface={},
            artifact_text=f"body_{k}",
            embedding=_unit_vec(k),
            spec={"mode": "sympy_identity", "lhs": "(x+1)**2", "rhs": "x**2+2*x+1"},
        )
        bk = committer.commit(dk, verifiers).block
        assert bk is not None
        retriever.add_block(bk)
        res_k = retriever.retrieve(f"extra theorem {k}", _unit_vec(k), query_signature=f"sig_{k}", k=4)
        assert any(h.key == bk.key for h in res_k)


def test_alignment_guard_rejects_vacuous() -> None:
    guard = AlignmentGuard(guard_fnr=0.0, guard_fpr=0.0)
    vacuous = BlockDraft(
        name="alg.vac",
        kind="computation",
        nl_claim="vacuous interval",
        formal_statement="bad",
        interface={},
        artifact_text="x",
        spec={"interval": (5.0, 1.0)},
    )
    ok, info = guard.check(vacuous)
    assert not ok and info["vacuous_domain"] is True


def test_dag_cycle_rejection_and_cache_eviction() -> None:
    import pytest
    from clm.dag import BlockDAG

    dag = BlockDAG()
    dag.add_node(("blk_a", 1), Tier.T0_LEAN_KERNEL, [])
    dag.add_node(("blk_b", 1), Tier.T1_EXACT_NUMERIC, [("blk_a", 1)])
    with pytest.raises(ValueError, match="Self-dependency"):
        dag.add_node(("blk_a", 1), Tier.T0_LEAN_KERNEL, [("blk_a", 1)])
    with pytest.raises(ValueError, match="Cycle detected"):
        dag.add_node(("blk_a", 1), Tier.T0_LEAN_KERNEL, [("blk_b", 1)])

    cache = MemoCache()
    h = hash_inputs(10)
    assert cache.put("blk_a", 1, h, Tier.T0_LEAN_KERNEL, 100)
    assert cache.put("blk_b", 1, h, Tier.T1_EXACT_NUMERIC, 200)
    rep = dag.retract("blk_a", "bad axiom", cache=cache)
    assert rep.evicted_cache_entries == 2
    hit_a, _ = cache.get("blk_a", 1, h)
    hit_b, _ = cache.get("blk_b", 1, h)
    assert not hit_a and not hit_b
