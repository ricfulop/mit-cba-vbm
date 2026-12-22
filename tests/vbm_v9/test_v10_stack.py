"""Unit and integration tests for VBM v10 proving stack (P0 + P1 + P2 + P3) on top of vbm_v9."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vbm_v9 import (
    DEFAULT_STRATEGIES_8,
    SAFE_SIMP_PLUMBING,
    PublicEntry,
    TieredPublicCatalog,
    amplify_candidates,
    expand_allowed_public,
    extract_missing_lemma_queries,
    extract_prefix_goal_trace,
    make_safe_simp_finisher,
    make_zero_leak_rw_finisher,
    pick_best_feedback,
    rank_preview_statements,
    select_turn_strategies,
    verify_speculative_helper,
)
from vbm_v9.protocol import ProbeResult


@dataclass
class _FakePool:
    """Minimal fake pool implementing `probe_batch` for deterministic offline unit tests."""

    responses: list[ProbeResult]
    calls: list[list[Any]]

    def probe_batch(
        self,
        items: list[Any],
        *,
        authorized_stored: Any = (),
        stop_on_first_ok: bool = False,
        deadline: float | None = None,
    ) -> tuple[list[ProbeResult], dict[str, Any]]:
        self.calls.append(list(items))
        return self.responses[: len(items)], {"elapsed_ns": 1_000_000}


class _FailingGigaLeanClient:
    """Fake GigaLeanClient that always raises to test P1 circuit-breaker failover."""

    def __init__(self) -> None:
        self.pinned_snapshot_id = None
        self.search_calls = 0
        self.batch_calls = 0

    def type_search(self, *args: Any, **kwargs: Any) -> Any:
        self.search_calls += 1
        raise RuntimeError("sqlite3.DatabaseError: database disk image is malformed")

    def get_decls_batch(self, *args: Any, **kwargs: Any) -> Any:
        self.batch_calls += 1
        raise RuntimeError("sqlite3.DatabaseError: database disk image is malformed")

    def close(self) -> None:
        pass


def test_p0_adaptive_strategies_and_amplification():
    assert len(DEFAULT_STRATEGIES_8) == 8
    t1 = select_turn_strategies(1, initial_k=4, escalated_k=8)
    t2 = select_turn_strategies(2, initial_k=4, escalated_k=8)
    assert len(t1) == 4
    assert len(t2) == 8
    assert t2[4].name == "E_safe_simp_only"

    rw = make_zero_leak_rw_finisher(
        "(intro n; induction n)",
        stored_names=["Stored.helper"],
        allowed_public=["Nat.add_comm", "Nat.add_zero", "of_eq_true"],
    )
    assert rw is not None
    assert "Stored.helper" in rw
    assert "Nat.add_zero" in rw
    assert "Nat.add_comm" not in rw  # cyclic comm excluded
    assert "of_eq_true" not in rw  # plumbing excluded from rw list

    simp = make_safe_simp_finisher(
        "(intro n; induction n)",
        stored_names=["Stored.helper"],
        allowed_public=["Nat.add_comm", "Nat.add_zero", "of_eq_true"],
    )
    assert simp is not None
    assert "simp only [Stored.helper, Nat.add_zero]" in simp
    assert "Nat.add_comm" not in simp

    amp = amplify_candidates(
        [("A", "(intro x; rfl)"), ("B", "(intro x; rfl)")],
        stored_names=["Stored.helper"],
        allowed_public=["Nat.add_zero"],
    )
    # Deduplicated raw + rw_finisher + simp_finisher = 3 unique scripts
    assert [c.variant for c in amp] == ["raw", "rw_finisher", "simp_finisher"]


def test_p0_pick_best_feedback_prefers_open_goals():
    sc, fb = pick_best_feedback(
        ["(bad syntax", "(rw [x])", "(intro a; induction a)"],
        [
            "unexpected token",
            "tactic `rewrite` failed",
            "open goals\ncase cons\n⊢ a + 0 = a",
        ],
    )
    assert sc == "(intro a; induction a)"
    assert "open goals" in fb


def test_p2_expand_allowed_public_excludes_held():
    expanded = expand_allowed_public(
        ["Nat.add_zero", "Secret.held_thm"],
        held=["Secret.held_thm", "eq_self"],
        include_simp_plumbing=True,
    )
    assert "Nat.add_zero" in expanded
    assert "of_eq_true" in expanded
    assert "congrFun'" in expanded
    assert "Secret.held_thm" not in expanded
    assert "eq_self" not in expanded  # held always wins over SAFE_SIMP_PLUMBING

    no_plumbing = expand_allowed_public(
        ["Nat.add_zero"], held=(), include_simp_plumbing=False
    )
    assert no_plumbing == ("Nat.add_zero",)


def test_p2_extract_prefix_goal_trace_finds_deepest_open_goal():
    pool = _FakePool(
        responses=[
            ProbeResult(ok=False, feedback="open goals\n⊢ a + b = b + a", elapsed_ns=1),
            ProbeResult(ok=False, feedback="open goals\ncase succ\n⊢ n + 1 = 1 + n", elapsed_ns=1),
            ProbeResult(ok=False, feedback="tactic `rewrite` failed", elapsed_ns=1),
        ],
        calls=[],
    )
    trace = extract_prefix_goal_trace(
        pool,
        raw="Demo.goal",
        script="(intro a b; induction a; rw [bad_lemma]; rfl)",
        allowed_public=("Nat.add_zero",),
        held=("Demo.secret",),
    )
    assert trace.prefixes_probed == 3
    assert trace.valid_prefix == "(intro a b; induction a)"
    assert "case succ" in trace.open_goal_state
    assert len(pool.calls) == 1
    assert "of_eq_true" in pool.calls[0][0].allowed
    assert "Demo.secret" in pool.calls[0][0].held


def test_p1_subgoal_retrieve_held_filter_and_circuit_breaker():
    local = [
        PublicEntry(name="List.reverse_cons", statement="∀ a l, (a :: l).reverse = l.reverse ++ [a]"),
        PublicEntry(name="List.append_assoc", statement="∀ l1 l2 l3, (l1 ++ l2) ++ l3 = l1 ++ (l2 ++ l3)"),
        PublicEntry(name="List.reverse_nil", statement="[].reverse = []"),
    ]
    flaky = _FailingGigaLeanClient()
    cat = TieredPublicCatalog(
        local,
        mode="hybrid_live",
        gigalean=flaky,  # type: ignore[arg-type]
        remote_failure_threshold=2,
        remote_cooldown_sec=60.0,
    )

    # Extract queries from failed scripts + stuck subgoal, excluding held & current_allowed
    qs = extract_missing_lemma_queries(
        goal_statement="∀ xs, xs.reverse.reverse = xs",
        stuck_subgoal="⊢ (xs.reverse ++ [a]).reverse = a :: xs",
        failed_scripts=["(rw [List.reverse_append, List.reverse_cons])"],
        current_allowed=["List.reverse_cons"],
        held=["List.reverse_nil"],
    )
    assert "List.reverse_append" in qs
    assert "List.append_assoc" in qs
    assert "List.reverse_cons" not in qs
    assert "List.reverse_nil" not in qs

    # First two remote failures trip the circuit breaker while still returning L0 local hits
    entries1, nq1 = cat.subgoal_retrieve(
        "∀ xs, xs.reverse.reverse = xs",
        stuck_subgoal="⊢ xs.reverse ++ [] = xs.reverse",
        failed_scripts=["(rw [List.reverse_append])"],
        held=["List.reverse_nil"],
    )
    assert nq1 > 0
    names1 = {e.name for e in entries1}
    assert "List.reverse_cons" in names1
    assert "List.append_assoc" in names1
    assert "List.reverse_nil" not in names1
    assert flaky.batch_calls == 1
    assert cat.remote_circuit_open is False

    # Second remote failure opens the circuit breaker
    cat.discover_gigalean("List.reverse", held=("List.reverse_nil",))
    assert flaky.search_calls == 1
    assert cat.remote_circuit_open is True

    # Third call short-circuits cleanly to L0 without hitting remote again
    hits3 = cat.discover_gigalean("List.reverse", held=("List.reverse_nil",))
    assert flaky.search_calls == 1  # did not call remote while circuit open
    assert any(h.name == "List.reverse_cons" for h in hits3)
    assert all(h.name != "List.reverse_nil" for h in hits3)


def test_p3_rank_preview_statements_and_verify_speculative_helper():
    payloads = [
        {"candidate": "Stored.unrelated", "statement": "∀ n : Nat, n * 1 = n", "status": "no_match"},
        {"candidate": "Stored.rev_acc", "statement": "∀ xs ys, GigaBench.revAcc xs ys = xs.reverse ++ ys", "status": "no_match"},
        {"candidate": "Stored.rev_eq", "statement": "∀ xs, GigaBench.myRev xs = xs.reverse", "status": "no_match"},
    ]
    ranked = rank_preview_statements(
        "∀ xs ys, GigaBench.myRev (xs ++ ys) = GigaBench.myRev ys ++ GigaBench.myRev xs",
        payloads,
        top_k=2,
    )
    assert len(ranked) == 2
    assert ranked[0].candidate == "Stored.rev_eq"
    assert "GigaBench.myRev" in ranked[0].overlap_tokens

    pool_ok = _FakePool(
        responses=[ProbeResult(ok=False, feedback="open goals\n⊢ main_goal", elapsed_ns=1)],
        calls=[],
    )
    ok, fb = verify_speculative_helper(
        pool_ok,
        raw="Demo.goal",
        helper_have_tactic="have h_bridge : ∀ n, n + 0 = n := by intro n; exact Nat.add_zero n",
        allowed_public=("Nat.add_zero",),
    )
    assert ok is True
    assert "open goals" in fb

    ok_bad, _ = verify_speculative_helper(
        pool_ok,
        raw="Demo.goal",
        helper_have_tactic="rw [Nat.add_zero]",
        allowed_public=("Nat.add_zero",),
    )
    assert ok_bad is False
