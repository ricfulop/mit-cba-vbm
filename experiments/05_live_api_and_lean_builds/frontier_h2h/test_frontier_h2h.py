"""Offline tests for the Lane 4C wrapper. Run from experiments/05_live_api_and_lean_builds/:

    python3 -m unittest frontier_h2h.test_frontier_h2h -v

No network, keys or third-party packages are needed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path

from frontier_h2h import run_h2h
from frontier_h2h.adapters import Adapter, CLIError, Completion, DryRunAdapter
from frontier_h2h.arms import (
    MAX_OUTPUT_TOKENS,
    Budget,
    BudgetExceeded,
    Checker,
    DryTools,
    VerifiedBlocks,
    run_task,
    worst_case_usd,
)
from frontier_h2h.manifest import Task, check_splits, synthetic_manifest
from frontier_h2h.pricing import SCENARIOS, Usage, cost_usd, task_run_cost
from frontier_h2h.store import SqliteVerifiedStore, guard_class

# A full 40-hex pin: the retraction guard accepts only those.
PIN = "74af66e0efa81b88015ad1a417c9749fe05e2636"


def _py_task(task_id: str, prompt: str, expected: str, split: str = "eval", deps=()) -> Task:
    return Task(
        task_id=task_id,
        domain="python",
        split=split,
        prompt=prompt,
        expected=expected,
        pinned_sha="synthetic",
        deps=tuple(deps),
        synthetic=True,
    )


class _BadJSONAdapter(Adapter):
    model = "claude-opus-5-5"

    def complete(self, messages, *, max_output_tokens, task_key=None):
        return Completion(
            text="I think it is 4.", usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn"
        )


class _ReplyAdapter(Adapter):
    """Returns one fixed reply, so a test chooses exactly what the model wrote."""

    model = "claude-opus-5-5"

    def __init__(self, text: str) -> None:
        self._text = text

    def complete(self, messages, *, max_output_tokens, task_key=None):
        return Completion(text=self._text, usage=Usage(input_tokens=10, output_tokens=5), stop_reason="end_turn")


class _CLIErrorAdapter(Adapter):
    """Stands in for a CLI call that timed out or exited non-zero, after it may already have been billed."""

    model = "claude-opus-5-5"

    def complete(self, messages, *, max_output_tokens, task_key=None):
        raise CLIError("claude call exceeded 900s")


class PricingTests(unittest.TestCase):
    def test_claude_typical_task_run_matches_hand_calculation(self):
        # First call: 4,000 fresh input at $4, 4,000 cache-write tokens at $8 (2x), 2,000 output at $20: $0.088.
        # Two later calls: 4,000 input at $4, 4,000 cache reads at $0.20, 2,000 output at $20: $0.0568 each.
        self.assertAlmostEqual(task_run_cost("claude-opus-5-5", SCENARIOS["typical"]), 0.2016, places=4)

    def test_gpt_sol_typical_task_run_matches_hand_calculation(self):
        self.assertAlmostEqual(task_run_cost("gpt-6.2-sol", SCENARIOS["typical"]), 0.0928, places=4)

    def test_cache_write_costs_more_than_plain_input_and_cache_read_less(self):
        plain = cost_usd("claude-opus-5-5", Usage(input_tokens=1000))
        write = cost_usd("claude-opus-5-5", Usage(cache_write_tokens=1000))
        read = cost_usd("claude-opus-5-5", Usage(cache_read_tokens=1000))
        self.assertGreater(write, plain)
        self.assertLess(read, plain)


class SplitTests(unittest.TestCase):
    def test_synthetic_splits_are_disjoint(self):
        tasks = synthetic_manifest(20, 5, seed=7)
        ev = [t for t in tasks if t.split == "eval"]
        ho = [t for t in tasks if t.split == "holdout"]
        summary = check_splits(ev, holdout_tasks=ho)
        self.assertEqual((summary["eval"], summary["holdout"], summary["eval_vs_holdout"]), (20, 5, 0))

    def test_eval_holdout_overlap_is_rejected(self):
        ev = synthetic_manifest(3)
        leak = _py_task("leak", ev[0].prompt, "1", split="holdout")
        with self.assertRaises(ValueError):
            check_splits(ev, holdout_tasks=[leak])

    def test_duplicate_eval_prompt_is_rejected(self):
        ev = synthetic_manifest(3)
        with self.assertRaises(ValueError):
            check_splits([ev[0], dataclasses.replace(ev[0], task_id="dup")])

    def test_non_eval_task_inside_eval_is_rejected(self):
        ev = synthetic_manifest(2, 1)
        with self.assertRaises(ValueError):
            check_splits([ev[2]])  # the holdout task


class BudgetTests(unittest.TestCase):
    def test_reserve_refuses_a_call_that_could_cross_the_cap(self):
        with self.assertRaises(BudgetExceeded):
            Budget(0.01).reserve("claude-opus-5-5", 1000, 4096)

    def test_charge_accumulates_spend(self):
        budget = Budget(10.0)
        # Each request stays under the 272K long-context line, so the standard $2/M rate applies to both.
        budget.charge("gpt-6.2-sol", Usage(input_tokens=200_000))
        budget.charge("gpt-6.2-sol", Usage(input_tokens=200_000))
        self.assertAlmostEqual(budget.spent_usd, 2 * 200_000 * 2.00 / 1e6)

    def test_held_reservations_count_against_the_cap(self):
        model = "claude-opus-5-5"
        worst = worst_case_usd(model, 1000, 1000)
        budget = Budget(2.5 * worst)
        budget.reserve(model, 1000, 1000)
        budget.reserve(model, 1000, 1000)
        with self.assertRaises(BudgetExceeded):
            budget.reserve(model, 1000, 1000)
        self.assertAlmostEqual(budget.held_usd, 2 * worst)
        self.assertEqual(budget.spent_usd, 0.0)

    def test_charge_settles_a_hold_at_its_actual_cost(self):
        model = "claude-opus-5-5"
        worst = worst_case_usd(model, 1000, 1000)
        budget = Budget(10 * worst)
        ticket = budget.reserve(model, 1000, 1000)
        actual = budget.charge(model, Usage(input_tokens=500, output_tokens=100), ticket=ticket)
        self.assertAlmostEqual(budget.spent_usd, actual)
        self.assertEqual(budget.held_usd, 0.0)
        with self.assertRaises(KeyError):  # a hold settles once
            budget.charge(model, Usage(input_tokens=1), ticket=ticket)
        self.assertAlmostEqual(budget.spent_usd, actual)

    def test_concurrent_reserves_never_jointly_cross_the_cap(self):
        model = "claude-opus-5-5"
        worst = worst_case_usd(model, 1000, 1000)
        budget = Budget(5.5 * worst)  # room for exactly five holds
        barrier = threading.Barrier(40)
        outcomes: list[str] = []
        record = threading.Lock()

        def take():
            barrier.wait(timeout=30)
            try:
                budget.reserve(model, 1000, 1000)
                result = "granted"
            except BudgetExceeded:
                result = "refused"
            with record:
                outcomes.append(result)

        threads = [threading.Thread(target=take) for _ in range(40)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(outcomes.count("granted"), 5)
        self.assertEqual(outcomes.count("refused"), 35)
        self.assertLessEqual(budget.held_usd, budget.cap_usd)

    def test_concurrent_charges_lose_no_spend(self):
        model = "claude-opus-5-5"
        usage = Usage(input_tokens=1000, output_tokens=1000)
        unit = cost_usd(model, usage)
        budget = Budget(1e9)

        def run(calls):
            for _ in range(calls):
                budget.charge(model, usage, ticket=budget.reserve(model, 1000, 1000))

        threads = [threading.Thread(target=run, args=(200,)) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertAlmostEqual(budget.spent_usd, 1600 * unit)
        self.assertEqual(budget.held_usd, 0.0)


class ReservationAllowanceTests(unittest.TestCase):
    """A hold is the call's worst case, which is also the settlement of a call that reports no billing."""

    MODEL = "claude-opus-5-5"

    def test_the_allowance_prices_the_continued_turn_as_a_cache_write(self):
        # Boop's #17968 fixture: 1,500 input and 8,192 output tokens.
        first = cost_usd(self.MODEL, Usage(cache_write_tokens=1500, output_tokens=8192))
        second = cost_usd(self.MODEL, Usage(cache_write_tokens=9692, output_tokens=8192))
        self.assertAlmostEqual(worst_case_usd(self.MODEL, 1500, 8192), first + second)
        self.assertAlmostEqual(worst_case_usd(self.MODEL, 1500, 8192), 0.41722, places=5)
        # Twice the one-turn figure ($0.33968) falls short of what a continued call can cost.
        one_turn = cost_usd(self.MODEL, Usage(input_tokens=1500, output_tokens=8192))
        self.assertGreater(worst_case_usd(self.MODEL, 1500, 8192), 2 * one_turn)

    def test_the_cli_bills_cache_writes_at_twice_the_input_rate(self):
        # The e0 16k and e3 medium rows back out to $8.0000 per million cache-write tokens, 2x the $4 input rate.
        self.assertAlmostEqual(cost_usd(self.MODEL, Usage(cache_write_tokens=1_000_000)), 8.0)

    def test_a_reservation_admits_a_call_only_if_its_worst_case_fits(self):
        worst = worst_case_usd(self.MODEL, 1500, 8192)
        with self.assertRaises(BudgetExceeded):
            Budget(worst - 1e-6).reserve(self.MODEL, 1500, 8192)
        budget = Budget(worst)
        ticket = budget.reserve(self.MODEL, 1500, 8192)
        self.assertEqual(budget.held_usd, worst)
        budget.charge(self.MODEL, Usage(), ticket=ticket, cost=worst)  # the timeout settlement
        self.assertAlmostEqual(budget.spent_usd, worst)
        self.assertEqual(budget.held_usd, 0.0)
        self.assertEqual(budget.overrun_usd, 0.0)

    def test_a_settlement_above_its_hold_is_counted_as_overrun(self):
        budget = Budget(10.0)
        worst = worst_case_usd(self.MODEL, 1000, 1000)
        ticket = budget.reserve(self.MODEL, 1000, 1000)
        budget.charge(self.MODEL, Usage(), ticket=ticket, cost=worst + 0.5)
        self.assertAlmostEqual(budget.overrun_usd, 0.5)
        self.assertAlmostEqual(budget.spent_usd, worst + 0.5)
        self.assertEqual(budget.held_usd, 0.0)


class _RaisingAdapter:
    """Stands in for a provider call that fails after it may already have been billed."""

    model = "claude-opus-5-5"

    def complete(self, messages, *, max_output_tokens, task_key):
        raise RuntimeError("provider unavailable")


class BudgetSettlementTests(unittest.TestCase):
    def test_a_call_that_raises_settles_its_hold_at_worst_case(self):
        task = synthetic_manifest(2, 1)[0]
        budget = Budget(5.0)
        with self.assertRaises(RuntimeError):
            run_task("plain_agent", task, _RaisingAdapter(), budget=budget, checker=Checker(), tools=DryTools())
        self.assertEqual(budget.held_usd, 0.0)
        self.assertGreaterEqual(budget.spent_usd, worst_case_usd(_RaisingAdapter.model, 0, MAX_OUTPUT_TOKENS))


class CLIErrorRowTests(unittest.TestCase):
    """A CLI failure ends its row with an error. The arm goes on, and the hold settles at worst case."""

    def test_a_cli_error_ends_its_row_and_settles_the_hold(self):
        t = _py_task("f1", "Compute 7 plus 7 as an integer.", "14")
        budget = Budget(5.0)
        row = run_task("plain_agent", t, _CLIErrorAdapter(), budget=budget, checker=Checker(), tools=DryTools())
        self.assertEqual((row["stop_reason"], row["solved"], row["calls"]), ("cli_error", False, 1))
        self.assertIn("exceeded 900s", row["error"])
        self.assertEqual(budget.held_usd, 0.0)
        self.assertGreater(row["cost_usd"], 0.0)
        self.assertAlmostEqual(row["cost_usd"], budget.spent_usd)

    def test_the_next_task_still_runs_after_a_cli_error(self):
        first = _py_task("f2", "Compute 8 plus 8 as an integer.", "16")
        second = _py_task("f3", "Compute 9 plus 9 as an integer.", "18")
        budget = Budget(5.0)
        run_task("plain_rag", first, _CLIErrorAdapter(), budget=budget, checker=Checker(), tools=DryTools())
        row = run_task(
            "plain_rag",
            second,
            DryRunAdapter("claude-opus-5-5", {second.key: "18"}),
            budget=budget,
            checker=Checker(),
            tools=DryTools(),
        )
        self.assertTrue(row["solved"])


class ArmTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _vbm(self, name: str = "blocks.sqlite") -> VerifiedBlocks:
        store = SqliteVerifiedStore(self.tmp / name)
        return VerifiedBlocks(store, guard_class()(store))

    def test_rag_is_one_call_with_no_tools(self):
        t = _py_task("a", "Compute 2 plus 2 as an integer.", "4")
        row = run_task(
            "plain_rag",
            t,
            DryRunAdapter("claude-opus-5-5", {t.key: "4"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
        )
        self.assertEqual((row["calls"], row["tool_calls"], row["solved"]), (1, 0, True))

    def test_agent_uses_one_tool_then_answers(self):
        t = _py_task("b", "Compute 3 plus 3 as an integer.", "6")
        row = run_task(
            "plain_agent",
            t,
            DryRunAdapter("gpt-6.2-sol", {t.key: "6"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
        )
        self.assertEqual((row["calls"], row["tool_calls"], row["solved"]), (2, 1, True))

    def test_vbm_reuses_an_admitted_block_with_zero_calls(self):
        blocks = self._vbm()
        t1 = _py_task("c1", "Compute 4 plus 4 as an integer.", "8")
        t2 = dataclasses.replace(t1, task_id="c2")  # same prompt, new task id
        first = run_task(
            "vbm_gigalean",
            t1,
            DryRunAdapter("claude-opus-5-5", {t1.key: "8"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
            blocks=blocks,
        )
        self.assertTrue(first["admitted"])
        second = run_task(
            "vbm_gigalean",
            t2,
            DryRunAdapter("claude-opus-5-5", {t1.key: "8"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
            blocks=blocks,
        )
        self.assertEqual((second["reused"], second["calls"], second["solved"]), (True, 0, True))

    def test_retracted_block_is_not_reused(self):
        blocks = self._vbm()
        dep = ("repo-a", "Mod/A.lean")
        t = dataclasses.replace(_py_task("d", "Compute 5 plus 5 as an integer.", "10", deps=[dep]), pinned_sha=PIN)
        run_task(
            "vbm_gigalean",
            t,
            DryRunAdapter("claude-opus-5-5", {t.key: "10"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
            blocks=blocks,
        )
        self.assertEqual(blocks.lookup(t), "10")
        blocks.retract([(dep[0], dep[1], PIN)], "upstream changed")
        self.assertIsNone(blocks.lookup(t))
        again = run_task(
            "vbm_gigalean",
            dataclasses.replace(t, task_id="d2"),
            DryRunAdapter("claude-opus-5-5", {t.key: "10"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
            blocks=blocks,
        )
        self.assertFalse(again["reused"])
        self.assertGreaterEqual(again["calls"], 1)
        # The retracted ID cannot be re-admitted: the guard refuses it, and the answer is not admitted.
        self.assertFalse(again["admitted"])
        self.assertIn("retracted block ID cannot be reused", again["admission_denied"])

    def test_unparseable_output_is_a_protocol_error_not_a_pass(self):
        t = _py_task("e", "Compute 6 plus 6 as an integer.", "12")
        row = run_task(
            "plain_agent",
            t,
            _BadJSONAdapter(),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
        )
        self.assertEqual((row["protocol_error"], row["solved"], row["stop_reason"]), (True, False, "protocol_error"))

    def test_protocol_row_says_why_the_reply_was_refused(self):
        t = _py_task("e2", "Compute 6 plus 6 as an integer.", "12")
        row = run_task("plain_agent", t, _BadJSONAdapter(), budget=Budget(5), checker=Checker(), tools=DryTools())
        detail = row["protocol_detail"]
        self.assertTrue(detail["reason"].startswith("not JSON"))
        self.assertEqual(detail["reply_head"], "I think it is 4.")
        self.assertEqual((detail["reply_tail"], detail["reply_chars"]), ("", len("I think it is 4.")))
        self.assertEqual((detail["stop_reason"], detail["output_tokens"]), ("end_turn", 5))

    def test_a_fenced_reply_is_refused_and_kept_whole(self):
        t = _py_task("e3", "Compute 6 plus 6 as an integer.", "12")
        fenced = '```json\n{"action": "final", "answer": "12"}\n```'
        row = run_task(
            "plain_agent", t, _ReplyAdapter(fenced), budget=Budget(5), checker=Checker(), tools=DryTools()
        )
        self.assertTrue(row["protocol_error"])
        self.assertIn("at char 0", row["protocol_detail"]["reason"])
        self.assertEqual((row["protocol_detail"]["reply_head"], row["protocol_detail"]["reply_tail"]), (fenced, ""))

    def test_a_long_reply_keeps_its_head_and_its_tail(self):
        t = _py_task("e4", "Compute 6 plus 6 as an integer.", "12")
        row = run_task(
            "plain_agent", t, _ReplyAdapter("x" * 600), budget=Budget(5), checker=Checker(), tools=DryTools()
        )
        detail = row["protocol_detail"]
        self.assertEqual((len(detail["reply_head"]), len(detail["reply_tail"]), detail["reply_chars"]), (240, 120, 600))

    def test_a_tool_call_in_plain_rag_is_a_recorded_protocol_error(self):
        t = _py_task("e5", "Compute 6 plus 6 as an integer.", "12")
        call = '{"action": "tool", "tool": "search", "args": {"query": "sum"}}'
        row = run_task(
            "plain_rag", t, _ReplyAdapter(call), budget=Budget(5), checker=Checker(), tools=DryTools()
        )
        self.assertTrue(row["protocol_error"])
        self.assertIn("plain_rag has no tools", row["protocol_detail"]["reason"])

    def test_a_valid_reply_carries_no_protocol_detail(self):
        t = _py_task("e6", "Compute 6 plus 6 as an integer.", "12")
        row = run_task(
            "plain_rag",
            t,
            DryRunAdapter("claude-opus-5-5", {t.key: "12"}),
            budget=Budget(5),
            checker=Checker(),
            tools=DryTools(),
        )
        self.assertTrue(row["solved"])
        self.assertIsNone(row["protocol_detail"])

    def test_lean_tasks_fail_loudly_until_the_lean_checker_is_wired(self):
        t = Task(task_id="lean-1", domain="lean4", split="eval", prompt="prove it", expected=None, pinned_sha="423f3d49")
        with self.assertRaises(NotImplementedError):
            Checker().check(t, "anything")


class DryRunEndToEnd(unittest.TestCase):
    def test_full_dry_run_covers_every_task_run_within_chunk_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = run_h2h.main(["--n-eval", "20", "--out", tmp, "--run-id", "unittest"])
            self.assertEqual(rc, 0)
            lines = [line for line in buf.getvalue().splitlines() if line.strip()]
            self.assertTrue(all(len(line.encode("utf-8")) < 32 * 1024 for line in lines))
            parsed = [json.loads(line) for line in lines]
            rows = [p for p in parsed if p["type"] == "row"]
            self.assertEqual(len(rows), 20 * len(run_h2h.DEFAULT_ARMS) * len(run_h2h.DEFAULT_MODELS))
            summary = parsed[-1]
            self.assertEqual(summary["type"], "summary")
            self.assertTrue(summary["evidence"].startswith("none"))
            self.assertEqual(sum(g["false_admits"] for g in summary["groups"]), 0)
            self.assertEqual(sum(g["wrong_reuse"] for g in summary["groups"]), 0)

    def test_cap_too_small_for_one_call_halts_every_task_without_spending(self):
        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_h2h.main(["--n-eval", "3", "--max-usd", "0.0001", "--out", tmp, "--run-id", "capped"])
            parsed = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
            rows = [p for p in parsed if p["type"] == "row"]
            self.assertTrue(rows and all(r["budget_halt"] for r in rows))
            self.assertEqual(parsed[-1]["budget"]["spent_usd"], 0.0)


class PriceSourceTests(unittest.TestCase):
    def test_every_price_row_is_checked_against_a_provider_page(self):
        from frontier_h2h.pricing import PRICES

        self.assertTrue(PRICES and all(p.verified for p in PRICES.values()))

    def test_gpt_long_context_tier_applies_only_above_272k_input(self):
        short = cost_usd("gpt-6.2-sol", Usage(input_tokens=200_000))
        long = cost_usd("gpt-6.2-sol", Usage(input_tokens=300_000))
        self.assertAlmostEqual(short, 200_000 * 2.00 / 1e6)
        self.assertAlmostEqual(long, 300_000 * 4.00 / 1e6)

    def test_long_tier_counts_cache_reads_toward_the_threshold(self):
        # 200K uncached + 80K cached = 280K total input, over the 272K line, so long rates apply to both parts.
        c = cost_usd("gpt-6.2-sol", Usage(input_tokens=200_000, cache_read_tokens=80_000))
        self.assertAlmostEqual(c, (200_000 * 4.00 + 80_000 * 0.20) / 1e6)


class CaseSensitiveScoringTests(unittest.TestCase):
    """Director ruling (q70): Python string answers match exactly, case included. Lean answers pass through."""

    def test_wrong_case_scores_wrong(self):
        t = _py_task("py-str", "Return the code for Cd.", '"Cd"')
        checker = Checker()
        self.assertFalse(checker.check(t, '"cd"'))
        self.assertFalse(checker.check(t, '"CD"'))
        self.assertFalse(checker.check(t, '"cD"'))

    def test_correct_case_scores_right(self):
        t = _py_task("py-str", "Return the code for Cd.", '"Cd"')
        self.assertTrue(Checker().check(t, '"Cd"'))

    def test_whitespace_runs_collapse_but_the_quotes_stay(self):
        t = _py_task("py-str", "Return the code for Cd.", '"Cd"')
        self.assertTrue(Checker().check(t, ' "Cd"\n'))
        self.assertFalse(Checker().check(t, "Cd"))  # not JSON: the quotes are part of the answer

    def test_numbers_keep_their_text(self):
        t = _py_task("py-num", "Return 40.", "40")
        self.assertTrue(Checker().check(t, "40"))
        self.assertFalse(Checker().check(t, "40.0"))

    def test_lean_answers_reach_the_lean_checker_verbatim(self):
        seen: list[str] = []

        class _Lean:
            def check(self, task, answer):
                seen.append(answer)
                return answer == "simp"

        lean_task = Task(task_id="lean-1", domain="lean4", split="eval", prompt="prove it", expected=None,
                         pinned_sha="423f3d49")
        checker = Checker(lean=_Lean())
        self.assertFalse(checker.check(lean_task, "Simp"))
        self.assertTrue(checker.check(lean_task, "simp"))
        self.assertEqual(seen, ["Simp", "simp"])


if __name__ == "__main__":
    unittest.main()
