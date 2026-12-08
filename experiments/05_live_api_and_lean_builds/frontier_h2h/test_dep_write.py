"""Offline fixtures for the vbm_reuse dependency write step (Lane 4C): one call per skill, admitted only on its train
examples, with the protocol fields kept on a refused reply.

    python3 -B -m unittest frontier_h2h.test_dep_write -v      (from experiments/05_live_api_and_lean_builds)
"""

from __future__ import annotations

import json
import unittest

from frontier_h2h.adapters import Adapter, CLIError, Completion
from frontier_h2h.arms import Budget, write_dependency, write_messages
from frontier_h2h.dep_store import ALLOWED_IMPORTS, DependencyStore, Skill
from frontier_h2h.pricing import Usage

MODEL = "claude-opus-5-5"
FOLD = Skill(
    skill_id="s100/fold_s1", name="fold_s1", stage=6, retracted_at=None, train=((1, 4), (2, 7), (5, 16)),
    prompt="Write `def fold_s1(x: int) -> int` for the internal `fold` service API: return 3x + 1.",
)
CORRECT = "def fold_s1(x: int) -> int:\n    return x * 3 + 1\n"


class _Scripted(Adapter):
    """Replies in order. An exception in the list is raised instead of replied, and each reply costs $0.01."""

    def __init__(self, *replies) -> None:
        self.model = MODEL
        self._replies = list(replies)
        self.calls = 0

    def complete(self, messages, *, max_output_tokens, task_key=None):
        self.calls += 1
        reply = self._replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return Completion(text=reply, usage=Usage(input_tokens=500, output_tokens=60), stop_reason="end_turn",
                          cost_usd=0.01)


def _answer(code: str) -> str:
    return json.dumps({"action": "final", "answer": code})


class WriteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = DependencyStore()
        self.budget = Budget(cap_usd=50.0)

    def test_a_correct_reply_is_admitted_and_its_code_is_recorded(self):
        row = write_dependency(_Scripted(_answer(CORRECT)), FOLD, self.store, self.budget)
        self.assertTrue(row["admitted"], row["admission"])
        self.assertEqual(row["code"], CORRECT)
        self.assertEqual((row["kind"], row["task_id"]), ("dependency", "dep:s100/fold_s1"))
        self.assertEqual((row["calls"], row["stop_reason"]), (1, "end_turn"))
        self.assertIsNotNone(self.store.block(FOLD.skill_id, FOLD.name, eval_stage=6))
        self.assertAlmostEqual(row["cost_usd"], 0.01)
        self.assertAlmostEqual(self.budget.spent_usd, 0.01)  # settled on the run's budget
        self.assertEqual(self.budget.held_usd, 0.0)

    def test_a_reply_failing_the_train_examples_is_recorded_and_not_admitted(self):
        wrong = "def fold_s1(x: int) -> int:\n    return x * 3\n"
        row = write_dependency(_Scripted(_answer(wrong)), FOLD, self.store, self.budget)
        self.assertFalse(row["admitted"])
        self.assertEqual(row["admission"]["reason"], "passed 0 of 3 train examples")
        self.assertIsNone(self.store.block(FOLD.skill_id, FOLD.name, eval_stage=6))

    def test_a_reply_that_breaks_the_protocol_keeps_its_head_its_parse_error_and_its_output_tokens(self):
        prose = "Here is the function:\n" + CORRECT
        row = write_dependency(_Scripted(prose), FOLD, self.store, self.budget)
        detail = row["protocol_detail"]
        self.assertTrue(row["protocol_error"])
        self.assertEqual(row["stop_reason"], "protocol_error")
        self.assertTrue(detail["parse_error"].startswith("not JSON"), detail["parse_error"])
        self.assertEqual(detail["reason"], detail["parse_error"])
        self.assertEqual(detail["reply_head"], prose[:240])
        self.assertEqual(detail["output_tokens"], 60)
        self.assertFalse(row["admitted"])
        self.assertIsNone(self.store.block(FOLD.skill_id, FOLD.name, eval_stage=6))

    def test_a_tool_action_is_a_protocol_error_because_writing_offers_no_tools(self):
        reply = json.dumps({"action": "tool", "tool": "search", "args": {}})
        row = write_dependency(_Scripted(reply), FOLD, self.store, self.budget)
        self.assertTrue(row["protocol_error"])
        self.assertIn("no tools", row["protocol_detail"]["parse_error"])

    def test_a_fenced_answer_is_admitted_without_its_fence(self):
        row = write_dependency(_Scripted(_answer("```python\n" + CORRECT + "```")), FOLD, self.store, self.budget)
        self.assertTrue(row["admitted"], row["admission"])
        self.assertEqual(row["code"], CORRECT)

    def test_a_cli_failure_settles_at_the_billed_figure_and_admits_nothing(self):
        row = write_dependency(_Scripted(CLIError("timed out", billed_usd=0.02)), FOLD, self.store, self.budget)
        self.assertEqual((row["stop_reason"], row["error"]), ("cli_error", "timed out"))
        self.assertAlmostEqual(row["cost_usd"], 0.02)
        self.assertFalse(row["admitted"])

    def test_a_write_that_cannot_fit_the_cap_halts_before_any_call(self):
        adapter = _Scripted()  # no reply queued: a call would fail the test
        row = write_dependency(adapter, FOLD, self.store, Budget(cap_usd=0.01))
        self.assertTrue(row["budget_halt"])
        self.assertEqual(row["stop_reason"], "budget_halt")
        self.assertEqual(adapter.calls, 0)

    def test_the_write_prompt_carries_the_contract_and_only_the_train_examples(self):
        user = write_messages(FOLD)[1]["content"]
        self.assertIn(FOLD.prompt, user)
        self.assertIn("  1 -> 4", user)
        self.assertIn("  5 -> 16", user)
        examples = [line for line in user.splitlines() if line.startswith("  ")]
        self.assertEqual(len(examples), 3)  # the three train pairs, and no eval or holdout example
        for module in ALLOWED_IMPORTS:  # the prompt names exactly the modules that admission allows
            self.assertIn(f"`{module}`", user)
        self.assertNotIn("`os`", user)


if __name__ == "__main__":
    unittest.main()
