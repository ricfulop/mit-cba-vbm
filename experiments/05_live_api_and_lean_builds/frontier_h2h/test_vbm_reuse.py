"""Offline fixtures for the vbm_reuse arm (Lane 4C). The verified dependency code that the store serves at a task's eval
stage goes ahead of its prompt. Nothing else changes: with nothing served, the arm sends plain_agent's messages exactly.

    python3 -B -m unittest frontier_h2h.test_vbm_reuse -v      (from experiments/05_live_api_and_lean_builds)
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import unittest

from frontier_h2h import run_h2h
from frontier_h2h.adapters import Adapter, Completion
from frontier_h2h.arms import ARMS, Budget, Checker, DryTools, run_task
from frontier_h2h.dep_store import DependencyStore, Skill, injection, served_blocks
from frontier_h2h.manifest import Task
from frontier_h2h.pricing import Usage

MODEL = "claude-opus-5-5"
PACK = "phase4-python-suite"
INNER = Skill(skill_id="s100/fold_s1", name="fold_s1", stage=6, retracted_at=None, train=((1, 4), (2, 7), (5, 16)))
OUTER = Skill(skill_id="s100/twice_s1", name="twice_s1", stage=100, retracted_at=None, train=((1, 2), (3, 6)))
RETIRED = Skill(skill_id="s100/old_s1", name="old_s1", stage=6, retracted_at=50, train=((1, 1), (2, 2)))
INNER_CODE = "def fold_s1(x: int) -> int:\n    return x * 3 + 1\n"
OUTER_CODE = "def twice_s1(x: int) -> int:\n    return x * 2\n"
RETIRED_CODE = "def old_s1(x: int) -> int:\n    return x\n"


def _task() -> Task:
    """A composition over fold_s1 (stage 6) and twice_s1 (stage 100): twice_s1(fold_s1(1)) is 8."""
    return Task(
        task_id="comp:s100/eval_stage_100/fold_s1->twice_s1#e0", domain="python", split="eval",
        prompt="Return twice_s1(fold_s1(x)) for the integer x = 1.", expected="8", pinned_sha="0" * 40,
        deps=((PACK, INNER.skill_id), (PACK, OUTER.skill_id)),
    )


def _stocked() -> tuple[DependencyStore, dict[str, Skill]]:
    """A store holding the three skills, each admitted on its own train examples, and the pack that names them."""
    store = DependencyStore()
    pack = {skill.skill_id: skill for skill in (INNER, OUTER, RETIRED)}
    for skill, code in ((INNER, INNER_CODE), (OUTER, OUTER_CODE), (RETIRED, RETIRED_CODE)):
        verdict = store.admit(skill, code)
        if not verdict.admitted:
            raise AssertionError(verdict.reason)
    return store, pack


class _Recording(Adapter):
    """Records each message list it is sent, and answers each one with the same final action."""

    def __init__(self, answer: str = "8") -> None:
        self.model = MODEL
        self._answer = answer
        self.sent: list[list[dict]] = []

    def complete(self, messages, *, max_output_tokens, task_key=None):
        self.sent.append([dict(message) for message in messages])
        reply = json.dumps({"action": "final", "answer": self._answer})
        return Completion(text=reply, usage=Usage(input_tokens=100, output_tokens=10), stop_reason="end_turn",
                          cost_usd=0.001)


def _run(arm: str, adapter: _Recording, task: Task | None = None, **kwargs) -> dict:
    return run_task(arm, task or _task(), adapter, budget=Budget(cap_usd=5.0), checker=Checker(), tools=DryTools(),
                    **kwargs)


class ServingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store, self.pack = _stocked()

    def test_a_dependency_is_served_from_its_stage_on_in_the_order_of_the_task_deps(self):
        deps = (INNER.skill_id, OUTER.skill_id)
        at_6 = served_blocks(self.store, self.pack, deps, eval_stage=6)
        at_100 = served_blocks(self.store, self.pack, deps, eval_stage=100)
        reversed_at_100 = served_blocks(self.store, self.pack, deps[::-1], eval_stage=100)
        self.assertEqual([b.skill_id for b in at_6], [INNER.skill_id])  # twice_s1 is not introduced until stage 100
        self.assertEqual([b.skill_id for b in at_100], [INNER.skill_id, OUTER.skill_id])
        self.assertEqual([b.skill_id for b in reversed_at_100], [OUTER.skill_id, INNER.skill_id])

    def test_a_retracted_dependency_is_served_only_before_its_retraction(self):
        before = served_blocks(self.store, self.pack, (RETIRED.skill_id,), eval_stage=40)
        after = served_blocks(self.store, self.pack, (RETIRED.skill_id,), eval_stage=60)
        self.assertEqual([b.skill_id for b in before], [RETIRED.skill_id])
        self.assertEqual(after, [])

    def test_a_dependency_the_pack_does_not_hold_is_refused(self):
        with self.assertRaises(ValueError):
            served_blocks(self.store, self.pack, ("s100/missing_s1",), eval_stage=100)


class ArmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store, self.pack = _stocked()

    def test_with_nothing_served_vbm_reuse_sends_exactly_plain_agents_messages(self):
        plain, reuse = _Recording(), _Recording()
        plain_row = _run("plain_agent", plain)
        reuse_row = _run("vbm_reuse", reuse)
        self.assertEqual(reuse.sent, plain.sent)
        self.assertEqual((reuse_row["injected_skills"], reuse_row["preface_sha256"]), ([], None))
        self.assertEqual((plain_row["injected_skills"], plain_row["preface_sha256"]), ([], None))

    def test_served_code_goes_ahead_of_the_prompt_and_its_skills_are_recorded(self):
        task = _task()
        blocks = served_blocks(self.store, self.pack, [path for _, path in task.deps], eval_stage=100)
        preface = injection(blocks)
        adapter = _Recording()
        row = _run("vbm_reuse", adapter, task, preface=preface, injected_skills=tuple(b.skill_id for b in blocks))
        user = adapter.sent[0][1]["content"]
        self.assertEqual(user, f"{preface.rstrip()}\n\nTASK: {task.prompt}")
        self.assertIn(OUTER_CODE.rstrip(), user)
        self.assertEqual(row["injected_skills"], [INNER.skill_id, OUTER.skill_id])
        self.assertEqual(row["preface_sha256"], hashlib.sha256(preface.encode("utf-8")).hexdigest())
        self.assertTrue(row["solved"])

    def test_verified_code_is_refused_for_every_arm_but_vbm_reuse(self):
        for arm in ("plain_rag", "plain_agent", "vbm_gigalean"):
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                _run(arm, _Recording(), preface="VERIFIED DEPENDENCY CODE", injected_skills=(INNER.skill_id,))

    def test_the_arm_is_registered_and_the_runner_refuses_it_without_its_dependency_inputs(self):
        self.assertIn("vbm_reuse", ARMS)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            run_h2h.main(["--arms", "vbm_reuse"])
        self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
