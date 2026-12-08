"""Declared repeats (Lane 4C): a repeat re-runs an eval row with its prompt, and check_splits accepts exactly that. Any
other duplicate prompt, and any repeat that hides an overlap, is still refused.

    python3 -B -m unittest frontier_h2h.test_declared_repeats -v      (from experiments/05_live_api_and_lean_builds)
"""

from __future__ import annotations

import dataclasses
import unittest

from frontier_h2h.manifest import REPEAT_SUFFIX, Task, check_splits


def _row(task_id: str, prompt: str = "Return the integer 8.") -> Task:
    return Task(task_id=task_id, domain="python", split="eval", prompt=prompt, expected="8", pinned_sha="0" * 40)


class DeclaredRepeatTests(unittest.TestCase):
    def test_a_repeat_of_an_eval_row_with_the_same_prompt_is_accepted(self):
        base = _row("comp:c#e0")
        summary = check_splits([base, dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX)])
        self.assertEqual(summary["eval"], 2)
        self.assertEqual(summary["eval_vs_holdout"], 0)

    def test_a_repeat_with_another_prompt_or_without_an_original_is_refused(self):
        base = _row("comp:c#e0")
        other_prompt = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX, prompt="Return the integer 9.")
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([base, other_prompt])
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([_row("comp:d#e0" + REPEAT_SUFFIX)])

    def test_a_repeat_of_a_repeat_is_refused(self):
        base = _row("comp:c#e0")
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([base, dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX * 2)])

    def test_a_second_row_with_the_same_prompt_that_is_not_a_repeat_is_still_refused(self):
        base = _row("comp:c#e0")
        with self.assertRaisesRegex(ValueError, "duplicate prompts"):
            check_splits([base, dataclasses.replace(base, task_id="comp:c#e1")])

    def test_a_repeat_does_not_hide_an_overlap_with_the_holdout(self):
        base = _row("comp:c#e0")
        repeat = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX)
        with self.assertRaisesRegex(ValueError, "split overlap"):
            check_splits([base, repeat], holdout_tasks=[_row("holdout:x")])

    def test_a_repeat_that_changes_the_prompt_only_in_case_is_refused(self):
        base = _row("comp:c#e0", prompt="Return the integer 8.")
        folded = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX, prompt="return the integer 8.")
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([base, folded])

    def test_a_repeat_that_changes_the_expected_answer_is_refused(self):
        base = _row("comp:c#e0")
        other = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX, expected="9")
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([base, other])

    def test_a_repeat_that_changes_its_dependencies_is_refused(self):
        base = dataclasses.replace(_row("comp:c#e0"), deps=(("phase4-python-suite", "s100/fold_s1"),))
        other = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX,
                                    deps=(("phase4-python-suite", "s100/twice_s1"),))
        with self.assertRaisesRegex(ValueError, "does not repeat"):
            check_splits([base, other])

    def test_a_repeat_listed_twice_is_refused_by_its_duplicate_id(self):
        base = _row("comp:c#e0")
        repeat = dataclasses.replace(base, task_id="comp:c#e0" + REPEAT_SUFFIX)
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            check_splits([base, repeat, repeat])

    def test_two_rows_with_one_task_id_are_refused(self):
        base = _row("comp:c#e0")
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            check_splits([base, dataclasses.replace(base, prompt="Return the integer 9.")])


if __name__ == "__main__":
    unittest.main()
