"""Offline fixtures for the skill-keyed verified dependency store (Lane 4C, vbm_reuse).

    python3 -B -m unittest frontier_h2h.test_dep_store -v      (from experiments/05_live_api_and_lean_builds)
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import dep_store
from frontier_h2h.dep_store import DependencyStore, Skill, admit_code, injection, load_skills, static_problem

# A synthetic train skill: fold(x) = 3x + 1, with three train examples.
FOLD = Skill(skill_id="s100/fold_s1", name="fold_s1", stage=6, retracted_at=None, train=((1, 4), (2, 7), (5, 16)))
CORRECT = "def fold_s1(x: int) -> int:\n    return x * 3 + 1\n"


class AdmissionTests(unittest.TestCase):
    def test_a_block_that_passes_every_train_example_is_admitted_and_served(self):
        store = DependencyStore()
        verdict = store.admit(FOLD, CORRECT)
        self.assertTrue(verdict.admitted, verdict.reason)
        self.assertEqual((verdict.passed, verdict.total), (3, 3))
        block = store.block(FOLD.skill_id, FOLD.name, eval_stage=6)
        self.assertIsNotNone(block)
        self.assertEqual(block.code, CORRECT)  # the exact text, not a rewrite of it

    def test_a_block_failing_a_train_example_is_refused_and_never_served(self):
        store = DependencyStore()
        verdict = store.admit(FOLD, "def fold_s1(x: int) -> int:\n    return x * 3\n")
        self.assertFalse(verdict.admitted)
        self.assertEqual(verdict.reason, "passed 0 of 3 train examples")
        self.assertIsNone(store.block(FOLD.skill_id, FOLD.name, eval_stage=6))
        self.assertEqual(store.snapshot(), [])

    def test_a_block_that_raises_counts_as_failed_not_as_a_crash(self):
        verdict = admit_code(FOLD, "def fold_s1(x: int) -> int:\n    raise ValueError('no')\n")
        self.assertFalse(verdict.admitted)
        self.assertEqual(verdict.reason, "passed 0 of 3 train examples")

    def test_a_block_that_prints_does_not_spoil_its_verdict(self):
        code = "def fold_s1(x: int) -> int:\n    print('noise')\n    return x * 3 + 1\n"
        self.assertTrue(admit_code(FOLD, code).admitted)

    def test_a_block_that_hangs_is_refused_at_the_timeout(self):
        verdict = admit_code(FOLD, "def fold_s1(x: int) -> int:\n    while True:\n        pass\n", timeout_s=1.0)
        self.assertFalse(verdict.admitted)
        self.assertTrue(verdict.reason.startswith("timed out"), verdict.reason)

    def test_the_block_must_define_the_skill_function(self):
        verdict = admit_code(FOLD, "def other(x: int) -> int:\n    return x * 3 + 1\n")
        self.assertFalse(verdict.admitted)
        self.assertEqual(verdict.reason, "does not define fold_s1")

    def test_a_skill_without_train_examples_is_never_admitted(self):
        empty = Skill(skill_id="s100/fold_s1", name="fold_s1", stage=6, retracted_at=None, train=())
        verdict = admit_code(empty, CORRECT)  # zero of zero would otherwise pass
        self.assertFalse(verdict.admitted)
        self.assertEqual(verdict.reason, "no train examples")

    def test_the_static_checks_refuse_unlisted_imports_forbidden_names_and_top_level_statements(self):
        cases = {
            "import os\ndef fold_s1(x):\n    return x": "imports os, which is not an allowed module",
            "from os import path\ndef fold_s1(x):\n    return x": "imports os, which is not an allowed module",
            "import os.path\ndef fold_s1(x):\n    return x": "imports os.path, which is not an allowed module",
            "from . import sibling\ndef fold_s1(x):\n    return x": "imports ., which is not an allowed module",
            "def fold_s1(x):\n    return open('f')": "uses open",
            "def fold_s1(x):\n    return x.__class__": "uses the attribute __class__",
            "print(1)\ndef fold_s1(x):\n    return x": "top-level Expr is not allowed",
            "if True:\n    pass\ndef fold_s1(x):\n    return x": "top-level If is not allowed",
        }
        for code, reason in cases.items():
            with self.subTest(code=code):
                self.assertEqual(static_problem(code, "fold_s1"), reason)
        self.assertTrue(static_problem("def fold_s1(x:\n    return x", "fold_s1").startswith("syntax error"))

    def test_the_static_checks_refuse_top_level_values_and_signatures_that_run_code(self):
        cases = {
            "X = print(1)\ndef fold_s1(x):\n    return x": "a top-level assignment is not a plain literal",
            "import re\nPAT = re.compile('a')\ndef fold_s1(x):\n    return x":
                "a top-level assignment is not a plain literal",
            "TABLE: dict[str, int] = dict(a=1)\ndef fold_s1(x):\n    return x":
                "a top-level annotated assignment is not a plain literal",
            "def fold_s1(x, y=len('ab')):\n    return x": "a default or annotation runs code",
            "def fold_s1(x: len('ab')):\n    return x": "a default or annotation runs code",
            "def fold_s1(x) -> len('ab'):\n    return x": "a default or annotation runs code",
            "import functools\n@functools.lru_cache\ndef fold_s1(x):\n    return x": "a decorator runs code",
        }
        for code, reason in cases.items():
            with self.subTest(code=code):
                self.assertEqual(static_problem(code, "fold_s1"), reason)

    def test_allowed_imports_literal_constants_and_lambda_defaults_pass_the_static_checks(self):
        code = (
            '"""Fold."""\n'
            "from __future__ import annotations\n"
            "import re\n"
            "from math import floor\n"
            "TABLE: dict[str, int] = {'a': 1}\n"
            "K = 3\n"
            "def fold_s1(x: int, key=lambda v: len(v)) -> int:\n"
            "    return floor(x * K + 1) + len(re.findall('a', ''))\n"
        )
        self.assertIsNone(static_problem(code, "fold_s1"))

    def test_a_block_that_imports_an_allowed_module_is_admitted_when_it_passes(self):
        code = "import math\n\ndef fold_s1(x: int) -> int:\n    return math.floor(x * 3 + 1)\n"
        self.assertTrue(admit_code(FOLD, code).admitted)


class IsolationTests(unittest.TestCase):
    def test_the_block_runs_in_a_python_dash_I_subprocess_with_a_minimal_environment(self):
        with mock.patch.object(dep_store.subprocess, "run", wraps=dep_store.subprocess.run) as run:
            self.assertTrue(admit_code(FOLD, CORRECT).admitted)
        command = run.call_args.args[0]
        self.assertEqual(command[1], "-I")
        self.assertEqual(set(run.call_args.kwargs["env"]), {"PATH"})


class ServingTests(unittest.TestCase):
    def test_a_block_is_served_only_from_its_introduction_until_its_retraction(self):
        retracted = Skill(skill_id="s100/fold_s1", name="fold_s1", stage=6, retracted_at=9, train=FOLD.train)
        store = DependencyStore()
        self.assertTrue(store.admit(retracted, CORRECT).admitted)
        self.assertIsNone(store.block(retracted.skill_id, retracted.name, eval_stage=5))  # not yet introduced
        self.assertIsNotNone(store.block(retracted.skill_id, retracted.name, eval_stage=6))
        self.assertIsNotNone(store.block(retracted.skill_id, retracted.name, eval_stage=8))
        self.assertIsNone(store.block(retracted.skill_id, retracted.name, eval_stage=9))  # retracted by then

    def test_the_store_is_keyed_by_skill_and_function_name(self):
        store = DependencyStore()
        store.admit(FOLD, CORRECT)
        self.assertIsNone(store.block(FOLD.skill_id, "fold_other", eval_stage=6))
        self.assertIsNone(store.block("s100/other", FOLD.name, eval_stage=6))

    def test_injection_carries_exactly_the_verified_code_and_nothing_else(self):
        store = DependencyStore()
        store.admit(FOLD, CORRECT)
        block = store.block(FOLD.skill_id, FOLD.name, eval_stage=6)
        header = "VERIFIED DEPENDENCY CODE (each block passed its skill's train examples; use it exactly as written):"
        expected = header + "\n\n# s100/fold_s1\n" + CORRECT.rstrip() + "\n"
        self.assertEqual(injection([block]), expected)  # the header and the verified code, nothing else
        self.assertEqual(injection([]), "")

    def test_the_receipt_snapshot_records_each_admitted_block_by_its_hash(self):
        store = DependencyStore()
        store.admit(FOLD, CORRECT)
        [entry] = store.snapshot()
        self.assertEqual(entry["skill_id"], FOLD.skill_id)
        self.assertEqual(len(entry["code_sha256"]), 64)
        self.assertEqual(entry["train_passed"], 3)


class PackTests(unittest.TestCase):
    ROW = {"skill_id": "s100/fold_s1", "name": "fold_s1", "stage": 6, "retracted_at": None, "role": "train",
           "train": [[1, 4], [2, 7]], "signature": "def fold_s1(x: int) -> int", "prompt": "Write fold_s1.",
           "supersedes": None, "version": 1}

    def _pack(self, *rows: dict) -> Path:
        path = Path(self.tmp.name) / "pack.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_load_skills_reads_train_skills_as_argument_and_return_pairs(self):
        skills = load_skills(self._pack(self.ROW))
        self.assertEqual(skills["s100/fold_s1"],
                         Skill("s100/fold_s1", "fold_s1", 6, None, ((1, 4), (2, 7)), "Write fold_s1."))

    def test_load_skills_refuses_a_non_train_role_and_a_repeated_skill(self):
        with self.assertRaises(ValueError):
            load_skills(self._pack(dict(self.ROW, role="eval")))
        with self.assertRaises(ValueError):
            load_skills(self._pack(self.ROW, self.ROW))


if __name__ == "__main__":
    unittest.main()
