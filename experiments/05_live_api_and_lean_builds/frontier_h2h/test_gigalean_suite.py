"""Offline tests for the Stage 0 suite reader. Run from experiments/05_live_api_and_lean_builds/:

    python3 -m unittest frontier_h2h.test_gigalean_suite -v

Fixture suites are written to a temp directory with the builder's layout and sha256
manifest. The real-suite test runs only when GIGALEAN_SUITE_ROOT names a builder output.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from frontier_h2h import run_h2h
from frontier_h2h.arms import Checker
from frontier_h2h.gigalean_suite import SUITE_REPO, SuiteError, load_suite, main, sample_eval
from frontier_h2h.manifest import check_splits, load_jsonl

PINNED = "423f3d4973f31aac82f408780025cd1cc148026a"
PROMPT_TAIL = "Answer with only the JSON encoding of the return value."


def _skill(name, sig, train, eval_, *, role="train", version=1, retracted_at=None, supersedes=None):
    return {"skill_id": f"s48/{name}", "name": name, "api": "svc", "family": "fixture", "stage": 1,
            "version": version, "params": {}, "src": "", "signature": sig,
            "prompt": f"Write `{sig}` for the internal `svc` service API: fixture. "
                      "Follow svc's documented contract exactly.",
            "train": train, "eval": eval_, "controls_discriminated": 0, "n_controls": 0,
            "natural_eval_pass": 0.0, "role": role, "retracted_at": retracted_at, "supersedes": supersedes}


def _comp(comp_id, kind, inner, outer, sig, eval_, invalidated_at=None):
    return {"comp_id": comp_id, "kind": kind, "tag": "fixture", "inner": inner, "outer": outer,
            "inner_stage": 1, "outer_stage": 1, "gap": 0, "eval_at_stage": 1, "signature": sig,
            "prompt": f"Write `{sig}`: return the composition, composing the `svc` and `svc` contracts "
                      "you were trained on.",
            "eval": eval_, "invalidated_at_stage": invalidated_at}


def _fixture_rows():
    alpha = _skill("alpha", "def alpha(amount: int) -> int", [[1, 10], [2, 20], [3, 30]], [[4, 40], [5, 50]])
    gamma = _skill("gamma", "def gamma(amount: int) -> int", [[1, 2], [2, 4]], [[3, 6]])
    beta_v1 = _skill("beta_v1", "def beta_v1(text: str) -> str", [["ab", "AB"]], [["cd", "CD"]], retracted_at=12)
    beta_v2 = _skill("beta_v2", "def beta_v2(text: str) -> str", [["ab", "Ab"]], [["cd", "Cd"]],
                     version=2, supersedes="s48/beta_v1")
    hold = _skill("hold", "def hold(day: int) -> int", [[1, 2]], [[7, 9], [8, 10]], role="holdout")
    comp_ok = _comp("s48/eval_stage_6/alpha->gamma", "eval_stage_6", "s48/alpha", "s48/gamma",
                    "def gamma__after__alpha(amount: int) -> int", [[4, 80], [5, 100]])
    comp_bad = _comp("s48/eval_stage_6/beta_v1->beta_v2", "eval_stage_6", "s48/beta_v1", "s48/beta_v2",
                     "def beta_v2__after__beta_v1(text: str) -> str", [["x", "X"]], invalidated_at=12)
    ret = {"stage": 12, "retracted": "s48/beta_v1", "replacement": "s48/beta_v2", "family": "fixture",
           "admitted_stage": 1, "v1_agrees_on_v2_eval": 0.0}
    return {"skills": [alpha, beta_v1, beta_v2, gamma], "holdout": [hold],
            "compositions": [comp_ok, comp_bad], "retractions": [ret]}


def _write_suite(root: Path, rows: dict, *, passing: bool = True) -> None:
    base = root / "s48"
    base.mkdir(parents=True)
    files = {}
    for key in ("skills", "holdout", "compositions", "retractions"):
        path = base / f"{key}.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[key]), encoding="utf-8")
        files[f"s48/{key}.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (base / "schedule.json").write_text("{}", encoding="utf-8")
    files["s48/schedule.json"] = hashlib.sha256((base / "schedule.json").read_bytes()).hexdigest()
    manifest = {"gigalean_commit": PINNED, "all_gates_pass": passing, "gates": {"s48": {}}, "files": files}
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


class FixtureSuiteTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "suite"
        _write_suite(self.root, _fixture_rows())
        self.suite = load_suite(self.root)
        self.by_id = {t.task_id: t for t in self.suite.eval_tasks + self.suite.holdout_tasks}

    def tearDown(self):
        self._tmp.cleanup()

    def test_counts_and_exclusions(self):
        c = self.suite.counts
        self.assertEqual(c["skill_eval_tasks"], 4)  # alpha 2, gamma 1, beta_v2 1
        self.assertEqual(c["composition_eval_tasks"], 2)
        self.assertEqual(len(self.suite.eval_tasks), 6)
        self.assertEqual(len(self.suite.holdout_tasks), 2)
        self.assertEqual(c["retracted_skills_excluded"], 1)  # beta_v1
        self.assertEqual(c["invalidated_compositions_excluded"], 1)  # beta_v1 -> beta_v2
        self.assertEqual(c["str_tasks_case_sensitive"], 1)  # the "Cd" answer
        self.assertEqual(c["duplicate_prompts_dropped"], 0)

    def test_ids_splits_and_fields(self):
        ids = [t.task_id for t in self.suite.eval_tasks]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(set(ids), {"skill:s48/alpha#e0", "skill:s48/alpha#e1", "skill:s48/gamma#e0",
                                    "skill:s48/beta_v2#e0", "comp:s48/eval_stage_6/alpha->gamma#e0",
                                    "comp:s48/eval_stage_6/alpha->gamma#e1"})
        self.assertTrue(all(t.split == "eval" for t in self.suite.eval_tasks))
        self.assertTrue(all(t.split == "holdout" for t in self.suite.holdout_tasks))
        for t in self.suite.eval_tasks + self.suite.holdout_tasks:
            self.assertEqual((t.domain, t.synthetic, t.pinned_sha), ("python", False, PINNED))
        check_splits(self.suite.eval_tasks, self.suite.holdout_tasks)  # raises on any overlap

    def test_expected_is_json_of_the_return_value(self):
        self.assertEqual(self.by_id["skill:s48/alpha#e0"].expected, "40")
        self.assertEqual(self.by_id["skill:s48/beta_v2#e0"].expected, '"Cd"')
        self.assertEqual(self.by_id["comp:s48/eval_stage_6/alpha->gamma#e1"].expected, "100")

    def test_skill_prompt_teaches_then_queries(self):
        prompt = self.by_id["skill:s48/alpha#e0"].prompt
        self.assertIn("  amount=1 -> 10\n  amount=2 -> 20\n  amount=3 -> 30", prompt)
        self.assertIn("for amount=4.", prompt)
        self.assertTrue(prompt.endswith(PROMPT_TAIL))

    def test_composition_prompt_carries_both_contracts(self):
        prompt = self.by_id["comp:s48/eval_stage_6/alpha->gamma#e0"].prompt
        self.assertIn("Contract 1: ", prompt)
        self.assertIn("Contract 2: ", prompt)
        self.assertIn("  amount=1 -> 10", prompt)  # inner (alpha) pairs
        self.assertIn("  amount=1 -> 2", prompt)  # outer (gamma) pairs
        self.assertIn("for amount=4.", prompt)

    def test_deps_pin_the_skills_used(self):
        self.assertEqual(self.by_id["skill:s48/beta_v2#e0"].deps, ((SUITE_REPO, "s48/beta_v2"),))
        self.assertEqual(self.by_id["comp:s48/eval_stage_6/alpha->gamma#e0"].deps,
                         ((SUITE_REPO, "s48/alpha"), (SUITE_REPO, "s48/gamma")))

    def test_holdout_task_uses_its_own_skill(self):
        t = self.by_id["holdout:s48/hold#e1"]
        self.assertEqual((t.split, t.expected, t.deps), ("holdout", "10", ((SUITE_REPO, "s48/hold"),)))

    def test_checker_accepts_the_json_answer(self):
        t = self.by_id["skill:s48/alpha#e0"]
        checker = Checker()
        self.assertTrue(checker.check(t, "40"))
        self.assertTrue(checker.check(t, " 40 "))
        self.assertFalse(checker.check(t, "41"))

    def test_checker_is_case_sensitive_on_strings(self):
        # Director ruling (q70): a wrong-case string answer scores wrong.
        t = self.by_id["skill:s48/beta_v2#e0"]
        self.assertTrue(Checker().check(t, '"Cd"'))
        self.assertFalse(Checker().check(t, '"cd"'))
        self.assertFalse(Checker().check(t, '"CD"'))
        self.assertFalse(Checker().check(t, '"Dc"'))

    def test_tampered_file_is_refused(self):
        with (self.root / "s48" / "skills.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaisesRegex(SuiteError, "sha256 mismatch"):
            load_suite(self.root)

    def test_failed_gates_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "suite"
            _write_suite(root, _fixture_rows(), passing=False)
            with self.assertRaisesRegex(SuiteError, "all_gates_pass"):
                load_suite(root)

    def test_identical_repeat_is_dropped_and_counted(self):
        rows = _fixture_rows()
        rows["compositions"].append(_comp("s48/eval_stage_9/alpha->gamma", "eval_stage_9", "s48/alpha",
                                          "s48/gamma", "def gamma__after__alpha(amount: int) -> int",
                                          [[4, 80], [5, 100]]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "suite"
            _write_suite(root, rows)
            suite = load_suite(root)
        self.assertEqual(suite.counts["duplicate_prompts_dropped"], 2)
        self.assertEqual(len(suite.eval_tasks), 6)

    def test_conflicting_repeat_is_refused(self):
        rows = _fixture_rows()
        rows["compositions"].append(_comp("s48/eval_stage_9/alpha->gamma", "eval_stage_9", "s48/alpha",
                                          "s48/gamma", "def gamma__after__alpha(amount: int) -> int",
                                          [[4, 81], [5, 100]]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "suite"
            _write_suite(root, rows)
            with self.assertRaisesRegex(SuiteError, "share a prompt but not an answer"):
                load_suite(root)

    def test_sample_is_seeded_and_ordered(self):
        a = sample_eval(self.suite.eval_tasks, 3, seed=1)
        b = sample_eval(self.suite.eval_tasks, 3, seed=1)
        self.assertEqual([t.task_id for t in a], [t.task_id for t in b])
        self.assertEqual([t.task_id for t in a], sorted(t.task_id for t in a))
        with self.assertRaises(SuiteError):
            sample_eval(self.suite.eval_tasks, 99)

    def test_cli_manifest_loads_in_the_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "manifest.jsonl"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["--root", str(self.root), "--out", str(out), "--sample-eval", "3"]), 0)
            summary = json.loads(buf.getvalue().split(" ", 1)[1])
            self.assertEqual((summary["eval_written"], summary["holdout_written"]), (3, 2))
            self.assertEqual(len(load_jsonl(out)), 5)
            eval_tasks, holdout, _calibration = run_h2h.load_tasks(argparse.Namespace(manifest=out, limit=None))
            self.assertEqual((len(eval_tasks), len(holdout)), (3, 2))


@unittest.skipUnless(os.environ.get("GIGALEAN_SUITE_ROOT"), "set GIGALEAN_SUITE_ROOT to a builder output directory")
class RealSuiteTest(unittest.TestCase):
    """Counts for the pinned 615d6bf suite, both streams, all gates passing (validated 2026-12-07)."""

    def test_builder_output_matches_the_validated_counts(self):
        suite = load_suite(os.environ["GIGALEAN_SUITE_ROOT"])
        c = suite.counts
        self.assertEqual((len(suite.eval_tasks), len(suite.holdout_tasks)), (4344, 192))
        self.assertEqual((c["skill_eval_tasks"], c["composition_eval_tasks"]), (3936, 408))
        self.assertEqual((c["retracted_skills_excluded"], c["invalidated_compositions_excluded"]), (12, 7))
        self.assertEqual(c["str_tasks_case_sensitive"], 904)
        self.assertEqual(c["split_check"]["eval_vs_holdout"], 0)


if __name__ == "__main__":
    unittest.main()
