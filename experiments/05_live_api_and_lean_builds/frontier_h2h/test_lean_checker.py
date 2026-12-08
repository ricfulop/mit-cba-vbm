"""Offline tests for the Lean checker wiring (lean_checker.py and Checker(lean=...)).

    python3 -m unittest frontier_h2h.test_lean_checker -v

LEAN_SIDE_DIR (experiments/07_phase4 at 05b7041) adds the real import of LeanSide. Adding
LEAN_FORMAL_PAPERS_ROOT (a formal-papers checkout at the pinned SHA) and LEAN_4C_MANIFEST checks
every 4C Lean row against that checkout. Nothing here builds Lean.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h.adapters import DryRunAdapter
from frontier_h2h.arms import Budget, Checker, DryTools, run_task
from frontier_h2h.lean_checker import LeanChecker, LeanRowError, lean_task, load_side, paper_of, verify_rows
from frontier_h2h.manifest import Task, load_jsonl

PINNED = "74af66e0efa81b88015ad1a417c9749fe05e2636"
PAPER = "arxiv/2608.00001"
FILE = f"{PAPER}/Papers/P/Main.lean"
SOURCE = "import Mathlib\n\ntheorem foo_bar (n : Nat) : n + 0 = n := by\n  simp\n"
STATEMENT = "theorem foo_bar (n : Nat) : n + 0 = n"


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _statement_hash(statement: str, name: str) -> str:
    return _h(re.sub(r"\s+", " ", statement.split(name, 1)[-1]).strip())


# stage0's two helpers, for fixture files that have no comments. RealSideTest uses the real module.
S0 = types.SimpleNamespace(h=_h, strip_comments=lambda src: src)


class FakeSide:
    """Quacks like a LeanSide whose build has finished. check() records its input and returns a fixed verdict."""

    def __init__(self, repo: Path, *, built: dict | None = None, error: str | None = None,
                 lake: Path | None = Path("/fake/lake"), alive: bool = False, verdict: bool = True) -> None:
        self.repo = repo
        self.built = {PAPER: True} if built is None else built
        self.error = error
        self.lake = lake
        self._alive = alive
        self._verdict = verdict
        self.calls: list[tuple[dict, str]] = []

    def is_alive(self) -> bool:
        return self._alive

    def check(self, task: dict, proof: str) -> dict:
        self.calls.append((task, proof))
        return {"pass": self._verdict, "rc": 0 if self._verdict else 1, "errors": 0, "axioms": [], "seconds": 0.0}


class _Repo(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "formal-papers"
        (self.repo / PAPER).mkdir(parents=True)
        (self.repo / PAPER / "lakefile.toml").write_text('name = "paper"\n', encoding="utf-8")
        (self.repo / FILE).parent.mkdir(parents=True)
        (self.repo / FILE).write_text(SOURCE, encoding="utf-8")

    def row(self, drop: tuple[str, ...] = (), **overrides) -> Task:
        start = SOURCE.index("theorem")
        data = {
            "task_id": "lean26:foo", "domain": "lean4", "split": "eval", "prompt": f"File `{FILE}`: write the tactic proof.",
            "expected": None, "pinned_sha": PINNED, "deps": [["google-deepmind/formal-papers-2026", FILE]],
            "synthetic": False, "file": FILE, "name": "foo_bar", "span": [start, len(SOURCE.rstrip())],
            "file_sha256": _h(SOURCE), "statement_sha256": _statement_hash(STATEMENT, "foo_bar"),
        }
        data.update(overrides)
        for key in drop:
            data.pop(key)
        return Task.from_dict(data)


class LeanTaskTest(_Repo):
    def test_the_task_dict_is_the_one_lean_side_takes(self):
        start = SOURCE.index("theorem")
        self.assertEqual(lean_task(self.row(), self.repo, S0), {
            "task_id": "lean26:foo", "file": FILE, "name": "foo_bar", "span": [start, len(SOURCE.rstrip())],
            "statement": STATEMENT, "paper": PAPER})

    def test_a_row_missing_a_needed_key_is_refused(self):
        with self.assertRaisesRegex(LeanRowError, r"no \['span'\]"):
            lean_task(self.row(drop=("span",)), self.repo, S0)

    def test_a_file_that_no_longer_matches_is_refused(self):
        (self.repo / FILE).write_text(SOURCE.replace("simp", "rfl"), encoding="utf-8")
        with self.assertRaisesRegex(LeanRowError, "file differs"):
            lean_task(self.row(), self.repo, S0)

    def test_a_statement_that_no_longer_matches_is_refused(self):
        wrong = _statement_hash("theorem other_name (n : Nat) : n = n", "foo_bar")
        with self.assertRaisesRegex(LeanRowError, "statement differs"):
            lean_task(self.row(statement_sha256=wrong), self.repo, S0)

    def test_a_paper_without_a_lakefile_is_refused(self):
        (self.repo / PAPER / "lakefile.toml").unlink()
        with self.assertRaisesRegex(LeanRowError, "no lakefile.toml"):
            lean_task(self.row(), self.repo, S0)

    def test_the_paper_is_the_first_two_path_levels(self):
        self.assertEqual(paper_of("arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"),
                         "arxiv/2608.00188")
        for bad in ("Main.lean", "x/Main.lean", "../x/y/Main.lean", "/x/y/Main.lean"):
            with self.subTest(file=bad), self.assertRaises(LeanRowError):
                paper_of(bad)

    def test_verify_rows_counts_lean_rows_and_stops_on_a_mismatch(self):
        py = Task(task_id="py-1", domain="python", split="eval", prompt="Return 4.", expected="4", pinned_sha="synthetic")
        self.assertEqual(verify_rows([self.row(), py], self.repo, S0), 1)
        with self.assertRaises(LeanRowError):
            verify_rows([self.row(), self.row(file_sha256="0" * 64)], self.repo, S0)


class LeanCheckerTest(_Repo):
    def test_a_side_that_is_still_building_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "still building"):
            LeanChecker(FakeSide(self.repo, alive=True), S0)

    def test_a_side_that_failed_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "failed: clone failed"):
            LeanChecker(FakeSide(self.repo, error="clone failed", lake=None), S0)

    def test_a_side_with_no_toolchain_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "no Lean toolchain"):
            LeanChecker(FakeSide(self.repo, lake=None), S0)

    def test_the_rebuilt_task_goes_to_lean_side_and_its_verdict_comes_back(self):
        side = FakeSide(self.repo, verdict=True)
        self.assertTrue(LeanChecker(side, S0).check(self.row(), "simp"))
        task, proof = side.calls[0]
        self.assertEqual((task["statement"], task["paper"], proof), (STATEMENT, PAPER, "simp"))
        self.assertFalse(LeanChecker(FakeSide(self.repo, verdict=False), S0).check(self.row(), "rfl"))

    def test_a_paper_that_did_not_build_is_refused_before_lean_runs(self):
        side = FakeSide(self.repo, built={})
        with self.assertRaisesRegex(LeanRowError, "did not build"):
            LeanChecker(side, S0).check(self.row(), "simp")
        self.assertEqual(side.calls, [])

    def test_a_row_that_does_not_match_is_refused_before_lean_runs(self):
        side = FakeSide(self.repo)
        with self.assertRaises(LeanRowError):
            LeanChecker(side, S0).check(self.row(file_sha256="0" * 64), "simp")
        self.assertEqual(side.calls, [])


class CheckerWiringTest(_Repo):
    def test_without_a_lean_checker_lean_stays_unscored(self):
        checker = Checker()
        self.assertTrue(checker.supports("python"))
        self.assertFalse(checker.supports("lean4"))
        with self.assertRaises(NotImplementedError):
            checker.check(self.row(), "simp")

    def test_with_a_lean_checker_lean_is_scored_and_python_still_is(self):
        checker = Checker(lean=LeanChecker(FakeSide(self.repo, verdict=True), S0))
        self.assertTrue(checker.supports("lean4"))
        self.assertTrue(checker.check(self.row(), "simp"))
        py = Task(task_id="py-1", domain="python", split="eval", prompt="Return 4.", expected="4", pinned_sha="synthetic")
        self.assertTrue(checker.check(py, " 4 "))

    def test_run_task_marks_a_lean_row_checked_and_solved_through_lean_side(self):
        row, side = self.row(), FakeSide(self.repo, verdict=True)
        result = run_task("plain_rag", row, DryRunAdapter("claude-opus-5-5", {row.key: "simp"}),
                          budget=Budget(5.0), checker=Checker(lean=LeanChecker(side, S0)), tools=DryTools())
        self.assertEqual((result["checked"], result["solved"]), (True, True))
        self.assertEqual(side.calls[0][1], "simp")

    def test_run_task_leaves_a_lean_row_unscored_without_a_lean_checker(self):
        row = self.row()
        result = run_task("plain_rag", row, DryRunAdapter("claude-opus-5-5", {row.key: "simp"}),
                          budget=Budget(5.0), checker=Checker(), tools=DryTools())
        self.assertEqual((result["checked"], result["solved"]), (False, None))


class LoadSideTest(unittest.TestCase):
    def test_a_directory_without_lean_calibrate_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            load_side(tmp)


FAKE_STAGE0 = '''
import hashlib

PAPERS_SHA = "__SHA__"


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def strip_comments(src):
    return src
'''

FAKE_LEAN_SIDE = '''
import pathlib

CONSTRUCTED = []


class LeanSide:
    """Records its construction. start() either finishes at once, or fails the way LeanSide.run() reports failure."""

    def __init__(self, root, papers):
        CONSTRUCTED.append((str(root), list(papers)))
        self.repo = pathlib.Path("__REPO__")
        self.built = {p: True for p in papers}
        self.error = None
        self.lake = pathlib.Path("/fake/lake")

    def start(self):
        if __FAIL__:
            self.error = "clone failed"
            self.lake = None

    def join(self):
        pass

    def is_alive(self):
        return False

    def check(self, task, proof):
        return {"pass": True}
'''


class LiveWiringTest(_Repo):
    """The CLI's Lean flags and the live path. Each test writes a fake 07_phase4 directory, so no LeanSide is built."""

    def setUp(self) -> None:
        super().setUp()
        # load_side imports two modules by name and adds their directory to sys.path: undo both after each test.
        for patch in (mock.patch.object(sys, "path", list(sys.path)), mock.patch.dict(sys.modules)):
            patch.start()
            self.addCleanup(patch.stop)

    def side_dir(self, *, fail: bool = False, sha: str = PINNED) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "stage0_lean_curriculum.py").write_text(FAKE_STAGE0.replace("__SHA__", sha), encoding="utf-8")
        side = FAKE_LEAN_SIDE.replace("__REPO__", str(self.repo)).replace("__FAIL__", str(fail))
        (root / "lean_calibrate.py").write_text(side, encoding="utf-8")
        return root

    def args(self, side: Path | None, *, live: bool = True) -> argparse.Namespace:
        return argparse.Namespace(live=live, lean_side_dir=side, formal_papers_root=self.repo,
                                  lean_work=Path("/unused/lean-work"), out=Path("/unused"), run_id="t")

    @staticmethod
    def constructed() -> list:
        return sys.modules["lean_calibrate"].CONSTRUCTED

    def test_a_live_run_with_lean_rows_builds_one_side_and_scores_through_it(self):
        checker = run_h2h.make_checker(self.args(self.side_dir()), [self.row()])
        self.assertTrue(checker.supports("lean4"))
        self.assertEqual(self.constructed(), [("/unused/lean-work", [PAPER])])
        self.assertTrue(checker.check(self.row(), "simp"))

    def test_a_row_pinned_to_another_sha_is_refused_before_any_side_is_built(self):
        with self.assertRaisesRegex(LeanRowError, "pinned to"):
            run_h2h.make_checker(self.args(self.side_dir()), [self.row(pinned_sha="1" * 40)])
        self.assertEqual(self.constructed(), [])

    def test_a_row_that_does_not_match_the_checkout_is_refused_before_any_side_is_built(self):
        with self.assertRaises(LeanRowError):
            run_h2h.make_checker(self.args(self.side_dir()), [self.row(file_sha256="0" * 64)])
        self.assertEqual(self.constructed(), [])

    def test_a_side_that_fails_to_build_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "LeanSide failed: clone failed"):
            run_h2h.make_checker(self.args(self.side_dir(fail=True)), [self.row()])

    def test_a_dry_run_loads_and_builds_nothing(self):
        checker = run_h2h.make_checker(self.args(self.side_dir(), live=False), [self.row()])
        self.assertFalse(checker.supports("lean4"))
        self.assertNotIn("lean_calibrate", sys.modules)

    def test_a_live_run_without_lean_rows_builds_nothing(self):
        py = Task(task_id="py-1", domain="python", split="eval", prompt="Return 4.", expected="4", pinned_sha="synthetic")
        checker = run_h2h.make_checker(self.args(self.side_dir()), [py])
        self.assertTrue(checker.supports("python"))
        self.assertNotIn("lean_calibrate", sys.modules)

    def test_the_cli_refuses_a_side_in_a_dry_run(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            run_h2h.main(["--lean-side-dir", str(self.side_dir()), "--formal-papers-root", str(self.repo),
                          "--lean-work", "/unused"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("needs --live", err.getvalue())

    def test_the_cli_needs_the_checkout_and_the_work_directory_with_a_side(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            run_h2h.main(["--live", "--manifest", "/unused.jsonl", "--gigalean-root", "/unused",
                          "--lean-side-dir", str(self.side_dir())])
        self.assertIn("needs --formal-papers-root and --lean-work", err.getvalue())

    def test_the_cli_refuses_the_checkout_or_work_directory_without_a_side(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            run_h2h.main(["--lean-work", "/unused"])
        self.assertIn("need --lean-side-dir", err.getvalue())


@unittest.skipUnless(os.environ.get("LEAN_SIDE_DIR"), "set LEAN_SIDE_DIR to experiments/07_phase4 at 05b7041")
class RealSideTest(unittest.TestCase):
    def test_the_real_lean_side_is_pinned_and_refuses_until_built(self):
        s0, lean_calibrate = load_side(os.environ["LEAN_SIDE_DIR"])
        self.assertEqual(s0.PAPERS_SHA, PINNED)
        with tempfile.TemporaryDirectory() as tmp:
            side = lean_calibrate.LeanSide(Path(tmp), [PAPER])  # constructed, never started: no build runs
            with self.assertRaisesRegex(RuntimeError, "no Lean toolchain"):
                LeanChecker(side, s0)

    @unittest.skipUnless(os.environ.get("LEAN_FORMAL_PAPERS_ROOT") and os.environ.get("LEAN_4C_MANIFEST"),
                         "set LEAN_FORMAL_PAPERS_ROOT (a checkout at the pinned SHA) and LEAN_4C_MANIFEST")
    def test_every_4c_lean_row_rebuilds_from_the_pinned_checkout(self):
        s0, _ = load_side(os.environ["LEAN_SIDE_DIR"])
        rows = load_jsonl(os.environ["LEAN_4C_MANIFEST"])
        self.assertEqual(verify_rows(rows, os.environ["LEAN_FORMAL_PAPERS_ROOT"], s0), len(rows))


if __name__ == "__main__":
    unittest.main()
