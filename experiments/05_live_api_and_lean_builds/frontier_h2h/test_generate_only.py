"""Offline tests for --generate-only: refusals before any task is loaded, and the record a grader reads later.

    python3 -m unittest frontier_h2h.test_generate_only -v
"""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest

from frontier_h2h import run_h2h
from frontier_h2h.manifest import Task

REPO = "google-deepmind/formal-papers-2026"
PATH = "arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"
PINNED = "74af66e0efa81b88015ad1a417c9749fe05e2636"


def _lean_row() -> dict:
    return {
        "task_id": "lean26:5e76401d7c3f", "domain": "lean4", "split": "eval",
        "prompt": f"File `{PATH}` (Lean 4, Mathlib):\n```lean\n-- statement elided\n```",
        "expected": None, "pinned_sha": PINNED, "deps": [[REPO, PATH]], "synthetic": False,
        "file": PATH, "name": "hermitianSubalgebra_basicRealPolySubalg", "span": [20912, 21172],
        "file_sha256": "d66a151a4df0813cc7bb9e07374b8fd0c39331661f26be04428aa89ea8dd96c5",
        "statement_sha256": "ef623af02e80f157fb054d190f440cdca55c4558d2e89cb8523d3d7c0fc8b5ae",
    }


class GenerateOnlyRefusalTests(unittest.TestCase):
    def _refused(self, argv: list[str]) -> str:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
            run_h2h.main(argv)
        self.assertEqual(ctx.exception.code, 2)
        return err.getvalue()

    def test_generate_only_needs_live(self):
        with tempfile.TemporaryDirectory() as out:
            msg = self._refused(["--generate-only", "--run-id", "g", "--out", out])
        self.assertIn("--generate-only needs --live", msg)

    def test_generate_only_is_exclusive_with_lean_side(self):
        # The live checks that come first only test that a path was given, so nothing here is read from disk.
        with tempfile.TemporaryDirectory() as out:
            msg = self._refused([
                "--generate-only", "--live", "--manifest", "unread.jsonl", "--gigalean-root", "unread",
                "--lean-side-dir", "unread", "--formal-papers-root", "unread", "--lean-work", "unread",
                "--run-id", "g", "--out", out,
            ])
        self.assertIn("are exclusive: LeanSide grades what it is given", msg)


class GenerationRecordTests(unittest.TestCase):
    def test_the_record_is_unchecked_and_keeps_the_manifest_row(self):
        task = Task.from_dict(_lean_row())
        row = {
            "arm": "plain_rag", "model": "claude-opus-5-5", "task_id": task.task_id,
            "answer": "theorem t : True := trivial", "stop_reason": "final", "protocol_error": False,
            "checked": False, "retrieval_refused": False,
        }
        rec = run_h2h.generated_record(row, task)
        self.assertFalse(rec["checked"])
        self.assertEqual(rec["answer"], "theorem t : True := trivial")
        self.assertEqual(Task.from_dict(dict(rec["manifest_row"])), task)

    def test_a_row_that_never_answered_still_records(self):
        task = Task.from_dict(_lean_row())
        row = {
            "arm": "plain_agent", "model": "claude-opus-5-5", "task_id": task.task_id,
            "stop_reason": "max_turns", "protocol_error": False, "checked": False,
        }
        rec = run_h2h.generated_record(row, task)
        self.assertIsNone(rec["answer"])
        self.assertEqual(rec["stop_reason"], "max_turns")


if __name__ == "__main__":
    unittest.main()
