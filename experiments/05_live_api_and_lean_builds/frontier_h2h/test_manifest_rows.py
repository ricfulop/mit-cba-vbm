"""Offline tests for manifest rows with Lean metadata (formal-papers-2026 4C rows).

    python3 -m unittest frontier_h2h.test_manifest_rows -v

The real-file test runs only when LEAN_4C_MANIFEST names the 4C JSONL.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

from frontier_h2h import run_h2h
from frontier_h2h.manifest import LEAN_EXTRA_KEYS, Task, check_splits, dump_jsonl, load_jsonl, strict_holdout

REPO = "google-deepmind/formal-papers-2026"
PATH = "arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"
PINNED = "74af66e0efa81b88015ad1a417c9749fe05e2636"


def _lean_row(task_id: str = "lean26:5e76401d7c3f", split: str = "eval") -> dict:
    return {
        "task_id": task_id, "domain": "lean4", "split": split,
        "prompt": f"File `{PATH}` (Lean 4, Mathlib):\n```lean\n-- statement elided\n```",
        "expected": None, "pinned_sha": PINNED, "deps": [[REPO, PATH]], "synthetic": False,
        "file": PATH, "name": "hermitianSubalgebra_basicRealPolySubalg", "span": [20912, 21172],
        "file_sha256": "d66a151a4df0813cc7bb9e07374b8fd0c39331661f26be04428aa89ea8dd96c5",
        "statement_sha256": "ef623af02e80f157fb054d190f440cdca55c4558d2e89cb8523d3d7c0fc8b5ae",
    }


class LeanRowTest(unittest.TestCase):
    def test_lean_metadata_is_kept_on_the_task(self):
        t = Task.from_dict(_lean_row())
        self.assertEqual((t.domain, t.split, t.expected, t.synthetic), ("lean4", "eval", None, False))
        self.assertEqual(t.deps, ((REPO, PATH),))
        self.assertEqual(set(t.extra), set(LEAN_EXTRA_KEYS))
        self.assertEqual(t.extra["name"], "hermitianSubalgebra_basicRealPolySubalg")
        self.assertEqual(t.extra["span"], [20912, 21172])

    def test_to_dict_gives_back_the_original_row(self):
        row = _lean_row()
        self.assertEqual(Task.from_dict(row).to_dict(), row)

    def test_dump_and_load_keep_the_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.jsonl"
            dump_jsonl([Task.from_dict(_lean_row())], path)
            (t,) = load_jsonl(path)
        self.assertEqual(t.extra["file"], PATH)
        self.assertEqual(t.deps, ((REPO, PATH),))

    def test_unknown_key_is_still_refused(self):
        # A typo must not quietly default a row to real evidence.
        row = _lean_row()
        row["syntetic"] = True
        with self.assertRaises(TypeError):
            Task.from_dict(row)

    def test_extra_outside_the_allowlist_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown extra keys"):
            Task(task_id="x", domain="lean4", split="eval", prompt="p", expected=None,
                 pinned_sha=PINNED, extra={"notes": "free text"})


class LiveRunPreflightTest(unittest.TestCase):
    def test_live_run_stops_before_any_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "lean.jsonl"
            dump_jsonl([Task.from_dict(_lean_row())], manifest)
            out = Path(tmp) / "out"
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                run_h2h.main(["--manifest", str(manifest), "--out", str(out), "--run-id", "t",
                              "--arms", "plain_rag", "--live", "--gigalean-root", tmp])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("live run:", err.getvalue())
            self.assertFalse((out / "t").exists())  # refused before the run directory is created


class DryRunPlumbingTest(unittest.TestCase):
    def test_dry_run_scores_python_and_leaves_lean_unscored(self):
        py = Task(task_id="a-py", domain="python", split="eval", prompt="Return 2 + 2 as text.",
                  expected="4", pinned_sha="synthetic")
        rows = [Task.from_dict(_lean_row("lean-1")),
                Task.from_dict(dict(_lean_row("lean-2"), prompt="a second statement")),
                py,
                Task.from_dict(dict(_lean_row("lean-h", split="holdout"), prompt="a held-out statement"))]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "mixed.jsonl"
            dump_jsonl(rows, manifest)
            out = Path(tmp) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                code = run_h2h.main(["--manifest", str(manifest), "--out", str(out), "--run-id", "t",
                                     "--models", "claude-opus-5-5", "--arms", "plain_rag,vbm_gigalean"])
            results = [json.loads(line) for line in (out / "t" / "results.jsonl").read_text().splitlines()]
            summary = json.loads((out / "t" / "summary.json").read_text())
        self.assertEqual(code, 0)
        self.assertEqual(len(results), 3 * 2)  # three eval tasks, two arms; the holdout task is not run
        lean = [r for r in results if r["domain"] == "lean4"]
        self.assertTrue(all(r["checked"] is False and r["solved"] is None and not r["admitted"] for r in lean))
        self.assertEqual(summary["unchecked_domains"], ["lean4"])
        for group in summary["groups"]:
            self.assertEqual((group["n"], group["checked"], group["unchecked"]), (3, 1, 2))
            self.assertIn(group["solve_rate"], (0.0, 1.0))
        self.assertEqual(summary["split_check"]["holdout"], 1)
        self.assertEqual((summary["split_check"]["holdout_strict"], summary["split_check"]["holdout_strict_excluded"]),
                         (1, 0))  # a holdout row with no Lean file path is kept by the strict subset


class TaskIdIntakeTest(unittest.TestCase):
    """A manifest with a blank or duplicate task_id is refused whole, before any model call."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _write(self, rows: list[dict]) -> Path:
        path = self.tmp / "m.jsonl"
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
        return path

    def test_a_duplicate_task_id_refuses_the_whole_file(self):
        path = self._write([_lean_row("lean26:same"), dict(_lean_row("lean26:same"), prompt="another statement")])
        with self.assertRaisesRegex(ValueError, "duplicate task_id.*lean26:same"):
            load_jsonl(path)

    def test_a_duplicate_across_splits_is_refused_too(self):
        path = self._write([_lean_row("lean26:same", "eval"),
                            dict(_lean_row("lean26:same", "holdout"), prompt="held out")])
        with self.assertRaisesRegex(ValueError, "duplicate task_id"):
            load_jsonl(path)

    def test_a_blank_task_id_is_refused(self):
        with self.assertRaisesRegex(ValueError, "without a task_id"):
            load_jsonl(self._write([_lean_row("   ")]))

    def test_a_non_string_task_id_is_refused(self):
        with self.assertRaisesRegex(ValueError, "without a task_id"):
            load_jsonl(self._write([dict(_lean_row(), task_id=7)]))

    def test_distinct_task_ids_load(self):
        path = self._write([_lean_row("lean26:a"), dict(_lean_row("lean26:b"), prompt="second statement")])
        self.assertEqual([t.task_id for t in load_jsonl(path)], ["lean26:a", "lean26:b"])

    def test_the_cli_refuses_a_duplicate_manifest_before_any_model_call(self):
        path = self._write([_lean_row("lean26:same"), dict(_lean_row("lean26:same"), prompt="another statement")])
        out = self.tmp / "out"
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            run_h2h.main(["--manifest", str(path), "--out", str(out), "--run-id", "t", "--arms", "plain_rag"])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("manifest refused", err.getvalue())
        self.assertFalse((out / "t").exists())  # refused before the run directory is created


def _python(task_id: str, split: str, prompt: str, expected: str) -> Task:
    return Task(task_id=task_id, domain="python", split=split, prompt=prompt, expected=expected, pinned_sha="synthetic")


class CalibrationOverlapTest(unittest.TestCase):
    """The CLI checks eval against calibration rows as well as holdout, before any model call."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _argv(self, rows: list[Task]) -> tuple[list[str], Path]:
        manifest = self.tmp / "m.jsonl"
        dump_jsonl(rows, manifest)
        out = self.tmp / "out"
        argv = ["--manifest", str(manifest), "--out", str(out), "--run-id", "t",
                "--models", "claude-opus-5-5", "--arms", "plain_rag"]
        return argv, out

    def test_a_calibration_row_with_an_eval_prompt_is_refused_before_any_call(self):
        argv, out = self._argv([_python("py-e", "eval", "Return 2 + 2 as text.", "4"),
                                _python("py-c", "calibration", "Return 2 + 2 as text.", "4")])
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            run_h2h.main(argv)
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("split check refused", err.getvalue())
        self.assertIn("'eval_vs_calibration': 1", err.getvalue())
        self.assertFalse((out / "t").exists())  # refused before the run directory is created

    def test_a_distinct_calibration_row_is_counted_and_never_run(self):
        argv, out = self._argv([_python("py-e", "eval", "Return 2 + 2 as text.", "4"),
                                _python("py-c", "calibration", "Return 3 + 3 as text.", "6")])
        with contextlib.redirect_stdout(io.StringIO()):
            code = run_h2h.main(argv)
        results = [json.loads(line) for line in (out / "t" / "results.jsonl").read_text().splitlines()]
        split_check = json.loads((out / "t" / "summary.json").read_text())["split_check"]
        self.assertEqual(code, 0)
        self.assertEqual(len(results), 1)  # the eval task only: the calibration row is never run
        self.assertEqual((split_check["calibration"], split_check["eval_vs_calibration"]), (1, 0))


@unittest.skipUnless(os.environ.get("LEAN_4C_MANIFEST"), "set LEAN_4C_MANIFEST to the 4C JSONL")
class RealLeanManifestTest(unittest.TestCase):
    def test_the_4c_file_loads_through_the_runner(self):
        path = Path(os.environ["LEAN_4C_MANIFEST"])
        rows = load_jsonl(path)
        eval_tasks, holdout, calibration = run_h2h.load_tasks(argparse.Namespace(manifest=path, limit=None))
        # The 4C export is 576 rows: 454 eval, 2 calibration, 120 holdout. Checking the totals and the frozen holdout,
        # not each split, keeps this valid when the export is regenerated and only the eval/calibration mix moves.
        self.assertEqual(len(rows), 576)
        self.assertEqual(len(rows), len(eval_tasks) + len(holdout) + len(calibration))
        self.assertEqual(len(holdout), 120)
        self.assertEqual(len(eval_tasks) + len(calibration), 456)
        summary = check_splits(eval_tasks, holdout_tasks=holdout, calibration_tasks=calibration)
        self.assertEqual((summary["eval_vs_holdout"], summary["eval_vs_calibration"]), (0, 0))
        self.assertTrue(all(t.domain == "lean4" and t.extra["file"] for t in rows))
        # The frozen 120 less arxiv/2607.00040's 12 rows: the paper-level strict sensitivity.
        self.assertEqual(len(strict_holdout(holdout)), 108)


class StrictHoldoutTest(unittest.TestCase):
    """The paper-level strict subset leaves out arxiv/2607.00040 and nothing else."""

    def test_only_that_paper_is_dropped(self):
        def row(task_id: str, file: str | None) -> Task:
            return Task(task_id=task_id, domain="lean4", split="holdout", prompt=f"statement {task_id}",
                        expected=None, pinned_sha=PINNED, extra={"file": file} if file else {})

        held = [row("a", "arxiv/2607.00040/Papers/arxiv_2607_00040/MonteCarlo.lean"),
                row("b", "arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"),
                row("c", None),
                row("d", "arxiv/2607.000401/Papers/x.lean")]  # a neighbouring paper id is not the excluded paper
        self.assertEqual([t.task_id for t in strict_holdout(held)], ["b", "c", "d"])


if __name__ == "__main__":
    unittest.main()
