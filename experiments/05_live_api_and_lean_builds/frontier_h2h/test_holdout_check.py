"""Offline tests for holdout_check, on the fixture suite. Run from experiments/05_live_api_and_lean_builds/:

    python3 -m unittest frontier_h2h.test_holdout_check -v
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from frontier_h2h.gigalean_suite import SuiteError, load_suite
from frontier_h2h.holdout_check import main, verify
from frontier_h2h.manifest import dump_jsonl
from frontier_h2h.test_gigalean_suite import _comp, _fixture_rows, _skill, _write_suite


class HoldoutCheckTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _suite(self, rows: dict) -> tuple[Path, Path]:
        """A fixture suite on disk, and its full task manifest."""
        root = Path(tempfile.mkdtemp(dir=self.dir)) / "suite"
        _write_suite(root, rows)
        suite = load_suite(root)
        manifest = Path(tempfile.mkdtemp(dir=self.dir)) / "manifest.jsonl"
        dump_jsonl(suite.eval_tasks + suite.holdout_tasks, manifest)
        return root, manifest

    def _tool_root(self, files: dict[str, str] | None = None) -> Path:
        tool = Path(tempfile.mkdtemp(dir=self.dir))
        (tool / "README.md").write_text("nothing relevant here\n", encoding="utf-8")
        for name, text in (files or {}).items():
            (tool / name).write_text(text, encoding="utf-8")
        return tool

    @staticmethod
    def _violations(receipt: dict) -> dict:
        return {c["check"]: c["violations"] for c in receipt["checks"]}

    def test_clean_suite_passes_with_every_check_at_zero(self):
        root, manifest = self._suite(_fixture_rows())
        receipt = verify(root, manifest, self._tool_root(), expect_eval=6, expect_holdout=2)
        self.assertEqual(receipt["verdict"], "PASS", receipt["checks"])
        self.assertTrue(all(v == 0 for v in self._violations(receipt).values()))
        self.assertEqual(receipt["counts"]["holdout_skills"], 1)
        self.assertEqual(receipt["tool_files_scanned"], 1)

    def test_a_composition_built_on_a_holdout_skill_fails(self):
        rows = _fixture_rows()
        rows["compositions"].append(_comp("s48/eval_stage_7/hold->gamma", "eval_stage_7", "s48/hold", "s48/gamma",
                                          "def gamma__after__hold(day: int) -> int", [[7, 9]]))
        root, manifest = self._suite(rows)
        receipt = verify(root, manifest, self._tool_root(), expect_eval=7, expect_holdout=2)
        self.assertEqual(receipt["verdict"], "FAIL")
        v = self._violations(receipt)
        self.assertEqual(v["compositions_name_holdout_skill"], 1)
        self.assertEqual(v["eval_deps_name_holdout_skill"], 1)
        self.assertEqual(v["holdout_prompt_text_in_eval_prompt"], 1)  # the composition's prompt carries hold

    def test_holdout_prompt_text_in_an_eval_prompt_fails(self):
        rows = _fixture_rows()
        rows["skills"][3]["prompt"] = rows["holdout"][0]["prompt"]  # gamma's prompt becomes hold's prompt
        root, manifest = self._suite(rows)
        receipt = verify(root, manifest, self._tool_root(), expect_eval=6, expect_holdout=2)
        self.assertEqual(receipt["verdict"], "FAIL")
        # gamma's own query, plus comp_ok's two queries: gamma is comp_ok's outer contract, so its prompt is there too.
        self.assertEqual(self._violations(receipt)["holdout_prompt_text_in_eval_prompt"], 3)

    def test_a_holdout_query_pair_matches_only_the_exact_line(self):
        rows = _fixture_rows()
        # day=7 -> 9 is hold's query (7, 9): an exact hit. day=8 -> 100 only prefixes hold's (8, 10): no hit.
        rows["skills"].append(_skill("delta", "def delta(day: int) -> int", [[7, 9], [8, 100]], [[1, 1]]))
        root, manifest = self._suite(rows)
        receipt = verify(root, manifest, self._tool_root(), expect_eval=7, expect_holdout=2)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertEqual(self._violations(receipt)["holdout_eval_pair_in_eval_prompt"], 1)
        pair = next(c for c in receipt["checks"] if c["check"] == "holdout_eval_pair_in_eval_prompt")
        self.assertEqual(pair["examples"], ["s48/hold: day=7 -> 9"])

    def test_a_holdout_name_in_a_tool_file_fails(self):
        root, manifest = self._suite(_fixture_rows())
        tool = self._tool_root({"notes.txt": "a file that mentions def hold(day: int) -> int\n"})
        receipt = verify(root, manifest, tool, expect_eval=6, expect_holdout=2)
        self.assertEqual(receipt["verdict"], "FAIL")
        hits = next(c for c in receipt["checks"] if c["check"] == "holdout_identifiers_in_tool_results")
        self.assertGreaterEqual(hits["violations"], 1)
        self.assertIn("notes.txt", hits["examples"][0])

    def test_a_wrong_task_count_is_refused_as_a_failed_count(self):
        root, manifest = self._suite(_fixture_rows())
        receipt = verify(root, manifest, self._tool_root(), expect_eval=5, expect_holdout=2)
        self.assertEqual(receipt["failed_checks"], ["counts"])

    def test_a_tampered_suite_is_refused_not_receipted(self):
        root, manifest = self._suite(_fixture_rows())
        with (root / "s48" / "holdout.jsonl").open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaises(SuiteError):
            verify(root, manifest, self._tool_root(), expect_eval=6, expect_holdout=2)

    def test_main_writes_a_pass_receipt_and_refuses_a_missing_tool_root_without_one(self):
        root, manifest = self._suite(_fixture_rows())
        out = self.dir / "receipt.json"
        argv = ["--root", str(root), "--manifest", str(manifest), "--expect-eval", "6", "--expect-holdout", "2"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv + ["--tool-root", str(self._tool_root()), "--out", str(out)]), 0)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["verdict"], "PASS")
        missing_out = self.dir / "missing.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = main(argv + ["--tool-root", str(self.dir / "absent"), "--out", str(missing_out)])
        self.assertEqual(code, 2)
        self.assertFalse(missing_out.exists())


if __name__ == "__main__":
    unittest.main()
