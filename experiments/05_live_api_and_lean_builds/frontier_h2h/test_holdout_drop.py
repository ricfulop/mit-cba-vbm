"""Offline tests for holdout_drop, on the fixture suite. Run from experiments/05_live_api_and_lean_builds/:

    python3 -m unittest frontier_h2h.test_holdout_drop -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from frontier_h2h.gigalean_suite import load_suite
from frontier_h2h.holdout_check import HoldoutCheckError, verify
from frontier_h2h.holdout_drop import drop
from frontier_h2h.manifest import dump_jsonl, load_jsonl
from frontier_h2h.test_gigalean_suite import _fixture_rows, _skill, _write_suite


class HoldoutDropTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _new_dir(self) -> Path:
        return Path(tempfile.mkdtemp(dir=self.dir))

    def _suite(self, rows: dict) -> tuple[Path, Path]:
        """A fixture suite on disk, and its full task manifest."""
        root = self._new_dir() / "suite"
        _write_suite(root, rows)
        suite = load_suite(root)
        manifest = self._new_dir() / "manifest.jsonl"
        dump_jsonl(suite.eval_tasks + suite.holdout_tasks, manifest)
        return root, manifest

    def _tool_root(self) -> Path:
        tool = self._new_dir()
        (tool / "README.md").write_text("nothing relevant here\n", encoding="utf-8")
        return tool

    def test_the_carrier_is_dropped_every_holdout_row_stays_and_the_result_verifies(self):
        rows = _fixture_rows()
        # delta's pair day=7 -> 9 is hold's query (7, 9), so delta carries it. day=8 -> 100 only prefixes (8, 10).
        rows["skills"].append(_skill("delta", "def delta(day: int) -> int", [[7, 9], [8, 100]], [[1, 1]]))
        root, manifest = self._suite(rows)
        out = self._new_dir() / "clean.jsonl"
        receipt = drop(root, manifest, out)
        self.assertEqual((receipt["source_eval"], receipt["dropped_eval"], receipt["kept_eval"],
                          receipt["holdout_kept"]), (7, 1, 6, 2))
        self.assertEqual(receipt["dropped_tasks"], [{"task_id": "skill:s48/delta#e0",
                                                     "holdout_pairs": ["s48/hold: day=7 -> 9"]}])
        self.assertEqual(receipt["dropped_by_holdout_skill"], {"s48/hold": 1})
        kept = load_jsonl(out)
        self.assertNotIn("skill:s48/delta#e0", {t.task_id for t in kept})
        self.assertEqual(sum(t.split == "holdout" for t in kept), 2)
        self.assertEqual(verify(root, out, self._tool_root(), expect_eval=6, expect_holdout=2)["verdict"], "PASS")

    def test_a_clean_manifest_drops_nothing_and_is_copied_unchanged(self):
        root, manifest = self._suite(_fixture_rows())
        out = self._new_dir() / "same.jsonl"
        receipt = drop(root, manifest, out)
        self.assertEqual((receipt["dropped_eval"], receipt["kept_eval"]), (0, 6))
        self.assertEqual(out.read_text(encoding="utf-8"), manifest.read_text(encoding="utf-8"))

    def test_it_refuses_to_write_over_its_source(self):
        root, manifest = self._suite(_fixture_rows())
        with self.assertRaises(HoldoutCheckError):
            drop(root, manifest, manifest)


if __name__ == "__main__":
    unittest.main()
