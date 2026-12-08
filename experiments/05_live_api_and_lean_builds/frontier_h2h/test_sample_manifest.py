"""Tests for the stratified sampler: the allocation, source-line fidelity, determinism and the write-once rule."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from frontier_h2h import sample_manifest as sm


def line(task_id, split="eval", prompt=None, deps=()):
    row = {"deps": [list(d) for d in deps], "domain": "python", "expected": "1", "pinned_sha": "a" * 40,
           "prompt": prompt if prompt is not None else f"prompt of {task_id}", "split": split,
           "synthetic": False, "task_id": task_id}
    return json.dumps(row, sort_keys=True) + "\n"


def build_source():
    """36 eval rows (12 skill s48, 4 comp s48, 20 skill s100) and 3 holdout rows."""
    out = []
    for k in range(12):
        out.append(line(f"skill:s48/alpha_s48s{k:03d}#e{k % 3}"))
    for k in range(4):
        out.append(line(f"comp:s48/eval_stage_48/alpha_s48s{k:03d}->beta#e0",
                        deps=[("repo", f"s48/alpha_s48s{k:03d}")]))
    for k in range(20):
        out.append(line(f"skill:s100/gamma_s100s{k:03d}#e{k % 2}"))
    for k in range(3):
        out.append(line(f"holdout:s100/gamma_s100s{k:03d}#e0", split="holdout"))
    return "".join(out)


class StratumTest(unittest.TestCase):
    def test_kind_and_stream(self):
        self.assertEqual(sm.stratum("skill:s100/brisk_backoff_s100s096c#e0"), ("skill", "s100"))
        self.assertEqual(sm.stratum("comp:s48/eval_stage_48/a->b#e0"), ("comp", "s48"))

    def test_refuses_ids_it_cannot_place(self):
        for bad in ("holdout:s100/x#e0", "skill:nostream#e0", "skill:/x#e0"):
            with self.assertRaises(ValueError, msg=bad):
                sm.stratum(bad)


class AllocateTest(unittest.TestCase):
    def test_population_split_of_500(self):
        sizes = {("skill", "s48"): 1536, ("comp", "s48"): 160, ("skill", "s100"): 2360, ("comp", "s100"): 248}
        share, _ = sm.allocate(sizes, 500)
        self.assertEqual(share, {("skill", "s48"): 178, ("comp", "s48"): 19,
                                 ("skill", "s100"): 274, ("comp", "s100"): 29})
        self.assertEqual(sum(share.values()), 500)

    def test_refuses_more_than_the_population(self):
        with self.assertRaises(ValueError):
            sm.allocate({("skill", "s48"): 3}, 4)


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.source = build_source()

    def test_counts_follow_the_allocation(self):
        _, parts = sm.draw(self.source, 10, 7)
        self.assertEqual(parts["eval_rows"], 10)
        self.assertEqual(parts["holdout_rows"], 3)
        selected = {(s["kind"], s["stream"]): s["selected"] for s in parts["strata"]}
        # Quotas are 3.33, 1.11 and 5.56; the one spare seat goes to the largest remainder, skill s100.
        self.assertEqual(selected, {("comp", "s48"): 1, ("skill", "s48"): 3, ("skill", "s100"): 6})

    def test_rows_are_source_lines_in_source_order(self):
        text, _ = sm.draw(self.source, 10, 7)
        source_lines = self.source.splitlines(keepends=True)
        out_lines = text.splitlines(keepends=True)
        self.assertTrue(set(out_lines) <= set(source_lines))
        positions = [source_lines.index(one) for one in out_lines]
        self.assertEqual(positions, sorted(positions))

    def test_every_holdout_row_is_kept(self):
        text, _ = sm.draw(self.source, 10, 7)
        self.assertEqual(sum('"split": "holdout"' in one for one in text.splitlines()), 3)

    def test_same_seed_same_sample_and_another_seed_changes_it(self):
        first, _ = sm.draw(self.source, 10, 7)
        second, _ = sm.draw(self.source, 10, 7)
        self.assertEqual(first, second)
        self.assertGreater(len({sm.draw(self.source, 10, seed)[0] for seed in (1, 2, 3, 4, 5)}), 1)

    def test_refuses_an_unknown_split_and_a_repeated_id(self):
        with self.assertRaises(ValueError):
            sm.draw(self.source + line("skill:s48/zeta_s48s000#e0", split="calibration"), 10, 7)
        with self.assertRaises(ValueError):
            sm.draw(self.source + line("skill:s48/alpha_s48s000#e0"), 10, 7)

    def test_info_counts_repeats_and_dependency_coverage(self):
        text, parts = sm.draw(self.source, 10, 7)
        info = parts["info"]
        self.assertEqual(info["exact_prompt_repeat_groups"]["population"], 0)
        self.assertEqual(info["comp_dependencies_resolving_to_a_skill_row"], {"dependencies": 4, "resolving": 4})
        sampled = [json.loads(one) for one in text.splitlines()]
        sampled_skills = {sm.skill_path(r["task_id"]) for r in sampled if r["task_id"].startswith("skill:")}
        sampled_comps = [r for r in sampled if r["task_id"].startswith("comp:")]
        expected = sum(1 for r in sampled_comps if all(d[1] in sampled_skills for d in r["deps"]))
        self.assertEqual(info["comp_rows"]["sample_with_every_dependency_skill_sampled"], expected)

    def test_counts_repeated_prompts(self):
        source = self.source + line("skill:s100/dup_s100s000#e0", prompt="same text") \
            + line("skill:s100/dup_s100s001#e0", prompt="same text")
        _, parts = sm.draw(source, 10, 7)
        self.assertEqual(parts["info"]["exact_prompt_repeat_groups"]["population"], 1)


class MainTest(unittest.TestCase):
    def test_writes_once_and_the_receipt_digests_match_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.jsonl"
            src.write_text(build_source(), encoding="utf-8")
            out, receipt = Path(tmp) / "sample.jsonl", Path(tmp) / "receipt.json"
            argv = ["--source", str(src), "--out", str(out), "--receipt", str(receipt),
                    "--n-eval", "10", "--seed", "7"]
            self.assertEqual(sm.main(argv), 0)
            record = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(record["output"]["sha256"], hashlib.sha256(out.read_bytes()).hexdigest())
            self.assertEqual(record["source"]["sha256"], hashlib.sha256(src.read_bytes()).hexdigest())
            self.assertEqual(record["output"]["eval_rows"], 10)
            self.assertEqual(sm.main(argv), 2)  # the locked files are not rewritten

    def test_a_bad_source_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.jsonl"
            src.write_text(build_source() + line("skill:s48/zeta_s48s000#e0", split="calibration"), encoding="utf-8")
            out, receipt = Path(tmp) / "sample.jsonl", Path(tmp) / "receipt.json"
            code = sm.main(["--source", str(src), "--out", str(out), "--receipt", str(receipt), "--n-eval", "10"])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            self.assertFalse(receipt.exists())


if __name__ == "__main__":
    unittest.main()
