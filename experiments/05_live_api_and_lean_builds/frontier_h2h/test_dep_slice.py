"""Tests for the dependency-closed slice: eligibility, whole-composition draws, repeat placement, the pack and the
write-once rule. The fixtures are small synthetic suites, so the rules are checked without the real data."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from frontier_h2h import dep_slice as ds


def skill(sid, stage, role="train", retracted_at=None):
    return {"skill_id": sid, "name": sid.split("/", 1)[1], "signature": f"def {sid}(x: int) -> int",
            "prompt": f"prompt of {sid}", "train": [[1, 2], [3, 4]], "stage": stage, "retracted_at": retracted_at,
            "role": role, "supersedes": None, "version": 1, "src": "def leak(): pass", "eval": [[9, 9]]}


def comp(cid, eval_stage, inner, outer, invalidated=None):
    return {"comp_id": cid, "eval_at_stage": eval_stage, "inner": inner, "outer": outer,
            "invalidated_at_stage": invalidated, "gap": 1, "prompt": f"compose {cid}", "eval": [[1, 1]],
            "signature": "def f(x: int) -> int", "tag": "t", "kind": f"eval_stage_{eval_stage}",
            "inner_stage": 0, "outer_stage": 0}


def fixture():
    s = {r["skill_id"]: r for r in [
        skill("s48/a", 1), skill("s48/b", 2), skill("s48/c", 2, retracted_at=5), skill("s48/d", 3),
        skill("s48/h", 1, role="holdout"), skill("s48/e", 4, retracted_at=4),
    ]}
    comps = [
        comp("s48/c1", 2, "s48/a", "s48/b"),          # eligible: outer introduced at the eval stage
        comp("s48/c2", 3, "s48/b", "s48/d"),          # eligible
        comp("s48/c3", 5, "s48/c", "s48/a"),          # excluded: inner retracted at 5
        comp("s48/c4", 4, "s48/a", "s48/e"),          # excluded: outer retracted at 4
        comp("s48/c5", 3, "s48/h", "s48/a"),          # excluded: holdout dependency
        comp("s48/c6", 3, "s48/d", "s48/a", invalidated=3),  # excluded: invalidated
        comp("s48/c7", 6, "s48/a", "s48/d"),          # eligible
        comp("s48/c8", 2, "s48/d", "s48/a"),          # excluded: dependency introduced after the eval stage
        comp("s48/c9", 6, "s48/c", "s48/b"),          # excluded: inner retracted before 6
    ]
    return s, comps


def population_text(comps, skills):
    lines = []
    for c in comps:
        for k in range(8):
            row = {"deps": [["repo", c["inner"]], ["repo", c["outer"]]], "domain": "python", "expected": "1",
                   "pinned_sha": "a" * 40, "prompt": f"prompt {c['comp_id']} {k}", "split": "eval",
                   "synthetic": False, "task_id": f"comp:{c['comp_id']}#e{k}"}
            lines.append(json.dumps(row, sort_keys=True) + "\n")
    for sid in list(skills)[:2]:
        row = {"deps": [], "domain": "python", "expected": "2", "pinned_sha": "a" * 40,
               "prompt": f"holdout {sid}", "split": "holdout", "synthetic": False,
               "task_id": f"holdout:{sid}#e0"}
        lines.append(json.dumps(row, sort_keys=True) + "\n")
    return "".join(lines)


class EligibilityTest(unittest.TestCase):
    def test_each_rule(self):
        skills, comps = fixture()
        eligible = {c["comp_id"] for c in comps if ds.dependency_facts(c, skills) is not None}
        self.assertEqual(eligible, {"s48/c1", "s48/c2", "s48/c7"})

    def test_same_stage_dependency_counts_as_earlier_in_the_stream(self):
        skills, comps = fixture()
        c1 = next(c for c in comps if c["comp_id"] == "s48/c1")
        self.assertIsNotNone(ds.dependency_facts(c1, skills))  # outer b is introduced at stage 2, the eval stage


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.skills, self.comps = fixture()
        self.pop = population_text(self.comps, self.skills)
        self.suites = {"s48": (self.skills, self.comps)}

    def test_draws_whole_compositions_and_counts_rows(self):
        manifest, _, parts = ds.build(self.pop, self.suites, n_comps=2, n_repeats=2, seed=7)
        self.assertEqual(parts["eligible_comps"], {"s48": 3})
        chosen = {c["comp_id"] for c in parts["comps"]}
        self.assertEqual(len(chosen), 2)
        self.assertTrue(chosen <= {"s48/c1", "s48/c2", "s48/c7"})
        self.assertEqual(parts["counts"], {"eval_rows": 18, "base_rows": 16, "repeat_rows": 2,
                                           "holdout_rows": 2, "dependency_skills": parts["counts"]["dependency_skills"]})
        rows = [json.loads(line) for line in manifest.splitlines()]
        self.assertEqual(sum(r["split"] == "eval" for r in rows), 18)
        self.assertEqual(sum(r["split"] == "holdout" for r in rows), 2)
        self.assertEqual([r["split"] for r in rows[-2:]], ["holdout", "holdout"])

    def test_repeats_follow_their_originals_with_the_same_prompt(self):
        manifest, _, _ = ds.build(self.pop, self.suites, n_comps=2, n_repeats=2, seed=7)
        rows = [json.loads(line) for line in manifest.splitlines()]
        index = {r["task_id"]: i for i, r in enumerate(rows)}
        repeats = [r for r in rows if r["task_id"].endswith(ds.REPEAT_SUFFIX)]
        self.assertEqual(len(repeats), 2)
        for r in repeats:
            original = rows[index[r["task_id"][: -len(ds.REPEAT_SUFFIX)]]]
            self.assertLess(index[original["task_id"]], index[r["task_id"]])
            self.assertEqual(original["prompt"], r["prompt"])

    def test_pack_holds_only_the_dependencies_of_the_chosen_compositions(self):
        _, pack, parts = ds.build(self.pop, self.suites, n_comps=2, n_repeats=0, seed=7)
        records = [json.loads(line) for line in pack.splitlines()]
        needed = {dep for c in parts["comps"] for dep in (c["inner"], c["outer"])}
        self.assertEqual({r["skill_id"] for r in records}, needed)
        for r in records:
            self.assertNotIn("src", r)
            self.assertNotIn("eval", r)
            self.assertIn("train", r)

    def test_receipt_reports_the_strict_count(self):
        _, _, parts = ds.build(self.pop, self.suites, n_comps=3, n_repeats=0, seed=7)
        self.assertEqual(parts["closure"]["comps"], 3)
        self.assertEqual(parts["closure"]["dependencies_introduced_by_eval_stage"], 6)
        self.assertEqual(parts["closure"]["comps_with_both_dependencies_strictly_earlier"], 1)  # only c7 qualifies

    def test_receipt_states_the_causal_rule_and_flags_long_gap_comps(self):
        skills, comps = fixture()
        for comp in comps:
            if comp["comp_id"] == "s48/c7":
                comp["kind"], comp["gap"] = "long_gap_1+3", 3
        pop = population_text(comps, skills)
        _, _, parts = ds.build(pop, {"s48": (skills, comps)}, n_comps=3, n_repeats=0, seed=7)
        self.assertIn("Stream order", parts["causal_definition"])
        self.assertEqual(parts["long_gap"]["eligible_ids"], ["s48/c7"])
        self.assertEqual(parts["long_gap"]["chosen_ids"], ["s48/c7"])
        self.assertEqual(parts["long_gap"]["chosen_gaps"], [3])

    def test_refuses_a_composition_without_eight_rows(self):
        short = "".join(line for line in self.pop.splitlines(keepends=True) if "s48/c1#e7" not in line)
        with self.assertRaises(ValueError):
            ds.build(short, self.suites, n_comps=3, n_repeats=0, seed=7)


class MainTest(unittest.TestCase):
    def test_writes_once_and_the_receipt_digests_match(self):
        skills, comps = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pop = root / "population.jsonl"
            pop.write_text(population_text(comps, skills), encoding="utf-8")
            suite = root / "suite"
            (suite / "s48").mkdir(parents=True)
            (suite / "manifest.json").write_text('{"all_gates_pass": true}', encoding="utf-8")
            (suite / "s48" / "skills.jsonl").write_text("".join(json.dumps(s) + "\n" for s in skills.values()),
                                                        encoding="utf-8")
            (suite / "s48" / "compositions.jsonl").write_text("".join(json.dumps(c) + "\n" for c in comps),
                                                              encoding="utf-8")
            out = {k: root / f"{k}.out" for k in ("manifest", "pack", "receipt")}
            argv = ["--population", str(pop), "--suite-root", str(suite), "--out-manifest", str(out["manifest"]),
                    "--out-pack", str(out["pack"]), "--out-receipt", str(out["receipt"]),
                    "--n-comps", "2", "--n-repeats", "2", "--seed", "7"]
            (suite / "s100").mkdir()  # an empty second stream: nothing is eligible there
            (suite / "s100" / "skills.jsonl").write_text("", encoding="utf-8")
            (suite / "s100" / "compositions.jsonl").write_text("", encoding="utf-8")
            self.assertEqual(ds.main(argv), 0)
            record = json.loads(out["receipt"].read_text(encoding="utf-8"))
            self.assertEqual(record["output"]["manifest"]["sha256"],
                             hashlib.sha256(out["manifest"].read_bytes()).hexdigest())
            self.assertEqual(record["output"]["pack"]["sha256"],
                             hashlib.sha256(out["pack"].read_bytes()).hexdigest())
            self.assertEqual(ds.main(argv), 2)


if __name__ == "__main__":
    unittest.main()
