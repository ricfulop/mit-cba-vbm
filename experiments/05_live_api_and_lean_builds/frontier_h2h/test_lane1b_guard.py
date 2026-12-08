"""Offline tests for the Lane 1B guard on the live GigaLean tools (gigalean_guard.py, EnvTools, plain_rag).

    python3 -m unittest frontier_h2h.test_lane1b_guard -v

LANE4C_EXCLUSIONS (lane1b_task_source_exclusions.json) and LANE4C_MANIFEST (stage0_lean_tasks_4c.jsonl) add the
checks on the real artifacts: the guard builds from the real exclusions, and every eval prompt scrubs clean.
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest
from pathlib import Path

from frontier_h2h import gigalean_guard
from frontier_h2h.adapters import DryRunAdapter
from frontier_h2h.arms import Budget, Checker, EnvTools, ToolError, run_task
from frontier_h2h.denylist import Denylist as FrontierDenylist
from frontier_h2h.lane1b_denylist_env import Denylist as GuardDenylist
from frontier_h2h.lane1b_denylist_env import DenylistGigaLeanEnv, make_proxy
from frontier_h2h.manifest import Task

# lane1b_denylist_env.py at fb30ee1, as a git blob id.
PINNED_BLOB = "f46a99de0433be0d603fbdb673405e6f802b774a"
HELD_REPO = "google-deepmind/formal-papers-2026"
HELD_PATH = "arxiv/2606.05977/Papers/arxiv_2606_05977/BornDataMatrix.lean"
PUBLIC_REPO = "leanprover-community/mathlib4"
PUBLIC_PATH = "Mathlib/Data/Nat/Basic.lean"
EXCLUSIONS = {
    "paper_dirs_by_split": {"eval": ["arxiv/2606.05977"], "holdout": ["arxiv/2607.00040"]},
    "entries": [{
        "index_module": "arxiv.2606.05977.Papers.arxiv_2606_05977.BornDataMatrix",
        "path": HELD_PATH,
        "repo": HELD_REPO,
    }],
    "task_source_paths": ["arxiv/2606.05977/Papers/arxiv_2606_05977/Extra.lean"],
}


class FakeInner:
    """Stands in for GigaLeanRLMEnv. Records each call it receives, so a refused call leaves no record."""

    def __init__(self, leak_text: bool = False) -> None:
        self.calls: list[tuple] = []
        self.leak_text = leak_text

    def _repo_map(self):
        return {PUBLIC_REPO: {}, HELD_REPO: {}}

    def search(self, query, *, domain=None, repo=None, assistant=None, tier=None, trust_level=None,
               verified_only=False, limit=25):
        self.calls.append(("search", query, limit))
        return [{"repo": PUBLIC_REPO, "path": PUBLIC_PATH}, {"repo": HELD_REPO, "path": HELD_PATH}]

    def domain_slice(self, domain_slug, limit=100):
        self.calls.append(("domain_slice", domain_slug, limit))
        return [{"repo": PUBLIC_REPO, "path": PUBLIC_PATH}]

    def read_decls(self, repo, path, *, text=None):
        self.calls.append(("read_decls", repo, path))
        body = "-- see arXiv 2606.05977" if self.leak_text else "theorem t : True := trivial"
        return {"repo": repo, "path": path, "text": body}


class VendoredGuardTests(unittest.TestCase):
    def test_vendored_file_is_the_fb30ee1_blob(self):
        data = (Path(__file__).parent / "lane1b_denylist_env.py").read_bytes()
        self.assertEqual(hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest(), PINNED_BLOB)


class GuardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inner = FakeInner()
        self.deny = GuardDenylist(EXCLUSIONS)
        self.guard = DenylistGigaLeanEnv(self.inner, self.deny)
        self.frontier = FrontierDenylist([HELD_PATH], ["arxiv/2606.05977"])
        self.tools = EnvTools(
            make_proxy(self.guard.call),
            self.frontier,
            scrub=lambda q: gigalean_guard.scrub_query(q, self.deny),
            guard=self.guard,
        )

    def test_held_out_path_is_refused_before_the_inner_env(self):
        with self.assertRaises(PermissionError):
            self.guard.call("read_decls", HELD_REPO, HELD_PATH)
        self.assertEqual(self.inner.calls, [])

    def test_held_out_path_under_another_repo_spelling_is_refused(self):
        with self.assertRaises(PermissionError):
            self.guard.call("read_decls", "Google-DeepMind/formal-papers-2026.git", HELD_PATH)
        self.assertEqual(self.inner.calls, [])

    def test_repo_outside_the_pinned_map_is_refused(self):
        with self.assertRaises(PermissionError):
            self.guard.call("read_decls", "someone/fork", PUBLIC_PATH)
        self.assertEqual(self.inner.calls, [])

    def test_the_model_sees_one_generic_refusal(self):
        with self.assertRaises(ToolError) as ctx:
            self.tools.call("read_decls", {"repo": "someone/fork", "path": PUBLIC_PATH})
        self.assertEqual(str(ctx.exception), "not available")
        self.assertEqual(self.inner.calls, [])

    def test_content_gate_refuses_a_result_that_names_a_task_paper(self):
        self.inner.leak_text = True
        with self.assertRaises(ToolError) as ctx:
            self.tools.call("read_decls", {"repo": PUBLIC_REPO, "path": PUBLIC_PATH})
        self.assertEqual(str(ctx.exception), "not available")

    def test_search_query_is_scrubbed_and_held_out_hits_are_dropped(self):
        out = self.tools.call("search", {"query": "2606.05977 and 2606_05977 prove 2 + 2 = 4", "limit": 5})
        query = self.inner.calls[0][1]
        self.assertFalse(self.deny.text_denied(query))
        self.assertIn("prove 2 + 2 = 4", query)
        self.assertIn(PUBLIC_PATH, out)
        self.assertNotIn(HELD_PATH, out)

    def test_a_query_of_only_held_out_ids_is_answered_without_a_search(self):
        self.assertEqual(self.tools.call("search", {"query": "2606-05977", "limit": 5}), "[]")
        self.assertEqual(self.inner.calls, [])

    def test_scrub_removes_every_spelling_and_keeps_other_text(self):
        text = "2606.05977 2606_05977 2606-05977 2606/05977 2606 05977 keep 1234 and 2606.05978"
        out = gigalean_guard.scrub_query(text, self.deny)
        self.assertFalse(self.deny.text_denied(out))
        self.assertIn("keep 1234", out)
        self.assertIn("2606.05978", out)  # a different id is not held out

    def test_legit_access_is_served_and_the_audit_shows_no_overlap(self):
        self.tools.call("read_decls", {"repo": PUBLIC_REPO, "path": PUBLIC_PATH})
        audit = self.guard.disjointness_audit()
        self.assertEqual(audit["holdout_overlap"], 0)
        self.assertEqual(audit["accessed_files"], 1)
        self.assertEqual(audit["served"], 1)


class BuildEnvTests(unittest.TestCase):
    def test_build_env_puts_the_guard_in_front_of_the_inner_env(self):
        class FakeRlm:
            @staticmethod
            def GigaLeanRLMEnv(root):
                return FakeInner()

        env, guard, scrub = gigalean_guard.build_env("unused-root", EXCLUSIONS, FakeRlm)
        with self.assertRaises(PermissionError):
            env.read_decls(HELD_REPO, HELD_PATH)
        self.assertEqual(guard.counters["blocked_args"], 1)
        self.assertFalse(GuardDenylist(EXCLUSIONS).text_denied(scrub("2606.05977 still a query")))


class PlainRagTests(unittest.TestCase):
    def test_a_refused_retrieval_does_not_stop_the_row(self):
        class Refuses:
            def call(self, tool, args):
                raise ToolError("not available")

        task = Task(task_id="t1", domain="python", split="eval", prompt="What is 2 + 2?", expected="4",
                    pinned_sha="synthetic", synthetic=True)
        row = run_task(
            "plain_rag",
            task,
            DryRunAdapter("claude-opus-5-5", {task.key: "4"}),
            budget=Budget(1.0),
            checker=Checker(),
            tools=Refuses(),
            top_k=8,
        )
        self.assertTrue(row["retrieval_refused"])
        self.assertIn("stop_reason", row)


@unittest.skipUnless(os.environ.get("LANE4C_EXCLUSIONS") and os.environ.get("LANE4C_MANIFEST"),
                     "set LANE4C_EXCLUSIONS and LANE4C_MANIFEST to the real Stage 0 artifacts")
class RealArtifactTests(unittest.TestCase):
    def test_every_eval_prompt_scrubs_clean(self):
        exclusions = json.loads(Path(os.environ["LANE4C_EXCLUSIONS"]).read_text(encoding="utf-8"))
        deny = GuardDenylist(exclusions)
        lines = Path(os.environ["LANE4C_MANIFEST"]).read_text(encoding="utf-8").splitlines()
        evals = [r for r in (json.loads(line) for line in lines if line.strip()) if r["split"] == "eval"]
        self.assertTrue(evals)
        for r in evals:
            self.assertFalse(deny.text_denied(gigalean_guard.scrub_query(r["prompt"], deny)), r["task_id"])


if __name__ == "__main__":
    unittest.main()
