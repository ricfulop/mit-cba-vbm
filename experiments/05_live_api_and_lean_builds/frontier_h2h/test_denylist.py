"""Offline tests for the held-out denylist on the retrieval tools (denylist.py and EnvTools).

    python3 -m unittest frontier_h2h.test_denylist -v

LANE4C_DENYLIST (boop's compact artifact, subcall_denylist_source_only.json) adds the check on the real file.
LANE4C_IMPORT_NAMES (boop's subcall_import_names.json) adds the check that the derived module names match it.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from frontier_h2h import run_h2h
from frontier_h2h.adapters import DryRunAdapter
from frontier_h2h.arms import Budget, Checker, EnvTools, ToolError, run_task
from frontier_h2h.denylist import Denylist, OutputRefused, PathRefused
from frontier_h2h.manifest import Task, dump_jsonl

REPO = "google-deepmind/formal-papers-2026"
HELD = "arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"
OTHER_HELD = "arxiv/2606.12194/Papers/arxiv_2606_12194/CapSets.lean"
PUBLIC = "arxiv/2608.00001/Papers/P/Main.lean"
HELD_TEXT = "held_theorem_body"
DENY = Denylist([HELD, OTHER_HELD], ["arxiv/2608.00188", "arxiv/2606.12194"])
HELD_SPELLINGS = (
    HELD,
    "/" + HELD,
    "./" + HELD,
    "arxiv/2608.00188/Papers/./arxiv_2608_00188//PolySpacesHermitian.lean",
    "arxiv/2608.00188/Papers/../Papers/arxiv_2608_00188/PolySpacesHermitian.lean",
    "ARXIV/2608.00188/Papers/arxiv_2608_00188/polyspaceshermitian.lean",
    "arxiv/2608.00188/.lake/build/lib/PolySpacesHermitian.olean",
)


def _hit(path: str) -> dict:
    return {"repo": REPO, "path": path, "module": "Module", "url": f"https://example.invalid/{path}", "score": 1.0}


VISIBLE_MODULE = "Mathlib.Algebra.Basic"
VISIBLE_PAPER_MODULE = "Papers.arxiv_2608_00001.Main"
IMPORTS_IN_FAKE = (VISIBLE_MODULE, "Papers.arxiv_2608_00188.PolySpacesHermitian", "PolySpacesHermitian",
                   VISIBLE_PAPER_MODULE)


def _imports_output(repo: str, path: str, modules) -> dict:
    """The shape GigaLeanRLMEnv.imports returns: one entry per import line."""
    entries = [{"line": str(i), "module": m, "resolved_repo": repo} for i, m in enumerate(modules, 1)]
    return {"repo": repo, "path": path, "import_count": len(entries), "imports": entries}


def _module_forms(path: str) -> tuple[str, str]:
    """A held-out file's Lean module name and GigaLean's index name, from arxiv/<id>/Papers/arxiv_<id>/Stem.lean."""
    m = re.fullmatch(r"arxiv/(\d{4}\.\d{5})/(.+)\.lean", path)
    leaf = m.group(2).replace("/", ".")
    return leaf, f"arxiv.{m.group(1)}.{leaf}"


class FakeEnv:
    """Stands in for GigaLeanRLMEnv. Search and domain_slice return every held-out spelling and one public hit.
    The path methods return held text for a held-out path, so any leak shows up in the output."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def search(self, query, *, limit=25, **_):
        self.calls.append(("search", query))
        return [_hit(p) for p in HELD_SPELLINGS] + [_hit(PUBLIC)]

    def domain_slice(self, domain, limit=100):
        self.calls.append(("domain_slice", domain))
        return [_hit(p) for p in HELD_SPELLINGS] + [_hit(PUBLIC)]

    def _read(self, name, repo, path):
        self.calls.append((name, repo, path))
        body = HELD_TEXT if "2608.00188" in path else "public_lemma"
        return {"repo": repo, "path": path, "declarations": [{"name": body}]}

    def read_decls(self, repo, path):
        return self._read("read_decls", repo, path)

    def imports(self, repo, path):
        self.calls.append(("imports", repo, path))
        return _imports_output(repo, path, IMPORTS_IN_FAKE)

    def megatheorems(self, repo, path):
        return self._read("megatheorems", repo, path)


class RecordingAdapter(DryRunAdapter):
    """A dry-run adapter that keeps every message it was sent."""

    def __init__(self, model, answers):
        super().__init__(model, answers)
        self.sent: list[list[dict]] = []

    def complete(self, messages, **kwargs):
        self.sent.append(list(messages))
        return super().complete(messages, **kwargs)


class DenylistLoadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def artifact(self, entries=None, papers=("arxiv/2608.00188", "arxiv/2606.12194"), indexed=None, sha=None) -> Path:
        entries = entries if entries is not None else [{"path": HELD, "repo": REPO}, {"path": OTHER_HELD, "repo": REPO}]
        body = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        doc = {
            "entries": entries,
            "entries_sha256": sha or hashlib.sha256(body).hexdigest(),
            "holdout_papers": list(papers),
            "indexed_entries": len(entries) if indexed is None else indexed,
        }
        path = self.tmp / "denylist.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def test_a_fixture_loads_and_blocks_its_files_and_its_paper_directories(self):
        deny = Denylist.load(self.artifact())
        self.assertEqual(deny.size, 2)
        self.assertTrue(deny.blocks(HELD))
        self.assertTrue(deny.blocks("arxiv/2608.00188/.lake/build/lib/Generated.olean"))  # not listed, still held out
        self.assertFalse(deny.blocks(PUBLIC))

    def test_entries_that_do_not_match_their_hash_are_refused(self):
        with self.assertRaisesRegex(ValueError, "entries_sha256"):
            Denylist.load(self.artifact(sha="0" * 64))

    def test_a_count_that_disagrees_with_the_artifact_is_refused(self):
        with self.assertRaisesRegex(ValueError, "entries, but the artifact says 5"):
            Denylist.load(self.artifact(indexed=5))

    def test_an_entry_outside_the_holdout_papers_is_refused(self):
        with self.assertRaisesRegex(ValueError, "outside the holdout papers"):
            Denylist.load(self.artifact(papers=("arxiv/2608.00188",)))

    def test_a_missing_artifact_is_an_os_error(self):
        with self.assertRaises(OSError):
            Denylist.load(self.tmp / "absent.json")

    def test_a_denylist_needs_paper_directories(self):
        with self.assertRaises(ValueError):
            Denylist([HELD], [])


@unittest.skipUnless(os.environ.get("LANE4C_DENYLIST"), "set LANE4C_DENYLIST to boop's compact artifact")
class RealDenylistTest(unittest.TestCase):
    def test_the_compact_artifact_loads_with_73_source_paths(self):
        deny = Denylist.load(os.environ["LANE4C_DENYLIST"])
        self.assertEqual(deny.size, 73)
        self.assertTrue(deny.blocks(HELD))
        self.assertTrue(deny.blocks("arxiv/2611.23018/.lake/build/lib/Generated.olean"))
        self.assertFalse(deny.blocks(PUBLIC))


class PathRulesTest(unittest.TestCase):
    def test_every_spelling_of_a_held_out_file_is_held_out(self):
        for spelling in HELD_SPELLINGS:
            with self.subTest(path=spelling):
                self.assertTrue(DENY.blocks(spelling))

    def test_a_neighbouring_paper_is_not_held_out(self):
        self.assertFalse(DENY.blocks("arxiv/2608.001880/Papers/x/Main.lean"))
        self.assertFalse(DENY.blocks(PUBLIC))

    def test_checked_path_gives_the_canonical_path_with_its_case(self):
        self.assertEqual(DENY.checked_path("/arxiv/2608.00001//Papers/P/./Main.lean"), PUBLIC)

    def test_a_path_that_leaves_the_repository_is_refused(self):
        for bad in ("../x.lean", "arxiv/2608.00001/../../../x.lean"):
            with self.subTest(path=bad), self.assertRaisesRegex(PathRefused, "leaves the repository"):
                DENY.checked_path(bad)

    def test_a_held_out_path_is_refused_with_a_message_that_does_not_name_the_split(self):
        with self.assertRaisesRegex(PathRefused, "^path not available$"):
            DENY.checked_path(HELD)

    def test_an_empty_path_is_refused(self):
        with self.assertRaisesRegex(PathRefused, "no path given"):
            DENY.checked_path("")


class EnvToolsTest(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.tools = EnvTools(self.env, DENY)

    def test_search_hits_under_a_held_out_path_are_dropped_and_public_hits_kept(self):
        out = json.loads(self.tools.call("search", {"query": "polyspaces hermitian"}))
        self.assertEqual([hit["path"] for hit in out], [PUBLIC])

    def test_domain_slice_records_under_a_held_out_path_are_dropped(self):
        out = json.loads(self.tools.call("domain_slice", {"domain": "algebra"}))
        self.assertEqual([hit["path"] for hit in out], [PUBLIC])

    def test_each_path_tool_refuses_a_held_out_input_before_the_env_runs(self):
        for tool in ("read_decls", "imports", "megatheorems"):
            for spelling in HELD_SPELLINGS:
                with self.subTest(tool=tool, path=spelling), self.assertRaises(ToolError):
                    self.tools.call(tool, {"repo": REPO, "path": spelling})
        self.assertFalse([c for c in self.env.calls if c[0] in ("read_decls", "imports", "megatheorems")])

    def test_the_repo_string_does_not_change_what_is_held_out(self):
        with self.assertRaises(ToolError):
            self.tools.call("read_decls", {"repo": "google-deepmind/formal-papers", "path": HELD})

    def test_a_public_path_still_reads(self):
        out = json.loads(self.tools.call("read_decls", {"repo": REPO, "path": PUBLIC}))
        self.assertEqual(out["path"], PUBLIC)
        self.assertEqual(out["declarations"][0]["name"], "public_lemma")

    def test_a_replay_through_all_five_routes_returns_no_held_out_path(self):
        probes = [
            ("search", {"query": HELD}),
            ("domain_slice", {"domain": "algebra"}),
            ("read_decls", {"repo": REPO, "path": HELD}),
            ("imports", {"repo": REPO, "path": HELD}),
            ("megatheorems", {"repo": REPO, "path": HELD}),
        ]
        for tool, args in probes:
            with self.subTest(tool=tool):
                try:
                    text = self.tools.call(tool, args)
                except ToolError:
                    continue
                for needle in ("2608.00188", "PolySpacesHermitian", "polyspaceshermitian", HELD_TEXT):
                    self.assertNotIn(needle, text)


class PlainRagPromptTest(unittest.TestCase):
    def test_the_plain_rag_prompt_carries_no_held_out_hit(self):
        task = Task(task_id="eval-1", domain="python", split="eval", prompt="Return 4.", expected="4",
                    pinned_sha="synthetic")
        adapter = RecordingAdapter("claude-opus-5-5", {task.key: "4"})
        run_task("plain_rag", task, adapter, budget=Budget(5.0), checker=Checker(), tools=EnvTools(FakeEnv(), DENY))
        sent = " ".join(m["content"] for call in adapter.sent for m in call)
        self.assertIn(PUBLIC, sent)
        self.assertNotIn("2608.00188", sent)
        self.assertNotIn(HELD_TEXT, sent)


class LiveDenylistGateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.manifest = self.tmp / "m.jsonl"
        dump_jsonl([Task(task_id="py-1", domain="python", split="eval", prompt="Return 4.", expected="4",
                         pinned_sha="synthetic")], self.manifest)
        self.out = self.tmp / "out"

    def live_argv(self, *extra: str) -> list[str]:
        return ["--manifest", str(self.manifest), "--out", str(self.out), "--run-id", "t", "--arms", "plain_rag",
                "--live", "--gigalean-root", str(self.tmp), *extra]

    def test_live_refuses_without_a_denylist_before_any_model_call(self):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            run_h2h.main(self.live_argv())
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("--live needs --denylist", err.getvalue())
        self.assertFalse((self.out / "t").exists())

    def test_live_refuses_a_denylist_that_fails_its_check(self):
        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps({"entries": [], "entries_sha256": "0", "holdout_papers": [],
                                   "indexed_entries": 0}), encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
            run_h2h.main(self.live_argv("--denylist", str(bad)))
        self.assertEqual(stop.exception.code, 2)
        self.assertIn("denylist refused", err.getvalue())
        self.assertFalse((self.out / "t").exists())


class _Listing:
    """Every held-out path as a search or domain_slice hit, plus one public hit. The path routes record their calls."""

    def __init__(self, paths, modules=()):
        self._paths = paths
        self._modules = tuple(modules)
        self.calls: list[tuple] = []

    def search(self, query, *, limit=25, **_):
        self.calls.append(("search", query))
        return [_hit(p) for p in self._paths] + [_hit(PUBLIC)]

    def domain_slice(self, domain, limit=100):
        self.calls.append(("domain_slice", domain))
        return [_hit(p) for p in self._paths] + [_hit(PUBLIC)]

    def _read(self, name, repo, path):
        self.calls.append((name, repo, path))
        return {"repo": repo, "path": path, "declarations": [{"name": "public_lemma"}]}

    def read_decls(self, repo, path):
        return self._read("read_decls", repo, path)

    def imports(self, repo, path):
        self.calls.append(("imports", repo, path))
        return _imports_output(repo, path, self._modules + (VISIBLE_MODULE,))

    def megatheorems(self, repo, path):
        return self._read("megatheorems", repo, path)


@unittest.skipUnless(os.environ.get("LANE4C_DENYLIST"), "set LANE4C_DENYLIST to boop's compact artifact")
class RealDenylistFiveRoutesTest(unittest.TestCase):
    """Every held-out path in the artifact is refused or dropped on all five routes, in the spellings a model could send."""

    @classmethod
    def setUpClass(cls):
        artifact = os.environ["LANE4C_DENYLIST"]
        cls.artifact = artifact
        cls.paths = [e["path"] for e in json.loads(Path(artifact).read_text(encoding="utf-8"))["entries"]]
        cls.deny = Denylist.load(artifact)
        forms = [_module_forms(p) for p in cls.paths]
        cls.leaves = [leaf for leaf, _ in forms]
        cls.indexed = [index for _, index in forms]
        cls.stems = sorted({leaf.rsplit(".", 1)[-1] for leaf in cls.leaves})

    def test_search_and_domain_slice_drop_every_held_out_path(self):
        tools = EnvTools(_Listing(self.paths), self.deny)
        for tool, args in (("search", {"query": "x"}), ("domain_slice", {"domain": "algebra"})):
            with self.subTest(tool=tool):
                text = tools.call(tool, args)
                self.assertEqual([hit["path"] for hit in json.loads(text)], [PUBLIC])
                for p in self.paths:
                    self.assertNotIn(p.casefold(), text.casefold())

    def test_path_routes_refuse_every_held_out_path_in_each_spelling(self):
        env = _Listing(self.paths)
        tools = EnvTools(env, self.deny)
        for tool in ("read_decls", "imports", "megatheorems"):
            for p in self.paths:
                for spelling in (p, "/" + p, "./" + p, p.upper()):
                    with self.subTest(tool=tool, path=spelling), self.assertRaises(ToolError):
                        tools.call(tool, {"repo": REPO, "path": spelling})
        self.assertFalse([c for c in env.calls if c[0] in ("read_decls", "imports", "megatheorems")])

    def test_a_public_path_still_reads_with_the_real_artifact(self):
        out = json.loads(EnvTools(_Listing(self.paths), self.deny).call("read_decls", {"repo": REPO, "path": PUBLIC}))
        self.assertEqual(out["path"], PUBLIC)

    def test_every_held_out_module_name_is_blocked(self):
        for name in self.leaves + self.indexed + self.stems:
            with self.subTest(name=name):
                self.assertTrue(self.deny.module_blocked(name))
        self.assertFalse(self.deny.module_blocked(VISIBLE_MODULE))

    def test_imports_drops_every_held_out_module_name(self):
        tools = EnvTools(_Listing(self.paths, self.leaves + self.indexed + self.stems), self.deny)
        text = tools.call("imports", {"repo": REPO, "path": PUBLIC})
        self.assertEqual([e["module"] for e in json.loads(text)["imports"]], [VISIBLE_MODULE])
        for name in self.leaves + self.indexed:
            self.assertNotIn(name.casefold(), text.casefold())

    def test_the_derived_module_names_match_the_names_artifact(self):
        if not os.environ.get("LANE4C_IMPORT_NAMES"):
            self.skipTest("set LANE4C_IMPORT_NAMES to boop's subcall_import_names.json")
        names = json.loads(Path(os.environ["LANE4C_IMPORT_NAMES"]).read_text(encoding="utf-8"))
        doc = json.loads(Path(self.artifact).read_text(encoding="utf-8"))
        prefixes = sorted({"Papers.arxiv_" + d.split("/", 1)[1].replace(".", "_") for d in doc["holdout_papers"]})
        self.assertEqual(sorted(set(self.leaves)), sorted(names["leaf_module_names"]))
        self.assertEqual(sorted(set(self.indexed)), sorted(names["gigalean_index_module_names"]))
        self.assertEqual(prefixes, sorted(names["named_import_prefixes"]))
        self.assertLessEqual(set(names["bare_stems_in_visible_and_heldout_paths"]), set(self.stems))


class ModuleNameRulesTest(unittest.TestCase):
    """A held-out paper's module is blocked in every root and index spelling; a visible module is kept."""

    def test_a_held_out_module_is_blocked_in_every_spelling(self):
        names = ("Papers.arxiv_2608_00188.PolySpacesHermitian", "Paper.arxiv_2608_00188.Helpers",
                 "arxiv.2608.00188.Papers.arxiv_2608_00188.PolySpacesHermitian",
                 "papers.ARXIV_2608_00188.Unindexed.Sub", "Papers.arxiv_2608_00188", "arxiv_2608_00188")
        for name in names:
            with self.subTest(name=name):
                self.assertTrue(DENY.module_blocked(name))

    def test_a_held_out_file_stem_is_blocked_as_a_bare_name(self):
        for name in ("PolySpacesHermitian", "polyspaceshermitian", "PolySpacesHermitian.Sub"):
            with self.subTest(name=name):
                self.assertTrue(DENY.module_blocked(name))

    def test_visible_modules_are_kept(self):
        for name in (VISIBLE_MODULE, "Mathlib.Data.Real.Basic", VISIBLE_PAPER_MODULE,
                     "Papers.arxiv_2608_001880.Main", "Batteries.Data.List", "Lean.Elab.Command"):
            with self.subTest(name=name):
                self.assertFalse(DENY.module_blocked(name))

    def test_a_name_that_is_not_text_or_is_blank_is_blocked(self):
        for name in (None, 3, "", "   "):
            with self.subTest(name=name):
                self.assertTrue(DENY.module_blocked(name))

    def test_filter_imports_drops_held_out_entries_and_recounts(self):
        out = DENY.filter_imports(_imports_output(REPO, PUBLIC, IMPORTS_IN_FAKE))
        self.assertEqual([e["module"] for e in out["imports"]], [VISIBLE_MODULE, VISIBLE_PAPER_MODULE])
        self.assertEqual((out["import_count"], out["repo"], out["path"]), (2, REPO, PUBLIC))

    def test_filter_imports_refuses_an_output_it_cannot_read(self):
        for bad in ({"declarations": []}, {"imports": "Papers.arxiv_2608_00188.X"}, ["Papers.arxiv_2608_00188.X"]):
            with self.subTest(out=bad), self.assertRaises(OutputRefused):
                DENY.filter_imports(bad)

    def test_a_holding_directory_that_is_not_an_arxiv_id_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not an arXiv id directory"):
            Denylist([HELD], ["papers/held"])


class ImportsRouteTest(unittest.TestCase):
    def test_a_public_file_returns_only_its_visible_imports(self):
        out = json.loads(EnvTools(FakeEnv(), DENY).call("imports", {"repo": REPO, "path": PUBLIC}))
        self.assertEqual([e["module"] for e in out["imports"]], [VISIBLE_MODULE, VISIBLE_PAPER_MODULE])
        self.assertEqual(out["import_count"], 2)
        self.assertNotIn("PolySpacesHermitian", json.dumps(out))

    def test_an_imports_output_it_cannot_read_is_a_tool_error(self):
        class Unreadable(FakeEnv):
            def imports(self, repo, path):
                return ["Papers.arxiv_2608_00188.PolySpacesHermitian"]

        with self.assertRaises(ToolError):
            EnvTools(Unreadable(), DENY).call("imports", {"repo": REPO, "path": PUBLIC})


if __name__ == "__main__":
    unittest.main()
