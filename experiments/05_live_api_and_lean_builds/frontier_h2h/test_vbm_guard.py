"""Offline tests for the VBM store under boop's retraction guard (2649b7c).

    python3 -m unittest frontier_h2h.test_vbm_guard -v

Every store scenario runs on SqliteVerifiedStore. The same scenarios run on the real
bridge when GIGALEAN_ROOT names a GigaLean checkout at 423f3d49 (no network needed).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h import store as store_module
from frontier_h2h.adapters import DryRunAdapter
from frontier_h2h.arms import AdmissionDenied, Budget, Checker, DryTools, VerifiedBlocks, run_task
from frontier_h2h.manifest import Task, dump_jsonl
from frontier_h2h.store import SqliteVerifiedStore, _ClosingConnection, closing_store, guard_class

REPO = "google-deepmind/formal-papers-2026"
PATH = "arxiv/2608.00188/Papers/arxiv_2608_00188/PolySpacesHermitian.lean"
OLD_PIN = "74af66e0efa81b88015ad1a417c9749fe05e2636"
NEW_PIN = "2" * 40
GUARD_TRIGGERS = {
    "guard_retracted_block_insert",
    "guard_retracted_block_update",
    "guard_verified_dependency_insert",
    "guard_verified_dependency_update",
}


def _task(prompt: str, pin: str = OLD_PIN, deps=((REPO, PATH),), task_id: str = "t") -> Task:
    return Task(task_id=task_id, domain="python", split="eval", prompt=prompt, expected="10",
                pinned_sha=pin, deps=tuple(deps))


class BlockIdTest(unittest.TestCase):
    def test_same_prompt_pin_and_deps_share_an_id(self):
        self.assertEqual(VerifiedBlocks.block_id(_task("p")),
                         VerifiedBlocks.block_id(_task("p", task_id="another-task-id")))

    def test_a_new_pin_gets_a_fresh_id(self):
        self.assertNotEqual(VerifiedBlocks.block_id(_task("p")), VerifiedBlocks.block_id(_task("p", pin=NEW_PIN)))

    def test_a_different_dependency_set_gets_a_fresh_id(self):
        wider = _task("p", deps=((REPO, PATH), ("repo-b", "B.lean")))
        self.assertNotEqual(VerifiedBlocks.block_id(_task("p")), VerifiedBlocks.block_id(wider))

    def test_dependency_order_does_not_change_the_id(self):
        a = _task("p", deps=((REPO, PATH), ("repo-b", "B.lean")))
        b = _task("p", deps=(("repo-b", "B.lean"), (REPO, PATH)))
        self.assertEqual(VerifiedBlocks.block_id(a), VerifiedBlocks.block_id(b))

    def test_prompts_that_differ_only_in_case_get_different_ids(self):
        upper = _task("How many uppercase letters are in 'A'?")
        lower = _task("How many uppercase letters are in 'a'?")
        self.assertNotEqual(VerifiedBlocks.block_id(upper), VerifiedBlocks.block_id(lower))

    def test_prompts_that_differ_only_in_spacing_get_different_ids(self):
        self.assertNotEqual(
            VerifiedBlocks.block_id(_task("Compute 2 plus 2.")), VerifiedBlocks.block_id(_task("Compute  2 plus 2."))
        )

    def test_domain_is_part_of_the_id(self):
        py = _task("p")
        lean = dataclasses.replace(py, domain="lean4", expected=None)
        self.assertNotEqual(VerifiedBlocks.block_id(py), VerifiedBlocks.block_id(lean))


class _StoreScenarios:
    """Scenarios for any store with the bridge's interface. A subclass supplies open_store()."""

    def open_store(self, path: Path):
        raise NotImplementedError

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = self.open_store(Path(tmp.name) / "blocks.sqlite")
        self.guard = guard_class()(self.store)
        self.blocks = VerifiedBlocks(self.store, self.guard)

    def test_guard_triggers_are_installed(self):
        with contextlib.closing(sqlite3.connect(self.store.db_path)) as conn:
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
        self.assertTrue(GUARD_TRIGGERS <= names, GUARD_TRIGGERS - names)

    def test_installing_the_guard_twice_is_harmless(self):
        guard_class()(self.store)

    def test_admitted_answer_is_reused(self):
        t = _task("Compute 4 plus 4 as an integer.")
        self.blocks.admit(t, "8")
        self.assertEqual(self.blocks.lookup(t), "8")

    def test_a_case_variant_prompt_is_never_served_another_prompts_block(self):
        upper = _task("How many uppercase letters are in 'A'?")
        lower = _task("How many uppercase letters are in 'a'?")
        self.blocks.admit(upper, "1")
        self.assertIsNone(self.blocks.lookup(lower))
        self.blocks.admit(lower, "0")
        self.assertEqual(self.blocks.lookup(lower), "0")
        self.assertEqual(self.blocks.lookup(upper), "1")

    def test_retracted_revision_stays_blocked(self):
        t = _task("Compute 5 plus 5 as an integer.")
        block_id = VerifiedBlocks.block_id(t)
        self.blocks.admit(t, "10")
        report = self.blocks.retract([(REPO, PATH, OLD_PIN)], "upstream revision withdrawn")
        self.assertEqual(report["retracted_blocks"], [block_id])
        self.assertIsNone(self.blocks.lookup(t))
        with self.assertRaisesRegex(AdmissionDenied, "retracted block ID cannot be reused"):
            self.blocks.admit(t, "10")
        self.assertEqual(self.store.get_block(block_id)["status"], "RETRACTED")

    def test_a_newer_revision_gets_a_fresh_id_and_is_admitted(self):
        old = _task("Compute 6 plus 6 as an integer.")
        new = dataclasses.replace(old, pinned_sha=NEW_PIN)
        self.blocks.admit(old, "12")
        self.blocks.retract([(REPO, PATH, OLD_PIN)], "old revision withdrawn")
        self.assertNotEqual(VerifiedBlocks.block_id(old), VerifiedBlocks.block_id(new))
        self.blocks.admit(new, "12")
        self.assertEqual(self.blocks.lookup(new), "12")
        self.assertIsNone(self.blocks.lookup(old))

    def test_a_retired_revision_refuses_a_new_block_and_leaves_none_behind(self):
        self.blocks.retract([(REPO, PATH, OLD_PIN)], "withdrawn before any admission")
        t = _task("Compute 7 plus 7 as an integer.")
        with self.assertRaisesRegex(AdmissionDenied, "retired upstream dependency"):
            self.blocks.admit(t, "14")
        self.assertIsNone(self.store.get_block(VerifiedBlocks.block_id(t)))

    def test_retracting_a_path_refuses_every_pin_of_it(self):
        old = _task("Compute 8 plus 8 as an integer.")
        new = dataclasses.replace(old, pinned_sha=NEW_PIN)
        self.blocks.admit(old, "16")
        self.blocks.admit(new, "16")
        report = self.blocks.retract([(REPO, PATH, None)], "whole path withdrawn")
        self.assertEqual(sorted(report["retracted_blocks"]),
                         sorted([VerifiedBlocks.block_id(old), VerifiedBlocks.block_id(new)]))
        later = _task("Compute 9 plus 9 as an integer.", pin=NEW_PIN)
        with self.assertRaisesRegex(AdmissionDenied, "retired upstream dependency"):
            self.blocks.admit(later, "18")

    def test_retracting_one_pin_leaves_other_pins_reusable(self):
        old = _task("Compute 2 plus 3 as an integer.")
        new = dataclasses.replace(old, pinned_sha=NEW_PIN)
        self.blocks.admit(old, "5")
        self.blocks.admit(new, "5")
        self.blocks.retract([(REPO, PATH, OLD_PIN)], "old pin only")
        self.assertIsNone(self.blocks.lookup(old))
        self.assertEqual(self.blocks.lookup(new), "5")

    def test_retract_refuses_a_pin_that_is_not_a_full_sha(self):
        with self.assertRaises(ValueError):
            self.blocks.retract([(REPO, PATH, "synthetic")], "bad pin")

    def test_other_integrity_errors_are_not_denials(self):
        class Broken:
            def register_block(self, *args, **kwargs):
                raise sqlite3.IntegrityError("UNIQUE constraint failed: blocks.block_id")

        blocks = VerifiedBlocks(Broken(), self.guard)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "UNIQUE"):
            blocks.admit(_task("Compute 1 plus 1 as an integer."), "2")

    def test_admission_through_the_arm_is_recorded(self):
        t = dataclasses.replace(_task("Compute 3 plus 3 as an integer."), expected="6")
        row = run_task("vbm_gigalean", t, DryRunAdapter("claude-opus-5-5", {t.key: "6"}),
                       budget=Budget(5), checker=Checker(), tools=DryTools(), blocks=self.blocks)
        self.assertTrue(row["admitted"])
        self.assertIsNone(row["admission_denied"])

    def test_a_denial_keeps_the_checker_result_on_the_row(self):
        t = dataclasses.replace(_task("Compute 10 plus 10 as an integer."), expected="20")
        self.blocks.retract([(REPO, PATH, OLD_PIN)], "withdrawn")
        row = run_task("vbm_gigalean", t, DryRunAdapter("claude-opus-5-5", {t.key: "20"}),
                       budget=Budget(5), checker=Checker(), tools=DryTools(), blocks=self.blocks)
        self.assertTrue(row["solved"])  # the checker passed the answer
        self.assertFalse(row["admitted"])
        self.assertFalse(row["reused"])
        self.assertIn("retired upstream dependency", row["admission_denied"])


class FixtureStoreTest(_StoreScenarios, unittest.TestCase):
    def open_store(self, path: Path):
        return SqliteVerifiedStore(path)


@unittest.skipUnless(os.environ.get("GIGALEAN_ROOT"), "set GIGALEAN_ROOT to a GigaLean checkout at 423f3d49")
class BridgeStoreTest(_StoreScenarios, unittest.TestCase):
    def open_store(self, path: Path):
        root = os.environ["GIGALEAN_ROOT"]
        if root not in sys.path:
            sys.path.insert(0, root)
        from gigalean.clm_bridge import CLMVerifiedStore

        return CLMVerifiedStore(path)


class ClosingConnectionTest(unittest.TestCase):
    """The bridge opens a connection per method and never closes it. The closing store must close every one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        with contextlib.closing(sqlite3.connect(self.dir / "c.sqlite")) as conn, conn:
            conn.execute("CREATE TABLE t (x INTEGER)")

    def _count(self) -> int:
        with contextlib.closing(sqlite3.connect(self.dir / "c.sqlite")) as conn:
            return conn.execute("SELECT COUNT(*) FROM t").fetchone()[0]

    def test_a_block_that_ends_normally_commits_and_closes(self):
        wrapper = _ClosingConnection(str(self.dir / "c.sqlite"))
        with wrapper as conn:
            conn.execute("INSERT INTO t VALUES (1)")
        self.assertEqual(self._count(), 1)
        with self.assertRaises(sqlite3.ProgrammingError):
            wrapper._conn.execute("SELECT 1")

    def test_a_block_that_raises_rolls_back_closes_and_reraises(self):
        wrapper = _ClosingConnection(str(self.dir / "c.sqlite"))
        with self.assertRaisesRegex(RuntimeError, "refused"):
            with wrapper as conn:
                conn.execute("INSERT INTO t VALUES (2)")
                raise RuntimeError("refused")
        self.assertEqual(self._count(), 0)
        with self.assertRaises(sqlite3.ProgrammingError):
            wrapper._conn.execute("SELECT 1")

    def test_every_connection_a_bridge_style_method_opens_is_closed(self):
        opened: list[_ClosingConnection] = []

        class Recording(_ClosingConnection):
            def __init__(self, path):
                super().__init__(path)
                opened.append(self)

        class BridgeShaped:
            """Every method opens `with self._connect() as conn`, as the bridge's methods do."""

            def __init__(self, db_path):
                self.db_path = Path(db_path)
                with self._connect() as conn:
                    conn.execute("CREATE TABLE IF NOT EXISTS blocks (block_id TEXT)")

            def _connect(self):
                raise AssertionError("the closing subclass replaces _connect")

            def count(self):
                with self._connect() as conn:
                    return conn.execute("SELECT COUNT(*) FROM blocks").fetchone()[0]

        with mock.patch.object(store_module, "_ClosingConnection", Recording):
            store = closing_store(BridgeShaped)(self.dir / "b.sqlite")
            self.assertEqual(store.count(), 0)
        self.assertEqual(len(opened), 2)  # one for the schema, one for the count
        for wrapper in opened:
            with self.subTest(wrapper=wrapper), self.assertRaises(sqlite3.ProgrammingError):
                wrapper._conn.execute("SELECT 1")


@unittest.skipUnless(os.environ.get("GIGALEAN_ROOT"), "set GIGALEAN_ROOT to a GigaLean checkout at 423f3d49")
class ClosingBridgeStoreTest(_StoreScenarios, unittest.TestCase):
    """Every store scenario on the real bridge, with each connection closed when its block ends."""

    def open_store(self, path: Path):
        root = os.environ["GIGALEAN_ROOT"]
        if root not in sys.path:
            sys.path.insert(0, root)
        from gigalean.clm_bridge import CLMVerifiedStore

        return closing_store(CLMVerifiedStore)(path)


@unittest.skipUnless(os.environ.get("GIGALEAN_ROOT"), "set GIGALEAN_ROOT to a GigaLean checkout at 423f3d49")
class LiveMakeStoreTest(unittest.TestCase):
    def test_the_live_store_is_the_closing_bridge_store_with_the_guard_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(live=True, gigalean_root=Path(os.environ["GIGALEAN_ROOT"]))
            store, _guard = run_h2h.make_store(Path(tmp) / "s.sqlite", args)
            self.assertEqual(type(store).__name__, "ClosingVerifiedStore")
            self.assertEqual(type(store).__mro__[1].__name__, "CLMVerifiedStore")
            with contextlib.closing(sqlite3.connect(store.db_path)) as conn:
                names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
        self.assertTrue(GUARD_TRIGGERS <= names)


class MakeStoreTest(unittest.TestCase):
    def test_dry_run_store_has_the_guard_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            store, _guard = run_h2h.make_store(Path(tmp) / "s.sqlite",
                                               argparse.Namespace(live=False, gigalean_root=None))
            self.assertIsInstance(store, SqliteVerifiedStore)
            with contextlib.closing(sqlite3.connect(store.db_path)) as conn:
                names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")}
        self.assertTrue(GUARD_TRIGGERS <= names)


class StaleStoreTest(unittest.TestCase):
    def test_a_reused_run_id_is_refused_before_any_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "m.jsonl"
            dump_jsonl([_task("Compute 3 plus 4 as an integer.")], manifest)
            out = Path(tmp) / "out"
            argv = ["--manifest", str(manifest), "--out", str(out), "--run-id", "t",
                    "--models", "claude-opus-5-5", "--arms", "vbm_gigalean"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(run_h2h.main(argv), 0)
            summary = json.loads((out / "t" / "summary.json").read_text())
            self.assertEqual(summary["groups"][0]["admission_denials"], 0)
            # A run dir that already has a run is refused first, and the refusal names the run to resume.
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                run_h2h.main(argv)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("already has a run", err.getvalue())
            # A store left with no run record (a crash before the header was written) is still refused before any call.
            (out / "t" / "run.json").unlink()
            (out / "t" / "results.jsonl").unlink()
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as stop:
                run_h2h.main(argv)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("store already exists", err.getvalue())


if __name__ == "__main__":
    unittest.main()
