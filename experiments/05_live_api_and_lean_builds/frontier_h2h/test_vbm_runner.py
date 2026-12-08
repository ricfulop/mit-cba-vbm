"""Offline end-to-end tests for the vbm_reuse runner (Lane 4C). Dependency writes run before any eval row. Each eval
row is served the verified code its stage allows. A resumed run keeps what it wrote and writes again only what has no
answer, and a composition that does not match the slice is refused before any model call.

    python3 -B -m unittest frontier_h2h.test_vbm_runner -v      (from experiments/05_live_api_and_lean_builds)
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h.adapters import Adapter, CLIError, Completion
from frontier_h2h.pricing import Usage

MODEL = "claude-opus-5-5"
PACK = "phase4-python-suite"
FOLD_CODE = "def fold_s1(x: int) -> int:\n    return x * 3 + 1\n"
TWICE_CODE = "def twice_s1(x: int) -> int:\n    return x * 2\n"
CODE = {"s100/fold_s1": FOLD_CODE, "s100/twice_s1": TWICE_CODE}
PACK_ROWS = (
    {"role": "train", "skill_id": "s100/fold_s1", "name": "fold_s1", "stage": 6, "retracted_at": None,
     "train": [[1, 4], [2, 7], [5, 16]], "prompt": "Write `def fold_s1(x: int) -> int`: return 3x + 1."},
    {"role": "train", "skill_id": "s100/twice_s1", "name": "twice_s1", "stage": 100, "retracted_at": None,
     "train": [[1, 2], [3, 6]], "prompt": "Write `def twice_s1(x: int) -> int`: return 2x."},
)
# Two compositions of the same two skills. twice_s1 is introduced at stage 100, so the
# stage-6 row is served fold_s1 only.
STAGE_6 = "comp:s100/eval_stage_6/fold_s1->twice_s1#e0"
STAGE_100 = "comp:s100/eval_stage_100/fold_s1->twice_s1#e0"
REPEAT_6 = STAGE_6 + "~r1"
# Each base task's prompt and expected answer: fold_s1(1) = 4 and twice_s1(4) = 8; fold_s1(2) = 7 and twice_s1(7) = 14.
PROMPTS = {
    STAGE_6: ("Return twice_s1(fold_s1(x)) for the integer x = 1.", "8"),
    STAGE_100: ("Return twice_s1(fold_s1(x)) for the integer x = 2.", "14"),
}
EXPECTED = dict(PROMPTS.values())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _eval_rows(*task_ids: str) -> list[dict]:
    """Manifest rows for eval tasks. A repeat takes its base task's prompt, as a declared repeat does."""
    rows = []
    for task_id in task_ids:
        prompt, expected = PROMPTS[task_id.split("~")[0]]
        rows.append({
            "task_id": task_id, "domain": "python", "split": "eval", "prompt": prompt, "expected": expected,
            "pinned_sha": "0" * 40, "deps": [[PACK, "s100/fold_s1"], [PACK, "s100/twice_s1"]], "synthetic": False,
        })
    return rows


def _receipt(repeats: tuple[dict, ...] = ()) -> dict:
    return {
        "comps": [
            {"comp_id": "s100/eval_stage_6/fold_s1->twice_s1", "eval_at_stage": 6, "inner": "s100/fold_s1",
             "outer": "s100/twice_s1"},
            {"comp_id": "s100/eval_stage_100/fold_s1->twice_s1", "eval_at_stage": 100, "inner": "s100/fold_s1",
             "outer": "s100/twice_s1"},
        ],
        "repeats": list(repeats),
    }


class _Solver(Adapter):
    """Writes each dependency's code from CODE and answers each eval row with its expected answer. Every call is logged
    as (task key, user message), in order, so a test can see what the model was sent. fail_on names a call that raises,
    as a crash would. cli_error names a call that fails as a CLI error, which the run records and goes on from."""

    def __init__(self, log: list[tuple[str, str]], fail_on: str | None = None, cli_error: str | None = None) -> None:
        self.model = MODEL
        self._log = log
        self._fail_on = fail_on
        self._cli_error = cli_error

    def complete(self, messages, *, max_output_tokens, task_key=None):
        user = messages[-1]["content"]
        self._log.append((task_key or "", user))
        if task_key is not None and task_key == self._fail_on:
            raise RuntimeError("power cut")
        if task_key is not None and task_key == self._cli_error:
            raise CLIError("timed out", billed_usd=0.02)
        if (task_key or "").startswith("dep:"):
            answer = CODE[task_key[len("dep:"):]]
        else:
            answer = EXPECTED[user.rsplit("TASK: ", 1)[-1]]
        text = json.dumps({"action": "final", "answer": answer})
        return Completion(text=text, usage=Usage(input_tokens=100, output_tokens=10), stop_reason="end_turn",
                          cost_usd=0.01)


class _Fixture(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.manifest = self.root / "eval.jsonl"
        self.pack = self.root / "pack.jsonl"
        self.receipt = self.root / "receipt.json"
        self.log: list[tuple[str, str]] = []
        self.write_inputs()

    def write_inputs(self, task_ids: tuple[str, ...] = (STAGE_6, STAGE_100), repeats: tuple[dict, ...] = (),
                     receipt: dict | None = None) -> None:
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in _eval_rows(*task_ids)), encoding="utf-8")
        self.pack.write_text("".join(json.dumps(row) + "\n" for row in PACK_ROWS), encoding="utf-8")
        self.receipt.write_text(json.dumps(receipt if receipt is not None else _receipt(repeats)), encoding="utf-8")

    def run_once(self, *extra: str, run_id: str = "r1", log: list | None = None, fail_on: str | None = None,
                 cli_error: str | None = None) -> int:
        calls = self.log if log is None else log

        def build(model, args, answers):
            return _Solver(calls, fail_on, cli_error)

        argv = ["--manifest", str(self.manifest), "--models", MODEL, "--arms", "vbm_reuse",
                "--dep-pack", str(self.pack), "--dep-receipt", str(self.receipt),
                "--out", str(self.out), "--run-id", run_id, *extra]
        with mock.patch.object(run_h2h, "make_adapter", build), contextlib.redirect_stdout(io.StringIO()):
            return run_h2h.main(argv)

    def run_dir(self, run_id: str = "r1") -> Path:
        return self.out / run_id

    def results(self) -> dict[str, dict]:
        return {r["task_id"]: r for r in _rows(self.run_dir() / run_h2h.RESULTS_FILE)}

    def dependencies(self) -> list[dict]:
        return _rows(self.run_dir() / run_h2h.DEPENDENCIES_FILE)

    def summary(self) -> dict:
        return json.loads((self.run_dir() / "summary.json").read_text(encoding="utf-8"))


class FreshRunTests(_Fixture):
    def test_every_dependency_is_written_and_admitted_before_any_eval_row_is_answered(self):
        self.assertEqual(self.run_once(), 0)
        keys = [key for key, _ in self.log]
        self.assertEqual(keys[:2], ["dep:s100/fold_s1", "dep:s100/twice_s1"])
        self.assertFalse(any(key.startswith("dep:") for key in keys[2:]))
        self.assertEqual(len(keys), 4)  # two dependency writes, then one call per eval row
        self.assertEqual([r["skill_id"] for r in self.dependencies()], ["s100/fold_s1", "s100/twice_s1"])
        self.assertEqual([r["code"] for r in self.dependencies()], [FOLD_CODE, TWICE_CODE])
        self.assertTrue(all(r["admitted"] for r in self.dependencies()))

    def test_each_eval_row_is_served_the_code_its_stage_allows_ahead_of_its_prompt(self):
        self.assertEqual(self.run_once(), 0)
        rows = self.results()
        self.assertEqual((rows[STAGE_6]["eval_stage"], rows[STAGE_100]["eval_stage"]), (6, 100))
        self.assertEqual(rows[STAGE_6]["injected_skills"], ["s100/fold_s1"])
        self.assertEqual(rows[STAGE_100]["injected_skills"], ["s100/fold_s1", "s100/twice_s1"])
        self.assertTrue(all(r["solved"] for r in rows.values()), rows)
        sent = {user.rsplit("TASK: ", 1)[-1]: user for key, user in self.log if not key.startswith("dep:")}
        at_6 = sent[PROMPTS[STAGE_6][0]]
        at_100 = sent[PROMPTS[STAGE_100][0]]
        self.assertTrue(at_6.startswith("VERIFIED DEPENDENCY CODE"))
        self.assertIn(FOLD_CODE.rstrip(), at_6)
        self.assertNotIn(TWICE_CODE.rstrip(), at_6)  # twice_s1 is not introduced until stage 100
        self.assertIn(TWICE_CODE.rstrip(), at_100)

    def test_the_header_pins_the_dependency_pack_and_receipt_and_the_summary_counts_the_writes(self):
        self.assertEqual(self.run_once(), 0)
        header = json.loads((self.run_dir() / run_h2h.HEADER_FILE).read_text(encoding="utf-8"))
        self.assertEqual(
            (header["dep_pack_sha256"], header["dep_receipt_sha256"]), (_sha(self.pack), _sha(self.receipt)),
        )
        self.assertEqual(self.summary()["dependencies"], {
            "skills": 2, "written_rows": 2, "admitted": 2, "unanswered_skills": [], "held_rows": 0,
        })

    def test_a_declared_repeat_is_served_like_its_original(self):
        self.write_inputs(task_ids=(STAGE_6, STAGE_100, REPEAT_6),
                          repeats=({"repeat_task_id": REPEAT_6, "of": STAGE_6, "eval_stage": 6},))
        self.assertEqual(self.run_once(), 0)
        rows = self.results()
        self.assertEqual(len(rows), 3)
        self.assertEqual((rows[REPEAT_6]["eval_stage"], rows[REPEAT_6]["injected_skills"]), (6, ["s100/fold_s1"]))
        self.assertTrue(rows[REPEAT_6]["solved"])


class ConcurrentRunTests(_Fixture):
    def test_two_workers_still_write_every_dependency_before_any_eval_row(self):
        self.assertEqual(self.run_once("--workers", "2"), 0)
        keys = [key for key, _ in self.log]
        self.assertEqual(sorted(keys[:2]), ["dep:s100/fold_s1", "dep:s100/twice_s1"])
        self.assertFalse(any(key.startswith("dep:") for key in keys[2:]))
        self.assertEqual(sorted(r["skill_id"] for r in self.dependencies()), ["s100/fold_s1", "s100/twice_s1"])
        self.assertTrue(all(r["solved"] for r in self.results().values()))


class ResumeTests(_Fixture):
    def test_a_crash_during_a_dependency_write_is_recorded_and_only_that_skill_is_written_again(self):
        with self.assertRaises(RuntimeError):
            self.run_once(fail_on="dep:s100/twice_s1")
        self.assertEqual([(r["skill_id"], r["stop_reason"]) for r in self.dependencies()],
                         [("s100/fold_s1", "end_turn"), ("s100/twice_s1", "interrupted")])
        self.assertGreater(self.dependencies()[-1]["cost_usd"], 0)  # the call in flight is billed at its worst case
        resumed: list[tuple[str, str]] = []
        self.assertEqual(self.run_once("--resume", log=resumed), 0)
        keys = [key for key, _ in resumed]
        self.assertEqual(keys[0], "dep:s100/twice_s1")
        self.assertEqual(sum(key.startswith("dep:") for key in keys), 1)  # fold_s1 is kept, not written again
        self.assertEqual(len(keys), 3)  # one dependency write, then the two eval rows

    def test_the_spend_on_record_counts_toward_the_cap_of_a_resumed_run(self):
        with self.assertRaises(RuntimeError):
            self.run_once(fail_on="dep:s100/twice_s1")
        self.assertEqual(self.run_once("--resume", log=[]), 0)
        recorded = sum(r["cost_usd"] for r in self.dependencies() + list(self.results().values()))
        self.assertAlmostEqual(self.summary()["budget"]["spent_usd"], recorded, delta=1e-5)

    def test_a_resume_of_a_finished_run_makes_no_model_call(self):
        self.assertEqual(self.run_once(), 0)
        resumed: list[tuple[str, str]] = []
        self.assertEqual(self.run_once("--resume", log=resumed), 0)
        self.assertEqual(resumed, [])


class RefusalTests(_Fixture):
    def test_a_composition_whose_skills_differ_from_the_task_deps_is_refused_before_any_model_call(self):
        receipt = _receipt()
        receipt["comps"][1]["outer"] = "s100/other_s1"  # the composition now names a skill the task does not use
        self.write_inputs(receipt=receipt)
        err = io.StringIO()
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(err):
            self.run_once()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("dependency inputs refused", err.getvalue())
        self.assertEqual(self.log, [])
        self.assertFalse(self.run_dir().exists())  # no run directory either

    def test_a_repeat_the_receipt_does_not_declare_is_refused_before_any_model_call(self):
        self.write_inputs(task_ids=(STAGE_6, STAGE_100, REPEAT_6))  # the receipt lists no repeats
        err = io.StringIO()
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(err):
            self.run_once()
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("does not declare", err.getvalue())
        self.assertEqual(self.log, [])


class HeldRowTests(_Fixture):
    """A dependency whose write did not answer holds the vbm_reuse rows it would serve."""

    def test_a_dependency_whose_write_errors_holds_the_rows_that_would_be_served_it(self):
        self.assertEqual(self.run_once(cli_error="dep:s100/twice_s1"), 0)
        self.assertEqual([(r["skill_id"], r["stop_reason"]) for r in self.dependencies()],
                         [("s100/fold_s1", "end_turn"), ("s100/twice_s1", "cli_error")])
        rows = self.results()
        # twice_s1 is not served at stage 6, so that row runs; STAGE_100 is served it, so it waits
        self.assertEqual(list(rows), [STAGE_6])
        self.assertEqual(rows[STAGE_6]["injected_skills"], ["s100/fold_s1"])
        self.assertEqual(self.summary()["dependencies"]["held_rows"], 1)
        self.assertEqual(self.summary()["dependencies"]["unanswered_skills"], ["s100/twice_s1"])

    def test_a_resume_writes_the_held_dependency_and_then_runs_its_row_with_the_block(self):
        self.run_once(cli_error="dep:s100/twice_s1")
        resumed: list[tuple[str, str]] = []
        self.assertEqual(self.run_once("--resume", log=resumed), 0)
        keys = [key for key, _ in resumed]
        self.assertEqual(keys[0], "dep:s100/twice_s1")  # the held dependency is written again
        self.assertEqual(len(keys), 2)  # then the one held row; STAGE_6 was answered on the first run
        rows = self.results()
        self.assertEqual(sorted(rows), sorted([STAGE_6, STAGE_100]))
        self.assertEqual(rows[STAGE_100]["injected_skills"], ["s100/fold_s1", "s100/twice_s1"])
        self.assertEqual(rows[STAGE_6]["injected_skills"], ["s100/fold_s1"])
        self.assertEqual(self.summary()["dependencies"]["held_rows"], 0)


class ResumeRefusalTests(_Fixture):
    def test_a_resumed_run_refuses_a_dependency_pack_that_has_changed(self):
        self.assertEqual(self.run_once(), 0)
        self.pack.write_text(self.pack.read_text(encoding="utf-8") + "\n", encoding="utf-8")  # same skills, other bytes
        err = io.StringIO()
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(err):
            self.run_once("--resume")
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("dep_pack_sha256", err.getvalue())


if __name__ == "__main__":
    unittest.main()
