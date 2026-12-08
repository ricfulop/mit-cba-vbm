"""Offline tests for resuming a run. Each row is on disk before the next task starts. A resumed run keeps the rows on
record, restores their spend, and runs again each task that has no answer.

    python3 -m unittest frontier_h2h.test_resume -v
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h.adapters import Adapter, CLIError, Completion, DryRunAdapter
from frontier_h2h.arms import Budget, BudgetExceeded
from frontier_h2h.pricing import Usage

MODEL = "claude-opus-5-5"
N_EVAL = 4


class _Scripted(Adapter):
    """A dry-run adapter with a hook before each call. The hook can raise to stand in for a crash or a CLI failure."""

    def __init__(self, log: Path, hook, answers: dict[str, str]) -> None:
        self.model = MODEL
        self._log = log
        self._hook = hook
        self._inner = DryRunAdapter(MODEL, answers)
        self.calls = 0
        self.rows_on_disk: list[int] = []

    def complete(self, messages, *, max_output_tokens, task_key=None):
        self.rows_on_disk.append(_lines(self._log))
        index = self.calls
        self.calls += 1
        if self._hook is not None:
            self._hook(index)
        return self._inner.complete(messages, max_output_tokens=max_output_tokens, task_key=task_key)


class _Overbilling(_Scripted):
    """Bills its second call at $5, far past the allowance that call was reserved at."""

    def complete(self, messages, *, max_output_tokens, task_key=None):
        comp = super().complete(messages, max_output_tokens=max_output_tokens, task_key=task_key)
        if self.calls == 2:  # the call just made is the second, index 1
            return Completion(text=comp.text, usage=comp.usage, stop_reason=comp.stop_reason, cost_usd=5.0)
        return comp


def _lines(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(out: Path, run_id: str, *extra: str, hook=None, adapter_cls=_Scripted) -> tuple[int, _Scripted]:
    """One dry run of the N_EVAL-task plain_rag pilot. Returns the exit code and the adapter that made the calls."""
    made: list[_Scripted] = []

    def build(model, args, answers):
        made.append(adapter_cls(out / run_id / run_h2h.RESULTS_FILE, hook, answers))
        return made[-1]

    argv = ["--n-eval", str(N_EVAL), "--models", MODEL, "--arms", "plain_rag",
            "--out", str(out), "--run-id", run_id, *extra]
    with mock.patch.object(run_h2h, "make_adapter", build), contextlib.redirect_stdout(io.StringIO()):
        code = run_h2h.main(argv)
    return code, made[-1]


class _RunTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.log = self.out / "r1" / run_h2h.RESULTS_FILE

    def summary(self) -> dict:
        return json.loads((self.out / "r1" / "summary.json").read_text(encoding="utf-8"))

    def refusal(self, *extra: str, run_id: str = "r1") -> str:
        """The message of a run that argparse refuses (exit code 2)."""
        err = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
            _run(self.out, run_id, *extra)
        self.assertEqual(ctx.exception.code, 2)
        return err.getvalue()

    def assert_spend_on_record(self, rows: list[dict]) -> None:
        """The summary's spend is the spend on every row on record, the superseded ones included."""
        self.assertAlmostEqual(self.summary()["budget"]["spent_usd"], sum(r["cost_usd"] for r in rows), delta=1e-5)


class FreshRunTests(_RunTest):
    def test_each_row_is_on_disk_before_the_next_call(self):
        code, adapter = _run(self.out, "r1")
        self.assertEqual(code, 0)
        self.assertEqual(adapter.rows_on_disk, list(range(N_EVAL)))  # before call k, k rows were on disk
        self.assertEqual(len(_rows(self.log)), N_EVAL)

    def test_a_fresh_run_refuses_a_run_dir_that_already_has_a_run(self):
        _run(self.out, "r1")
        self.assertIn("--resume", self.refusal())

    def test_the_header_records_what_the_rows_depend_on(self):
        _run(self.out, "r1")
        header = json.loads((self.out / "r1" / run_h2h.HEADER_FILE).read_text(encoding="utf-8"))
        self.assertEqual((header["top_k"], header["models"], header["arms"]), (8, [MODEL], ["plain_rag"]))
        self.assertEqual(header["max_output_tokens"], run_h2h.MAX_OUTPUT_TOKENS)


class ResumeTests(_RunTest):
    def test_a_crash_is_recorded_and_a_resume_runs_the_rest(self):
        def crash_on_third(index):
            if index == 2:
                raise RuntimeError("power cut")

        with self.assertRaises(RuntimeError):
            _run(self.out, "r1", hook=crash_on_third)
        rows = _rows(self.log)
        self.assertEqual(len(rows), 3)  # two answered tasks, then the task in flight
        self.assertEqual(rows[-1]["stop_reason"], "interrupted")
        self.assertGreater(rows[-1]["cost_usd"], 0)  # the call in flight is billed at its worst case

        code, second = _run(self.out, "r1", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual(second.calls, N_EVAL - 2)  # the interrupted task and the one after it
        rows = _rows(self.log)
        self.assertEqual(len(rows), N_EVAL + 1)  # the interrupted record stays on record, superseded
        summary = self.summary()
        self.assertEqual(summary["groups"][0]["n"], N_EVAL)
        self.assertEqual((summary["rows_on_record"], summary["superseded_rows"]), (N_EVAL + 1, 1))
        self.assert_spend_on_record(rows)

    def test_a_cli_error_runs_again_on_resume_and_the_last_row_counts(self):
        def cli_error_on_second(index):
            if index == 1:
                raise CLIError("claude exited 1 [subtype='error_max_tokens']")

        code, _ = _run(self.out, "r1", hook=cli_error_on_second)
        self.assertEqual(code, 0)
        self.assertEqual([r["stop_reason"] for r in _rows(self.log)].count("cli_error"), 1)
        code, second = _run(self.out, "r1", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual(second.calls, 1)  # only the task that got no answer
        rows = _rows(self.log)
        self.assertEqual(len(rows), N_EVAL + 1)  # the error row stays on record
        summary = self.summary()
        self.assertEqual(summary["groups"][0]["n"], N_EVAL)
        self.assertEqual((summary["rows_on_record"], summary["superseded_rows"]), (N_EVAL + 1, 1))
        self.assert_spend_on_record(rows)

    def test_a_torn_last_line_is_cut_off_before_the_run_goes_on(self):
        def crash_on_third(index):
            if index == 2:
                raise RuntimeError("power cut")

        with self.assertRaises(RuntimeError):
            _run(self.out, "r1", hook=crash_on_third)
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write('{"arm": "plain_rag", "mod')  # the start of a row, cut off by a hard kill
        code, _ = _run(self.out, "r1", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual(len(_rows(self.log)), N_EVAL + 1)  # every line parses: the fragment is gone

    def test_a_terminal_signal_records_the_task_in_flight_and_exits(self):
        def sigterm_on_second(index):
            if index == 1:
                os.kill(os.getpid(), signal.SIGTERM)

        with self.assertRaises(SystemExit) as ctx:
            _run(self.out, "r1", hook=sigterm_on_second)
        self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
        rows = _rows(self.log)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["stop_reason"], "interrupted")
        code, second = _run(self.out, "r1", "--resume")
        self.assertEqual(code, 0)
        self.assertEqual(second.calls, N_EVAL - 1)  # the interrupted task and the two after it

    def test_a_resume_with_different_settings_is_refused(self):
        _run(self.out, "r1")
        self.assertIn("top_k", self.refusal("--resume", "--top-k", "3"))

    def test_a_resume_at_another_output_cap_is_refused(self):
        # A run started at the old 8,192-token cap, resumed at the cap in force now.
        with mock.patch.object(run_h2h, "MAX_OUTPUT_TOKENS", 8192):
            _run(self.out, "r1")
        self.assertIn("max_output_tokens", self.refusal("--resume"))

    def test_a_resume_may_raise_the_usd_cap(self):
        _run(self.out, "r1")
        code, _ = _run(self.out, "r1", "--resume", "--max-usd", "6")
        self.assertEqual(code, 0)

    def test_a_resume_needs_a_run_to_continue(self):
        self.assertIn("nothing to resume", self.refusal("--resume", run_id="never"))


class OverrunTests(_RunTest):
    def test_an_overrun_on_record_is_still_counted_after_a_resume(self):
        def crash_on_fourth(index):
            if index == 3:
                raise RuntimeError("power cut")

        with self.assertRaises(RuntimeError):
            _run(self.out, "r1", "--max-usd", "50", hook=crash_on_fourth, adapter_cls=_Overbilling)
        on_record = sum(r["overrun_usd"] for r in _rows(self.log))
        self.assertGreater(on_record, 4.0)  # the $5 bill, less the allowance that call was reserved at

        code, _ = _run(self.out, "r1", "--resume", "--max-usd", "50")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(self.summary()["budget"]["overrun_usd"], on_record, places=5)


class _ToolThenCrash(Adapter):
    """Call 1 asks for a tool and is billed $5, far past its hold. Call 2 raises, so the task is interrupted mid-way."""

    def __init__(self, log: Path, hook, answers: dict[str, str]) -> None:
        self.model = MODEL
        self.calls = 0

    def complete(self, messages, *, max_output_tokens, task_key=None):
        self.calls += 1
        if self.calls == 1:
            text = json.dumps({"action": "tool", "tool": "search", "args": {"query": "dry run", "limit": 3}})
            return Completion(text=text, usage=Usage(input_tokens=100, output_tokens=20), stop_reason="end_turn",
                              cost_usd=5.0)
        raise RuntimeError("power cut")


class InterruptedOverrunTests(_RunTest):
    def test_an_overrun_on_an_earlier_call_of_an_interrupted_task_is_kept(self):
        # Boop's fixture (#18095): the task's first call overran its hold by about $4.21, and its second call was
        # interrupted. The interrupted record keeps that overrun, and so does the resumed summary.
        with self.assertRaises(RuntimeError):
            _run(self.out, "r1", "--arms", "plain_agent", "--max-usd", "50", adapter_cls=_ToolThenCrash)
        (interrupted,) = [r for r in _rows(self.log) if r["stop_reason"] == "interrupted"]
        self.assertGreater(interrupted["overrun_usd"], 4.0)
        self.assertLess(interrupted["overrun_usd"], 5.0)
        code, _ = _run(self.out, "r1", "--resume", "--arms", "plain_agent", "--max-usd", "50")
        self.assertEqual(code, 0)
        self.assertAlmostEqual(self.summary()["budget"]["overrun_usd"], interrupted["overrun_usd"], places=5)


class SettleLogTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "results.jsonl"

    def test_a_torn_last_line_is_cut_and_the_rows_before_it_kept(self):
        self.path.write_bytes(b'{"a": 1}\n{"a": 2}\n{"a": ')
        self.assertEqual(run_h2h.settle_log(self.path), [{"a": 1}, {"a": 2}])
        self.assertEqual(self.path.read_bytes(), b'{"a": 1}\n{"a": 2}\n')

    def test_an_intact_last_row_without_its_newline_is_kept_and_closed(self):
        self.path.write_bytes(b'{"a": 1}\n{"a": 2}')
        self.assertEqual(run_h2h.settle_log(self.path), [{"a": 1}, {"a": 2}])
        self.assertEqual(self.path.read_bytes(), b'{"a": 1}\n{"a": 2}\n')

    def test_a_bad_line_before_the_end_is_refused_and_left_alone(self):
        original = b'{"a": 1}\nnot json\n{"a": 3}\n'
        self.path.write_bytes(original)
        with self.assertRaises(ValueError):
            run_h2h.settle_log(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_an_empty_log_stays_empty(self):
        self.path.write_bytes(b"")
        self.assertEqual(run_h2h.settle_log(self.path), [])


class AnsweredTests(unittest.TestCase):
    def test_a_reply_answers_its_task_and_a_failed_call_does_not(self):
        self.assertTrue(run_h2h.answered({"stop_reason": "end_turn"}))
        self.assertTrue(run_h2h.answered({"stop_reason": "protocol_error"}))  # the model replied; the reply did not parse
        for stop in ("cli_error", "budget_halt", "interrupted"):
            self.assertFalse(run_h2h.answered({"stop_reason": stop}), stop)


class BudgetRestoreTests(unittest.TestCase):
    def test_restored_spend_counts_against_the_cap(self):
        budget = Budget(1.0)
        budget.restore(0.9)
        with self.assertRaises(BudgetExceeded):
            budget.reserve(MODEL, 1000, 10000)  # a worst case of $0.46 against the $0.1 left

    def test_a_restore_carries_the_overrun_on_record(self):
        budget = Budget(10.0)
        budget.restore(1.0, 0.25)
        self.assertEqual((budget.spent_usd, budget.overrun_usd), (1.0, 0.25))
        with self.assertRaises(ValueError):
            budget.restore(1.0, -0.1)

    def test_a_restore_is_refused_while_a_hold_is_open(self):
        budget = Budget(1.0)
        budget.reserve(MODEL, 1000, 1000)
        with self.assertRaises(RuntimeError):
            budget.restore(0.1)


if __name__ == "__main__":
    unittest.main()
