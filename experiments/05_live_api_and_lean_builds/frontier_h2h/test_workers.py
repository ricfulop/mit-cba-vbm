"""Offline tests for running tasks at more than one worker (Lane 4C, Fix 3).

One worker runs the tasks in order, as before. More run the model calls in parallel, and each row must match the row an
in-order run records. Tool calls, Lean checks and the verified-block store are serialized, and the interrupted record
of a task carries that task's own spend.

    python3 -m unittest frontier_h2h.test_workers -v
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h.adapters import Adapter, Completion
from frontier_h2h.arms import (
    MAX_OUTPUT_TOKENS, Budget, BudgetExceeded, Checker, EnvTools, VerifiedBlocks, worst_case_usd,
)
from frontier_h2h.denylist import Denylist
from frontier_h2h.manifest import synthetic_manifest
from frontier_h2h.pricing import Usage

MODEL = "claude-opus-5-5"
N_EVAL = 8


def _eval_tasks():
    return [t for t in synthetic_manifest(N_EVAL) if t.split == "eval"]


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class _Stats:
    """How many calls are in flight at once, so a test can see whether the calls overlapped."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.in_flight = 0
        self.most = 0

    def enter(self) -> None:
        with self._lock:
            self.in_flight += 1
            self.most = max(self.most, self.in_flight)

    def leave(self) -> None:
        with self._lock:
            self.in_flight -= 1


def _reply(answers: dict[str, str], key: str) -> str:
    """A final answer that depends only on the task key: right for every second key, wrong for the rest."""
    right = sum(map(ord, key)) % 2 == 0
    return json.dumps({"action": "final", "answer": answers.get(key, "") if right else "WRONG"})


class _Pure(Adapter):
    """Pauses, then answers from the task key alone, so concurrent calls finish out of order."""

    def __init__(self, answers: dict[str, str], stats: _Stats) -> None:
        self.model = MODEL
        self._answers = answers
        self._stats = stats

    def complete(self, messages, *, max_output_tokens, task_key=None):
        self._stats.enter()
        try:
            time.sleep(0.05)
            text = _reply(self._answers, task_key or "")
        finally:
            self._stats.leave()
        usage = Usage(input_tokens=sum(len(m["content"]) for m in messages) // 4, output_tokens=20)
        return Completion(text=text, usage=usage, stop_reason="end_turn")


class _Priced(Adapter):
    """Bills each call `cost` (default $0.50) after `pause` seconds in flight. The task named by `fail_key` pauses, then
    raises, once the others finish."""

    def __init__(self, answers: dict[str, str], fail_key: str | None = None, cost: float = 0.5,
                 pause: float = 0.0) -> None:
        self.model = MODEL
        self._answers = answers
        self._fail_key = fail_key
        self._cost = cost
        self._pause = pause

    def complete(self, messages, *, max_output_tokens, task_key=None):
        if task_key is not None and task_key == self._fail_key:
            time.sleep(0.3)
            raise RuntimeError("the call failed in flight")
        time.sleep(self._pause)  # the hold stays open while the call is in flight
        text = json.dumps({"action": "final", "answer": self._answers.get(task_key or "", "")})
        return Completion(text=text, usage=Usage(input_tokens=100, output_tokens=20), stop_reason="end_turn",
                          cost_usd=self._cost)


class _Busy:
    """Counts the calls inside it at once, and pauses inside each, so overlapping calls would show."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.inside = 0
        self.most = 0

    def visit(self) -> None:
        with self._lock:
            self.inside += 1
            self.most = max(self.most, self.inside)
        time.sleep(0.01)
        with self._lock:
            self.inside -= 1


class _BusyStore:
    def __init__(self, busy: _Busy) -> None:
        self._busy = busy

    def get_block(self, block_id):
        self._busy.visit()
        return None


class _BusyEnv:
    def __init__(self, busy: _Busy) -> None:
        self._busy = busy

    def search(self, query, limit=10):
        self._busy.visit()
        return []


class _BusyLean:
    def __init__(self, busy: _Busy) -> None:
        self._busy = busy

    def check(self, task, answer):
        self._busy.visit()
        return True


class _Mixed(Adapter):
    """Bills the task named by `bill_key` at $5, far past its hold. The task named by `fail_key` pauses, then raises.
    Every other call is billed $0.50."""

    def __init__(self, answers: dict[str, str], bill_key: str, fail_key: str) -> None:
        self.model = MODEL
        self._answers = answers
        self._bill_key = bill_key
        self._fail_key = fail_key

    def complete(self, messages, *, max_output_tokens, task_key=None):
        if task_key == self._fail_key:
            time.sleep(0.3)
            raise RuntimeError("the call failed in flight")
        cost = 5.0 if task_key == self._bill_key else 0.5
        text = json.dumps({"action": "final", "answer": self._answers.get(task_key or "", "")})
        return Completion(text=text, usage=Usage(input_tokens=100, output_tokens=20), stop_reason="end_turn",
                          cost_usd=cost)


def _run(out: Path, run_id: str, make, *extra: str) -> int:
    """One run of N_EVAL synthetic plain_rag tasks. `make(answers)` builds the adapter. Later flags win."""

    def build(model, args, answers):
        return make(answers)

    argv = ["--n-eval", str(N_EVAL), "--models", MODEL, "--arms", "plain_rag", "--max-usd", "50",
            "--out", str(out), "--run-id", run_id, *extra]
    with mock.patch.object(run_h2h, "make_adapter", build), contextlib.redirect_stdout(io.StringIO()):
        return run_h2h.main(argv)


class _TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def log(self, run_id: str) -> Path:
        return self.out / run_id / run_h2h.RESULTS_FILE

    def summary(self, run_id: str) -> dict:
        return json.loads((self.out / run_id / "summary.json").read_text(encoding="utf-8"))


class WorkerArgumentTests(_TempDirTest):
    def test_the_worker_count_is_from_one_to_six(self):
        for bad in ("0", "7"):
            err = io.StringIO()
            with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
                _run(self.out, f"bad-{bad}", lambda answers: _Pure(answers, _Stats()), "--workers", bad)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("--workers must be from 1 to 6", err.getvalue())


class ConcurrentRunTests(_TempDirTest):
    def test_four_workers_record_the_rows_an_in_order_run_records(self):
        serial_stats, parallel_stats = _Stats(), _Stats()
        self.assertEqual(_run(self.out, "serial", lambda a: _Pure(a, serial_stats)), 0)
        self.assertEqual(_run(self.out, "parallel", lambda a: _Pure(a, parallel_stats), "--workers", "4"), 0)

        serial = {r["task_id"]: r for r in _rows(self.log("serial"))}
        parallel_rows = _rows(self.log("parallel"))
        parallel = {r["task_id"]: r for r in parallel_rows}
        self.assertEqual(len(parallel_rows), N_EVAL)  # every task once, none twice
        self.assertEqual(set(parallel), set(serial))
        for task_id, row in serial.items():
            for field in ("arm", "model", "solved", "stop_reason", "answer", "cost_usd", "calls", "usage"):
                self.assertEqual(parallel[task_id][field], row[field], (task_id, field))
        self.assertEqual(serial_stats.most, 1)
        self.assertGreaterEqual(parallel_stats.most, 2)  # the calls did overlap
        self.assertEqual(self.summary("parallel")["workers"], 4)

    def test_concurrent_reservations_never_cross_the_cap(self):
        self.assertEqual(_run(self.out, "capped", lambda a: _Priced(a), "--workers", "4", "--max-usd", "2"), 0)
        rows = _rows(self.log("capped"))
        calls = sum(r["calls"] for r in rows)
        halts = sum(bool(r["budget_halt"]) for r in rows)
        # Each call settles at $0.50, so no more than four fit under a $2 cap. The rest are halted, without a call.
        self.assertLessEqual(calls, 4)
        self.assertGreaterEqual(halts, N_EVAL - 4)
        self.assertLessEqual(self.summary("capped")["budget"]["spent_usd"], 2.0 + 1e-9)

    def test_a_reservation_blocked_by_open_holds_waits_instead_of_halting(self):
        # Each call holds about $0.79 and settles at $0.01, so all eight fit a $1.10 cap one call at a time. With four
        # workers, each call in flight for 50 ms, the second reservation is blocked by the first hold, not by spend,
        # so it must wait, not halt.
        tight = ("--max-usd", "1.10")
        self.assertEqual(_run(self.out, "serial-tight", lambda a: _Priced(a, cost=0.01, pause=0.05), *tight), 0)
        self.assertEqual(_run(self.out, "parallel-tight", lambda a: _Priced(a, cost=0.01, pause=0.05), "--workers",
                              "4", *tight), 0)
        for run_id in ("serial-tight", "parallel-tight"):
            rows = _rows(self.log(run_id))
            self.assertEqual(sum(bool(r["budget_halt"]) for r in rows), 0, run_id)
            self.assertEqual(sum(r["calls"] for r in rows), N_EVAL, run_id)

    def test_a_failing_task_records_only_its_own_spend(self):
        fail_key = sorted(t.key for t in _eval_tasks())[1]
        with self.assertRaises(RuntimeError):
            _run(self.out, "crash", lambda a: _Priced(a, fail_key), "--workers", "2")
        interrupted = [r for r in _rows(self.log("crash")) if r["stop_reason"] == "interrupted"]
        self.assertEqual(len(interrupted), 1)
        # The one call in flight, settled at its worst case: about $0.79. The $0.50 of a task that finished alongside
        # it must not be in this record.
        self.assertGreater(interrupted[0]["cost_usd"], 0.75)
        self.assertLess(interrupted[0]["cost_usd"], 0.80)
        self.assertEqual(interrupted[0]["overrun_usd"], 0.0)

    def test_another_workers_overrun_stays_out_of_an_interrupted_row(self):
        ordered = _eval_tasks()  # at two workers the first two in the queue start together
        bill, fail = ordered[0], ordered[1]
        with self.assertRaises(RuntimeError):
            _run(self.out, "mixed", lambda a: _Mixed(a, bill.key, fail.key), "--workers", "2")
        rows = {r["task_id"]: r for r in _rows(self.log("mixed"))}
        # The billed call overran its hold by about $4.21 on its own row. The failing task's record must not take it,
        # even when that settlement lands while the failing call is in flight.
        self.assertGreater(rows[bill.task_id]["overrun_usd"], 4.0)
        self.assertEqual(rows[fail.task_id]["stop_reason"], "interrupted")
        self.assertEqual(rows[fail.task_id]["overrun_usd"], 0.0)


class BudgetWaitTests(unittest.TestCase):
    def test_a_refusal_while_holds_are_open_waits_for_their_settlement(self):
        worst = worst_case_usd(MODEL, 1000, MAX_OUTPUT_TOKENS)
        budget = Budget(cap_usd=2.5 * worst)
        first = budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)
        budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)  # two holds open: 2 worst of 2.5 worst
        with self.assertRaises(BudgetExceeded):
            budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)  # without wait, the refusal comes at once
        outcome: dict[str, object] = {}

        def third() -> None:
            try:
                outcome["ticket"] = budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS, wait=True)  # 3 worst would cross
            except BudgetExceeded as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=third, daemon=True)
        thread.start()
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())  # blocked by the open holds, not refused
        budget.charge(MODEL, Usage(), ticket=first, cost=0.0)  # the first hold settles well below its worst case
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertIn("ticket", outcome)

    def test_a_waiting_reservation_is_not_stalled_by_a_non_finite_settlement(self):
        worst = worst_case_usd(MODEL, 1000, MAX_OUTPUT_TOKENS)
        budget = Budget(cap_usd=1.5 * worst)
        ticket = budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)
        outcome: dict[str, object] = {}

        def waiter() -> None:
            try:
                outcome["ticket"] = budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS, wait=True)
            except BudgetExceeded as exc:
                outcome["error"] = exc

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        time.sleep(0.05)
        self.assertTrue(thread.is_alive())  # blocked by the open hold
        budget.charge(MODEL, Usage(), ticket=ticket, cost=float("nan"))  # settles at its hold: spend is one worst
        thread.join(timeout=10)
        self.assertFalse(thread.is_alive())  # refused, not stalled: 2 worst would cross 1.5 worst with nothing held
        self.assertIn("error", outcome)

    def test_a_refusal_with_no_hold_open_stays_final(self):
        worst = worst_case_usd(MODEL, 1000, MAX_OUTPUT_TOKENS)
        budget = Budget(cap_usd=1.5 * worst)
        ticket = budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)
        budget.charge(MODEL, Usage(), ticket=ticket, cost=worst)  # spent a whole hold
        with self.assertRaises(BudgetExceeded):
            budget.reserve(MODEL, 1000, MAX_OUTPUT_TOKENS)  # 2 worst would cross 1.5 worst, and nothing is held
        self.assertEqual(budget.held_usd, 0.0)


class SharedBlockTests(_TempDirTest):
    def test_tasks_that_share_a_block_are_named_in_a_store_arm_only(self):
        task = _eval_tasks()[0]
        twin = dataclasses.replace(task, task_id=task.task_id + "-twin")
        block = f"{MODEL}:{VerifiedBlocks.block_id(task)}"
        self.assertEqual(run_h2h.shared_block_ids([MODEL], ["vbm_gigalean"], [task, twin]), [block])
        self.assertEqual(run_h2h.shared_block_ids([MODEL], ["plain_rag"], [task, twin]), [])
        self.assertEqual(run_h2h.shared_block_ids([MODEL], ["vbm_gigalean"], [task]), [])

    def test_a_run_with_a_shared_block_is_refused_above_one_worker(self):
        base = _eval_tasks()
        twin = dataclasses.replace(base[0], task_id=base[0].task_id + "-twin")
        err = io.StringIO()
        # check_splits refuses duplicate prompts first, so it is set aside here to reach the gate itself.
        with mock.patch.object(run_h2h, "load_tasks", return_value=(base + [twin], [], [])):
            with mock.patch.object(run_h2h, "check_splits", return_value={}):
                with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
                    run_h2h.main(["--n-eval", str(N_EVAL), "--models", MODEL, "--arms", "vbm_gigalean",
                                  "--workers", "2", "--out", str(self.out), "--run-id", "shared"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("would race", err.getvalue())
        self.assertFalse((self.out / "shared").exists())  # refused before the run directory exists


class SerializationTests(unittest.TestCase):
    def test_store_calls_arrive_one_at_a_time(self):
        busy = _Busy()
        blocks = VerifiedBlocks(_BusyStore(busy), guard=None)
        task = _eval_tasks()[0]
        threads = [threading.Thread(target=blocks.lookup, args=(task,)) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(busy.most, 1)

    def test_tool_calls_reach_the_env_one_at_a_time(self):
        busy = _Busy()
        tools = EnvTools(_BusyEnv(busy), Denylist(["held/paper.lean"], ["arxiv/0000.00000"]))
        threads = [threading.Thread(target=tools.call, args=("search", {"query": "lemma"})) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(busy.most, 1)

    def test_lean_checks_run_one_at_a_time(self):
        busy = _Busy()
        checker = Checker(lean=_BusyLean(busy))
        task = dataclasses.replace(_eval_tasks()[0], domain="lean4")
        threads = [threading.Thread(target=checker.check, args=(task, "simp")) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(busy.most, 1)


if __name__ == "__main__":
    unittest.main()
