"""Offline tests for the zero-key CLI adapter. A fake `claude` executable stands in for the real CLI; no network.

Run from experiments/05_live_api_and_lean_builds/:

    python3 -m unittest frontier_h2h.test_cli_adapters -v
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from frontier_h2h import run_h2h
from frontier_h2h.adapters import CLIError, ClaudeCLIAdapter, DryRunAdapter, render_transcript
from frontier_h2h.arms import Budget, Checker, DryTools, run_task, worst_case_usd
from frontier_h2h.manifest import Task
from frontier_h2h.pricing import Usage, cost_usd

# Replays the JSON shape of the real CLI (fields taken from a live canary) and records how it was launched.
FAKE_CLAUDE = """#!PYTHON
import json, os, sys, time

if "--version" in sys.argv:
    print("fake-claude 0.0 (test)")
    raise SystemExit(0)
prompt = sys.stdin.read()
cwd = os.getcwd()
log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "w", encoding="utf-8") as fh:
        json.dump({"argv": sys.argv[1:], "stdin": prompt, "cwd": cwd,
                   "cwd_entries": sorted(os.listdir(cwd)), "env_keys": sorted(os.environ),
                   "env_output_cap": os.environ.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS")}, fh)
mode = os.environ.get("FAKE_CLAUDE_MODE", "success")
if mode == "exit":
    sys.stderr.write("boom")
    raise SystemExit(3)
if mode == "not_json":
    print("not json at all")
    raise SystemExit(0)
if mode == "sleep":
    time.sleep(3)
if mode == "exit_json":
    # The CLI reports a failed call on stdout as JSON, and exits 1.
    print(json.dumps({"type": "result", "subtype": "error_max_tokens", "is_error": True,
                      "stop_reason": "max_tokens", "num_turns": 1, "permission_denials": [],
                      "usage": {"output_tokens": 8192}}))
    raise SystemExit(1)
side = {"inputTokens": 1328, "outputTokens": 17, "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0, "costUSD": 0.0001413}
billed = {"claude-opus-5-5": {"inputTokens": 2, "outputTokens": 93, "cacheReadInputTokens": 0,
                              "cacheCreationInputTokens": 1320, "costUSD": 0.012428},
          "claude-haiku-5-5": side}
if mode == "unknown_model":
    billed["claude-sonnet-x"] = dict(side)
if mode == "no_main":
    del billed["claude-opus-5-5"]
result = {"type": "result", "subtype": "success", "is_error": False,
          "result": os.environ.get("FAKE_CLAUDE_RESULT", "OK"), "stop_reason": "end_turn",
          "num_turns": 1, "permission_denials": [],
          "total_cost_usd": float(os.environ.get("FAKE_CLAUDE_TOTAL", "0.0125693")),
          "usage": {"input_tokens": 2, "cache_creation_input_tokens": 1320,
                    "cache_read_input_tokens": 0, "output_tokens": 93},
          "modelUsage": billed}
if mode == "is_error":
    result.update(is_error=True, subtype="error_during_execution")
if mode == "two_turns":
    result["num_turns"] = 2
if mode == "denied":
    result["permission_denials"] = [{"tool_name": "Bash"}]
print(json.dumps(result))
"""

SYSTEM_AND_QUESTION = [
    {"role": "system", "content": "SYS"},
    {"role": "user", "content": "Compute 2 plus 2."},
]


class FakeClaude:
    """Writes the fake executable into a directory and names the file where each launch is recorded."""

    def __init__(self, directory: Path) -> None:
        self.path = directory / "claude"
        self.path.write_text(FAKE_CLAUDE.replace("PYTHON", sys.executable), encoding="utf-8")
        self.path.chmod(self.path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        self.log = directory / "launch.json"

    def env(self, mode: str = "success", **extra: str) -> dict[str, str]:
        return {"FAKE_CLAUDE_MODE": mode, "FAKE_CLAUDE_LOG": str(self.log), **extra}

    def recorded(self) -> dict:
        return json.loads(self.log.read_text(encoding="utf-8"))


class _CLITest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.fake = FakeClaude(Path(tmp.name))

    def run_call(self, messages, *, mode="success", adapter_kwargs=None, **env):
        # The adapter is built inside the patched environment, as a live run builds it.
        with mock.patch.dict(os.environ, self.fake.env(mode, **env)):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path), **(adapter_kwargs or {}))
            completion = adapter.complete(messages, max_output_tokens=4096)
        return adapter, completion


class ClaudeCLICallTests(_CLITest):
    def test_tools_mcp_skills_and_session_persistence_are_off(self):
        self.run_call(SYSTEM_AND_QUESTION)
        argv = self.fake.recorded()["argv"]
        self.assertIn("-p", argv)
        self.assertEqual(argv[argv.index("--model") + 1], "claude-opus-5-5")
        self.assertEqual(argv[argv.index("--effort") + 1], "high")
        self.assertEqual(argv[argv.index("--output-format") + 1], "json")
        self.assertEqual(argv[argv.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", argv)
        self.assertEqual(argv[argv.index("--mcp-config") + 1], '{"mcpServers":{}}')
        self.assertIn("--disable-slash-commands", argv)
        self.assertIn("--no-session-persistence", argv)
        self.assertEqual(argv[argv.index("--system-prompt") + 1], "SYS")
        self.assertNotIn("--bare", argv)  # --bare would refuse the subscription login

    def test_each_call_runs_in_a_fresh_empty_directory_outside_the_repository(self):
        self.run_call(SYSTEM_AND_QUESTION)
        call = self.fake.recorded()
        self.assertEqual(call["cwd_entries"], [])
        self.assertNotEqual(Path(call["cwd"]).resolve(), Path.cwd().resolve())
        self.assertFalse(Path(call["cwd"]).exists())  # removed once the call returns

    def test_api_key_variables_never_reach_the_child(self):
        adapter, _ = self.run_call(SYSTEM_AND_QUESTION, ANTHROPIC_API_KEY="test-not-a-key")
        self.assertNotIn("ANTHROPIC_API_KEY", self.fake.recorded()["env_keys"])
        self.assertIn("ANTHROPIC_API_KEY", adapter.audit["stripped_env"])

    def test_a_lone_user_turn_is_sent_unchanged_on_stdin(self):
        self.run_call(SYSTEM_AND_QUESTION)
        self.assertEqual(self.fake.recorded()["stdin"], "Compute 2 plus 2.")

    def test_a_longer_history_is_sent_as_labelled_turns(self):
        history = [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "TASK"},
            {"role": "assistant", "content": '{"action": "tool"}'},
            {"role": "user", "content": "TOOL_RESULT: 4"},
        ]
        self.run_call(history)
        self.assertEqual(
            self.fake.recorded()["stdin"],
            'USER:\nTASK\n\nASSISTANT:\n{"action": "tool"}\n\nUSER:\nTOOL_RESULT: 4\n\nASSISTANT:',
        )

    def test_success_maps_the_model_under_test_and_charges_the_larger_cost(self):
        adapter, comp = self.run_call(SYSTEM_AND_QUESTION)
        self.assertEqual(comp.text, "OK")
        self.assertEqual(comp.stop_reason, "end_turn")
        self.assertEqual(
            comp.usage, Usage(input_tokens=2, cache_write_tokens=1320, cache_read_tokens=0, output_tokens=93)
        )
        # The reported total (side call included) beats the wrapper's 0.008468 for these tokens.
        self.assertAlmostEqual(comp.cost_usd, 0.0125693)
        self.assertEqual(adapter.audit["aux_calls"], {"claude-haiku-5-5": 1})
        self.assertAlmostEqual(adapter.audit["aux_cost_usd"], 0.0001413)
        self.assertEqual(adapter.audit["calls"], 1)
        self.assertEqual(adapter.audit["version"], "fake-claude 0.0 (test)")

    def test_a_reported_total_below_the_wrapper_price_is_not_trusted(self):
        _, comp = self.run_call(SYSTEM_AND_QUESTION, FAKE_CLAUDE_TOTAL="0.000001")
        self.assertAlmostEqual(comp.cost_usd, cost_usd("claude-opus-5-5", comp.usage))

    def test_anything_the_wrapper_cannot_audit_fails_closed(self):
        cases = {
            "exit": "exited 3",
            "not_json": "no JSON result",
            "is_error": "error_during_execution",
            "two_turns": "one turn",
            "denied": "permission denials",
            "unknown_model": "outside the audit list",
            "no_main": "no billing record",
        }
        for mode, fragment in cases.items():
            with self.subTest(mode=mode):
                with self.assertRaises(CLIError) as ctx:
                    self.run_call(SYSTEM_AND_QUESTION, mode=mode)
                self.assertIn(fragment, str(ctx.exception))

    def test_a_call_that_hangs_times_out_and_fails_closed(self):
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="sleep", adapter_kwargs={"timeout_s": 0.5})
        self.assertIn("exceeded", str(ctx.exception))

    def test_the_reserved_output_reaches_the_child_as_its_output_cap(self):
        self.run_call(SYSTEM_AND_QUESTION)  # max_output_tokens=4096, as run_task passes it
        self.assertEqual(self.fake.recorded()["env_output_cap"], "4096")

    def test_the_default_wall_timeout_is_240_seconds(self):
        default = inspect.signature(ClaudeCLIAdapter.__init__).parameters["timeout_s"].default
        self.assertEqual(default, 240.0)

    def test_a_failed_exit_says_what_the_cli_reported(self):
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="exit_json")
        message = str(ctx.exception)
        self.assertIn("exited 1", message)
        self.assertIn("subtype='error_max_tokens'", message)
        self.assertIn("stop_reason='max_tokens'", message)
        self.assertIn("output_tokens=8192", message)

    def test_a_refused_reply_says_what_the_cli_reported(self):
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="two_turns")
        message = str(ctx.exception)
        self.assertIn("num_turns=2", message)
        self.assertIn("stop_reason='end_turn'", message)

    def test_a_refused_reply_carries_what_the_cli_billed(self):
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="two_turns", FAKE_CLAUDE_TOTAL="0.29")
        self.assertAlmostEqual(ctx.exception.billed_usd, 0.29)  # the CLI's total is the larger figure here
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="two_turns", FAKE_CLAUDE_TOTAL="0.001")
        priced = cost_usd(
            "claude-opus-5-5", Usage(input_tokens=2, cache_write_tokens=1320, cache_read_tokens=0, output_tokens=93)
        )
        self.assertAlmostEqual(ctx.exception.billed_usd, priced)  # the wrapper's price is the larger figure here

    def test_a_non_finite_reported_total_is_refused_and_billed_at_the_wrapper_price(self):
        # A NaN total is a successful reply with no usable bill, so the call is refused. The refusal carries the
        # wrapper's price for the usage, since the CLI's own figure cannot be used.
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, FAKE_CLAUDE_TOTAL="nan")
        self.assertIn("no usable total cost", str(ctx.exception))
        priced = cost_usd(
            "claude-opus-5-5", Usage(input_tokens=2, cache_write_tokens=1320, cache_read_tokens=0, output_tokens=93)
        )
        self.assertAlmostEqual(ctx.exception.billed_usd, priced)

    def test_a_timeout_reports_no_billing(self):
        with self.assertRaises(CLIError) as ctx:
            self.run_call(SYSTEM_AND_QUESTION, mode="sleep", adapter_kwargs={"timeout_s": 0.5})
        self.assertIsNone(ctx.exception.billed_usd)

    def test_a_missing_cli_is_refused_when_the_adapter_is_built(self):
        with self.assertRaises(CLIError):
            ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path.parent / "no-such-claude"))


class TranscriptTests(unittest.TestCase):
    def test_an_empty_history_and_an_unknown_role_are_refused(self):
        with self.assertRaises(CLIError):
            render_transcript([])
        with self.assertRaises(CLIError):
            render_transcript([{"role": "tool", "content": "x"}])


def _two_plus_two() -> Task:
    return Task(
        task_id="cli-1", domain="python", split="eval", prompt="Compute 2 plus 2 as an integer.",
        expected="4", pinned_sha="synthetic", deps=(), synthetic=True,
    )


class CLIThroughTheRunnerTests(_CLITest):
    def test_a_plain_rag_task_settles_the_reported_cost_on_the_budget(self):
        task = Task(
            task_id="cli-1",
            domain="python",
            split="eval",
            prompt="Compute 2 plus 2 as an integer.",
            expected="4",
            pinned_sha="synthetic",
            deps=(),
            synthetic=True,
        )
        budget = Budget(5.0)
        answer = '{"action": "final", "answer": "4"}'
        with mock.patch.dict(os.environ, self.fake.env("success", FAKE_CLAUDE_RESULT=answer)):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path))
            row = run_task("plain_rag", task, adapter, budget=budget, checker=Checker(), tools=DryTools())
        self.assertTrue(row["solved"])
        self.assertEqual((row["calls"], row["protocol_error"]), (1, False))
        self.assertAlmostEqual(row["cost_usd"], 0.0125693, places=6)
        self.assertAlmostEqual(budget.spent_usd, row["cost_usd"], places=6)
        self.assertEqual(budget.held_usd, 0.0)

    def test_the_runner_caps_the_child_at_its_default_output_budget(self):
        task = _two_plus_two()
        answer = '{"action": "final", "answer": "4"}'
        with mock.patch.dict(os.environ, self.fake.env("success", FAKE_CLAUDE_RESULT=answer)):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path))
            row = run_task("plain_rag", task, adapter, budget=Budget(5.0), checker=Checker(), tools=DryTools())
        self.assertEqual(row["max_output_tokens"], 16384)
        self.assertEqual(self.fake.recorded()["env_output_cap"], "16384")

    def test_a_failed_call_ends_its_row_with_the_cli_report(self):
        task = _two_plus_two()
        with mock.patch.dict(os.environ, self.fake.env("exit_json")):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path))
            row = run_task("plain_rag", task, adapter, budget=Budget(5.0), checker=Checker(), tools=DryTools())
        self.assertEqual(row["stop_reason"], "cli_error")
        self.assertIn("error_max_tokens", row["error"])
        self.assertLessEqual(len(row["error"]), 300)

    def test_a_refused_call_is_charged_what_the_cli_billed(self):
        budget = Budget(5.0)
        with mock.patch.dict(os.environ, self.fake.env("two_turns", FAKE_CLAUDE_TOTAL="0.40")):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path))
            row = run_task("plain_rag", _two_plus_two(), adapter, budget=budget, checker=Checker(), tools=DryTools())
        self.assertEqual(row["stop_reason"], "cli_error")
        self.assertIn("one turn", row["error"])
        self.assertAlmostEqual(row["cost_usd"], 0.40, places=6)  # the CLI's own figure, charged as billed
        self.assertAlmostEqual(budget.spent_usd, 0.40, places=6)
        self.assertEqual(budget.held_usd, 0.0)

    def test_a_non_finite_total_settles_the_hold_at_the_billed_figure_and_keeps_spend_finite(self):
        budget = Budget(5.0)
        with mock.patch.dict(os.environ, self.fake.env("success", FAKE_CLAUDE_TOTAL="nan")):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path))
            row = run_task("plain_rag", _two_plus_two(), adapter, budget=budget, checker=Checker(), tools=DryTools())
        priced = cost_usd(
            "claude-opus-5-5", Usage(input_tokens=2, cache_write_tokens=1320, cache_read_tokens=0, output_tokens=93)
        )
        self.assertEqual(row["stop_reason"], "cli_error")
        self.assertAlmostEqual(row["cost_usd"], priced, places=6)
        self.assertAlmostEqual(budget.spent_usd, priced, places=6)  # a NaN spend would fail this comparison
        self.assertEqual(budget.held_usd, 0.0)

    def test_a_timed_out_call_is_charged_two_turns_at_the_cap(self):
        budget = Budget(5.0)
        with mock.patch.dict(os.environ, self.fake.env("sleep")):
            adapter = ClaudeCLIAdapter("claude-opus-5-5", cli=str(self.fake.path), timeout_s=0.5)
            row = run_task("plain_rag", _two_plus_two(), adapter, budget=budget, checker=Checker(), tools=DryTools())
        self.assertEqual(row["stop_reason"], "cli_error")
        worst = worst_case_usd("claude-opus-5-5", 0, 16384)
        # Nothing was reported, so the charge is the worst case the hold reserved: two turns at the cap. The input
        # estimate adds a little on top.
        self.assertGreaterEqual(row["cost_usd"], worst)
        self.assertLess(row["cost_usd"], worst + 0.01)
        self.assertEqual(budget.held_usd, 0.0)


class MakeAdapterTests(_CLITest):
    def test_the_cli_backend_is_built_for_a_live_claude_run_only(self):
        live = argparse.Namespace(
            live=True, backend="cli", claude_cli=str(self.fake.path), effort="high", call_timeout_s=240.0,
            base_url=None,
        )
        adapter = run_h2h.make_adapter("claude-opus-5-5", live, {})
        self.assertIsInstance(adapter, ClaudeCLIAdapter)
        self.assertEqual(adapter._timeout, 240.0)
        dry = argparse.Namespace(
            live=False, backend="cli", claude_cli=None, effort="high", call_timeout_s=240.0, base_url=None
        )
        self.assertIsInstance(run_h2h.make_adapter("claude-opus-5-5", dry, {}), DryRunAdapter)
        with self.assertRaises(SystemExit):
            run_h2h.make_adapter("gpt-6.2-sol", live, {})  # no Codex CLI adapter yet

    def test_the_wall_limit_is_a_run_setting_and_defaults_to_the_approved_240_seconds(self):
        self.assertEqual(run_h2h.build_parser().parse_args([]).call_timeout_s, 240.0)
        self.assertEqual(run_h2h.build_parser().parse_args(["--call-timeout-s", "300"]).call_timeout_s, 300.0)

    def test_a_cli_run_without_live_is_refused_by_the_parser(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run_h2h.main(["--backend", "cli", "--n-eval", "2"])


class BudgetReportedCostTests(unittest.TestCase):
    def test_a_reported_cost_is_charged_instead_of_the_priced_usage(self):
        budget = Budget(10.0)
        ticket = budget.reserve("claude-opus-5-5", 1000, 1000)
        charged = budget.charge("claude-opus-5-5", Usage(input_tokens=1000), ticket=ticket, cost=0.5)
        self.assertEqual(charged, 0.5)
        self.assertAlmostEqual(budget.spent_usd, 0.5)
        self.assertEqual(budget.held_usd, 0.0)

    def test_a_non_finite_reported_cost_settles_at_its_hold_and_keeps_spend_finite(self):
        budget = Budget(10.0)
        ticket = budget.reserve("claude-opus-5-5", 1000, 1000)
        worst = worst_case_usd("claude-opus-5-5", 1000, 1000)
        charged = budget.charge("claude-opus-5-5", Usage(input_tokens=1000), ticket=ticket, cost=float("nan"))
        self.assertAlmostEqual(charged, worst)  # the provider may still have billed the call, so its hold is the figure
        self.assertAlmostEqual(budget.spent_usd, worst)
        self.assertEqual(budget.overrun_usd, 0.0)
        self.assertEqual(budget.held_usd, 0.0)

    def test_a_non_finite_cost_with_no_hold_is_refused_before_any_change(self):
        budget = Budget(10.0)
        for bad in (float("nan"), float("inf")):
            with self.subTest(cost=bad), self.assertRaises(ValueError):
                budget.charge("claude-opus-5-5", Usage(input_tokens=1), cost=bad)
        self.assertEqual(budget.spent_usd, 0.0)

    def test_restore_refuses_a_non_finite_spend_or_overrun(self):
        budget = Budget(10.0)
        for spent, overrun in ((float("nan"), 0.0), (float("inf"), 0.0), (0.0, float("nan"))):
            with self.subTest(spent=spent, overrun=overrun), self.assertRaises(ValueError):
                budget.restore(spent, overrun)
        self.assertEqual(budget.spent_usd, 0.0)

    def test_a_negative_reported_cost_is_refused_before_any_change(self):
        budget = Budget(10.0)
        with self.assertRaises(ValueError):
            budget.charge("claude-opus-5-5", Usage(input_tokens=1), cost=-1.0)
        self.assertEqual(budget.spent_usd, 0.0)


if __name__ == "__main__":
    unittest.main()
