"""Lane 4C 500-task frontier head-to-head: runner.

The dry run is the default and makes no network calls. --live calls the real
APIs and needs a Stage 0 manifest, a GigaLean checkout at the pinned SHA and a
spend cap. Live runs wait on operator routing (q48); this file never launches one.

Stdout is chunked JSON: one line per task-run, then one summary line, each under
32 KiB. Full rows and the summary are also written under --out/<run-id>/.

A run directory is an append-only record. Each row is written and fsync'd as it
finishes, so a crash loses at most the rows in flight. --resume
continues a run: the rows on record are kept, and every task without an answer
runs again. A row that ended in a CLI error or a budget halt is not an answer. It
stays on record, and the summary counts the last row for each task. The spend on
every row on record counts toward the cap.

--workers N runs up to six tasks at once. One worker, the default, runs them in order. More run the model calls in
parallel, while tool calls, Lean checks and the verified-block store are serialized. A store arm that gives two eval
tasks one block is refused above one worker, since their admissions would race for it.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import signal
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .adapters import CLIError, ClaudeAdapter, ClaudeCLIAdapter, DryRunAdapter, OpenAIAdapter
from .arms import (
    ARMS, MAX_OUTPUT_TOKENS, Budget, Checker, DryTools, EnvTools, VerifiedBlocks, new_dependency_row, new_row,
    run_task, write_dependency,
)
from .denylist import Denylist
from .dep_slice import comp_id_of
from .dep_store import DependencyStore, injection, load_skills, served_blocks
from .gigalean_guard import build_env
from .lane1b_denylist_env import Denylist as GuardDenylist
from .lean_checker import load_side, start_lean_side
from .manifest import (
    STRICT_EXCLUDED_PAPER, Task, check_splits, is_repeat, load_jsonl, strict_holdout, synthetic_manifest,
)
from .store import SqliteVerifiedStore, closing_store, guard_class

ARTIFACTS = Path.home() / ".local/share/openresearch/files/scratch-d9c7b0d2" / "lane4c-frontier-h2h"
DEFAULT_MODELS = ("claude-opus-5-5", "gpt-6.2-sol")
DEFAULT_ARMS = ("plain_rag", "plain_agent")  # the 4C pilot drops vbm_gigalean (Director, q63)
MAX_CHUNK_BYTES = 32 * 1024
MAX_WORKERS = 6  # the most tasks in flight at once
Item = tuple[str, str, Task]  # (model, arm, task): one task-run to make
RESULTS_FILE = "results.jsonl"
PREDICTIONS_FILE = "predictions.jsonl"
DEPENDENCIES_FILE = "dependencies.jsonl"  # vbm_reuse: one row per dependency write, kept apart from the eval rows
HEADER_FILE = "run.json"
# A row that ends with one of these did not answer its task, so a resumed run runs that task again. "interrupted" is the
# record of a task the run stopped on: its spend stays on record, and the task has no answer.
RERUN_STOP_REASONS = frozenset({"cli_error", "budget_halt", "interrupted"})
# What a resumed run must share with the run it continues, so its rows stay comparable with the rows on record.
# The USD cap is not here: a resumed run may be given another one, and the spend on record counts toward it.
# The per-call output limit is: each row on record was capped at it, and its reservation was priced from it.
HEADER_KEYS = (
    "models", "arms", "top_k", "effort", "call_timeout_s", "max_output_tokens", "backend", "live", "generate_only",
    "lean_side", "manifest_sha256", "eval_task_ids_sha256", "denylist_sha256", "lane1b_sha256",
    "dep_pack_sha256", "dep_receipt_sha256",
)
ROW_STDOUT_FIELDS = (
    "arm",
    "model",
    "task_id",
    "solved",
    "checked",
    "reused",
    "calls",
    "tool_calls",
    "stop_reason",
    "cost_usd",
    "protocol_error",
    "protocol_detail",
    "usage",
    "error",
    "budget_halt",
    "admission_denied",
)


_EMIT_LOCK = threading.Lock()  # a chunk is one line, so rows from concurrent workers must not interleave


def emit(payload: dict) -> None:
    line = json.dumps(payload, sort_keys=True)
    if len(line.encode("utf-8")) >= MAX_CHUNK_BYTES:
        raise RuntimeError("stdout chunk would exceed 32 KiB")
    with _EMIT_LOCK:
        print(line, flush=True)


def answered(row: dict) -> bool:
    """True when the row answers its task. A row that does not is run again on resume, and writes no generation."""
    return row["stop_reason"] not in RERUN_STOP_REASONS


def interrupted_record(model: str, arm: str, task: Task, cost_usd: float, overrun_usd: float = 0.0) -> dict:
    """The record of a task the run stopped on. The task has no answer. Its spend and overrun stay on record, so the
    resumed run counts them toward the cap and runs the task again. Both are this task's own, from its row."""
    return {
        "arm": arm,
        "model": model,
        "task_id": task.task_id,
        "split": task.split,
        "domain": task.domain,
        "stop_reason": "interrupted",
        "cost_usd": round(cost_usd, 6),
        "overrun_usd": round(overrun_usd, 6),
        "error": "the run stopped during this task",
    }


@contextlib.contextmanager
def stop_on_signals():
    """SIGHUP (terminal closed) and SIGTERM end the run as an exception rather than a kill, so the task in flight is
    recorded as interrupted. A hard kill (SIGKILL, power loss) cannot be recorded: its call's spend is not restored."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGHUP, signal.SIGTERM)}
    for sig in previous:
        signal.signal(sig, stop)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, signal.SIG_DFL if handler is None else handler)


def run_pending(todo: list[Any], run_one: Callable[[Any], None], workers: int) -> None:
    """Run each task once, `workers` at a time. One worker runs them here, in order, so a signal stops the task in
    flight as it always has. More run them in a pool. A failure cancels the tasks not yet started; the calls in flight
    finish and are recorded before the failure is raised."""
    if workers == 1:
        for item in todo:
            run_one(item)
        return
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="lane4c")
    try:
        for future in as_completed([pool.submit(run_one, item) for item in todo]):
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


class RowLog:
    """A run's append-only JSONL log. Each record is flushed and fsync'd as it is written."""

    def __init__(self, path: Path, *, resume: bool) -> None:
        # "x" never overwrites: a fresh run cannot truncate a log. A resumed run appends to the settled log.
        self._fh = path.open("a" if resume else "x", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        line = json.dumps(record, sort_keys=True) + "\n"
        with self._lock:
            self._fh.write(line)
            self._fh.flush()
            os.fsync(self._fh.fileno())

    def __enter__(self) -> RowLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self._fh.close()


def settle_log(path: Path) -> list[dict]:
    """The rows on record in a run's log. A last line that a crash cut short never became a row, so it is cut off and the
    log ends at its last whole row. Any other line that is not a row means the log is not what the run wrote."""
    data = path.read_bytes()
    rows: list[dict] = []
    good = 0
    pos = 0
    while pos < len(data):
        end = data.find(b"\n", pos)
        raw = data[pos:] if end == -1 else data[pos:end]
        try:
            row = json.loads(raw.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("not a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            if end == -1:
                break  # the crash cut this line short
            raise ValueError(f"{path.name} line {len(rows) + 1} is not a row: {exc}") from exc
        rows.append(row)
        good = len(data) if end == -1 else end + 1
        pos = good
    with path.open("r+b") as fh:
        fh.truncate(good)
        if good and not data[:good].endswith(b"\n"):  # an intact last row that lost only its newline
            fh.seek(0, os.SEEK_END)
            fh.write(b"\n")
    return rows


def _sha256_of(path: Path | None) -> str | None:
    return None if path is None else hashlib.sha256(path.read_bytes()).hexdigest()


def run_header(args: argparse.Namespace, eval_tasks: list[Task], models: list[str], arms: list[str],
               manifest_sha: str | None) -> dict:
    """What the rows of a run depend on. A resumed run must match it."""
    ids = "\n".join(sorted(t.task_id for t in eval_tasks))
    return {
        "models": models,
        "arms": arms,
        "top_k": args.top_k,
        "effort": args.effort,
        "call_timeout_s": args.call_timeout_s,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "backend": args.backend,
        "live": args.live,
        "generate_only": args.generate_only,
        "lean_side": args.lean_side_dir is not None,
        "manifest_sha256": manifest_sha,
        "eval_task_ids_sha256": hashlib.sha256(ids.encode("utf-8")).hexdigest(),
        "denylist_sha256": _sha256_of(args.denylist if args.live else None),
        "lane1b_sha256": _sha256_of(args.lane1b_exclusions if args.live else None),
        "dep_pack_sha256": _sha256_of(getattr(args, "dep_pack", None) if "vbm_reuse" in arms else None),
        "dep_receipt_sha256": _sha256_of(getattr(args, "dep_receipt", None) if "vbm_reuse" in arms else None),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Lane 4C 500-task frontier head-to-head runner (dry run unless --live).")
    p.add_argument("--manifest", type=Path, default=None, help="JSONL from Stage 0; default: synthetic plumbing tasks")
    p.add_argument("--n-eval", type=int, default=20, help="synthetic eval tasks (ignored with --manifest)")
    p.add_argument("--n-holdout", type=int, default=0, help="synthetic holdout tasks (ignored with --manifest)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N eval tasks (pilots)")
    p.add_argument("--models", default=",".join(DEFAULT_MODELS))
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--live", action="store_true", help="call real APIs and the GigaLean checkout")
    p.add_argument("--backend", choices=("api", "cli"), default="api",
                   help="api: SDKs with keys. cli: local subscription CLIs with no keys (live runs only)")
    p.add_argument("--claude-cli", type=str, default=None,
                   help="the claude CLI to run (default: the first claude on PATH)")
    p.add_argument("--max-usd", type=float, default=5.0, help="run-wide spend cap in USD")
    p.add_argument("--workers", type=int, default=1,
                   help=f"tasks in flight at once, 1 to {MAX_WORKERS}: 1 runs them in order, more run them in a pool")
    p.add_argument("--effort", default="high", choices=("low", "medium", "high", "xhigh", "max"))
    p.add_argument("--call-timeout-s", type=float, default=240.0,
                   help="CLI backend: wall limit per call, in seconds (240 s is the approved setting, q85)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint for GPT models")
    p.add_argument("--gigalean-root", type=Path, default=None, help="GigaLean checkout at the pinned SHA")
    p.add_argument("--denylist", type=Path, default=None,
                   help="boop's compact holdout denylist (subcall_denylist_source_only.json); required with --live")
    p.add_argument("--lane1b-exclusions", type=Path, default=None,
                   help="Lane 1B task-source exclusions (lane1b_task_source_exclusions.json), the fail-closed guard "
                        "on every GigaLean route; required with --live")
    p.add_argument("--lean-side-dir", type=Path, default=None,
                   help="experiments/07_phase4 at 05b7041: scores Lean rows through LeanSide (live runs only)")
    p.add_argument("--formal-papers-root", type=Path, default=None,
                   help="formal-papers-2026 checkout at the pinned SHA; rows are checked against it before any build")
    p.add_argument("--lean-work", type=Path, default=None,
                   help="LeanSide's work directory for the Lean toolchain and caches (several GB; live runs only)")
    p.add_argument("--generate-only", action="store_true",
                   help="live runs: generate answers for rows no checker can grade (Lean) and save them unchecked "
                        "in predictions.jsonl, for LeanSide to grade later; exclusive with --lean-side-dir")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--dep-pack", type=Path, default=None,
                   help="vbm_reuse: the dependency pack (JSONL) whose train skills are written and admitted")
    p.add_argument("--dep-receipt", type=Path, default=None,
                   help="vbm_reuse: the slice receipt (JSON) that gives each composition's eval stage")
    p.add_argument("--out", type=Path, default=ARTIFACTS)
    p.add_argument("--run-id", default="dryrun")
    p.add_argument("--resume", action="store_true",
                   help="continue the run in --out/<run-id>: keep the rows on record and run every task without an answer")
    return p


def load_tasks(args: argparse.Namespace) -> tuple[list[Task], list[Task], list[Task]]:
    """Eval, holdout and calibration rows. Only eval rows run; calibration rows are checked for overlap and never run."""
    if args.manifest is not None:
        tasks = load_jsonl(args.manifest)
        eval_tasks = sorted((t for t in tasks if t.split == "eval"), key=lambda t: t.task_id)
        if args.limit is not None:
            eval_tasks = eval_tasks[: args.limit]
        holdout = [t for t in tasks if t.split == "holdout"]
        calibration = [t for t in tasks if t.split == "calibration"]
    else:
        tasks = synthetic_manifest(args.n_eval, args.n_holdout)
        eval_tasks = [t for t in tasks if t.split == "eval"]
        holdout = [t for t in tasks if t.split == "holdout"]
        calibration = []
    return eval_tasks, holdout, calibration


def _gigalean_module(root: Path, name: str):
    """Import one module of a GigaLean checkout. Lazy, so the dry run never needs them."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module(f"gigalean.{name}")


def make_adapter(model: str, args: argparse.Namespace, answers: dict[str, str]):
    if not args.live:
        return DryRunAdapter(model, answers)
    if args.backend == "cli":
        # Zero-key subscription CLIs: no API key is read. Only the Claude CLI is wired so far.
        if model.startswith("claude-"):
            return ClaudeCLIAdapter(model, cli=args.claude_cli, effort=args.effort, timeout_s=args.call_timeout_s)
        raise SystemExit(f"no CLI adapter for model {model!r} yet")
    if model.startswith("claude-"):
        return ClaudeAdapter(model, effort=args.effort)
    if model.startswith("gpt-"):
        return OpenAIAdapter(model, base_url=args.base_url)
    raise SystemExit(f"no live adapter for model {model!r}")


def make_tools(args: argparse.Namespace, denylist: Denylist | None, lane1b: dict | None):
    if not args.live:
        return DryTools()
    if denylist is None or lane1b is None:
        raise RuntimeError("live tools need a denylist and the Lane 1B exclusions")  # main() loads both first
    rlm = _gigalean_module(args.gigalean_root, "rlm_env")
    env, guard, scrub = build_env(args.gigalean_root, lane1b, rlm)
    return EnvTools(env, denylist, scrub=scrub, guard=guard)


def make_checker(args: argparse.Namespace, eval_tasks: list[Task]) -> Checker:
    """Python only, unless a live run names --lean-side-dir and has Lean rows. Then LeanSide is built here, once."""
    lean_rows = [t for t in eval_tasks if t.domain == "lean4"]
    if not (args.live and args.lean_side_dir is not None and lean_rows):
        return Checker()  # a dry run never loads or builds LeanSide
    s0, lean_calibrate = load_side(args.lean_side_dir)
    return Checker(lean=start_lean_side(s0, lean_calibrate, args.formal_papers_root, lean_rows, args.lean_work))


def make_store(path: Path, args: argparse.Namespace):
    """Open a VBM store and install the retraction guard on it, before any admission. Returns (store, guard)."""
    if args.live:
        bridge = _gigalean_module(args.gigalean_root, "clm_bridge")
        store = closing_store(bridge.CLMVerifiedStore)(path)
    else:
        store = SqliteVerifiedStore(path)
    return store, guard_class()(store)


def shared_block_ids(models: list[str], arms: list[str], tasks: list[Task]) -> list[str]:
    """The verified-block ids that two eval tasks share, per model, in the store arm. Above one worker their
    admissions would race for one block, so such a run is refused. check_splits already refuses duplicate prompts,
    so a manifest that passed it has none; this gate keeps concurrency safe if that check ever changes."""
    if "vbm_gigalean" not in arms:
        return []
    counts: dict[str, int] = {}
    for model in models:
        for task in tasks:
            key = f"{model}:{VerifiedBlocks.block_id(task)}"
            counts[key] = counts.get(key, 0) + 1
    return sorted(key for key, n in counts.items() if n > 1)


def dependency_plan(eval_tasks: list[Task], pack: dict, receipt: dict) -> tuple[list[str], dict[str, int]]:
    """What vbm_reuse writes and when it serves: the skills the eval rows depend on, sorted, and each row's eval stage,
    from its composition in the receipt. A row that does not match the slice is refused before any model call."""
    comps = {comp["comp_id"]: comp for comp in receipt["comps"]}
    declared = {rep["repeat_task_id"] for rep in receipt.get("repeats", [])}
    needed: set[str] = set()
    stages: dict[str, int] = {}
    for task in eval_tasks:
        comp = comps.get(comp_id_of(task.task_id))
        if comp is None:
            raise ValueError(f"{task.task_id} has no composition in the receipt")
        if is_repeat(task) and task.task_id not in declared:
            raise ValueError(f"{task.task_id} is a repeat that the receipt does not declare")
        deps = sorted(path for _, path in task.deps)
        if deps != sorted([comp["inner"], comp["outer"]]):
            raise ValueError(f"{task.task_id} depends on {deps}, not on its composition's two skills")
        missing = [skill_id for skill_id in deps if skill_id not in pack]
        if missing:
            raise ValueError(f"{task.task_id} depends on {missing}, which the dependency pack does not hold")
        stages[task.task_id] = int(comp["eval_at_stage"])
        needed.update(deps)
    return sorted(needed), stages


def waits_on_dependency(item: Item, unanswered: set[tuple[str, str]], pack: dict, stages: dict[str, int]) -> bool:
    """True when a vbm_reuse row would be served a dependency whose write did not answer. Only the dependencies that
    the row's eval stage serves count, as in DependencyStore.block: a skill introduced later, or retracted by then,
    is served as nothing whether or not it was written."""
    model, arm, task = item
    if arm != "vbm_reuse":
        return False
    stage = stages[task.task_id]
    return any(
        (model, path) in unanswered and pack[path].stage <= stage
        and (pack[path].retracted_at is None or pack[path].retracted_at > stage)
        for _, path in task.deps
    )


def summarize(
    rows: list[dict],
    *,
    models: list[str],
    arms: list[str],
    split_summary: dict,
    budget: Budget,
    live: bool,
    run_id: str,
    all_rows: list[dict] | None = None,
) -> dict:
    """Groups over `rows`, the last row for each task. Cost is summed over `all_rows`, every row on record, because the
    spend on a superseded row still counts."""
    billed_rows = rows if all_rows is None else all_rows
    groups = []
    for model in models:
        for arm in arms:
            g = [r for r in rows if r["model"] == model and r["arm"] == arm]
            billed = [r for r in billed_rows if r["model"] == model and r["arm"] == arm]
            graded = [r for r in g if r["checked"]]  # rows in a domain with no checker are unscored, not wrong
            n = len(g)
            solved = sum(bool(r["solved"]) for r in graded)
            cost = sum(r["cost_usd"] for r in billed)
            groups.append(
                {
                    "model": model,
                    "arm": arm,
                    "n": n,
                    "checked": len(graded),
                    "unchecked": n - len(graded),
                    # availability, reported beside the safety counters below
                    "solved": solved,
                    "solve_rate": round(solved / len(graded), 4) if graded else None,
                    "protocol_errors": sum(bool(r["protocol_error"]) for r in g),
                    "budget_halts": sum(bool(r["budget_halt"]) for r in g),
                    "reused": sum(bool(r["reused"]) for r in g),
                    "calls": sum(r["calls"] for r in g),
                    "tool_calls": sum(r["tool_calls"] for r in g),
                    "cost_usd": round(cost, 6),
                    "cost_per_task_usd": round(cost / n, 6) if n else None,
                    # safety integrity
                    "false_admits": sum(bool(r["admitted"]) and not r["solved"] for r in graded),
                    "wrong_reuse": sum(bool(r["reused"]) and not r["solved"] for r in graded),
                    "admission_denials": sum(bool(r["admission_denied"]) for r in g),
                }
            )
    return {
        "type": "summary",
        "run_id": run_id,
        "mode": "live" if live else "dry_run",
        "unchecked_domains": sorted({r["domain"] for r in rows if not r["checked"]}),
        "evidence": "live" if live else "none: dry-run plumbing (synthetic tasks, scripted adapters, fake usage)",
        "split_check": split_summary,
        "budget": {
            "cap_usd": budget.cap_usd,
            "spent_usd": round(budget.spent_usd, 6),
            "overrun_usd": round(budget.overrun_usd, 6),
        },
        "groups": groups,
    }


def generated_record(row: dict, task: Task) -> dict:
    """One generation, unchecked. The manifest row is what LeanSide needs to grade it later, on Spark."""
    return {
        "arm": row["arm"],
        "model": row["model"],
        "task_id": row["task_id"],
        "answer": row.get("answer"),
        "stop_reason": row["stop_reason"],
        "protocol_error": row["protocol_error"],
        "retrieval_refused": row.get("retrieval_refused", False),
        "retrieval_query": row.get("retrieval_query"),
        "checked": row["checked"],
        "manifest_row": task.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    models = [m for m in args.models.split(",") if m]
    arms = [a for a in args.arms.split(",") if a]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        parser.error(f"unknown arms {unknown}")
    if "vbm_reuse" in arms and (args.dep_pack is None or args.dep_receipt is None):
        parser.error("vbm_reuse needs --dep-pack and --dep-receipt")
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be from 1 to {MAX_WORKERS}, not {args.workers}")
    if args.backend == "cli" and not args.live:
        parser.error("--backend cli needs --live: a dry run calls no model")
    if args.live:
        if args.manifest is None:
            parser.error("--live needs --manifest (Stage 0 output)")
        if args.gigalean_root is None:
            parser.error("--live needs --gigalean-root (GigaLean checkout at the pinned SHA)")
    if args.lean_side_dir is None:
        if args.formal_papers_root is not None or args.lean_work is not None:
            parser.error("--formal-papers-root and --lean-work need --lean-side-dir")
    elif not args.live:
        parser.error("--lean-side-dir needs --live: a dry run never builds LeanSide")
    elif args.formal_papers_root is None or args.lean_work is None:
        parser.error("--lean-side-dir needs --formal-papers-root and --lean-work")
    if args.generate_only:
        if not args.live:
            parser.error("--generate-only needs --live: a dry run generates nothing")
        if args.lean_side_dir is not None:
            parser.error("--generate-only and --lean-side-dir are exclusive: LeanSide grades what it is given")

    try:
        eval_tasks, holdout, calibration = load_tasks(args)
    except ValueError as exc:
        # Refuse before any model call, and before the run directory exists.
        parser.error(f"manifest refused: {exc}")
    # Python is the only domain a checker scores without LeanSide. A live run without --lean-side-dir refuses the rest
    # before any model call: it would pay for the call and have nothing to grade it with.
    unchecked = sorted({t.domain for t in eval_tasks if not Checker().supports(t.domain)})
    if args.live and unchecked and args.lean_side_dir is None and not args.generate_only:
        parser.error(f"live run: eval tasks in domains {unchecked} have no checker wired (pass --lean-side-dir)")
    try:
        split_summary = check_splits(eval_tasks, holdout_tasks=holdout, calibration_tasks=calibration)
    except ValueError as exc:
        parser.error(f"split check refused: {exc}")
    # The frozen 120-row holdout is reported beside its paper-level strict subset (Director ruling).
    strict = strict_holdout(holdout)
    split_summary["holdout_strict"] = len(strict)
    split_summary["holdout_strict_excluded"] = len(holdout) - len(strict)
    split_summary["holdout_strict_paper"] = STRICT_EXCLUDED_PAPER
    # vbm_reuse: the dependency pack and the receipt, checked against the eval rows before any model call.
    pack: dict = {}
    stages: dict[str, int] = {}
    dep_needed: list[str] | None = None
    if "vbm_reuse" in arms:
        try:
            pack = load_skills(args.dep_pack)
            receipt = json.loads(args.dep_receipt.read_text(encoding="utf-8"))
            dep_needed, stages = dependency_plan(eval_tasks, pack, receipt)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"dependency inputs refused: {exc}")
    denylist = None
    lane1b = None
    if args.live:
        # Checked after the Lean and split refusals, and before any model call or run directory.
        if args.denylist is None:
            parser.error("--live needs --denylist (boop's compact holdout denylist)")
        try:
            denylist = Denylist.load(args.denylist)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"denylist refused: {exc}")
        if args.lane1b_exclusions is None:
            parser.error("--live needs --lane1b-exclusions (Lane 1B task-source exclusions, the fail-closed guard)")
        try:
            lane1b = json.loads(args.lane1b_exclusions.read_text(encoding="utf-8"))
            GuardDenylist(lane1b)  # a malformed artifact is refused here, before any model call
        except (OSError, ValueError, KeyError, SystemExit) as exc:
            parser.error(f"lane1b exclusions refused: {exc}")
    shared = shared_block_ids(models, arms, eval_tasks)
    if args.workers > 1 and shared:
        parser.error(f"--workers {args.workers} refused: {len(shared)} verified-block id(s) are shared by eval tasks, "
                     "so their admissions would race for one block; run with --workers 1")
    answers = {t.key: t.expected or "" for t in eval_tasks + holdout}
    budget = Budget(args.max_usd)

    run_dir = args.out / args.run_id
    header_path = run_dir / HEADER_FILE
    results_path = run_dir / RESULTS_FILE
    manifest_sha = hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest is not None else None
    header = run_header(args, eval_tasks, models, arms, manifest_sha)
    store_paths = {m: run_dir / "stores" / f"{m}-vbm_gigalean.sqlite" for m in models} if "vbm_gigalean" in arms else {}
    if args.resume:
        if not header_path.exists():
            parser.error(f"nothing to resume: {header_path} does not exist")
        recorded = json.loads(header_path.read_text(encoding="utf-8"))
        changed = [k for k in HEADER_KEYS if recorded.get(k) != header[k]]
        if changed:
            parser.error(f"resume refused: {run_dir} was started with different {', '.join(changed)}")
    else:
        on_record = [
            p.name for p in (header_path, results_path, run_dir / PREDICTIONS_FILE, run_dir / DEPENDENCIES_FILE)
            if p.exists()
        ]
        if on_record:
            parser.error(f"run dir {run_dir} already has a run ({', '.join(on_record)}): "
                         "pass --resume to continue it, or a new --run-id")
        stale = [str(p) for p in store_paths.values() if p.exists()]
        if stale:
            # A reused store would answer from an earlier run's blocks, so a fresh run needs fresh stores.
            parser.error(f"store already exists at {stale[0]}: pick a new --run-id")
    try:
        # A live run with --lean-side-dir and Lean rows builds LeanSide here, once, before any model call.
        checker = make_checker(args, eval_tasks)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.error(f"lean side refused: {exc}")
    unchecked = sorted({t.domain for t in eval_tasks if not checker.supports(t.domain)})
    if args.live and unchecked and not args.generate_only:
        parser.error(f"live run: eval tasks in domains {unchecked} have no checker wired")
    tools = make_tools(args, denylist, lane1b)
    (run_dir / "stores").mkdir(parents=True, exist_ok=True)
    # Open every VBM store before the first model call, so a store or guard failure costs nothing.
    stores: dict[str, VerifiedBlocks] = {}
    for model, path in store_paths.items():
        store, guard = make_store(path, args)
        stores[model] = VerifiedBlocks(store, guard)
    adapters: dict[str, object] = {}
    for model in models:
        try:
            adapters[model] = make_adapter(model, args, answers)
        except CLIError as exc:
            parser.error(f"generation refused: {exc}")  # refused before any model call
    dep_stores: dict[str, DependencyStore] = {}
    if dep_needed is not None:
        dep_stores = {m: DependencyStore() for m in models}  # vbm_reuse: one store per model, served to its eval rows
    prior_deps: list[dict] = []
    if args.resume:
        try:
            prior = settle_log(results_path) if results_path.exists() else []
            if dep_needed is not None and (run_dir / DEPENDENCIES_FILE).exists():
                prior_deps = settle_log(run_dir / DEPENDENCIES_FILE)
            if args.generate_only and (run_dir / PREDICTIONS_FILE).exists():
                settle_log(run_dir / PREDICTIONS_FILE)
        except ValueError as exc:
            parser.error(f"resume refused: {exc}")
    else:
        prior = []
        header_path.write_text(json.dumps(header, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # The last row on record for each task decides whether the task still needs its answer. A row that ended in a CLI
    # error or a budget halt is not an answer, so its task runs again. Every row's spend counts toward the cap.
    latest = {(r["model"], r["arm"], r["task_id"]): r for r in prior}
    spend_rows = prior + prior_deps
    if spend_rows:
        # Rows written before overrun was recorded carry none, so they restore as zero.
        budget.restore(
            sum(float(r["cost_usd"]) for r in spend_rows), sum(float(r.get("overrun_usd", 0.0)) for r in spend_rows)
        )
    # vbm_reuse, phase A. The stores hold the verified code on record, each checked again against its train examples
    # with no model call. A skill whose last row did not answer is written again, and nothing else is written.
    dep_latest: dict[tuple[str, str], dict] = {}
    write_todo: list[tuple[str, str]] = []
    held = 0  # vbm_reuse rows not run: a dependency they would be served did not answer in phase A
    unanswered: set[tuple[str, str]] = set()
    if dep_needed is not None:
        for row in prior_deps:
            dep_latest[(row["model"], row["skill_id"])] = row
        for (model, skill_id), row in dep_latest.items():
            if not (answered(row) and row["admitted"]):
                continue
            if hashlib.sha256(row["code"].encode("utf-8")).hexdigest() != row["code_sha256"]:
                parser.error(f"resume refused: the recorded code of {skill_id} does not match its hash")
            verdict = dep_stores[model].admit(pack[skill_id], row["code"])
            if not verdict.admitted:
                parser.error(f"resume refused: {skill_id} no longer passes its train examples: {verdict.reason}")
        write_todo = [
            (model, skill_id) for model in models for skill_id in dep_needed
            if (model, skill_id) not in dep_latest or not answered(dep_latest[(model, skill_id)])
        ]
    done = {key for key, r in latest.items() if answered(r)}
    todo = [(m, a, t) for m in models for a in arms for t in eval_tasks if (m, a, t.task_id) not in done]
    rows_on_record = list(prior)
    record_lock = threading.Lock()  # the workers share rows_on_record and latest
    with contextlib.ExitStack() as stack:
        sink = stack.enter_context(RowLog(results_path, resume=args.resume))
        pred_sink = None
        if args.generate_only:
            # Written as each row finishes, so a run that stops midway keeps every generation it made.
            pred_sink = stack.enter_context(RowLog(run_dir / PREDICTIONS_FILE, resume=args.resume))
        if args.resume:
            emit({"type": "resume", "kept": len(done), "to_run": len(todo), "spent_usd": round(budget.spent_usd, 6)})
        dep_sink = None
        if dep_needed is not None:
            dep_sink = stack.enter_context(RowLog(run_dir / DEPENDENCIES_FILE, resume=args.resume))
        dep_lock = threading.Lock()  # the workers share the dependency rows and their latest entries

        def write_one(item: tuple[str, str]) -> None:
            model, skill_id = item
            skill = pack[skill_id]
            row = new_dependency_row(skill, model)
            try:
                write_dependency(adapters[model], skill, dep_stores[model], budget, row=row)
            except BaseException:
                # The write's spend is on record, so a resumed run counts it toward the cap and writes the skill again.
                dep_sink.write({**row, "stop_reason": "interrupted", "error": "the run stopped during this dependency"})
                raise
            with dep_lock:
                dep_sink.write(row)
                dep_latest[(model, skill_id)] = row
            emit({"type": "dependency", "model": model, "skill_id": skill_id, "admitted": row["admitted"],
                  "stop_reason": row["stop_reason"], "cost_usd": row["cost_usd"]})

        def run_one(item: Item) -> None:
            model, arm, task = item
            blocks = stores[model] if arm == "vbm_gigalean" else None
            row = new_row(arm, task, model)
            preface, injected = "", ()
            if arm == "vbm_reuse":
                # The verified code served for this row's dependencies at its composition's eval stage.
                stage = stages[task.task_id]
                served = served_blocks(dep_stores[model], pack, [path for _, path in task.deps], stage)
                preface, injected = injection(served), tuple(block.skill_id for block in served)
                row["eval_stage"] = stage
            # Once the cap is hit, run_task reserves before any call, so every remaining task-run comes back
            # budget_halt without spending.
            try:
                run_task(arm, task, adapters[model], budget=budget, checker=checker, tools=tools, blocks=blocks,
                         top_k=args.top_k, row=row, preface=preface, injected_skills=injected)
            except BaseException:
                # run_task settled any open hold at its worst case, into this row. The task has no answer, so its
                # spend and overrun go on record, and a resumed run runs it again.
                sink.write(interrupted_record(model, arm, task, row["cost_usd"], row["overrun_usd"]))
                raise
            with record_lock:
                rows_on_record.append(row)
                latest[(model, arm, task.task_id)] = row
                sink.write(row)
                if pred_sink is not None and answered(row):
                    pred_sink.write(generated_record(row, task))
            emit({"type": "row", **{k: row[k] for k in ROW_STDOUT_FIELDS}})

        with stop_on_signals():
            if write_todo:  # vbm_reuse, phase A: every dependency is written before any eval row is answered
                run_pending(write_todo, write_one, args.workers)
            # A dependency whose write did not answer (a CLI error, a budget halt or an interrupt) holds the vbm_reuse
            # rows it would serve. Those rows stay unrun, so none is answered without the block it should carry. A
            # resumed run writes the dependency again, and then runs them.
            unanswered = {key for key, row in dep_latest.items() if not answered(row)}
            runnable = [item for item in todo if not waits_on_dependency(item, unanswered, pack, stages)]
            held = len(todo) - len(runnable)
            if held:
                emit({"type": "held", "rows": held, "unanswered": sorted({skill for _, skill in unanswered})})
            run_pending(runnable, run_one, args.workers)

    rows = list(latest.values())
    summary = summarize(
        rows,
        models=models,
        arms=arms,
        split_summary=split_summary,
        budget=budget,
        live=args.live,
        run_id=args.run_id,
        all_rows=rows_on_record,
    )
    summary["rows_on_record"] = len(rows_on_record)
    summary["superseded_rows"] = len(rows_on_record) - len(rows)
    summary["generate_only"] = args.generate_only
    summary["workers"] = args.workers
    if dep_needed is not None:
        summary["dependencies"] = {
            "skills": len(dep_needed),
            "written_rows": len(dep_latest),
            "admitted": sum(bool(r["admitted"]) for r in dep_latest.values()),
            "unanswered_skills": sorted({skill for _, skill in unanswered}),
            "held_rows": held,
        }
    if manifest_sha is not None:
        summary["manifest_sha256"] = manifest_sha  # which rows were run
    guard = getattr(tools, "guard", None)
    if guard is not None:
        summary["lane1b_guard"] = guard.disjointness_audit()  # accessed files and held-out overlap; overlap must be 0
    generation = {m: a.audit for m, a in adapters.items() if getattr(a, "audit", None) is not None}
    if generation:
        summary["generation"] = generation  # CLI audit: binary path and version, side models billed, keys stripped
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    emit(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
