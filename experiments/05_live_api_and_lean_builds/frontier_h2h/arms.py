"""The three arms, sharing one JSON action protocol.

Each model turn must return exactly one JSON object:
    {"action": "final", "answer": "..."}
    {"action": "tool", "tool": "<name>", "args": {...}}

plain_rag     one call. Top-k GigaLean search hits go in the prompt. No tools, no store.
plain_agent   tool loop over the GigaLean tools. No store, nothing reused across tasks.
vbm_gigalean  plain_agent plus a verified-block store. An ACTIVE block for the same
              prompt answers with zero model calls. A verified answer is admitted with
              its pinned GigaLean dependencies, so retraction can reach it later.
vbm_reuse     plain_agent plus verified dependency code. The code the store serves for the task's dependencies
              goes ahead of its prompt; with nothing served the arm is plain_agent exactly.

Safety counters (false_admits, wrong_reuse) are reported next to availability
counters (solve_rate, protocol_errors, budget_halts), never instead of them.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from typing import Any, Callable

from .adapters import Adapter, CLIError, Completion
from .denylist import Denylist, OutputRefused, PathRefused
from .dep_store import ALLOWED_IMPORTS, DependencyStore, Skill
from .manifest import Task, exact_prompt_key
from .pricing import Usage, cost_usd

ARMS = ("plain_rag", "plain_agent", "vbm_gigalean", "vbm_reuse")
TOOL_ARGS: dict[str, set[str]] = {
    "search": {"query", "limit"},
    "read_decls": {"repo", "path"},
    "imports": {"repo", "path"},
    "megatheorems": {"repo", "path"},
    "domain_slice": {"domain", "limit"},
}
MAX_TOOL_OUTPUT_CHARS = 4000
# The output cap on each model call. The CLI receives it as CLAUDE_CODE_MAX_OUTPUT_TOKENS, and the reserve is priced at
# it. Raised from 8,192 by the Director's decision (q86): e0 was refused for num_turns=2 at 8,192 twice, which fits a
# reply cut at the cap and continued. That is not confirmed, since the CLI keeps no per-turn stop reason.
MAX_OUTPUT_TOKENS = 16384


class ToolError(ValueError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def worst_case_usd(model: str, est_input_tokens: int, max_output_tokens: int) -> float:
    """The most one model call can cost, counting a reply cut at the cap that the CLI continues into a second turn.

    The second turn re-sends the first turn's input and reply. The provider bills that input as a cache write, the
    dearest input rate, and both turns are billed at the cap. A call that reports no billing, such as a timeout, settles
    at this figure, and its reservation holds the same figure, so a settlement cannot exceed its hold.
    """
    first = Usage(cache_write_tokens=est_input_tokens, output_tokens=max_output_tokens)
    second = Usage(cache_write_tokens=est_input_tokens + max_output_tokens, output_tokens=max_output_tokens)
    return cost_usd(model, first) + cost_usd(model, second)


class Budget:
    """Run-wide spend cap, safe to share between threads.

    reserve() holds a call's worst case (worst_case_usd) until charge() settles the hold at the call's actual cost.
    A reservation that would cross the cap is refused. A caller passing wait=True instead waits when only open holds
    cross it, since a settlement may come in below its hold and leave room. A refusal with no hold open is final,
    because spend only grows, so concurrent calls cannot jointly cross the cap. overrun_usd sums any settlement above
    its hold; it stays zero unless a provider bills beyond the two-turn allowance.
    """

    def __init__(self, cap_usd: float) -> None:
        if cap_usd <= 0:
            raise ValueError("cap_usd must be positive")
        self.cap_usd = cap_usd
        self.spent_usd = 0.0
        self.overrun_usd = 0.0
        self._held: dict[int, float] = {}
        self._next_ticket = 0
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)  # notified whenever a hold settles

    @property
    def held_usd(self) -> float:
        with self._lock:
            return sum(self._held.values())

    def reserve(self, model: str, est_input_tokens: int, max_output_tokens: int, *, wait: bool = False) -> int:
        """Hold one call's worst case and return its ticket.

        A call that would cross the cap is refused with BudgetExceeded. With wait, a call that is blocked only by open
        holds waits for one to settle and checks again. A refusal with no hold open is final, since spend only grows.
        A waiting caller must hold no reservation of its own, or no settlement can come.
        """
        worst = worst_case_usd(model, est_input_tokens, max_output_tokens)
        with self._lock:
            while True:
                held = sum(self._held.values())
                if self.spent_usd + held + worst <= self.cap_usd:
                    break
                if not wait or self.spent_usd + worst > self.cap_usd:
                    raise BudgetExceeded(
                        f"spent {self.spent_usd:.4f} + held {held:.4f} + reserve {worst:.4f} "
                        f"would cross cap {self.cap_usd:.2f}"
                    )
                self._settled.wait()  # an open hold settles and may free room; the spend alone decides the rest
            ticket = self._next_ticket
            self._next_ticket += 1
            self._held[ticket] = worst
            return ticket

    def restore(self, spent_usd: float, overrun_usd: float = 0.0) -> None:
        """Start from the spend and overrun already on record, so a resumed run answers to the same cap. Refused while
        a hold is open."""
        if not (math.isfinite(spent_usd) and math.isfinite(overrun_usd)) or spent_usd < 0 or overrun_usd < 0:
            raise ValueError("restored spend and overrun must be finite and not negative")
        with self._lock:
            if self._held:
                raise RuntimeError("cannot restore spend while a call holds its reserve")
            self.spent_usd = float(spent_usd)
            self.overrun_usd = float(overrun_usd)

    def charge(self, model: str, usage: Usage, ticket: int | None = None, cost: float | None = None) -> float:
        """Add a call's actual cost to spend. A ticket names the hold to settle; each hold settles once.

        cost is the provider's own figure for the call when it reports one; otherwise the usage is priced here. A figure
        that is NaN, infinite or negative is not a bill: a call with a hold settles at that hold, and a call without one
        is refused before any change. Spend therefore stays finite, and a waiting reservation is never stalled by it.
        """
        if cost is None:
            cost = cost_usd(model, usage)
        elif not math.isfinite(cost) or cost < 0:
            if ticket is None:
                raise ValueError("a reported cost must be finite and not negative")
            cost = None  # not a bill: the call settles at its hold below, as a call that reports nothing does
        with self._lock:
            if ticket is not None:
                held = self._held.pop(ticket)  # KeyError when the ticket is unknown or already settled
                if cost is None:
                    cost = held
                if cost > held:
                    self.overrun_usd += cost - held
            self.spent_usd += cost
            self._settled.notify_all()  # a reservation waiting on this hold may now fit
        return cost


class EnvTools:
    """Whitelisted GigaLeanRLMEnv tools. Model-chosen arguments reach the method by keyword only. Nothing is executed.

    Held-out papers never reach the model. A path argument naming one is refused before the env runs, search and
    domain_slice hits under one are dropped before the result is serialized, and imports drops held-out modules.
    Live runs pass the Lane 1B guard as `env` and its query scrub as `scrub`. A search query loses its held-out ids,
    and any call the guard refuses gets the same generic "not available", whatever the reason.
    """

    def __init__(
        self,
        env: Any,
        denylist: Denylist,
        *,
        scrub: Callable[[str], str] | None = None,
        guard: Any = None,
    ) -> None:
        self._env = env
        self._deny = denylist
        self._scrub = scrub or (lambda text: text)
        self.guard = guard  # the Lane 1B guard behind `env`, for its audit; None in a dry run
        self._lock = threading.Lock()  # one call at a time: the env is not built for concurrent callers

    def call(self, tool: str, args: dict) -> str:
        with self._lock:
            return self._call(tool, args)

    def _call(self, tool: str, args: dict) -> str:
        if tool not in TOOL_ARGS:
            raise ToolError(f"unknown tool {tool!r}")
        extra = set(args) - TOOL_ARGS[tool]
        if extra:
            raise ToolError(f"unexpected arguments {sorted(extra)} for {tool}")
        try:
            out = self._serve(tool, args)
        except PermissionError as exc:
            raise ToolError("not available") from exc
        return json.dumps(out, default=str)[:MAX_TOOL_OUTPUT_CHARS]

    def _serve(self, tool: str, args: dict) -> Any:
        if tool == "search":
            try:
                query = self._scrub(str(args.get("query", "")))
            except ValueError as exc:
                raise ToolError("not available") from exc
            if not query.strip():
                return []  # the query named only held-out ids, so there is nothing to search for
            hits = self._env.search(query, limit=min(int(args.get("limit", 10)), 25))
            return self._deny.filter_hits(hits)
        if tool == "domain_slice":
            hits = self._env.domain_slice(str(args.get("domain", "")), limit=min(int(args.get("limit", 25)), 100))
            return self._deny.filter_hits(hits)
        try:
            path = self._deny.checked_path(str(args.get("path", "")))
        except PathRefused as exc:
            raise ToolError(str(exc)) from exc
        out = getattr(self._env, tool)(str(args.get("repo", "")), path)
        if tool == "imports":
            try:
                out = self._deny.filter_imports(out)
            except OutputRefused as exc:
                raise ToolError(str(exc)) from exc
        return out


class DryTools:
    """Plumbing only: canned results, no GigaLean checkout needed."""

    def call(self, tool: str, args: dict) -> str:
        if tool not in TOOL_ARGS:
            raise ToolError(f"unknown tool {tool!r}")
        return json.dumps({"dry_run": True, "tool": tool, "args": args}, sort_keys=True)


def python_match(answer: str, expected: str) -> bool:
    """Case-sensitive match of a Python answer to its expected JSON encoding (Director ruling, q70).

    Runs of whitespace collapse on both sides, as before. Case does not fold, so '"cd"' does not
    match '"Cd"'. Whitespace inside a JSON string collapses too: the one leniency left.
    """
    return " ".join(answer.split()) == " ".join(expected.split())


class Checker:
    """Case-sensitive exact match for synthetic and Python tasks; the Lean checker when one is wired.

    Lean tasks are scored only through a LeanChecker (lean_checker.py), which runs LeanSide's check.
    Without one, Lean stays unscored: supports() is False and check() raises instead of passing silently.
    """

    def __init__(self, lean: Any = None) -> None:
        self._lean = lean
        self._lock = threading.Lock()  # LeanSide checks one proof at a time

    def supports(self, domain: str) -> bool:
        """True when check() can score this domain: Python always, Lean only with a LeanChecker wired."""
        return domain == "python" or (domain == "lean4" and self._lean is not None)

    def check(self, task: Task, answer: str) -> bool:
        if task.domain == "python" and task.expected is not None:
            return python_match(answer, task.expected)
        if task.domain == "lean4" and self._lean is not None:
            with self._lock:
                return bool(self._lean.check(task, answer))
        raise NotImplementedError(f"no checker wired for {task.domain} task {task.task_id}")


class AdmissionDenied(RuntimeError):
    """The retraction guard refused an admission. Expected, so it is recorded on the row beside the checker result."""


# Refusals from boop's guard (lib/gigalean_retraction_guard.py). Any other IntegrityError is a bug and propagates.
GUARD_DENIALS = (
    "retracted block ID cannot be reused",
    "retired upstream dependency",
    "missing or retracted CLM parent",
)


class VerifiedBlocks:
    """VBM memory over a verified store and its retraction guard. Only ACTIVE, unretracted blocks are reused."""

    def __init__(self, store: Any, guard: Any) -> None:
        self._store = store
        self._guard = guard
        # The store and its guard take one caller at a time: a block is read, admitted and retracted in order.
        self._lock = threading.Lock()

    @staticmethod
    def block_id(task: Task) -> str:
        """Bind the ID to the exact prompt text, domain, source pin and dependency identities.

        Case and spacing count, so a variant prompt never reuses another prompt's block.
        A new pin or dependency set gets a fresh ID, so a retracted ID never blocks it.
        A retired revision stays blocked: the guard refuses its dependency at insert.
        """
        identity = {
            "domain": task.domain,
            "prompt": exact_prompt_key(task.prompt),
            "pinned_sha": task.pinned_sha,
            "deps": sorted(list(dep) for dep in task.deps),
        }
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
        return f"h2h-{digest[:32]}"

    def lookup(self, task: Task) -> str | None:
        with self._lock:
            row = self._store.get_block(self.block_id(task))
        if not row or row.get("status") != "ACTIVE" or row.get("retracted_at"):
            return None
        return str(json.loads(row["lean_code"])["answer"])

    def admit(self, task: Task, answer: str) -> None:
        payload = json.dumps({"answer": answer, "domain": task.domain}, sort_keys=True)
        deps = [{"repo": repo, "path": path, "head_sha": task.pinned_sha} for repo, path in task.deps]
        tier = "T0_PYTHON_EXACT" if task.domain == "python" else "T0_LEAN4"
        try:
            with self._lock:
                self._store.register_block(self.block_id(task), task.prompt, payload, deps, verification_tier=tier)
        except sqlite3.IntegrityError as exc:
            if not any(reason in str(exc) for reason in GUARD_DENIALS):
                raise
            raise AdmissionDenied(str(exc)) from exc

    def retract(self, seeds: list[tuple[str, str, str | None]], reason: str) -> dict[str, Any]:
        """Retire each (repo, path, pinned_sha) through the guard. pinned_sha None retires every revision of the path."""
        retracted: set[str] = set()
        surviving: set[str] = set()
        for repo, path, pinned_sha in seeds:
            with self._lock:
                report = self._guard.retract_affected(repo, path, reason=reason, pinned_sha=pinned_sha)
            retracted.update(report["retracted_blocks"])
            surviving.update(report["surviving_blocks"])
        return {"retracted_blocks": sorted(retracted), "surviving_blocks": sorted(surviving)}


REPLY_HEAD_CHARS = 240
REPLY_TAIL_CHARS = 120


def _parse_action(text: str) -> tuple[dict | None, str | None]:
    """The action in one reply, or (None, reason) when the reply breaks the protocol."""
    try:
        obj = json.loads(text.strip())
    except (ValueError, TypeError) as exc:
        return None, f"not JSON: {getattr(exc, 'msg', exc)} at char {getattr(exc, 'pos', '?')}"
    if not isinstance(obj, dict):
        return None, f"JSON {type(obj).__name__}, not an object"
    if obj.get("action") not in ("final", "tool"):
        return None, f"action {str(obj.get('action'))[:40]!r} is neither final nor tool"
    return obj, None


def _protocol_detail(reason: str, comp: Completion) -> dict:
    """What a refused reply looked like, without keeping all of it: enough to tell a code fence, prose before the
    JSON, a cut-off reply or a wrong action apart from the log alone."""
    text = comp.text
    return {
        "reason": reason,
        "parse_error": reason,
        "reply_chars": len(text),
        "reply_head": text[:REPLY_HEAD_CHARS],
        "reply_tail": text[-REPLY_TAIL_CHARS:] if len(text) > REPLY_HEAD_CHARS else "",
        "stop_reason": comp.stop_reason,
        "output_tokens": comp.usage.output_tokens,
    }


def _add_usage(acc: dict[str, int], usage: Usage) -> None:
    acc["input_tokens"] += usage.input_tokens
    acc["cache_write_tokens"] += usage.cache_write_tokens
    acc["cache_read_tokens"] += usage.cache_read_tokens
    acc["output_tokens"] += usage.output_tokens


def _finish(row: dict, started: float) -> dict:
    row["wall_s"] = round(time.perf_counter() - started, 4)
    row["cost_usd"] = round(row["cost_usd"], 8)
    return row


RAG_STOPWORDS = frozenset({
    "theorem", "lemma", "example", "definition", "instance", "structure", "class", "namespace", "section",
    "variable", "public", "private", "protected", "noncomputable", "import", "module", "where", "with", "then",
    "else", "match", "open", "have", "show", "from", "suffices", "calc", "fun", "let", "exact", "apply", "intro",
    "intros", "simp", "only", "simpa", "dsimp", "rw", "rewrite", "unfold", "specialize", "refine", "constructor",
    "cases", "induction", "obtain", "rcases", "rintro", "use", "exists", "forall", "ring", "linarith", "nlinarith",
    "positivity", "omega", "decide", "norm_num", "aesop", "field_simp", "funext", "congr", "rfl", "trivial",
    "this", "sorry", "true", "false", "some", "none", "type", "prop", "sort", "contradiction", "assumption",
    "split", "trans", "symm", "ext", "conv", "mem", "lean", "mathlib",
    # Words the prompt carries outside the declarations: the expose attribute, the Papers namespace, the omission marker
    "expose", "papers", "arxiv", "attribute", "universe", "notation", "omitted", "earlier", "declarations",
})
# Generic Lean words of four letters or more, which name no topic of the paper.
RAG_GENERIC = frozenset({
    "zero", "nonneg", "nonpos", "assoc", "right", "left", "self", "comm", "eval", "mono", "succ", "pred", "cast",
    "lift",
})
_LEAN_BLOCK = re.compile(r"```lean\n(.*?)```", re.S)
_HEADER_LINE = re.compile(r"^File `[^`]*`.*$", re.M)
_IMPORT_LINE = re.compile(r"^\s*(public\s+)?import\b.*$|^\s*module\s*$", re.M)
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+")


def _code_only(text: str) -> str:
    """The Lean text without its comments. Block comments nest. A context window can open inside a comment, as the
    attribution of a truncated file does, so everything up to its first orphan "-/" is dropped."""
    opened, closed = text.find("/-"), text.find("-/")
    i = closed + 2 if closed != -1 and (opened == -1 or closed < opened) else 0
    out: list[str] = []
    depth = 0
    while i < len(text):
        if text.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and text.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            i += 1
        elif text.startswith("--", i):
            end = text.find("\n", i)
            i = len(text) if end == -1 else end
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def content_terms(prompt: str) -> list[str]:
    """Lowercase words from the file's Lean body, longest first. Index names are file and module names, so a
    declaration name like hausdorffMeasure_toParabolic_eq_zero yields its topic words: hausdorff, measure, parabolic.
    The header, attribution, imports, keywords and generic Lean words are left out."""
    fenced = _LEAN_BLOCK.search(prompt)
    body = _IMPORT_LINE.sub(" ", _code_only(fenced.group(1) if fenced else _HEADER_LINE.sub(" ", prompt)))
    first: dict[str, int] = {}
    for i, tok in enumerate(re.findall(r"[A-Za-z][A-Za-z0-9_]*", body)):
        for part in tok.split("_"):
            for word in _WORD.findall(part):
                w = word.lower()
                if len(w) >= 4 and w not in RAG_STOPWORDS and w not in RAG_GENERIC and not w.isdigit():
                    first.setdefault(w, i)
    return sorted(first, key=lambda t: (-len(t), first[t]))


def rag_retrieve(tools: Any, prompt: str, top_k: int) -> tuple[str, str | None, int]:
    """Plain RAG's one retrieval, made of a few searches. Returns (hits JSON, query used or None, searches made).

    GigaLean's search joins every word with AND, so the whole prompt matches nothing. Each candidate term is probed
    for a hit first, and the longest indexed terms are then tried as one AND query, shortened until it hits.
    """
    searches = 0
    indexed: list[str] = []
    for term in content_terms(prompt)[:12]:
        searches += 1
        if tools.call("search", {"query": term, "limit": 1}) != "[]":
            indexed.append(term)
    for n in (3, 2, 1):
        if len(indexed) < n:
            continue
        query = " ".join(indexed[:n])
        searches += 1
        hits = tools.call("search", {"query": query, "limit": top_k})
        if hits != "[]":
            return hits, query, searches
    return "[]", None, searches


def _settle(row: dict, budget: Budget, model: str, usage: Usage, ticket: int, held: float,
            cost: float | None = None) -> None:
    """Settle one call's hold: its cost goes on the row, and any amount past the hold goes on it as overrun."""
    spent = budget.charge(model, usage, ticket=ticket, cost=cost)
    row["cost_usd"] += spent
    row["overrun_usd"] += max(0.0, spent - held)


def new_row(arm: str, task: Task, model: str, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """One task-run's row before its first call. A caller that keeps the dict it passes to run_task can read what the
    task spent even when run_task raises."""
    return {
        "arm": arm,
        "model": model,
        "max_output_tokens": max_output_tokens,
        "task_id": task.task_id,
        "split": task.split,
        "domain": task.domain,
        "synthetic": task.synthetic,
        "solved": False,
        "answer": None,
        "reused": False,
        "admitted": False,
        "admission_denied": None,
        "injected_skills": [],
        "preface_sha256": None,
        "calls": 0,
        "tool_calls": 0,
        "stop_reason": None,
        "protocol_error": False,
        "protocol_detail": None,
        "error": None,
        "budget_halt": False,
        "usage": {"input_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0},
        "cost_usd": 0.0,
        "overrun_usd": 0.0,
    }


def run_task(
    arm: str,
    task: Task,
    adapter: Adapter,
    *,
    budget: Budget,
    checker: Checker,
    tools: EnvTools | DryTools,
    blocks: VerifiedBlocks | None = None,
    top_k: int = 8,
    max_turns: int = 6,
    max_output_tokens: int = MAX_OUTPUT_TOKENS,
    row: dict[str, Any] | None = None,
    preface: str = "",  # verified dependency code, shown ahead of the prompt; vbm_reuse only
    injected_skills: tuple[str, ...] = (),  # the skill ids of the blocks in preface
) -> dict:
    """Run one task through one arm with one adapter and return a JSON-ready row. Pass a row from new_row to keep a
    handle on it: when run_task raises, that row holds what the task had spent by then."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if (preface or injected_skills) and arm != "vbm_reuse":
        raise ValueError(f"only vbm_reuse takes verified dependency code, not {arm!r}")
    started = time.perf_counter()
    if row is None:
        row = new_row(arm, task, adapter.model, max_output_tokens)
    row["injected_skills"] = list(injected_skills)
    row["preface_sha256"] = hashlib.sha256(preface.encode("utf-8")).hexdigest() if preface else None
    # A domain with no checker is unscored: solved stays None, and nothing is admitted or reused for it.
    row["checked"] = checker.supports(task.domain)
    if not row["checked"]:
        row["solved"] = None
    try:
        if arm == "vbm_gigalean" and blocks is not None:
            cached = blocks.lookup(task)
            if cached is not None:
                row.update(reused=True, answer=cached, stop_reason="reused")
                if row["checked"]:
                    row["solved"] = checker.check(task, cached)
                return _finish(row, started)

        if arm == "plain_rag":
            system_policy = "TOOLS: none. Answer directly."
            row["retrieval_refused"] = False
            row["retrieval_query"], row["retrieval_searches"] = None, 0
            try:
                hits, row["retrieval_query"], row["retrieval_searches"] = rag_retrieve(tools, task.prompt, top_k)
            except ToolError as exc:
                # The guard refused the retrieval. The model answers with no retrieved text, and the row records it.
                hits = f"ERROR: {exc}"
                row["retrieval_refused"] = True
            user = f"RETRIEVED: {hits}\n\nTASK: {task.prompt}"
        else:
            system_policy = "TOOLS: " + ", ".join(sorted(TOOL_ARGS)) + ". Call at most one tool per turn."
            # With nothing served, vbm_reuse sends exactly the plain_agent prompt.
            user = f"{preface.rstrip()}\n\nTASK: {task.prompt}" if preface else task.prompt
        system = (
            "You answer benchmark tasks. Reply with exactly one JSON object and nothing else: "
            '{"action": "final", "answer": "..."} or {"action": "tool", "tool": NAME, "args": {...}}.\n'
            + system_policy
        )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

        final_answer: str | None = None
        for _ in range(max_turns):
            est_in = sum(len(m["content"]) for m in messages) // 4
            # Workers wait on each other's open holds. A serial run never has one open, so it never waits.
            hold = budget.reserve(adapter.model, est_in, max_output_tokens, wait=True)
            held = worst_case_usd(adapter.model, est_in, max_output_tokens)  # the amount reserved
            try:
                comp: Completion = adapter.complete(messages, max_output_tokens=max_output_tokens, task_key=task.key)
            except CLIError as exc:
                # The CLI failed, timed out or refused the reply, and the call may still have been billed. The hold
                # settles at what the CLI reported. A call that reported nothing, such as a timeout, settles at the
                # worst case its hold reserved: two turns at the cap, since the CLI has been seen to continue a reply
                # into a second turn. The row ends with the error, and the arm goes on to its next task.
                if exc.billed_usd is None:
                    billed = worst_case_usd(adapter.model, est_in, max_output_tokens)
                else:
                    billed = exc.billed_usd
                row["calls"] += 1
                _settle(row, budget, adapter.model, Usage(), hold, held, cost=billed)
                row["stop_reason"] = "cli_error"
                row["error"] = str(exc)[:300]
                break
            except BaseException:
                # The provider may have billed a call that raised, so the hold settles at its worst case.
                # The row takes the same amount, so a caller holding the row sees what this task spent.
                worst = worst_case_usd(adapter.model, est_in, max_output_tokens)
                _settle(row, budget, adapter.model, Usage(), hold, held, cost=worst)
                raise
            row["calls"] += 1
            row["stop_reason"] = comp.stop_reason
            _settle(row, budget, adapter.model, comp.usage, hold, held, cost=comp.cost_usd)
            _add_usage(row["usage"], comp.usage)

            action, reason = _parse_action(comp.text)
            if action is not None and action["action"] == "tool" and arm == "plain_rag":
                action, reason = None, "a tool call, but plain_rag has no tools"
            if action is None:
                row["protocol_error"] = True
                row["stop_reason"] = "protocol_error"
                row["protocol_detail"] = _protocol_detail(reason, comp)
                break
            if action["action"] == "final":
                final_answer = str(action.get("answer", ""))
                break
            try:
                result = tools.call(str(action.get("tool", "")), dict(action.get("args") or {}))
            except ToolError as exc:
                result = f"ERROR: {exc}"
            row["tool_calls"] += 1
            messages.append({"role": "assistant", "content": comp.text})
            messages.append({"role": "user", "content": f"TOOL_RESULT: {result}"})
        else:
            row["stop_reason"] = "max_turns"

        if final_answer is not None:
            row["answer"] = final_answer
            if row["checked"]:
                row["solved"] = checker.check(task, final_answer)
            if arm == "vbm_gigalean" and blocks is not None and row["solved"]:
                try:
                    blocks.admit(task, final_answer)
                except AdmissionDenied as exc:
                    # The guard refused the write. The checker result on this row stands.
                    row["admission_denied"] = str(exc)
                else:
                    row["admitted"] = True
    except BudgetExceeded as exc:
        row["budget_halt"] = True
        row["stop_reason"] = "budget_halt"
        row["budget_detail"] = str(exc)
    return _finish(row, started)


WRITE_SYSTEM = (
    "You write one Python function from its contract and its training examples. Reply with exactly one JSON object "
    'and nothing else: {"action": "final", "answer": "<the complete Python definition>"}.'
)
_CODE_FENCE = re.compile(r"^```[A-Za-z]*\n(.*?)\n?```$", re.S)


def write_messages(skill: Skill) -> list[dict[str, str]]:
    """The prompt that asks for one dependency's code: its contract and its train examples, and nothing else."""
    examples = "\n".join(f"  {json.dumps(arg)} -> {json.dumps(ret)}" for arg, ret in skill.train)
    modules = ", ".join(f"`{module}`" for module in sorted(ALLOWED_IMPORTS))
    user = (
        f"{skill.prompt}\n\nTraining examples for `{skill.name}` (argument -> return value, JSON):\n{examples}\n\n"
        f"Answer with the complete Python definition of `{skill.name}`. It runs only as written, at import and when "
        f"called: it may import only these standard modules: {modules}. Its module-level constants are plain literals, "
        "and its defaults and annotations call nothing. It has no decorators, module-level calls, tests or prints."
    )
    return [{"role": "system", "content": WRITE_SYSTEM}, {"role": "user", "content": user}]


def _unfenced(text: str) -> str:
    """The code in an answer, without a Markdown fence around it, ending in one newline."""
    stripped = text.strip()
    match = _CODE_FENCE.match(stripped)
    return (match.group(1) if match else stripped).rstrip() + "\n"


def new_dependency_row(skill: Skill, model: str, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """One dependency's row before its call. A caller that keeps it can read what the write spent when it raises."""
    return {
        "kind": "dependency", "arm": "vbm_reuse", "model": model, "task_id": f"dep:{skill.skill_id}",
        "skill_id": skill.skill_id, "name": skill.name, "max_output_tokens": max_output_tokens,
        "calls": 0, "stop_reason": None, "protocol_error": False, "protocol_detail": None, "error": None,
        "budget_halt": False, "admitted": False, "admission": None, "code": None, "code_sha256": None,
        "usage": {"input_tokens": 0, "cache_write_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0},
        "cost_usd": 0.0, "overrun_usd": 0.0,
    }


def write_dependency(adapter: Adapter, skill: Skill, store: DependencyStore, budget: Budget, *,
                     row: dict[str, Any] | None = None, max_output_tokens: int = MAX_OUTPUT_TOKENS) -> dict[str, Any]:
    """Ask the model for one dependency's code, and admit it only when it passes the skill's train examples. One call,
    no retry. A reply that breaks the protocol or fails the examples is recorded, and nothing is admitted from it."""
    if row is None:
        row = new_dependency_row(skill, adapter.model, max_output_tokens)
    task_id = row["task_id"]
    messages = write_messages(skill)
    est_in = sum(len(m["content"]) for m in messages) // 4
    try:
        hold = budget.reserve(adapter.model, est_in, max_output_tokens, wait=True)
    except BudgetExceeded as exc:
        row["budget_halt"] = True
        row["stop_reason"] = "budget_halt"
        row["budget_detail"] = str(exc)
        return row
    held = worst_case_usd(adapter.model, est_in, max_output_tokens)  # the amount reserved
    try:
        comp = adapter.complete(messages, max_output_tokens=max_output_tokens, task_key=task_id)
    except CLIError as exc:
        # As in run_task: a call that reported no billing settles at its worst case.
        billed = held if exc.billed_usd is None else exc.billed_usd
        row["calls"] += 1
        _settle(row, budget, adapter.model, Usage(), hold, held, cost=billed)
        row["stop_reason"] = "cli_error"
        row["error"] = str(exc)[:300]
        return row
    except BaseException:
        _settle(row, budget, adapter.model, Usage(), hold, held, cost=held)
        raise
    row["calls"] += 1
    row["stop_reason"] = comp.stop_reason
    _settle(row, budget, adapter.model, comp.usage, hold, held, cost=comp.cost_usd)
    _add_usage(row["usage"], comp.usage)
    action, reason = _parse_action(comp.text)
    if action is None or action["action"] != "final":
        row["protocol_error"] = True
        row["stop_reason"] = "protocol_error"
        row["protocol_detail"] = _protocol_detail(reason or "a tool action, and writing offers no tools", comp)
        return row
    code = _unfenced(str(action.get("answer", "")))
    verdict = store.admit(skill, code)
    row["admitted"] = verdict.admitted
    row["admission"] = {"passed": verdict.passed, "total": verdict.total, "reason": verdict.reason}
    row["code"] = code
    row["code_sha256"] = hashlib.sha256(code.encode("utf-8")).hexdigest()
    return row


__all__ = [
    "ARMS",
    "AdmissionDenied",
    "Budget",
    "BudgetExceeded",
    "Checker",
    "DryTools",
    "EnvTools",
    "ToolError",
    "VerifiedBlocks",
    "new_row",
    "run_task",
    "write_dependency",
    "write_messages",
]
