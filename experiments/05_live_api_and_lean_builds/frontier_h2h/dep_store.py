"""Skill-keyed verified dependency store for the vbm_reuse arm (Lane 4C).

A dependency skill's code is admitted only when it defines that skill's own function, imports only the allowed stdlib
modules, runs no code at import beyond literal constants, uses no forbidden name, and passes every train example of the
skill. The check runs in a `python3 -I` subprocess under a timeout. The store is
keyed by skill_id and function name. A lookup serves a block only at or after the skill's introduction stage and only
before its retraction: the stream order of the causal definition (#17629 Flag 1). Admission reads train pairs alone; no
eval or holdout row reaches this module.

    python3 -B -m unittest frontier_h2h.test_dep_store -v
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path

__all__ = [
    "ADMISSION_TIMEOUT_S",
    "ALLOWED_IMPORTS",
    "Block",
    "DependencyStore",
    "Skill",
    "Verdict",
    "admit_code",
    "injection",
    "load_skills",
    "served_blocks",
    "static_problem",
]

ADMISSION_TIMEOUT_S = 10.0

# Names a verified block may not use. The subprocess is the isolation; these refuse the obvious escape routes early.
FORBIDDEN_NAMES = frozenset({
    "__builtins__", "__import__", "breakpoint", "compile", "eval", "exec", "globals", "input", "locals", "open", "vars",
})

# The stdlib modules a block may import: pure code, with no file, process or network access.
ALLOWED_IMPORTS = frozenset({"__future__", "collections", "functools", "itertools", "math", "re", "string"})

# Runs in the child process. Its stdout is redirected while the block runs, so a block that prints cannot spoil the
# result, which is written to the real stdout at the end.
_HARNESS = r"""
import json
import sys

payload = json.loads(sys.stdin.read())
real_stdout = sys.stdout
sys.stdout = open("/dev/null", "w")
result = {"passed": 0, "total": len(payload["train"]), "error": None, "failures": []}
try:
    namespace = {"__name__": "candidate"}
    exec(compile(payload["code"], "<candidate>", "exec"), namespace)
    function = namespace[payload["name"]]
except BaseException as exc:
    result["error"] = "definition failed: " + type(exc).__name__ + ": " + str(exc)[:200]
else:
    for arg, want in payload["train"]:
        want_json = json.dumps(want, sort_keys=True)
        try:
            got_json = json.dumps(function(arg), sort_keys=True)
        except BaseException as exc:
            result["failures"].append({"arg": arg, "error": type(exc).__name__ + ": " + str(exc)[:200]})
            continue
        if got_json == want_json:
            result["passed"] += 1
        else:
            result["failures"].append({"arg": arg, "want": want, "got": got_json[:200]})
real_stdout.write(json.dumps(result, sort_keys=True))
"""


@dataclasses.dataclass(frozen=True)
class Skill:
    """A dependency skill: its function name, its introduction and retraction stages, and its train examples."""

    skill_id: str
    name: str
    stage: int
    retracted_at: int | None
    train: tuple[tuple[object, object], ...]  # (argument, return value) pairs; the only data admission reads
    prompt: str = ""  # the contract the model is asked to follow when it writes the code

    @classmethod
    def from_row(cls, row: dict) -> Skill:
        if row["role"] != "train":
            raise ValueError(f"{row['skill_id']} is not a train skill: role {row['role']!r}")
        train = tuple((pair[0], pair[1]) for pair in row["train"])
        return cls(row["skill_id"], row["name"], int(row["stage"]), row["retracted_at"], train, row.get("prompt", ""))


@dataclasses.dataclass(frozen=True)
class Verdict:
    skill_id: str
    name: str
    admitted: bool
    passed: int
    total: int
    reason: str  # empty when admitted


@dataclasses.dataclass(frozen=True)
class Block:
    """An admitted block: the exact code, with the skill's stage and retraction that the lookup checks."""

    skill_id: str
    name: str
    stage: int
    retracted_at: int | None
    code: str
    code_sha256: str
    train_passed: int


def load_skills(pack: Path) -> dict[str, Skill]:
    """The skills of a dependency pack (JSONL), keyed by skill_id. A duplicate skill_id is refused."""
    rows = [json.loads(line) for line in pack.read_text(encoding="utf-8").splitlines() if line.strip()]
    skills = [Skill.from_row(row) for row in rows]
    by_id = {skill.skill_id: skill for skill in skills}
    if len(by_id) != len(skills):
        raise ValueError(f"{pack} repeats a skill_id")
    return by_id


# Nodes that run code, or bind a name, when they are reached. A default or annotation holding one would run at import.
_RUNS_CODE = (ast.Call, ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)


def _inert(node: ast.AST) -> bool:
    """True when reaching `node` runs no code: a lambda's body runs only when called, so only its defaults count."""
    if isinstance(node, ast.Lambda):
        return _inert(node.args)
    if isinstance(node, _RUNS_CODE):
        return False
    return all(_inert(child) for child in ast.iter_child_nodes(node))


def _literal(node: ast.AST) -> bool:
    """True when `node` is a plain literal: it evaluates to itself and calls nothing."""
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return False
    return True


def static_problem(code: str, name: str) -> str | None:
    """Why a block is refused before it runs, or None when it may run. Admission executes only the function body: at
    import, a block holds its allowed stdlib imports, a docstring, literal constants, and definitions whose defaults and
    annotations call nothing. It defines `name`, and it has no forbidden name, no dunder name or attribute, and no
    decorator."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax error at line {exc.lineno}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"imports {alias.name}, which is not an allowed module"
        if isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"imports {module}, which is not an allowed module"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            return f"uses {node.id}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"uses the attribute {node.attr}"
    defined = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                return "a decorator runs code"
            if not _inert(node.args) or (node.returns is not None and not _inert(node.returns)):
                return "a default or annotation runs code"
            defined = defined or node.name == name
        elif isinstance(node, ast.Assign):
            if not all(isinstance(target, ast.Name) for target in node.targets) or not _literal(node.value):
                return "a top-level assignment is not a plain literal"
        elif isinstance(node, ast.AnnAssign):
            if not _inert(node.annotation):
                return "a default or annotation runs code"
            if not isinstance(node.target, ast.Name) or (node.value is not None and not _literal(node.value)):
                return "a top-level annotated assignment is not a plain literal"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            continue  # checked above
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue  # a docstring
        else:
            return f"top-level {type(node).__name__} is not allowed"
    if not defined:
        return f"does not define {name}"
    return None


def _run_isolated(code: str, name: str, train: Iterable[tuple[object, object]], timeout_s: float) -> dict:
    payload = json.dumps({"code": code, "name": name, "train": [list(pair) for pair in train]})
    with tempfile.TemporaryDirectory() as scratch:
        try:
            done = subprocess.run(
                [sys.executable, "-I", "-c", _HARNESS],
                input=payload, capture_output=True, text=True, cwd=scratch, timeout=timeout_s, check=False,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
        except subprocess.TimeoutExpired:
            return {"passed": 0, "error": f"timed out after {timeout_s:g} s"}
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return {"passed": 0, "error": f"harness output unreadable (exit {done.returncode})"}


def admit_code(skill: Skill, code: str, *, timeout_s: float = ADMISSION_TIMEOUT_S) -> Verdict:
    """The verdict on a candidate block: admitted only when it passes every train example of its skill."""
    total = len(skill.train)
    refused = dict(skill_id=skill.skill_id, name=skill.name, admitted=False, total=total)
    if total == 0:
        return Verdict(**refused, passed=0, reason="no train examples")
    problem = static_problem(code, skill.name)
    if problem is not None:
        return Verdict(**refused, passed=0, reason=problem)
    outcome = _run_isolated(code, skill.name, skill.train, timeout_s)
    passed = int(outcome.get("passed", 0))
    if outcome.get("error"):
        return Verdict(**refused, passed=passed, reason=str(outcome["error"]))
    if passed != total:
        return Verdict(**refused, passed=passed, reason=f"passed {passed} of {total} train examples")
    return Verdict(skill.skill_id, skill.name, True, passed, total, "")


class DependencyStore:
    """Admitted blocks keyed by (skill_id, function name). Admission and lookup may come from several workers."""

    def __init__(self, *, timeout_s: float = ADMISSION_TIMEOUT_S) -> None:
        self._timeout_s = timeout_s
        self._blocks: dict[tuple[str, str], Block] = {}
        self._lock = threading.Lock()

    def admit(self, skill: Skill, code: str) -> Verdict:
        verdict = admit_code(skill, code, timeout_s=self._timeout_s)
        if verdict.admitted:
            block = Block(skill_id=skill.skill_id, name=skill.name, stage=skill.stage, retracted_at=skill.retracted_at,
                          code=code, code_sha256=hashlib.sha256(code.encode("utf-8")).hexdigest(),
                          train_passed=verdict.passed)
            with self._lock:
                self._blocks[(skill.skill_id, skill.name)] = block
        return verdict

    def block(self, skill_id: str, name: str, *, eval_stage: int) -> Block | None:
        """The admitted block for this skill and function name, when the stream order serves it at eval_stage."""
        with self._lock:
            found = self._blocks.get((skill_id, name))
        if found is None or found.stage > eval_stage:  # not yet introduced at this stage
            return None
        if found.retracted_at is not None and found.retracted_at <= eval_stage:  # retracted by this stage
            return None
        return found

    def snapshot(self) -> list[dict]:
        """Every admitted block, for the receipt, in a fixed order."""
        with self._lock:
            blocks = sorted(self._blocks.values(), key=lambda block: (block.skill_id, block.name))
        return [{"skill_id": b.skill_id, "name": b.name, "stage": b.stage, "retracted_at": b.retracted_at,
                 "code_sha256": b.code_sha256, "train_passed": b.train_passed} for b in blocks]


def injection(blocks: Iterable[Block]) -> str:
    """The exact verified code of each block, for a prompt. Empty when there is none."""
    parts = [f"# {block.skill_id}\n{block.code.rstrip()}" for block in blocks]
    if not parts:
        return ""
    header = "VERIFIED DEPENDENCY CODE (each block passed its skill's train examples; use it exactly as written):"
    return header + "\n\n" + "\n\n".join(parts) + "\n"


def served_blocks(store: DependencyStore, skills: dict[str, Skill], deps: Iterable[str],
                  eval_stage: int) -> list[Block]:
    """The admitted blocks that a task's dependencies are served at its eval stage, in dependency order. A dependency
    the pack does not hold is refused: a task may not use a skill that was never written."""
    blocks: list[Block] = []
    for skill_id in deps:
        if skill_id not in skills:
            raise ValueError(f"{skill_id} is a dependency of a task but is not in the dependency pack")
        block = store.block(skill_id, skills[skill_id].name, eval_stage=eval_stage)
        if block is not None:
            blocks.append(block)
    return blocks
