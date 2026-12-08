"""Read the whir Stage 0 Python suite (commit 615d6bf) into Lane 4C manifest tasks.

The builder (experiments/07_phase4_gigalean/stage0_python_suite.py) writes
<root>/manifest.json and <root>/<stream>/{skills,holdout,compositions,retractions}.jsonl
(plus schedule.json per stream). This reader works
from those files alone and never imports the suite code. It refuses a root whose
manifest does not report all_gates_pass, or whose files differ from their sha256.

Tasks (domain "python", synthetic False):
  eval     skill:<skill_id>#e<k>       each live train skill (retracted v1 skills excluded)
  eval     comp:<comp_id>#e<k>         each composition not invalidated by a retraction
  holdout  holdout:<skill_id>#e<k>     each holdout skill (never trained by the curriculum)

Each prompt carries the teaching the suite defines: the skill's own training pairs,
and for a composition both contracts' pairs. The direct arms send only task.prompt,
so they see what the curriculum gave them. expected is the JSON encoding of the
return value. The runner's Checker compares the answer with the expected JSON
case-sensitively (whitespace runs collapse), so "Cd" and "cd" are different answers.
load_suite counts the string answers with an uppercase letter as str_tasks_case_sensitive.

deps pins each answer to the skills it uses, as (SUITE_REPO, skill_id), so a
retraction can cascade to the verified blocks built on those skills.

Run from experiments/05_live_api_and_lean_builds/:
    python3 -B -m frontier_h2h.gigalean_suite --root SUITE_DIR --out manifest.jsonl [--sample-eval N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .manifest import Task, check_splits, dump_jsonl

SUITE_REPO = "phase4-python-suite"
_SIGNATURE = re.compile(r"^def (\w+)\((\w+): ([\w\[\]]+)\) -> ([\w\[\]]+)$")


class SuiteError(ValueError):
    """The root is not a complete, pinned, all-gates-pass suite."""


def load_manifest(root: Path) -> dict:
    """Read <root>/manifest.json and check every file it lists against its sha256."""
    path = root / "manifest.json"
    if not path.is_file():
        raise SuiteError(f"no manifest.json in {root}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("all_gates_pass") is not True:
        raise SuiteError("suite manifest does not report all_gates_pass")
    for rel, digest in manifest["files"].items():
        target = root / rel
        if not target.is_file():
            raise SuiteError(f"missing suite file {rel}")
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise SuiteError(f"sha256 mismatch for {rel}")
    return manifest


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _signature(sig: str) -> tuple[str, str]:
    """Function name and argument name from 'def name(arg: type) -> type'."""
    match = _SIGNATURE.match(sig)
    if match is None:
        raise SuiteError(f"unparsed signature {sig!r}")
    return match.group(1), match.group(2)


def _examples(arg: str, pairs: list) -> str:
    return "\n".join(f"  {arg}={json.dumps(x)} -> {json.dumps(y)}" for x, y in pairs)


def _query(name: str, arg: str, x) -> str:
    return (f"Query: return the value of `{name}` for {arg}={json.dumps(x)}.\n"
            "Answer with only the JSON encoding of the return value.")


def skill_prompt(skill: dict, x) -> str:
    name, arg = _signature(skill["signature"])
    return (f"{skill['prompt']}\n\n"
            f"Training examples for `{name}` (argument -> return value, JSON):\n"
            f"{_examples(arg, skill['train'])}\n\n{_query(name, arg, x)}")


def composition_prompt(comp: dict, inner: dict, outer: dict, x) -> str:
    name, arg = _signature(comp["signature"])
    parts = [comp["prompt"], ""]
    for label, skill in (("Contract 1", inner), ("Contract 2", outer)):
        sname, sarg = _signature(skill["signature"])
        parts += [f"{label}: {skill['prompt']}",
                  f"Training examples for `{sname}` (argument -> return value, JSON):",
                  _examples(sarg, skill["train"]), ""]
    parts.append(_query(name, arg, x))
    return "\n".join(parts)


def _task(task_id: str, split: str, prompt: str, answer, deps: tuple, pinned: str) -> Task:
    return Task(task_id=task_id, domain="python", split=split, prompt=prompt,
                expected=json.dumps(answer), pinned_sha=pinned, deps=deps)


def _dedupe(tasks: list[Task], counts: dict) -> list[Task]:
    """Drop repeats of one prompt. A repeat must carry the same answer; otherwise the suite is inconsistent."""
    kept: dict[str, Task] = {}
    for task in sorted(tasks, key=lambda t: t.task_id):
        prior = kept.get(task.key)
        if prior is None:
            kept[task.key] = task
        elif prior.expected != task.expected:
            raise SuiteError(f"{task.task_id} and {prior.task_id} share a prompt but not an answer")
        else:
            counts["duplicate_prompts_dropped"] += 1
    return list(kept.values())


@dataclass(frozen=True)
class Suite:
    eval_tasks: list[Task]
    holdout_tasks: list[Task]
    retractions: list[dict]
    counts: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {**self.counts, "eval_tasks": len(self.eval_tasks), "holdout_tasks": len(self.holdout_tasks)}


def load_suite(root: str | Path) -> Suite:
    root = Path(root)
    manifest = load_manifest(root)
    pinned = manifest["gigalean_commit"]
    counts = {"retracted_skills_excluded": 0, "invalidated_compositions_excluded": 0,
              "duplicate_prompts_dropped": 0}
    evals: list[Task] = []
    holds: list[Task] = []
    retractions: list[dict] = []
    for stream in sorted(manifest["gates"]):
        base = root / stream
        skills = _rows(base / "skills.jsonl")
        holdout = _rows(base / "holdout.jsonl")
        comps = _rows(base / "compositions.jsonl")
        retractions += _rows(base / "retractions.jsonl")
        by_id = {s["skill_id"]: s for s in skills + holdout}
        for s in skills:
            if s["role"] != "train":
                raise SuiteError(f"{s['skill_id']}: role {s['role']!r} in skills.jsonl")
            if s["retracted_at"] is not None:
                counts["retracted_skills_excluded"] += 1
                continue
            for k, (x, y) in enumerate(s["eval"]):
                evals.append(_task(f"skill:{s['skill_id']}#e{k}", "eval", skill_prompt(s, x), y,
                                   ((SUITE_REPO, s["skill_id"]),), pinned))
        for c in comps:
            if c["invalidated_at_stage"] is not None:
                counts["invalidated_compositions_excluded"] += 1
                continue
            inner, outer = by_id[c["inner"]], by_id[c["outer"]]
            deps = ((SUITE_REPO, inner["skill_id"]), (SUITE_REPO, outer["skill_id"]))
            for k, (x, y) in enumerate(c["eval"]):
                evals.append(_task(f"comp:{c['comp_id']}#e{k}", "eval",
                                   composition_prompt(c, inner, outer, x), y, deps, pinned))
        for h in holdout:
            if h["role"] != "holdout":
                raise SuiteError(f"{h['skill_id']}: role {h['role']!r} in holdout.jsonl")
            for k, (x, y) in enumerate(h["eval"]):
                holds.append(_task(f"holdout:{h['skill_id']}#e{k}", "holdout", skill_prompt(h, x), y,
                                   ((SUITE_REPO, h["skill_id"]),), pinned))
    evals = sorted(_dedupe(evals, counts), key=lambda t: t.task_id)
    holds = sorted(_dedupe(holds, counts), key=lambda t: t.task_id)
    counts["split_check"] = check_splits(evals, holds)
    counts["skill_eval_tasks"] = sum(t.task_id.startswith("skill:") for t in evals)
    counts["composition_eval_tasks"] = sum(t.task_id.startswith("comp:") for t in evals)
    counts["str_tasks_case_sensitive"] = sum(
        isinstance(json.loads(t.expected), str) and json.loads(t.expected) != json.loads(t.expected).lower()
        for t in evals + holds)
    return Suite(evals, holds, retractions, counts)


def sample_eval(tasks: list[Task], n: int, seed: int = 7) -> list[Task]:
    """A seeded uniform sample of n eval tasks, in task_id order."""
    if not 0 < n <= len(tasks):
        raise SuiteError(f"cannot sample {n} of {len(tasks)} eval tasks")
    return sorted(random.Random(seed).sample(tasks, n), key=lambda t: t.task_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read the Stage 0 Python suite into a Lane 4C manifest.")
    parser.add_argument("--root", type=Path, required=True, help="suite output directory (holds manifest.json)")
    parser.add_argument("--out", type=Path, required=True, help="manifest JSONL to write")
    parser.add_argument("--sample-eval", type=int, default=None, help="keep a seeded uniform sample of N eval tasks")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    suite = load_suite(args.root)
    evals = suite.eval_tasks if args.sample_eval is None else sample_eval(suite.eval_tasks, args.sample_eval, args.seed)
    dump_jsonl(evals + suite.holdout_tasks, args.out)
    summary = {**suite.summary(), "eval_written": len(evals), "holdout_written": len(suite.holdout_tasks),
               "out": str(args.out)}
    print("GIGALEAN_SUITE " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
