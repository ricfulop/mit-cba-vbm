"""Task manifests and the split checks that gate a run.

A manifest is JSONL, one task per line. Synthetic tasks exist only to exercise
the plumbing; they carry synthetic=True and never count as evidence.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

SPLITS = ("calibration", "eval", "holdout")
DOMAINS = ("lean4", "python")
# Metadata that formal-papers-2026 Lean rows carry beyond the Task fields. Kept on the task, not dropped:
# the Lean checker needs file and name to find the declaration.
LEAN_EXTRA_KEYS = ("file", "name", "span", "file_sha256", "statement_sha256")


def normalize(text: str) -> str:
    return " ".join(text.split()).lower()


def prompt_key(text: str) -> str:
    """Key for split checks: case and spacing are folded, so near-duplicate prompts are caught as duplicates."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def exact_prompt_key(text: str) -> str:
    """Identity of the exact prompt text, for block IDs: 'A' and 'a' are different prompts."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Task:
    task_id: str
    domain: str
    split: str
    prompt: str
    expected: str | None  # reference answer for exact-match tasks; None for Lean tasks (the Lean build checks)
    pinned_sha: str  # GigaLean / formal-papers commit the task was sampled from
    deps: tuple[tuple[str, str], ...] = ()  # (repo, path) GigaLean dependencies a verified answer pins
    synthetic: bool = False
    extra: dict = field(default_factory=dict, compare=False, hash=False)  # LEAN_EXTRA_KEYS only

    def __post_init__(self) -> None:
        if self.domain not in DOMAINS:
            raise ValueError(f"{self.task_id}: unknown domain {self.domain!r}")
        if self.split not in SPLITS:
            raise ValueError(f"{self.task_id}: unknown split {self.split!r}")
        unknown = set(self.extra) - set(LEAN_EXTRA_KEYS)
        if unknown:
            raise ValueError(f"{self.task_id}: unknown extra keys {sorted(unknown)}")

    @property
    def key(self) -> str:
        return prompt_key(self.prompt)

    @classmethod
    def from_dict(cls, row: dict) -> "Task":
        # Unknown keys still raise TypeError; only the allowlisted Lean metadata is kept as extra.
        row = dict(row)
        extra = {k: row.pop(k) for k in LEAN_EXTRA_KEYS if k in row}
        row["deps"] = tuple(tuple(d) for d in row.get("deps", []))
        return cls(**row, extra=extra)

    def to_dict(self) -> dict:
        row = asdict(self)
        row.pop("extra")
        row.update(self.extra)
        row["deps"] = [list(d) for d in self.deps]
        return row


def synthetic_manifest(n_eval: int, n_holdout: int = 0, seed: int = 7) -> list[Task]:
    """Exact-answer Python arithmetic tasks. Plumbing only: synthetic=True.

    The first n_eval tasks are split "eval"; the next n_holdout are "holdout".
    Prompts are unique across both splits by construction.
    """
    rng = random.Random(seed)
    tasks: list[Task] = []
    seen: set[str] = set()
    total = n_eval + n_holdout
    while len(tasks) < total:
        a, b = rng.randint(2, 97), rng.randint(2, 97)
        c, m = rng.randint(0, 997), rng.randint(3, 89)
        prompt = f"Return ((({a}) * ({b})) + ({c})) mod ({m}) as a plain integer."
        key = prompt_key(prompt)
        if key in seen:
            continue
        seen.add(key)
        i = len(tasks)
        tasks.append(
            Task(
                task_id=f"synth-{i:04d}",
                domain="python",
                split="eval" if i < n_eval else "holdout",
                prompt=prompt,
                expected=str(((a * b) + c) % m),
                pinned_sha="synthetic",
                synthetic=True,
            )
        )
    return tasks


def check_task_ids(tasks: list[Task]) -> None:
    """Fail closed unless every task has a non-blank, unique string task_id.

    A duplicate would merge two tasks' results under one key, so the caller refuses the whole manifest.
    """
    blank = [t for t in tasks if not (isinstance(t.task_id, str) and t.task_id.strip())]
    if blank:
        raise ValueError(f"{len(blank)} task(s) without a task_id")
    counts = Counter(t.task_id for t in tasks)
    dupes = sorted(tid for tid, n in counts.items() if n > 1)
    if dupes:
        raise ValueError(f"{len(dupes)} duplicate task_id value(s), e.g. {dupes[:3]}")


def load_jsonl(path: str | Path) -> list[Task]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tasks = [Task.from_dict(json.loads(line)) for line in lines if line.strip()]
    check_task_ids(tasks)  # intake: a file with a duplicate or blank ID loads nothing
    return tasks


def dump_jsonl(tasks: list[Task], path: str | Path) -> None:
    text = "".join(json.dumps(t.to_dict(), sort_keys=True) + "\n" for t in tasks)
    Path(path).write_text(text, encoding="utf-8")


# A declared repeat re-runs an eval row: the same row under the row's task id plus this suffix. The slice receipt
# lists each repeat, so check_splits accepts exactly these as a second run of a row and refuses any other duplicate.
REPEAT_SUFFIX = "~r1"


def is_repeat(task: Task) -> bool:
    return task.task_id.endswith(REPEAT_SUFFIX)


def check_splits(
    eval_tasks: list[Task],
    holdout_tasks: list[Task] = (),
    calibration_tasks: list[Task] = (),
    sub_call_prompts: list[str] = (),
) -> dict:
    """Raise unless eval has unique task IDs and is duplicate-free apart from its declared repeats. A repeat must be an
    exact copy of its row under its own ID. Eval is also disjoint from holdout, calibration and sub-call prompts."""
    if any(t.split != "eval" for t in eval_tasks):
        raise ValueError("eval_tasks contains a non-eval task")
    # A duplicate ID would let two rows share one result, so a repeat listed twice would pass as two repeats.
    check_task_ids(eval_tasks)
    originals = [t for t in eval_tasks if not is_repeat(t)]
    by_id = {t.task_id: t for t in originals}
    for task in eval_tasks:
        if is_repeat(task):
            original = by_id.get(task.task_id[: -len(REPEAT_SUFFIX)])
            # Every field but the ID must match, so a changed prompt, answer, pin or dependency is refused even when
            # its normalized key is unchanged. The overlap checks below still compare normalized keys.
            if original is None or {**original.to_dict(), "task_id": task.task_id} != task.to_dict():
                raise ValueError(f"repeat {task.task_id} does not repeat an eval row exactly")
    original_keys = [t.key for t in originals]
    if len(set(original_keys)) != len(original_keys):
        raise ValueError("eval split contains duplicate prompts")
    eval_keys = {t.key for t in eval_tasks}  # a repeat adds no prompt
    hold = {t.key for t in holdout_tasks}
    cal = {t.key for t in calibration_tasks}
    subs = {prompt_key(p) for p in sub_call_prompts}
    overlaps = {
        "eval_vs_holdout": len(eval_keys & hold),
        "eval_vs_calibration": len(eval_keys & cal),
        "eval_vs_sub_calls": len(eval_keys & subs),
    }
    if any(overlaps.values()):
        raise ValueError(f"split overlap: {overlaps}")
    return {
        "eval": len(eval_tasks),
        "holdout": len(hold),
        "calibration": len(cal),
        "sub_call_prompts": len(subs),
        **overlaps,
    }


# Director ruling: arxiv/2607.00040 stays in the frozen holdout, and the paper-level strict subset leaves its rows
# out. Both counts are reported. The full holdout is never replaced by the strict one.
STRICT_EXCLUDED_PAPER = "arxiv/2607.00040"


def strict_holdout(holdout_tasks: list[Task]) -> list[Task]:
    """The holdout without the rows of STRICT_EXCLUDED_PAPER. A task with no Lean file path is kept."""
    prefix = STRICT_EXCLUDED_PAPER + "/"
    return [t for t in holdout_tasks if not str(t.extra.get("file", "")).startswith(prefix)]
