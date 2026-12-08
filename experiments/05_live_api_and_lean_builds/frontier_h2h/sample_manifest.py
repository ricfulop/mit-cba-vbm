"""Draw the stratified eval sample for the frontier head-to-head once, with a receipt.

The sample is a seeded subset of a task manifest that keeps the source's rows as they are. Strata are
(kind, stream): kind is "comp" or "skill" from the task id prefix, and stream ("s48" or "s100") is the part of the
id's path before its first "/", as in "skill:s100/brisk_backoff_s100s096c#e0". Each stratum takes its proportional
share of the eval rows by largest remainder. Inside a stratum, the rows with the smallest sha256("<seed>:<task_id>")
are taken. Every holdout row is kept, so the holdout check sees the whole holdout set.

Rows are copied line for line, in source order, so the sample is a strict subset of the source file. The receipt
records the rule, the seed, the counts per stratum, the digests of both files, the sampled ids, and a few counts
that show how the sample relates to composition dependencies and repeated prompts.

The output and receipt are written once: an existing file is refused, so a locked sample cannot change silently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .manifest import exact_prompt_key

DEFAULT_N_EVAL = 500
DEFAULT_SEED = 7
RULE = (
    "proportional stratified eval sample by (kind, stream), largest-remainder rounding; within each stratum the "
    "rows with the smallest sha256(seed:task_id); every holdout row kept; source order and bytes preserved"
)

Stratum = tuple[str, str]


def stratum(task_id: str) -> Stratum:
    """(kind, stream) of a task id such as 'skill:s100/brisk_backoff_s100s096c#e0'."""
    if task_id.startswith("comp:"):
        kind = "comp"
    elif task_id.startswith("skill:"):
        kind = "skill"
    else:
        raise ValueError(f"task id has neither a skill nor a comp kind: {task_id!r}")
    stream, slash, _ = task_id.split(":", 1)[1].partition("/")
    if not slash or not stream:
        raise ValueError(f"task id has no stream before its first '/': {task_id!r}")
    return kind, stream


def skill_path(task_id: str) -> str:
    """The skill a task belongs to, named as a composition's dependency names it: 's100/brisk_backoff_s100s096c'."""
    return task_id.split(":", 1)[1].split("#", 1)[0]


def ticket(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).hexdigest()


def allocate(sizes: dict[Stratum, int], n: int) -> tuple[dict[Stratum, int], dict[Stratum, Fraction]]:
    """Largest-remainder shares of n over the strata. Ties go to the stratum that sorts first."""
    total = sum(sizes.values())
    if not 0 < n <= total:
        raise ValueError(f"cannot draw {n} of {total} eval rows")
    quotas = {s: Fraction(n * size, total) for s, size in sizes.items()}
    share = {s: int(quota) for s, quota in quotas.items()}  # quotas are not negative, so int() is the floor
    spare = n - sum(share.values())  # always less than the number of strata
    for s in sorted(sizes, key=lambda k: (-(quotas[k] - share[k]), k))[:spare]:
        share[s] += 1
    for s, size in sizes.items():
        if share[s] > size:
            raise ValueError(f"stratum {s} would give {share[s]} of its {size} rows")
    return share, quotas


def draw(source_text: str, n_eval: int, seed: int) -> tuple[str, dict]:
    """The sampled manifest text and the receipt fields that describe the draw."""
    rows: list[tuple[str, dict]] = []
    for raw in source_text.splitlines(keepends=True):
        if raw.strip():
            rows.append((raw, json.loads(raw)))
    splits = {row["split"] for _, row in rows}
    if not splits <= {"eval", "holdout"}:
        raise ValueError(f"unexpected splits in the source: {sorted(splits - {'eval', 'holdout'})}")
    ids = [row["task_id"] for _, row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("a task_id appears more than once in the source")

    evals = [row for _, row in rows if row["split"] == "eval"]
    holdout = [row for _, row in rows if row["split"] == "holdout"]
    pools: dict[Stratum, list[dict]] = {}
    for row in evals:
        pools.setdefault(stratum(row["task_id"]), []).append(row)
    sizes = {s: len(members) for s, members in pools.items()}
    share, quotas = allocate(sizes, n_eval)

    chosen: set[str] = set()
    strata = []
    for s in sorted(pools):
        picked = sorted(pools[s], key=lambda row: ticket(seed, row["task_id"]))[: share[s]]
        chosen.update(row["task_id"] for row in picked)
        strata.append({"kind": s[0], "stream": s[1], "population": sizes[s],
                       "quota": round(float(quotas[s]), 4), "selected": share[s]})

    text = "".join(raw for raw, row in rows if row["split"] == "holdout" or row["task_id"] in chosen)
    sample = [row for _, row in rows if row["split"] == "eval" and row["task_id"] in chosen]
    written = [json.loads(line) for line in text.splitlines() if line.strip()]
    if sum(row["split"] == "eval" for row in written) != n_eval or len(written) - n_eval != len(holdout):
        raise RuntimeError("the sample does not hold the counts it was drawn for")

    def repeat_groups(items: list[dict]) -> int:
        counts = Counter(exact_prompt_key(row["prompt"]) for row in items)
        return sum(1 for n in counts.values() if n > 1)

    def deps_of(row: dict) -> list[str]:
        return [dep[1] for dep in row["deps"]]

    comps_all = [row for row in evals if row["task_id"].startswith("comp:")]
    comps = [row for row in sample if row["task_id"].startswith("comp:")]
    skills_all = {skill_path(row["task_id"]) for row in evals if row["task_id"].startswith("skill:")}
    skills_sampled = {skill_path(row["task_id"]) for row in sample if row["task_id"].startswith("skill:")}
    covered = sum(1 for row in comps if deps_of(row) and all(d in skills_sampled for d in deps_of(row)))
    info = {
        "exact_prompt_repeat_groups": {"population": repeat_groups(evals), "sample": repeat_groups(sample)},
        "comp_rows": {"population": len(comps_all), "sample": len(comps),
                      "sample_with_every_dependency_skill_sampled": covered},
        "comp_dependencies_resolving_to_a_skill_row": {
            "dependencies": sum(len(deps_of(row)) for row in comps_all),
            "resolving": sum(1 for row in comps_all for d in deps_of(row) if d in skills_all),
        },
    }
    return text, {
        "eval_rows": len(sample),
        "holdout_rows": len(holdout),
        "strata": strata,
        "sampled_eval_task_ids": [row["task_id"] for row in sample],
        "info": info,
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draw the stratified eval sample and write its receipt once.")
    parser.add_argument("--source", type=Path, required=True, help="task manifest JSONL to sample from")
    parser.add_argument("--out", type=Path, required=True, help="sampled manifest JSONL to write")
    parser.add_argument("--receipt", type=Path, required=True, help="sampling receipt JSON to write")
    parser.add_argument("--n-eval", type=int, default=DEFAULT_N_EVAL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    for path in (args.out, args.receipt):
        if path.exists():
            print(f"refusing to overwrite {path}: a locked sample is written once", file=sys.stderr)
            return 2
    source_bytes = args.source.read_bytes()
    try:
        text, parts = draw(source_bytes.decode("utf-8"), args.n_eval, args.seed)
    except (ValueError, KeyError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    body = text.encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)
    receipt = {
        "rule": RULE,
        "seed": args.seed,
        "n_eval": args.n_eval,
        "source": {"path": str(args.source), "sha256": _sha256(source_bytes)},
        "output": {"path": str(args.out), "sha256": _sha256(body),
                   "eval_rows": parts["eval_rows"], "holdout_rows": parts["holdout_rows"]},
        "strata": parts["strata"],
        "sampled_eval_task_ids": parts["sampled_eval_task_ids"],
        "info": parts["info"],
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "receipt": str(args.receipt),
                      "eval_rows": parts["eval_rows"], "holdout_rows": parts["holdout_rows"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
