"""Drop the eval tasks that carry a holdout query pair, and write a receipt for the drop.

Run from experiments/05_live_api_and_lean_builds/:

    python3 -B -m frontier_h2h.holdout_drop --root SUITE --manifest FULL.jsonl \\
        --out-manifest CLEAN.jsonl --out-receipt DROP.json

A carrier is an eval task whose prompt has an exact line 'arg=x -> y' equal to a holdout skill's query
(x, y): the test holdout_check applies. Carriers leave the eval set, and every holdout row stays. The
receipt names each dropped task with the holdout pair it carries, and the sha256 of both manifests.
Run holdout_check on CLEAN.jsonl to confirm the result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .gigalean_suite import _signature, load_manifest
from .holdout_check import HoldoutCheckError, holdout_skills
from .manifest import dump_jsonl, load_jsonl

RULE = "an eval task is dropped when its prompt has an exact line 'arg=x -> y' equal to a holdout query (x, y)"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_lines(skills: list[dict]) -> dict[str, list[tuple[str, str]]]:
    """Each holdout query as its exact prompt line: line -> [(skill_id, 'arg=x -> y'), ...]."""
    table: dict[str, list[tuple[str, str]]] = {}
    for s in skills:
        _name, arg = _signature(s["signature"])
        for x, y in s["eval"]:
            line = f"  {arg}={json.dumps(x)} -> {json.dumps(y)}"
            table.setdefault(line, []).append((s["skill_id"], line.strip()))
    return table


def carriers(evals: list, skills: list[dict]) -> dict[str, list[str]]:
    """Eval task_id -> the holdout pairs its prompt carries, each as 'skill_id: arg=x -> y'."""
    table = pair_lines(skills)
    found: dict[str, list[str]] = {}
    for t in evals:
        hits = sorted({f"{sid}: {text}" for line in set(t.prompt.split("\n")) for sid, text in table.get(line, [])})
        if hits:
            found[t.task_id] = hits
    return found


def drop(root: Path, manifest: Path, out_manifest: Path) -> dict:
    """Write the manifest without its carriers and return the receipt. Raises instead of writing on bad input."""
    if out_manifest.resolve() == manifest.resolve():
        raise HoldoutCheckError("the output manifest would overwrite its source")
    load_manifest(root)  # SuiteError unless the suite passed and every file matches its sha256
    tasks = load_jsonl(manifest)  # refuses a blank or duplicate task_id, whole
    other = [t.task_id for t in tasks if t.split not in ("eval", "holdout")]
    if other:
        raise HoldoutCheckError(f"rows that are neither eval nor holdout: {other[:3]}")
    skills = holdout_skills(root)
    evals = [t for t in tasks if t.split == "eval"]
    holds = [t for t in tasks if t.split == "holdout"]
    found = carriers(evals, skills)
    dump_jsonl([t for t in tasks if t.task_id not in found], out_manifest)
    by_skill: Counter = Counter()
    for hits in found.values():
        by_skill.update({hit.split(": ", 1)[0] for hit in hits})
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": RULE,
        "source_manifest": str(manifest),
        "source_manifest_sha256": _sha256(manifest),
        "suite_manifest_sha256": _sha256(root / "manifest.json"),
        "output_manifest": str(out_manifest),
        "output_manifest_sha256": _sha256(out_manifest),
        "source_eval": len(evals),
        "dropped_eval": len(found),
        "kept_eval": len(evals) - len(found),
        "holdout_kept": len(holds),
        "dropped_by_holdout_skill": dict(sorted(by_skill.items())),
        "dropped_tasks": [{"task_id": tid, "holdout_pairs": found[tid]} for tid in sorted(found)],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Drop the eval tasks that carry a holdout query pair, with a receipt.")
    parser.add_argument("--root", type=Path, required=True, help="Stage 0 suite output directory (holds manifest.json)")
    parser.add_argument("--manifest", type=Path, required=True, help="task manifest JSONL to filter")
    parser.add_argument("--out-manifest", type=Path, required=True, help="filtered manifest JSONL to write")
    parser.add_argument("--out-receipt", type=Path, required=True, help="drop receipt JSON to write")
    args = parser.parse_args(argv)
    try:
        receipt = drop(args.root, args.manifest, args.out_manifest)
    except (OSError, ValueError, RuntimeError) as exc:  # SuiteError and HoldoutCheckError included
        print("HOLDOUT_DROP refused: " + str(exc))
        return 2
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {k: receipt[k] for k in ("source_eval", "dropped_eval", "kept_eval", "holdout_kept",
                                       "output_manifest_sha256")}
    print("HOLDOUT_DROP " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
