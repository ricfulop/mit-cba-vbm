"""Check that the Python holdout cannot reach a live run.

The holdout is disjoint when no eval prompt shows any of its content and no file under the tool root
names it. Run from experiments/05_live_api_and_lean_builds/:

    python3 -B -m frontier_h2h.holdout_check --root SUITE --manifest MANIFEST.jsonl \\
        --tool-root GIGALEAN_EXPORT --out RECEIPT.json

Holdout skills come from the suite's holdout.jsonl files, read only after load_manifest() has checked
every suite file against its sha256. Each check counts violations, and the verdict is PASS only when all
of them are zero. A missing input, a failed suite gate, an unreadable tool file or a task count other
than the expected one stops the run with no receipt written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .gigalean_suite import _examples, _rows, _signature, load_manifest
from .manifest import load_jsonl

EXPECT_EVAL = 4344  # the pinned 615d6bf suite, both streams (test_gigalean_suite.RealSuiteTest)
EXPECT_HOLDOUT = 192


class HoldoutCheckError(RuntimeError):
    """An input or the tool scan failed, so no verdict is given."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _suite_rows(root: Path, name: str) -> list[dict]:
    rows: list[dict] = []
    for stream in sorted(load_manifest(root)["gates"]):
        rows += _rows(root / stream / name)
    return rows


def holdout_skills(root: Path) -> list[dict]:
    rows = _suite_rows(root, "holdout.jsonl")
    bad = [r["skill_id"] for r in rows if r["role"] != "holdout"]
    if bad:
        raise HoldoutCheckError(f"role other than holdout in holdout.jsonl: {bad[:3]}")
    return rows


def composition_rows(root: Path) -> list[dict]:
    """Every composition row, invalidated ones included: none may name a holdout skill."""
    return _suite_rows(root, "compositions.jsonl")


def _scan(labelled: list[tuple[str, str]], tool_root: Path) -> list[str]:
    """'path <- label' for every labelled literal found in a file under tool_root.

    Each regular file is memory-mapped and searched with bytes.find, so every needle is a literal and
    the cost is one linear pass per needle. Symlinks are skipped, as in _tree_stats. A file that cannot
    be read raises rather than passing.
    """
    needles: list[tuple[str, bytes]] = []
    for label, text in labelled:
        if not text.strip() or "\n" in text:
            raise HoldoutCheckError(f"needle for {label} is blank or spans lines")
        needles.append((label, text.encode("utf-8")))
    hits: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(tool_root):
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                continue
            try:
                with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as data:
                    for label, needle in needles:
                        if data.find(needle) != -1:
                            hits.append(f"{path} <- {label}")
            except OSError as exc:
                raise HoldoutCheckError(f"cannot read {path}: {exc}") from exc
    return hits


def _tree_stats(tool_root: Path) -> dict:
    files = nbytes = 0
    for dirpath, _dirnames, filenames in os.walk(tool_root):
        for name in filenames:
            path = Path(dirpath) / name
            if path.is_file() and not path.is_symlink():
                files += 1
                nbytes += path.stat().st_size
    return {"files": files, "bytes": nbytes}


def verify(root: Path, manifest: Path, tool_root: Path, *, expect_eval: int = EXPECT_EVAL,
           expect_holdout: int = EXPECT_HOLDOUT) -> dict:
    """Run every check and return the receipt. Raises instead of returning a verdict on bad input."""
    if not tool_root.is_dir():
        raise HoldoutCheckError(f"tool root is not a directory: {tool_root}")
    suite_manifest = load_manifest(root)  # SuiteError unless the suite passed and every file matches
    tasks = load_jsonl(manifest)  # refuses a blank or duplicate task_id, whole
    evals = [t for t in tasks if t.split == "eval"]
    holds = [t for t in tasks if t.split == "holdout"]
    other = [t.task_id for t in tasks if t.split not in ("eval", "holdout")]
    skills = holdout_skills(root)
    hold_ids = {s["skill_id"] for s in skills}
    comps = composition_rows(root)
    eval_lines: set[str] = set()  # every line of every eval prompt: exact-line matches only
    for t in evals:
        eval_lines.update(t.prompt.split("\n"))

    checks: list[dict] = []

    def record(name: str, found: list[str], note: str = "") -> None:
        checks.append({"check": name, "violations": len(found), "examples": found[:5], "note": note})

    record("counts", [] if (len(evals), len(holds)) == (expect_eval, expect_holdout) and not other
           else [f"eval={len(evals)} holdout={len(holds)} other={len(other)}"],
           f"expected eval={expect_eval} holdout={expect_holdout} and no other split")
    expected_hold = sorted(f"holdout:{s['skill_id']}#e{k}" for s in skills for k in range(len(s["eval"])))
    record("holdout_tasks_match_suite", sorted(set(expected_hold) ^ {t.task_id for t in holds}),
           "the holdout rows are exactly the suite's holdout skills, each query once")
    record("task_ids_disjoint", sorted({t.task_id for t in evals} & {t.task_id for t in holds}))
    eval_keys = {t.key for t in evals}
    record("prompt_keys_disjoint", [t.task_id for t in holds if t.key in eval_keys],
           "the case-folded prompt key the split check uses")
    record("eval_deps_name_holdout_skill",
           [t.task_id for t in evals if any(sid in hold_ids for _repo, sid in t.deps)])
    record("compositions_name_holdout_skill",
           [c["comp_id"] for c in comps if c["inner"] in hold_ids or c["outer"] in hold_ids])
    record("holdout_name_in_eval_prompt",
           [f"{s['name']} in {t.task_id}" for s in skills for t in evals if s["name"] in t.prompt])
    record("holdout_prompt_text_in_eval_prompt",
           [f"{s['skill_id']} in {t.task_id}" for s in skills for t in evals if s["prompt"] in t.prompt])

    train_hits: list[str] = []
    pair_hits: list[str] = []
    inputs_seen = 0
    for s in skills:
        _name, arg = _signature(s["signature"])
        block = _examples(arg, s["train"])
        train_hits += [f"{s['skill_id']} in {t.task_id}" for t in evals if block in t.prompt]
        for x, y in s["eval"]:
            pair = f"  {arg}={json.dumps(x)} -> {json.dumps(y)}"
            if pair in eval_lines:
                pair_hits.append(f"{s['skill_id']}: {pair.strip()}")
            if any(line.startswith(f"  {arg}={json.dumps(x)} -> ") for line in eval_lines):
                inputs_seen += 1
    record("holdout_train_block_in_eval_prompt", train_hits)
    record("holdout_eval_pair_in_eval_prompt", pair_hits, "exact line 'arg=x -> y' in an eval prompt")

    labelled = [(f"{s['skill_id']}:{kind}", text)
                for s in skills for kind, text in (("name", s["name"]), ("prompt", s["prompt"]))]
    tool_hits = _scan(labelled, tool_root)
    record("holdout_identifiers_in_tool_results", tool_hits,
           "literal byte search over every file under the tool root: skill names and prompt texts")
    stats = _tree_stats(tool_root)

    failed = [c["check"] for c in checks if c["violations"]]
    return {
        "verdict": "FAIL" if failed else "PASS",
        "failed_checks": failed,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suite_root": str(root),
        "suite_gigalean_commit": suite_manifest["gigalean_commit"],
        "suite_manifest_sha256": _sha256(root / "manifest.json"),
        "task_manifest": str(manifest),
        "task_manifest_sha256": _sha256(manifest),
        "tool_root": str(tool_root),
        "tool_files_scanned": stats["files"],
        "tool_bytes_scanned": stats["bytes"],
        "counts": {"eval": len(evals), "holdout": len(holds), "holdout_skills": len(skills),
                   "compositions": len(comps), "needles": len(labelled)},
        "info": {"holdout_queries_whose_input_appears_in_an_eval_prompt": inputs_seen},
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the Python holdout is disjoint from eval prompts and tools.")
    parser.add_argument("--root", type=Path, required=True, help="Stage 0 suite output directory (holds manifest.json)")
    parser.add_argument("--manifest", type=Path, required=True, help="task manifest JSONL the run reads")
    parser.add_argument("--tool-root", type=Path, required=True, help="GigaLean checkout or export the tools read")
    parser.add_argument("--out", type=Path, required=True, help="receipt JSON to write")
    parser.add_argument("--expect-eval", type=int, default=EXPECT_EVAL)
    parser.add_argument("--expect-holdout", type=int, default=EXPECT_HOLDOUT)
    args = parser.parse_args(argv)
    try:
        receipt = verify(args.root, args.manifest, args.tool_root,
                         expect_eval=args.expect_eval, expect_holdout=args.expect_holdout)
    except (OSError, ValueError, RuntimeError) as exc:  # SuiteError and HoldoutCheckError included
        print("HOLDOUT_CHECK refused: " + str(exc))
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("HOLDOUT_CHECK " + json.dumps({"verdict": receipt["verdict"], "failed_checks": receipt["failed_checks"],
                                         "out": str(args.out)}, sort_keys=True))
    return 0 if receipt["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
