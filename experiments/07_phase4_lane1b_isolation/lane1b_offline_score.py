"""Verify frozen Lane 1B generation logs and optionally batch-grade with LeanSide.

Run grading in a disposable offline-scoring workspace. The task manifest and Lean
checkout belong to this scorer and must stay off the generation host.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
from itertools import combinations
import json
import re
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from statistics import median
from typing import Any

from lane1b_denylist_env import Denylist
from lane1b_lean_gen import reassemble_all, recover_frames

HERE = Path(__file__).resolve().parent
SPLITS = {"eval": 456, "holdout": 120}
TURN_BUDGET = 8
PROBE_TURN_BUDGET = 16
PROBE_RULE = "turns==8 and not submitted"
FIRST_QWEN_ANNOUNCED_16_SHA = "496f6212e98cd2db811e19486c475e40b69fa936d9523b736d987ac4c2038772"
FIRST_QWEN_NEUTRAL_SHA = "bd03643f2ca0900282e991d65b7ebef094354302a4306470e11132d6bfbba913"
PROBE_PINS = {
    "qwen38_plain": {
        "source_run": "ea4687ce-753f-4fe5-a763-1134937f89d1",
        "parent_log_sha256": "29e00074e45db5a3abe460574dfe2ee7a64ea3ebc7f9a2a9bc3b602bb3170ad2",
        "selection_sha256": "8992151a70cc2bbeceba09da0ecd3b0c3ca1631a45ca3d5be10f765ddaf6ce03",
    },
    "rlm27b": {
        "source_run": "9a967d61-c285-43fc-b5e3-9c569b4137c9",
        "parent_log_sha256": "b0eaffe9ff34a1c3a2831b6a48521fa8fa0dc41028a26fd2c7f8856af4bd3d28",
        "selection_sha256": "f1a236977a8825887cf979e45089422c904f1b069f625819c5b0b4b133986c45",
    },
}
MANIFEST_SHA = "ae57f6cb59c48b585b28f82fdc889cf7baf5b947401ed8c2f01ed84435e1c1c1"
DENYLIST_SHA = "45950fd9dcd08308f5878329f540a217160b57f50696916da95f4135f7c059f5"
TASKS_SHA = "b49dcf65f3885ecd14cecf6ce1c72e2d92761384a813416a096317c95b86f8eb"
PAPERS_SHA = "74af66e0efa81b88015ad1a417c9749fe05e2636"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.36.0"
GIGALEAN_SHA = "423f3d4973f31aac82f408780025cd1cc148026a"
QWEN38 = ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0")
RLM27B = ("a1zhang/RLM-27B", "f0b3b27db57c211234cb55ec512d87f45dabdc4c")
ARMS = {
    "qwen38_vbm": (*QWEN38, True),
    "qwen38_plain": (*QWEN38, False),
    "rlm27b_env": (*RLM27B, True),
    "rlm27b": (*RLM27B, False),
}
ROW = "LANE1B_ROW_CHUNK"
GEN = "LANE1B_GEN_CHUNK"
ACCESS = "LANE1B_ACCESS_CHUNK"
DELTA = "LANE1B_ACCESS_DELTA"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_pinned(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if sha256(raw) != expected:
        raise ValueError(f"{path}: SHA-256 differs from the frozen input")
    return raw


def load_inputs(manifest: Path) -> tuple[dict, Denylist]:
    rows = [json.loads(line) for line in read_pinned(manifest, MANIFEST_SHA).splitlines()]
    tasks = {row["task_id"]: row for row in rows}
    if (len(tasks) != len(rows) or Counter(row["split"] for row in rows) != SPLITS
            or any(row["domain"] != "lean4" or row["pinned_sha"] != PAPERS_SHA for row in rows)):
        raise ValueError("Invalid frozen task roster")
    policy = json.loads(read_pinned(HERE / "lane1b_task_source_exclusions.json", DENYLIST_SHA))
    if policy["task_manifest_sha256"] != MANIFEST_SHA or policy["task_count_by_split"] != SPLITS:
        raise ValueError("The denylist does not bind the task roster")
    deny = Denylist(policy)
    if any(not deny.path_denied(row["file"]) for row in rows):
        raise ValueError("A manifest source path is missing from the denylist")
    return tasks, deny


def one_record(lines: list[str], tag: str) -> dict:
    records = [json.loads(line[len(tag) + 1:]) for line in lines if line.startswith(tag + " ")]
    if len(records) != 1 or not isinstance(records[0], dict):
        raise ValueError(f"Expected one {tag} record")
    return records[0]


def read_pairs(value: Any) -> set[tuple[str, str]]:
    if not isinstance(value, list) or any(
        not isinstance(pair, list) or len(pair) != 2
        or any(not isinstance(item, str) or not item.strip() for item in pair)
        for pair in value
    ):
        raise ValueError("Malformed accessed_pairs")
    pairs = {tuple(pair) for pair in value}
    if len(pairs) != len(value):
        raise ValueError("Duplicate entries in accessed_pairs")
    return pairs


def bind_rows(rows: list, tasks: dict, turn_budget: int) -> dict:
    bound = {}
    for row in rows:
        task_id = row["task_id"]
        if task_id in bound or task_id not in tasks:
            raise ValueError(f"Duplicate or unknown task ID {task_id!r}")
        if row["split"] != tasks[task_id]["split"]:
            raise ValueError(f"{task_id}: split differs from frozen roster")
        if type(row["submitted"]) is not bool or not isinstance(row["answer"], str):
            raise ValueError(f"{task_id}: malformed completion")
        if "error" not in row and row.get("self_check", {}).get("pass") is not True:
            raise ValueError(f"{task_id}: no passing REPL self-check recorded")
        if "error" not in row:
            turns = row.get("turns")
            if type(turns) is not int or not 1 <= turns <= turn_budget:
                raise ValueError(f"{task_id}: missing or invalid turn count")
        bound[task_id] = row
    return bound


def turn_report(rows: list[dict], turn_budget: int) -> dict:
    observed = [row["turns"] for row in rows if "error" not in row]
    submitted = [row["turns"] for row in rows if "error" not in row and row["submitted"]]
    return {
        "turn_budget": turn_budget,
        "turns_observed": len(observed),
        "median_turns_observed": median(observed) if observed else None,
        "median_turns_submitted": median(submitted) if submitted else None,
        "out_of_turns": sum("error" not in row and not row["submitted"] and row["turns"] == turn_budget
                            for row in rows),
        "submissions_by_turn": dict(sorted(Counter(submitted).items())),
    }


def coverage_summary(rows: list[dict], expected: int, turn_budget: int) -> dict:
    return {
        "frozen_tasks": expected,
        "recovered_tasks": len(rows),
        "missing_tasks": expected - len(rows),
        "submitted": sum(row["submitted"] for row in rows),
        "generation_errors": sum("error" in row for row in rows),
        "turns": turn_report(rows, turn_budget),
    }


def audit_log(raw: bytes, tasks: dict, deny: Denylist, *, partial: bool,
              probe_config: dict | None = None) -> tuple[dict, dict]:
    lines = raw.decode("utf-8", errors="replace" if partial else "strict").splitlines()
    config = one_record(lines, "LANE1B_CONFIG")
    arm = config["arm"]
    cohort = "probe" if probe_config is not None else "full-cohort arm"
    turn_budget = PROBE_TURN_BUDGET if probe_config is not None else TURN_BUDGET
    if (ARMS.get(arm) != tuple(config[k] for k in ("model", "revision", "with_env"))
            or config["tasks_sha256"] != TASKS_SHA or config["gigalean_sha"] != GIGALEAN_SHA
            or config["tasks"] != len(tasks) or config["limit"] != 0 or config["max_turns"] != turn_budget
            or set(config["splits"]) != set(SPLITS)):
        raise ValueError(f"Run config does not match the frozen {cohort}")
    if probe_config is None:
        if config.get("task_ids_file") or config.get("task_ids_sha256"):
            raise ValueError("Full-cohort audit received a filtered run")
    elif partial or any(config.get(key) != value for key, value in probe_config.items()):
        raise ValueError("Probe config does not match the frozen task selection and parent arm")
    evidence = {}
    incomplete = {}
    for tag in (ROW, GEN, ACCESS, DELTA):
        if partial:
            result = recover_frames(lines, tag)
            evidence[tag], incomplete[tag] = result["frames"], result["incomplete"]
        else:
            evidence[tag] = reassemble_all(lines, tag)
    bound = bind_rows(evidence[ROW], tasks, turn_budget)
    if not bound:
        raise ValueError("No complete task checkpoint was recovered")
    row_pairs = set().union(*(read_pairs(row["accessed_pairs"]) for row in bound.values()))
    delta_pairs = set()
    for delta in evidence[DELTA]:
        if delta["scope"] != "run_wide" or delta["emitted_after"] not in tasks:
            raise ValueError("Malformed run-wide access delta")
        delta_pairs.update(read_pairs(delta["pairs"]))
    total_pairs = row_pairs | delta_pairs
    final_gen, final_access = evidence[GEN], evidence[ACCESS]
    if partial:
        for access in final_access:
            total_pairs.update(read_pairs(access))
    else:
        summary = one_record(lines, "LANE1B_SUMMARY")
        if len(final_gen) != 1 or len(final_access) != 1 or set(bound) != set(tasks):
            raise ValueError("Completed run lacks its final frames or frozen task coverage")
        full = final_gen[0]
        if ((full["arm"], full["model"], full["tasks_sha256"]) != (arm, config["model"], TASKS_SHA)
                or bind_rows(full["rows"], tasks, turn_budget) != bound):
            raise ValueError("Final generation frame disagrees with checkpoint rows")
        if read_pairs(final_access[0]) != row_pairs or delta_pairs != row_pairs:
            raise ValueError("Per-task and run-wide retrieval records disagree")
        if (summary["rows"] != len(bound) or summary["submitted"] != sum(r["submitted"] for r in bound.values())
                or summary["errors"] != sum("error" in r for r in bound.values())):
            raise ValueError("Terminal row counts disagree with checkpoint rows")
        if config["with_env"]:
            audit = summary["audit"]
            if audit["accessed_files"] != len(total_pairs) or audit["holdout_overlap"] != 0:
                raise ValueError("Terminal retrieval audit disagrees with checkpoint rows")
    overlap = [pair for pair in sorted(total_pairs) if deny.path_denied(pair[1])]
    if overlap:
        raise ValueError(f"{len(overlap)}/{len(total_pairs)} denied unique accessed pairs")
    if total_pairs and not config["with_env"]:
        raise ValueError("Retrieval evidence was recorded for the arm without GigaLean")
    receipt = {
        "arm": arm,
        "model": config["model"],
        "revision": config["revision"],
        "with_env": config["with_env"],
        "log_sha256": sha256(raw),
        "manifest_sha256": MANIFEST_SHA,
        "scope": "recovered_prefix" if partial else "completed_run",
        "audit": {
            "task_attributed_pairs": len(row_pairs),
            "unique_observed_pairs": len(total_pairs),
            "denied_overlap": len(overlap),
        },
        "incomplete_frames": incomplete,
        "totals": coverage_summary(list(bound.values()), len(tasks), turn_budget),
        "splits": {},
    }
    expected_by_split = SPLITS if probe_config is None else Counter(task["split"] for task in tasks.values())
    for split in SPLITS:
        rows = [row for row in bound.values() if row["split"] == split]
        receipt["splits"][split] = coverage_summary(rows, expected_by_split[split], turn_budget)
    return receipt, bound


def audit_probe(parent_log: Path, probe_log: Path, selection_path: Path,
                tasks: dict, deny: Denylist) -> tuple[dict, dict]:
    parent, parent_rows = audit_log(parent_log.read_bytes(), tasks, deny, partial=False)
    arm = parent["arm"]
    pin = PROBE_PINS.get(arm)
    if pin is None or parent["log_sha256"] != pin["parent_log_sha256"]:
        raise ValueError("Probe parent does not match a frozen 8-turn run")
    selection = json.loads(read_pinned(selection_path, pin["selection_sha256"]))
    ids = selection["task_ids"]
    exhausted = {task_id for task_id, row in parent_rows.items()
                 if "error" not in row and row["turns"] == TURN_BUDGET and not row["submitted"]}
    if (selection["source_run"] != pin["source_run"] or selection["rule"] != PROBE_RULE
            or selection["n"] != len(ids) or len(set(ids)) != len(ids) or set(ids) != exhausted):
        raise ValueError("Probe selection differs from the parent tasks exhausted at 8 turns")
    ordered_ids_sha = sha256(json.dumps(ids).encode())
    config = {
        "arm": arm,
        "task_ids_file": f"lane1b_probe16_{arm}_task_ids.json",
        "task_ids_sha256": ordered_ids_sha,
    }
    raw = probe_log.read_bytes()
    received_config = one_record(raw.decode().splitlines(), "LANE1B_CONFIG")
    announced = received_config.get("announced_turns")
    shown = PROBE_TURN_BUDGET if announced is None else announced
    label = received_config.get("extra_turn_label")
    extra_turn_label = "over_budget" if label is None else label
    if shown not in (TURN_BUDGET, PROBE_TURN_BUDGET) or extra_turn_label not in ("neutral", "over_budget"):
        raise ValueError("Unrecognized probe turn protocol")
    if shown == PROBE_TURN_BUDGET:
        extra_turn_label = None
    receipt, bound = audit_log(raw, {task_id: tasks[task_id] for task_id in ids},
                               deny, partial=False, probe_config=config)
    for task_id, row in bound.items():
        parent_row = parent_rows[task_id]
        root_stops = parent_row.get("root_length_stops")
        sub_stops = parent_row.get("sub_length_stops")
        if (type(root_stops) is not int or not 0 <= root_stops <= TURN_BUDGET
                or type(sub_stops) is not int or sub_stops < 0):
            raise ValueError(f"{task_id}: malformed parent length-stop counts")
        row["parent_length_stops"] = {"root": root_stops, "sub": sub_stops}
        if shown == TURN_BUDGET and "error" not in row:
            row["matches_parent_finish_reasons_through_turn_8"] = (
                row["finish_reasons"][:TURN_BUDGET] == parent_row["finish_reasons"][:TURN_BUDGET]
            )
    receipt["scope"] = "completed_16_turn_regeneration_of_8_turn_exhausted_tasks"
    receipt["probe"] = {
        **pin, "selection_rule": PROBE_RULE, "task_ids_sha256": ordered_ids_sha,
        "announced_turns": shown, "max_turns": PROBE_TURN_BUDGET, "extra_turn_label": extra_turn_label,
    }
    return receipt, bound


def probe_comparison(receipt: dict, bound: dict) -> dict:
    grades = receipt.get("grade_rows")

    def summarize(rows: list[dict]) -> dict:
        submitted = [row for row in rows if "error" not in row and row["submitted"]]
        late = [row for row in submitted if row["turns"] > TURN_BUDGET]
        passed = [row for row in submitted if grades and grades[row["task_id"]]["status"] == "pass"]
        bands = {
            "through_turn_8": range(1, TURN_BUDGET + 1),
            "turns_9_to_15": range(TURN_BUDGET + 1, PROBE_TURN_BUDGET),
            "turn_16": (PROBE_TURN_BUDGET,),
        }
        return {
            "paired_tasks": len(rows),
            "submitted_at_8": 0,
            "submitted_at_16": len(submitted),
            "submitted_in_probe_through_turn_8": len(submitted) - len(late),
            "submitted_in_probe_turns_9_to_16": len(late),
            "passed_at_8": 0,
            "passed_at_16": len(passed) if grades is not None else None,
            "passed_in_probe_turns_9_to_16": (
                sum(row["turns"] > TURN_BUDGET for row in passed) if grades is not None else None
            ),
            "by_submit_turn": {
                band: {
                    "submitted": sum(row["turns"] in turns for row in submitted),
                    "passed": sum(row["turns"] in turns for row in passed) if grades is not None else None,
                }
                for band, turns in bands.items()
            },
        }

    def by_split(rows: list[dict]) -> dict:
        return {
            "totals": summarize(rows),
            "splits": {split: summarize([row for row in rows if row["split"] == split]) for split in SPLITS},
        }

    rows = list(bound.values())
    comparison = by_split(rows)
    if receipt["probe"]["announced_turns"] == TURN_BUDGET:
        same_reasons = [row for row in rows if row.get("matches_parent_finish_reasons_through_turn_8")]
        comparison["matched_finish_reasons_without_early_submission"] = by_split([
            row for row in same_reasons if not row["submitted"] or row["turns"] > TURN_BUDGET
        ])
        comparison["parent_finish_reason_prefix_matches"] = len(same_reasons)
    for label, fields in (("root", ("root",)), ("root_or_sub", ("root", "sub"))):
        groups = {"with_stop": [], "without_stop": []}
        for row in rows:
            had_stop = any(row["parent_length_stops"][field] > 0 for field in fields)
            groups["with_stop" if had_stop else "without_stop"].append(row)
        comparison[f"by_parent_{label}_length_stop"] = {
            group: by_split(group_rows) for group, group_rows in groups.items()
        }
    return comparison


def paired_submission_counts(receipts: list[tuple[dict, dict]], tasks: dict) -> list[dict]:
    """Pair submission outcomes by task ID before Lean proof grading."""
    pairs = []
    for (left, lhs), (right, rhs) in combinations(receipts, 2):
        if set(lhs) != set(tasks) or set(rhs) != set(tasks):
            raise ValueError("Paired submission counts require complete task coverage in both arms")
        split_counts = {}
        for split in SPLITS:
            task_ids = [task_id for task_id, task in tasks.items() if task["split"] == split]
            outcomes = Counter((lhs[task_id]["submitted"], rhs[task_id]["submitted"]) for task_id in task_ids)
            split_counts[split] = {
                "tasks": len(task_ids),
                "both_submitted": outcomes[True, True],
                "left_only": outcomes[True, False],
                "right_only": outcomes[False, True],
                "neither_submitted": outcomes[False, False],
            }
        pairs.append({"left_arm": left["arm"], "right_arm": right["arm"], "splits": split_counts})
    return pairs


@contextmanager
def spark_cache(base: Path, work_root: Path):
    """Acquire the same revision/toolchain lease as the Stratum B Spark jobs."""
    import fcntl

    cache = base.expanduser().resolve() / sha256(f"{PAPERS_SHA}\n{LEAN_TOOLCHAIN}".encode())
    root = work_root.resolve()
    if root.is_relative_to(cache) or cache.is_relative_to(root):
        raise ValueError("The private grading work root and shared cache must be disjoint")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Lean batch is using this persistent cache") from error
        yield cache, lock.fileno()


def stage_grader(root: Path, tasks: dict, *, cache: Path | None = None, lock_fd: int | None = None):
    import sys

    sys.path.insert(0, str(HERE.parent / "07_phase4"))
    sys.path.insert(0, str(HERE.parents[1]))
    import lean_calibrate as cal
    import stage0_lean_curriculum as stage0

    if stage0.PAPERS_SHA != PAPERS_SHA:
        raise ValueError("LeanSide checkout pin differs from frozen source")
    papers = sorted({"/".join(Path(row["file"]).parts[:2]) for row in tasks.values()})
    side = cal.LeanSide(root, papers, cache=cache, lock_fd=lock_fd, expected_toolchain=LEAN_TOOLCHAIN)
    side.start()
    side.join()
    if side.error or side.lake is None:
        raise RuntimeError(f"LeanSide setup failed: {side.error}")
    prepared = {}
    source_files = {}
    for task_id, row in tasks.items():
        file = row["file"]
        if file not in source_files:
            src = (side.repo / file).read_text(encoding="utf-8")
            source_files[file] = (src, stage0.h(src))
        src, file_sha = source_files[file]
        if file_sha != row["file_sha256"]:
            raise ValueError(f"{task_id}: source digest mismatch")
        statement, reference = cal.split_statement(src, row["span"])
        canonical = re.sub(r"\s+", " ", stage0.strip_comments(statement).split(row["name"], 1)[-1]).strip()
        if stage0.h(canonical) != row["statement_sha256"]:
            raise ValueError(f"{task_id}: theorem statement digest mismatch")
        prepared[task_id] = {**row, "paper": "/".join(Path(file).parts[:2]), "statement": statement,
                             "reference_proof": reference}
    return side, cal, prepared


def check_controls(side, prepared: dict, workers: int, *, on_result=None) -> dict:
    representatives = {}
    for task in prepared.values():
        representatives.setdefault(task["paper"], task)

    def check(task: dict) -> tuple[str, dict]:
        paper = task["paper"]
        if not side.built.get(paper, False):
            return paper, {"status": "paper_unavailable"}
        reference = side.check(task, task["reference_proof"], reject_placeholder_text=False)
        negative = side.check(task, "sorry", reject_placeholder_text=False)
        ok = reference["pass"] and not negative["pass"] and "sorryAx" in (negative["axioms"] or ())
        return paper, {"status": "pass" if ok else "control_failed", "reference": reference, "sorry": negative}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        controls = {}
        for paper, result in pool.map(check, representatives.values()):
            controls[paper] = result
            if on_result is not None:
                on_result(len(controls))
        return controls


def grade_rows(receipt: dict, bound: dict, side, cal, prepared: dict, controls: dict, workers: int) -> None:
    def grade(item: tuple[str, dict]) -> tuple[str, dict]:
        task_id, row = item
        task = prepared[task_id]
        control_status = controls[task["paper"]]["status"]
        if "error" in row:
            result = {"status": "generation_error"}
        elif not row["submitted"] or not row["answer"].strip():
            result = {"status": "no_submission"}
        elif control_status != "pass":
            result = {"status": control_status}
        else:
            check = side.check(task, cal.extract_proof(row["answer"]), reject_placeholder_text=False)
            status = "pass" if check["pass"] else "fail"
            if check["rc"] == -9 and check["seconds"] == 300:
                status = "timeout"
            result = {"status": status, "kernel": check}
        return task_id, {"split": task["split"], **result}

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(grade, bound.items()))

    def add_outcomes(stats: dict, rows) -> None:
        outcomes = Counter(r["status"] for r in rows)
        stats["grading_outcomes"] = dict(outcomes)
        stats["observed_passes_over_frozen_tasks"] = (
            outcomes["pass"] / stats["frozen_tasks"] if stats["frozen_tasks"] else None
        )
        stats["passes_over_submitted"] = outcomes["pass"] / stats["submitted"] if stats["submitted"] else None
        graded = outcomes["pass"] + outcomes["fail"]
        stats["passes_over_decisive_kernel_checks"] = outcomes["pass"] / graded if graded else None

    add_outcomes(receipt["totals"], results.values())
    for split, stats in receipt["splits"].items():
        add_outcomes(stats, (r for r in results.values() if r["split"] == split))
    receipt["paper_controls"] = controls
    receipt["grade_rows"] = results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="official stage0_lean_tasks_4c.jsonl")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--log", type=Path, action="append", help="raw generation log, one per arm")
    mode.add_argument("--probe", type=Path, nargs=3, action="append",
                      metavar=("PARENT_LOG", "PROBE_LOG", "SELECTION"),
                      help="audit a completed 16-turn probe against its 8-turn parent and frozen selection")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-output", type=Path, help="write task-paired submission counts for completed logs")
    parser.add_argument("--partial", action="store_true", help="recover intact checkpoints from a nonterminal log")
    parser.add_argument("--lean-work-root", type=Path, help="a fresh working directory inside the grading sandbox")
    parser.add_argument("--lean-cache-dir", type=Path, help="Spark cache base shared with the Stratum B certifier")
    parser.add_argument("--workers", type=int, default=4, help="concurrent LeanSide proof checks")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.lean_cache_dir is not None and args.lean_work_root is None:
        parser.error("--lean-cache-dir requires --lean-work-root")
    if args.probe and (args.partial or args.paired_output is not None):
        parser.error("--probe requires completed logs and writes its own paired comparisons")

    tasks, deny = load_inputs(args.manifest)
    if args.probe:
        receipts = [audit_probe(*paths, tasks, deny) for paths in args.probe]
        identities = {(r["arm"], r["probe"]["announced_turns"], r["probe"]["extra_turn_label"])
                      for r, _ in receipts}
    else:
        receipts = [audit_log(path.read_bytes(), tasks, deny, partial=args.partial) for path in args.log]
        identities = {r["arm"] for r, _ in receipts}
    if len(identities) != len(receipts):
        raise ValueError("Supply at most one log for each arm and turn protocol")
    if args.paired_output is not None:
        if args.partial or len(receipts) < 2:
            parser.error("--paired-output requires at least two completed logs")
        comparisons = paired_submission_counts(receipts, tasks)
        args.paired_output.write_text(json.dumps(comparisons, indent=2, sort_keys=True) + "\n")
    if args.lean_work_root is not None:
        lease = (spark_cache(args.lean_cache_dir, args.lean_work_root) if args.lean_cache_dir is not None
                 else nullcontext((None, None)))
        grade_tasks = tasks
        if args.probe:
            grade_ids = {task_id for _, bound in receipts for task_id in bound}
            grade_tasks = {task_id: task for task_id, task in tasks.items() if task_id in grade_ids}
        with lease as (cache, lock_fd):
            side, cal, prepared = stage_grader(args.lean_work_root, grade_tasks, cache=cache, lock_fd=lock_fd)
            controls = check_controls(side, prepared, args.workers)
            for receipt, bound in receipts:
                grade_rows(receipt, bound, side, cal, prepared, controls, args.workers)
    if args.probe:
        for receipt, bound in receipts:
            receipt["probe_comparison"] = probe_comparison(receipt, bound)
    args.output.write_text(json.dumps([r for r, _ in receipts], indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
