"""Pair kernel verdicts for the frozen Lane 1B turn-budget probes and controls."""

import argparse
from collections import Counter, defaultdict
import json
from math import comb, sqrt
from pathlib import Path
import sys

from lane1b_lean_gen import reassemble_all
from lane1b_offline_score import MANIFEST_SHA, PROBE_PINS, SPLITS, TURN_BUDGET, audit_log, load_inputs, one_record, sha256

PROBE_TAG = "LANE1B_SPARK_PROBE_GRADE_CHUNK"
PARENT_TAG = "LANE1B_SPARK_GRADE_CHUNK"
REPLICATE_TAG = "LANE1B_SPARK_REPLICATE_GRADE_CHUNK"
EXPECTED = {
    ("qwen38_plain", 16, None), ("qwen38_plain", 8, "over_budget"), ("qwen38_plain", 8, "neutral"),
    ("rlm27b", 16, None), ("rlm27b", 8, "neutral"),
}


def exact_mcnemar(left_only, right_only):
    discordant = left_only + right_only
    return min(1.0, 2 * sum(comb(discordant, j) for j in range(min(left_only, right_only) + 1)) / 2**discordant)


def wilson95(passed, count):
    z = 1.959963984540054
    p = passed / count
    denominator = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / denominator
    margin = z * sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def paired_counts(left, right, ids):
    table = Counter((left[tid]["status"] == "pass", right[tid]["status"] == "pass") for tid in ids)
    return {"tasks": len(ids), "both_pass": table[True, True], "left_only": table[True, False],
            "right_only": table[False, True], "neither_pass": table[False, False]}


def compare_pair(left, right, ids):
    counts = paired_counts(left, right, ids)
    counts["exact_mcnemar_p_two_sided"] = exact_mcnemar(counts["left_only"], counts["right_only"]) if ids else None
    return counts


def compare_by_paper(left, right, ids, papers):
    counts = compare_pair(left, right, ids)
    deltas = Counter()
    for tid in ids:
        deltas[papers[tid]] += (left[tid]["status"] == "pass") - (right[tid]["status"] == "pass")
    distribution = Counter({0: 1})
    for delta in filter(None, deltas.values()):
        updated = Counter()
        for total, frequency in distribution.items():
            updated[total + delta] += frequency
            updated[total - delta] += frequency
        distribution = updated
    observed = abs(sum(deltas.values()))
    counts["papers"] = len(deltas)
    counts["exact_paper_sign_flip_p_two_sided"] = (
        sum(frequency for total, frequency in distribution.items() if abs(total) >= observed)
        / sum(distribution.values())
    )
    return counts


def pair_by_stratum(left, right, left_stop, right_stop, tasks):
    ids = sorted(left)
    if set(right) != set(ids):
        raise ValueError("Paired controls cover different task IDs")
    return {
        "all": compare_pair(left, right, ids),
        "by_split": {split: compare_pair(left, right, [tid for tid in ids if tasks[tid]["split"] == split])
                     for split in SPLITS},
        "by_observed_length_stop": {
            arm: {group: compare_pair(left, right, [tid for tid in ids if statuses[tid] == status])
                  for group, status in (("no_stop", False), ("any_stop", True), ("unknown", None))}
            for arm, statuses in (("left", left_stop), ("right", right_stop))
        },
    }


def grade_receipts(path, tag):
    return reassemble_all(path.read_text().splitlines(), tag)


def replicate_readout(parent, replicate, parent_rows, replicate_rows, tasks):
    here = Path(__file__).resolve()
    sys.path[:0] = [str(here.parents[2]), str(here.parents[1] / "07_phase4")]
    from lean_calibrate import extract_proof, render_proof_body

    original_grades, replicate_grades = parent["grade_rows"], replicate["grade_rows"]
    if any(set(rows) != set(tasks) for rows in (parent_rows, replicate_rows, original_grades, replicate_grades)):
        raise ValueError("Replicate readout requires identical full-cohort task coverage")
    for rows, grades in ((parent_rows, original_grades), (replicate_rows, replicate_grades)):
        if any(grade["split"] != tasks[tid]["split"] or (grade["status"] == "pass" and not rows[tid]["submitted"])
               for tid, grade in grades.items()):
            raise ValueError("Replicate proof labels do not match the frozen generation rows")

    def summarize(ids):
        by_submission = defaultdict(list)
        for tid in ids:
            transition = replicate_rows[tid]["submitted"], parent_rows[tid]["submitted"]
            by_submission[transition].append(tid)
        submission_cells = {
            "both_submitted": by_submission[True, True],
            "replicate_only": by_submission[True, False],
            "original_only": by_submission[False, True],
            "neither_submitted": by_submission[False, False],
        }
        by_answer_match = defaultdict(list)
        by_body_match = defaultdict(list)
        for tid in submission_cells["both_submitted"]:
            left, right = replicate_rows[tid]["answer"], parent_rows[tid]["answer"]
            same_answer = left == right
            by_answer_match[same_answer].append(tid)
            same_body = same_answer or render_proof_body(extract_proof(left)) == render_proof_body(extract_proof(right))
            by_body_match[same_body].append(tid)
        return {
            "submission_transitions": {name: len(cell_ids) for name, cell_ids in submission_cells.items()},
            "kernel_passes_replicate_minus_original": compare_pair(replicate_grades, original_grades, ids),
            "kernel_passes_replicate_minus_original_by_submission": {
                name: paired_counts(replicate_grades, original_grades, cell_ids)
                for name, cell_ids in submission_cells.items()
            },
            "both_submitted_kernel_passes_by_answer_text": {
                label: paired_counts(replicate_grades, original_grades, by_answer_match[same_answer])
                for label, same_answer in (("identical", True), ("different", False))
            },
            "both_submitted_kernel_passes_by_lean_body": {
                label: paired_counts(replicate_grades, original_grades, by_body_match[same_body])
                for label, same_body in (("identical", True), ("different", False))
            },
        }

    overall = summarize(list(tasks))
    transitions = overall["submission_transitions"]
    non_submitters = transitions["replicate_only"] + transitions["neither_submitted"]
    parent_non_submitters = {
        "tasks": non_submitters,
        "replicate_submitted": transitions["replicate_only"],
    }
    if parent.get("arm") == "qwen38_plain":
        parent_non_submitters["below_preregistered_45_submission_floor"] = transitions["replicate_only"] < 45
    return {
        "all": overall,
        "by_split": {split: summarize([tid for tid, task in tasks.items() if task["split"] == split])
                     for split in SPLITS},
        "parent_non_submitter_check": parent_non_submitters,
        "parent_submitter_retention": {
            "tasks": transitions["both_submitted"] + transitions["original_only"],
            "replicate_submitted": transitions["both_submitted"],
        },
        "paper_controls": {name: dict(Counter(r["status"] for r in receipt["paper_controls"].values()))
                           for name, receipt in (("original", parent), ("replicate", replicate))},
        "scope": "This repeats one plain cell, with one draw per run, on the same tasks. "
                 "It measures discordance for this configuration and cohort. Within submission cells, "
                 "left-only means replicate-only proof pass and right-only means original-only proof pass. "
                 "Submission cells are descriptive strata based on observed outcomes.",
    }


def read_env_comparisons(env, parent, replicate, tasks):
    papers = {tid: "/".join(Path(task["file"]).parts[:2]) for tid, task in tasks.items()}
    for receipt in (env, parent, replicate):
        if (receipt["manifest_sha256"] != MANIFEST_SHA or receipt["revision"] != parent["revision"]
                or receipt["audit"]["denied_overlap"] != 0 or receipt["grade_rows"].keys() != tasks.keys()
                or any(row["split"] != tasks[tid]["split"] for tid, row in receipt["grade_rows"].items())
                or set(receipt["paper_controls"]) != set(papers.values())
                or any(row["status"] != "pass" for row in receipt["paper_controls"].values())):
            raise ValueError("Environment and plain comparisons require pinned tasks and passing paper controls")

    cohorts = {"all": list(tasks), **{split: [tid for tid in tasks if tasks[tid]["split"] == split]
                                      for split in SPLITS}}
    return {
        name: {split: compare_by_paper(left["grade_rows"], right["grade_rows"], ids, papers)
               for split, ids in cohorts.items()}
        for name, left, right in (
            ("env_minus_original", env, parent),
            ("env_minus_replicate", env, replicate),
            ("replicate_minus_original", replicate, parent),
        )
    }


def read_replicate(generation_paths, grade_paths, parents, tasks, deny):
    original_raw, replicate_raw = (path.read_bytes() for path in generation_paths)
    original, original_rows = audit_log(original_raw, tasks, deny, partial=False)
    repeated, repeated_rows = audit_log(replicate_raw, tasks, deny, partial=False)
    arm = original["arm"]
    if arm not in PROBE_PINS or repeated["arm"] != arm:
        raise ValueError("Replicate and original must use the same plain arm")
    parent = parents[arm]
    replicate, = [r for path in grade_paths for r in grade_receipts(path, REPLICATE_TAG) if r["arm"] == arm]
    if (one_record(original_raw.decode().splitlines(), "LANE1B_CONFIG")
            != one_record(replicate_raw.decode().splitlines(), "LANE1B_CONFIG")
            or parent["manifest_sha256"] != MANIFEST_SHA or replicate["manifest_sha256"] != MANIFEST_SHA
            or original["log_sha256"] != PROBE_PINS[arm]["parent_log_sha256"]
            or original["log_sha256"] != parent["log_sha256"]
            or original["log_sha256"] != replicate["original_generation_log_sha256"]
            or repeated["log_sha256"] != replicate["log_sha256"]
            or original["log_sha256"] == repeated["log_sha256"]):
        raise ValueError("Replicate, original and kernel-grade receipts do not bind")
    key = "qwen_plain_replicate" if arm == "qwen38_plain" else "rlm27b_plain_replicate"
    env_arm = "qwen38_vbm" if arm == "qwen38_plain" else "rlm27b_env"
    readout = replicate_readout(parent, replicate, original_rows, repeated_rows, tasks)
    if env_arm in parents:
        readout["environment_comparisons"] = read_env_comparisons(parents[env_arm], parent, replicate, tasks)
    return key, readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-grade-log", type=Path, required=True)
    parser.add_argument("--probe-grade-log", type=Path, action="append", default=[])
    parser.add_argument("--generation-log", type=Path, action="append", default=[])
    parser.add_argument("--replicate-generation", type=Path, nargs=2, metavar=("ORIGINAL", "REPLICATE"),
                        help="analyze the full-cell replicate against its original plain run")
    parser.add_argument("--replicate-grade-log", type=Path,
                        help="standalone full-cell replicate grading log")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replicate_grade_log and not args.replicate_generation:
        parser.error("--replicate-grade-log requires --replicate-generation")
    if bool(args.probe_grade_log) != bool(args.generation_log):
        parser.error("probe grading and probe generation logs are required together")
    if not args.probe_grade_log and not args.replicate_grade_log:
        parser.error("supply the probe logs or a standalone replicate grading log")

    tasks, deny = load_inputs(args.manifest)
    parents = {receipt["arm"]: receipt for receipt in grade_receipts(args.parent_grade_log, PARENT_TAG)}
    generation = {}
    for path in args.generation_log:
        raw = path.read_bytes()
        frame, = reassemble_all(raw.decode().splitlines(), "LANE1B_GEN_CHUNK")
        generation[sha256(raw)] = frame

    cohorts = {}
    result = {"against_selected_parent_non_submitters": {}, "control_contrasts": {}, "paper_controls": {}}
    for path in args.probe_grade_log:
        for receipt in grade_receipts(path, PROBE_TAG):
            metadata = receipt["probe"]
            arm = receipt["arm"]
            # The first Spark snapshot predates explicit protocol metadata and grades announced-16 probes only.
            key = arm, metadata.get("announced_turns", 16), metadata.get("extra_turn_label")
            if key in cohorts or key not in EXPECTED:
                raise ValueError(f"Unexpected or duplicate probe protocol {key}")
            parent = parents[arm]
            grades = receipt["grade_rows"]
            gen = generation[receipt["log_sha256"]]
            rows = {row["task_id"]: row for row in gen["rows"]}
            if (gen["arm"] != arm or len(rows) != len(gen["rows"]) or set(rows) != set(grades)
                    or len(grades) != receipt["totals"]["frozen_tasks"]
                    or receipt["manifest_sha256"] != MANIFEST_SHA or parent["manifest_sha256"] != MANIFEST_SHA
                    or parent["log_sha256"] != PROBE_PINS[arm]["parent_log_sha256"]
                    or set(parent["grade_rows"]) != set(tasks)):
                raise ValueError(f"{key}: grader, generation or parent binding differs")
            stops = {}
            for tid, grade in grades.items():
                row = rows[tid]
                if (parent["grade_rows"][tid]["status"] != "no_submission" or grade["split"] != tasks[tid]["split"]
                        or (grade["status"] == "pass" and not row["submitted"])):
                    raise ValueError(f"{key}: proof label or split differs from the selected parent cohort")
                stops[tid] = None if "error" in row else bool(row["root_length_stops"] + row["sub_length_stops"])
            early = {tid for tid, row in rows.items() if row["submitted"] and row["turns"] <= TURN_BUDGET}
            early_grades = {tid: grade if tid in early else {"status": "outside_early_band"}
                            for tid, grade in grades.items()}
            late_grades = {tid: {"status": "outside_late_band"} if tid in early else grade
                           for tid, grade in grades.items()}
            cohorts[key] = grades, stops, early_grades, late_grades
            by_cohort = {}
            splits = {split: [tid for tid in grades if tasks[tid]["split"] == split] for split in SPLITS}
            for split, ids in {"all": list(grades), **splits}.items():
                passed = sum(grades[tid]["status"] == "pass" for tid in ids)
                early_submitted = sum(tid in early for tid in ids)
                early_passed = sum(early_grades[tid]["status"] == "pass" for tid in ids)
                late_submitted = sum(rows[tid]["submitted"] and tid not in early for tid in ids)
                late_passed = passed - early_passed
                by_cohort[split] = {
                    "new_passes": passed, "tasks": len(ids), "wilson95": wilson95(passed, len(ids)),
                    "submissions_through_turn_8": early_submitted,
                    "passes_through_turn_8": early_passed,
                    "pass_per_submission_through_turn_8": early_passed / early_submitted if early_submitted else None,
                    "submissions_at_turns_9_to_16": late_submitted,
                    "passes_at_turns_9_to_16": late_passed,
                    "pass_per_submission_at_turns_9_to_16": late_passed / late_submitted if late_submitted else None,
                }
            label = f"{arm}:{key[1]}:{key[2] or 'default'}"
            result["against_selected_parent_non_submitters"][label] = by_cohort
            result["paper_controls"][label] = dict(Counter(r["status"] for r in receipt["paper_controls"].values()))
    if args.probe_grade_log and set(cohorts) != EXPECTED:
        raise ValueError("Need both announced-16 probes and all three announced-8 controls")
    contrasts = (
        ("qwen_over_budget_minus_neutral", ("qwen38_plain", 8, "over_budget"), ("qwen38_plain", 8, "neutral")),
        ("qwen_over_budget_minus_announced_16", ("qwen38_plain", 8, "over_budget"), ("qwen38_plain", 16, None)),
        ("qwen_neutral_minus_announced_16", ("qwen38_plain", 8, "neutral"), ("qwen38_plain", 16, None)),
        ("rlm_neutral_minus_announced_16", ("rlm27b", 8, "neutral"), ("rlm27b", 16, None)),
    )
    for name, left_key, right_key in contrasts if cohorts else ():
        left, left_stop, left_early, left_late = cohorts[left_key]
        right, right_stop, right_early, right_late = cohorts[right_key]
        pair = pair_by_stratum(left, right, left_stop, right_stop, tasks)
        pair["passes_through_turn_8"] = pair_by_stratum(left_early, right_early, left_stop, right_stop, tasks)
        pair["passes_at_turns_9_to_16"] = pair_by_stratum(left_late, right_late, left_stop, right_stop, tasks)
        result["control_contrasts"][name] = pair
    if args.replicate_generation:
        grade_paths = [args.replicate_grade_log] if args.replicate_grade_log else args.probe_grade_log
        key, analysis = read_replicate(args.replicate_generation, grade_paths, parents, tasks, deny)
        result[key] = analysis
    if args.probe_grade_log:
        result["scope"] = (
            "Primary comparisons use all frozen parent non-submitters with one draw per protocol. "
            "Turn-band comparisons keep that same denominator and count passes within the named band. "
            "Pass-per-submission rates condition on each arm's own submissions. "
            "McNemar tests are task-level and do not account for dependence within papers. "
            "Observed length-stop strata are descriptive and selected after generation."
        )
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
