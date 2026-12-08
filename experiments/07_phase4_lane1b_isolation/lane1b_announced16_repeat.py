"""Read the preregistered comparison for the second Qwen announced-16 draw."""

import argparse
import json
from pathlib import Path

from lane1b_lean_gen import reassemble_all
from lane1b_offline_score import FIRST_QWEN_ANNOUNCED_16_SHA, MANIFEST_SHA, PROBE_PINS, load_inputs, one_record, sha256
from lane1b_turn_control_contrasts import PROBE_TAG, compare_by_paper, grade_receipts

ARM = "qwen38_plain"
FROZEN_NEUTRAL_SHA = "bd03643f2ca0900282e991d65b7ebef094354302a4306470e11132d6bfbba913"


def load_draw(grade_path, generation_path, announced, extra_turn_label, tasks):
    raw = generation_path.read_bytes()
    digest = sha256(raw)
    receipt, = [row for row in grade_receipts(grade_path, PROBE_TAG) if row["log_sha256"] == digest]
    frame, = reassemble_all(raw.decode().splitlines(), "LANE1B_GEN_CHUNK")
    rows = {row["task_id"]: row for row in frame["rows"]}
    grades = receipt["grade_rows"]
    controls = receipt["paper_controls"]
    protocol = receipt["probe"]
    if (receipt["arm"] != ARM or frame["arm"] != ARM or receipt["manifest_sha256"] != MANIFEST_SHA
            or protocol.get("announced_turns", 16) != announced or protocol.get("extra_turn_label") != extra_turn_label
            or protocol["source_run"] != PROBE_PINS[ARM]["source_run"]
            or len(frame["rows"]) != 228 or len(rows) != 228 or rows.keys() != grades.keys()
            or len(controls) != 48 or any(row["status"] != "pass" for row in controls.values())
            or receipt["audit"]["denied_overlap"] != 0):
        raise ValueError(f"{generation_path}: inconsistent Qwen probe cohort or grading controls")
    for tid, grade in grades.items():
        if (grade["split"] != tasks[tid]["split"] or rows[tid]["split"] != grade["split"]
                or (grade["status"] == "pass" and not rows[tid]["submitted"])):
            raise ValueError(f"{generation_path}: inconsistent task split or proof verdict")
    return receipt, rows, one_record(raw.decode().splitlines(), "LANE1B_CONFIG")


def summarize(grades, rows, ids):
    bands = {"turns_1_to_7": range(1, 8), "turn_8": (8,), "turns_9_to_15": range(9, 16), "turn_16": (16,)}
    counts = {}
    for label, turns in bands.items():
        submitted = [tid for tid in ids if rows[tid]["submitted"] and rows[tid]["turns"] in turns]
        passed = sum(grades[tid]["status"] == "pass" for tid in submitted)
        counts[label] = {"submitted": len(submitted), "passed": passed,
                         "pass_per_submission": passed / len(submitted) if submitted else None}
    return {"tasks": len(ids), "passed": sum(grades[tid]["status"] == "pass" for tid in ids), "by_turn": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--first", type=Path, nargs=2, required=True, metavar=("GRADE_LOG", "GENERATION_LOG"))
    parser.add_argument("--neutral", type=Path, nargs=2, required=True, metavar=("GRADE_LOG", "GENERATION_LOG"))
    parser.add_argument("--repeat", type=Path, nargs=2, required=True, metavar=("GRADE_LOG", "GENERATION_LOG"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks, _ = load_inputs(args.manifest)
    first, first_rows, first_cfg = load_draw(*args.first, 16, None, tasks)
    neutral, neutral_rows, _ = load_draw(*args.neutral, 8, "neutral", tasks)
    repeat, repeat_rows, repeat_cfg = load_draw(*args.repeat, 16, None, tasks)
    if (first["log_sha256"], neutral["log_sha256"]) != (FIRST_QWEN_ANNOUNCED_16_SHA, FROZEN_NEUTRAL_SHA):
        raise ValueError("The first draw and neutral control must match the preregistered log digests")
    if (first_cfg != repeat_cfg or first_rows.keys() != repeat_rows.keys() or first_rows.keys() != neutral_rows.keys()
            or repeat["log_sha256"] == first["log_sha256"]
            or repeat["first_announced_16_log_sha256"] != first["log_sha256"]):
        raise ValueError("The repeat, first draw and neutral control do not match the frozen comparison")

    ids = sorted(repeat_rows)
    papers = {tid: "/".join(Path(tasks[tid]["file"]).parts[:2]) for tid in ids}
    cohorts = {"all": ids, "eval": [tid for tid in ids if tasks[tid]["split"] == "eval"],
               "holdout": [tid for tid in ids if tasks[tid]["split"] == "holdout"]}
    draws = {"repeat": (repeat, repeat_rows), "first": (first, first_rows), "neutral": (neutral, neutral_rows)}
    summaries = {
        label: {split: summarize(receipt["grade_rows"], rows, split_ids) for split, split_ids in cohorts.items()}
        for label, (receipt, rows) in draws.items()
    }
    contrasts = {
        label: {split: compare_by_paper(repeat["grade_rows"], draws[label][0]["grade_rows"], split_ids, papers)
                for split, split_ids in cohorts.items()}
        for label in ("neutral", "first")
    }
    passed = summaries["repeat"]["all"]["passed"]
    early_rate = summaries["repeat"]["all"]["by_turn"]["turns_1_to_7"]["pass_per_submission"]
    neutral_p = contrasts["neutral"]["all"]["exact_mcnemar_p_two_sided"]
    with args.output.open("x") as output:
        json.dump({
            "manifest_sha256": MANIFEST_SHA,
            "generation_log_sha256": {label: receipt["log_sha256"] for label, (receipt, _) in draws.items()},
            "grade_log_sha256": {label: sha256(getattr(args, label)[0].read_bytes()) for label in draws},
            "criteria_18306": {
                "at_least_15_passes": passed >= 15,
                "mcnemar_vs_neutral_below_0_01": neutral_p < 0.01,
                "overall_criterion_met": passed >= 15 and neutral_p < 0.01,
                "turns_1_to_7_pass_per_submission_at_least_0_25": early_rate is not None and early_rate >= 0.25,
            },
            "summaries": summaries,
            "repeat_minus": contrasts,
            "scope": "Matched single draws on the 228 Qwen parent non-submitters. "
                     "McNemar is task-level. Paper sign-flip is a post-hoc sensitivity check.",
        }, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
