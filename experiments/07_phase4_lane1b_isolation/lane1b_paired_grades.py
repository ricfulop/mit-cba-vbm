"""Compare the four completed Lane 1B cells by pinned task ID."""

import argparse
from collections import Counter
import json
from pathlib import Path

from lane1b_lean_gen import reassemble_all
from lane1b_offline_score import MANIFEST_SHA, SPLITS, load_inputs, sha256

BUNDLE = Path(__file__).resolve().parent / "spark_grading_inputs"
CONTRASTS = {
    "qwen_env_bundle_minus_plain": ("qwen38_vbm", "qwen38_plain"),
    "rlm_env_bundle_minus_plain": ("rlm27b_env", "rlm27b"),
    "rlm_minus_qwen_with_env": ("rlm27b_env", "qwen38_vbm"),
    "rlm_minus_qwen_without_env": ("rlm27b", "qwen38_plain"),
}
STATUSES = {"pass", "fail", "timeout", "generation_error", "no_submission",
            "paper_unavailable", "control_failed"}
CONTROL_STATUSES = {"pass", "paper_unavailable", "control_failed"}


def compare(receipts: list[dict], tasks: dict, generation_pins: dict) -> dict:
    arms = {receipt["arm"]: receipt for receipt in receipts}
    required_arms = {arm for pair in CONTRASTS.values() for arm in pair}
    if len(receipts) != len(required_arms) or set(arms) != required_arms:
        raise ValueError("Expected one complete grading receipt per cell")
    papers = {tid: "/".join(Path(row["file"]).parts[:2]) for tid, row in tasks.items()}
    controls = receipts[0]["paper_controls"]
    if set(controls) != set(papers.values()) or any(
        row["status"] not in CONTROL_STATUSES for row in controls.values()
    ):
        raise ValueError("Paper controls do not cover the frozen roster")
    for arm, receipt in arms.items():
        pin = generation_pins[arm]
        if (receipt["scope"] != "completed_run" or receipt["manifest_sha256"] != MANIFEST_SHA
                or receipt["log_sha256"] != pin["log"]["sha256"] or receipt["revision"] != pin["model_revision"]
                or receipt["totals"]["submitted"] != pin["submitted"] or receipt["audit"]["denied_overlap"] != 0
                or receipt["paper_controls"] != controls or set(receipt["grade_rows"]) != set(tasks)):
            raise ValueError(f"{arm}: inconsistent roster, controls, or generation pin")
        if sum(receipt["splits"][split]["submitted"] for split in SPLITS) != pin["submitted"]:
            raise ValueError(f"{arm}: split submission counts disagree with the generation pin")
        for tid, grade in receipt["grade_rows"].items():
            status = grade["status"]
            control = controls[papers[tid]]["status"]
            if (grade["split"] != tasks[tid]["split"] or status not in STATUSES
                    or (status in {"pass", "fail", "timeout"} and control != "pass")
                    or (status in {"control_failed", "paper_unavailable"} and status != control)
                    or (status == "pass" and grade.get("kernel", {}).get("pass") is not True)):
                raise ValueError(f"{arm}/{tid}: inconsistent kernel verdict")

    def summarize(ids):
        summary = {"tasks": len(ids), "cells": {}, "contrasts": {}}
        for arm, receipt in arms.items():
            outcomes = Counter(receipt["grade_rows"][tid]["status"] for tid in ids)
            summary["cells"][arm] = {
                "outcomes": dict(outcomes),
                "pass_rate": outcomes["pass"] / len(ids) if ids else None,
            }
        for name, (left, right) in CONTRASTS.items():
            outcomes = Counter((arms[left]["grade_rows"][tid]["status"] == "pass",
                                arms[right]["grade_rows"][tid]["status"] == "pass") for tid in ids)
            summary["contrasts"][name] = {
                "both_pass": outcomes[True, True],
                "left_only": outcomes[True, False],
                "right_only": outcomes[False, True],
                "neither_pass": outcomes[False, False],
                "pass_rate_difference": (outcomes[True, False] - outcomes[False, True]) / len(ids) if ids else None,
            }
        diffs = summary["contrasts"]
        summary["model_by_env_bundle_interaction"] = (
            diffs["rlm_env_bundle_minus_plain"]["pass_rate_difference"]
            - diffs["qwen_env_bundle_minus_plain"]["pass_rate_difference"] if ids else None
        )
        return summary

    splits = {}
    for split in SPLITS:
        ids = [tid for tid, task in tasks.items() if task["split"] == split]
        ready = [tid for tid in ids if controls[papers[tid]]["status"] == "pass"]
        splits[split] = {"frozen": summarize(ids), "paper_controls_passed": summarize(ready)}
        for arm, receipt in arms.items():
            submitted = receipt["splits"][split]["submitted"]
            outcome = splits[split]["frozen"]["cells"][arm]
            passed = outcome["outcomes"].get("pass", 0)
            if not passed <= submitted <= len(ids):
                raise ValueError(f"{arm}/{split}: inconsistent submission count")
            outcome["submitted"] = submitted
            outcome["passed_over_submitted"] = passed / submitted if submitted else None
    return {
        "scope": "One paired generation run per cell. Env access includes the env-specific prompt addendum.",
        "paper_control_outcomes": dict(Counter(control["status"] for control in controls.values())),
        "splits": splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grading_log", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    binding = json.loads((BUNDLE / "receipt.json").read_bytes())
    tasks, _ = load_inputs(args.manifest)
    raw = args.grading_log.read_bytes()
    receipts = reassemble_all(raw.decode().splitlines(), "LANE1B_SPARK_GRADE_CHUNK")
    pins = {item["arm"]: item for item in binding["generation_inputs"]}
    output = compare(receipts, tasks, pins)
    output["grading_log_sha256"] = sha256(raw)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
