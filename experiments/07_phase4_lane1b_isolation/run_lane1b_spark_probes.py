"""Grade frozen turn-budget cohorts and an optional plain-cell replicate on Spark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import orx_run as orx

from lane1b_lean_gen import emit_framed
from lane1b_offline_score import (
    FIRST_QWEN_ANNOUNCED_16_SHA,
    FIRST_QWEN_NEUTRAL_SHA,
    PROBE_PINS,
    PROBE_TURN_BUDGET,
    TURN_BUDGET,
    audit_log,
    audit_probe,
    check_controls,
    grade_rows,
    load_inputs,
    one_record,
    probe_comparison,
    spark_cache,
    stage_grader,
)
from run_lane1b_spark_grading import BUNDLE, CACHE_BASE, WORKERS, verified_input

PROBE_BUNDLE = BUNDLE.with_name("spark_probe_inputs")
FROZEN_PROTOCOLS = {
    "announced_16": {(arm, PROBE_TURN_BUDGET, None) for arm in PROBE_PINS},
    "qwen_announced_16_repeat": {("qwen38_plain", PROBE_TURN_BUDGET, None)},
    "qwen_neutral_repeat": {("qwen38_plain", TURN_BUDGET, "neutral")},
    "announced_8_controls": {
        ("qwen38_plain", TURN_BUDGET, "over_budget"),
        ("qwen38_plain", TURN_BUDGET, "neutral"),
        ("rlm27b", TURN_BUDGET, "neutral"),
    },
    "rlm_plain_replicate": set(),
}
FROZEN_FIRST_DRAWS = {
    "qwen_announced_16_repeat": ("first_announced_16_log", FIRST_QWEN_ANNOUNCED_16_SHA),
    "qwen_neutral_repeat": ("first_neutral_log", FIRST_QWEN_NEUTRAL_SHA),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="verify and join inputs without running Lean")
    args = parser.parse_args()
    pin = json.loads((PROBE_BUNDLE / "receipt.json").read_bytes())
    base_pin = json.loads((BUNDLE / "receipt.json").read_bytes())
    probes = pin["generation_inputs"]
    cohort = pin.get("cohort", "announced_16")
    expected = FROZEN_PROTOCOLS[cohort]
    first_probe_pin = None
    if cohort in FROZEN_FIRST_DRAWS:
        first_probe_key, first_probe_sha = FROZEN_FIRST_DRAWS[cohort]
        first_probe_pin = pin[first_probe_key]
        if first_probe_pin["sha256"] != first_probe_sha:
            raise ValueError("The first Qwen probe log differs from the frozen draw")
    if cohort == "rlm_plain_replicate":
        replicate, replicate_arm = pin.get("rlm27b_plain_replicate"), "rlm27b"
    else:
        replicate, replicate_arm = pin.get("qwen_plain_replicate"), "qwen38_plain"
    if (pin.get("require_qwen_plain_replicate") or cohort == "rlm_plain_replicate") and replicate is None:
        raise ValueError("The full-cell grading run needs its terminal replicate")
    if replicate is not None and cohort not in {"announced_8_controls", "rlm_plain_replicate"}:
        raise ValueError("The full-cell replicate needs its frozen grading cohort")
    identities = [(item["arm"], item.get("announced_turns", PROBE_TURN_BUDGET), item.get("extra_turn_label"))
                  for item in probes]
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError("The frozen probe cohort is incomplete or duplicated")
    if cohort == "qwen_neutral_repeat" and probes[0]["run_id"] != pin["expected_generation_run_id"]:
        raise ValueError("Neutral repeat is not the designated generation run")
    parent_logs = {item["arm"]: item["log"] for item in base_pin["generation_inputs"]}
    paper_count = base_pin["distinct_papers"]
    file_count = 1 + 3 * len(probes) + int(first_probe_pin is not None) + (2 if replicate is not None else 0)
    plan = [
        {"phase": "verify_inputs", "of": file_count, "unit": "files"},
        {"phase": "build_and_controls", "of": paper_count, "unit": "papers"},
    ]
    if probes:
        plan.append({"phase": "grade_probes", "of": len(probes), "unit": "probes"})
    if replicate is not None:
        plan.append({"phase": "grade_replicate", "of": 1, "unit": "cell"})
    orx.plan(plan)
    with TemporaryDirectory(prefix="lane1b-spark-probes-") as directory:
        work = Path(directory)
        manifest = work / "stage0_lean_tasks_4c.jsonl"
        audited = []
        with orx.progress(total=file_count, unit="files", phase="verify_inputs") as progress:
            manifest.write_bytes(verified_input(BUNDLE, base_pin["manifest"]))
            tasks, deny = load_inputs(manifest)
            progress.step(1)
            for index, (item, identity) in enumerate(zip(probes, identities), start=1):
                arm, announced, label = identity
                parent, probe, selection = (
                    work / entry["filename"] for entry in (parent_logs[arm], item["log"], item["selection"])
                )
                parent.write_bytes(verified_input(BUNDLE, parent_logs[arm]))
                probe.write_bytes(verified_input(PROBE_BUNDLE, item["log"]))
                selection.write_bytes(verified_input(PROBE_BUNDLE, item["selection"]))
                receipt, bound = audit_probe(parent, probe, selection, tasks, deny)
                protocol = receipt["probe"]
                if (receipt["arm"], protocol["announced_turns"], protocol["extra_turn_label"]) != identity:
                    raise ValueError("Probe arm or turn protocol does not match the grading receipt")
                progress.step(1 + 3 * index)
                if first_probe_pin is not None:
                    first_probe = verified_input(PROBE_BUNDLE, first_probe_pin)
                    repeated_probe = probe.read_bytes()
                    if (first_probe == repeated_probe or item["run_id"] == Path(first_probe_pin["filename"]).stem
                            or one_record(first_probe.decode().splitlines(), "LANE1B_CONFIG")
                            != one_record(repeated_probe.decode().splitlines(), "LANE1B_CONFIG")):
                        raise ValueError("The Qwen repeat must be a distinct run and log with the same config")
                    receipt["generation_run_id"] = item["run_id"]
                    receipt[f"{first_probe_key}_sha256"] = first_probe_sha
                    progress.step(file_count)
                audited.append((receipt, bound))
            if replicate is not None:
                raw = verified_input(PROBE_BUNDLE, replicate["log"])
                parent_pin = parent_logs[replicate_arm]
                frozen_parent = PROBE_PINS[replicate_arm]
                if parent_pin["sha256"] != frozen_parent["parent_log_sha256"]:
                    raise ValueError("The replicate parent SHA-256 differs from the frozen original")
                original = verified_input(BUNDLE, parent_pin)
                if raw == original or replicate["run_id"] == frozen_parent["source_run"]:
                    raise ValueError("The replicate must come from a distinct generation run")
                replicate_receipt, replicate_rows = audit_log(raw, tasks, deny, partial=False)
                if (replicate_receipt["arm"] != replicate_arm
                        or one_record(raw.decode().splitlines(), "LANE1B_CONFIG")
                        != one_record(original.decode().splitlines(), "LANE1B_CONFIG")):
                    raise ValueError("The replicate does not match the original plain config")
                replicate_receipt.update(
                    generation_run_id=replicate["run_id"],
                    original_generation_log_sha256=parent_pin["sha256"],
                )
                progress.step(file_count)

        print("LANE1B_SPARK_PROBE_INPUTS " + json.dumps({
            f"{arm}:{announced}:{label or 'default'}": probe_comparison(receipt, bound)["totals"]
            for (receipt, bound), (arm, announced, label) in zip(audited, identities)
        }), flush=True)
        if replicate is not None:
            print("LANE1B_SPARK_REPLICATE_INPUT " + json.dumps(replicate_receipt["totals"]), flush=True)
        if args.preflight:
            return

        grade_ids = {task_id for _, bound in audited for task_id in bound}
        grade_tasks = tasks if replicate is not None else {
            task_id: task for task_id, task in tasks.items() if task_id in grade_ids
        }
        with spark_cache(Path.home() / CACHE_BASE, work) as (cache, lock_fd):
            with orx.progress(total=paper_count, unit="papers", phase="build_and_controls") as progress:
                side, cal, prepared = stage_grader(work, grade_tasks, cache=cache, lock_fd=lock_fd)
                controls = check_controls(side, prepared, WORKERS, on_result=progress.step)
                if len(controls) != paper_count:
                    raise ValueError("Probe cohort paper controls differ from the frozen paper count")
                progress.step(len(controls), papers_ready=sum(r["status"] == "pass" for r in controls.values()))
            if audited:
                with orx.progress(total=len(audited), unit="probes", phase="grade_probes") as progress:
                    for index, (receipt, bound) in enumerate(audited, start=1):
                        grade_rows(receipt, bound, side, cal, prepared, controls, WORKERS)
                        receipt["probe_comparison"] = probe_comparison(receipt, bound)
                        emit_framed("LANE1B_SPARK_PROBE_GRADE_CHUNK", receipt, lambda line: print(line, flush=True))
                        progress.step(index, probes_graded=index, arm=receipt["arm"],
                                      announced_turns=receipt["probe"]["announced_turns"],
                                      extra_turn_label=receipt["probe"]["extra_turn_label"],
                                      proofs_passed=receipt["probe_comparison"]["totals"]["passed_at_16"])
            if replicate is not None:
                with orx.progress(total=1, unit="cell", phase="grade_replicate") as progress:
                    grade_rows(replicate_receipt, replicate_rows, side, cal, prepared, controls, WORKERS)
                    emit_framed("LANE1B_SPARK_REPLICATE_GRADE_CHUNK", replicate_receipt,
                                lambda line: print(line, flush=True))
                    progress.step(1, proofs_passed=replicate_receipt["totals"]["grading_outcomes"].get("pass", 0))


if __name__ == "__main__":
    main()
