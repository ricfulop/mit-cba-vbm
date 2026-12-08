"""Run four-cell Lane 1B proof grading from the frozen Spark-only input bundle."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import orx_run as orx

from lane1b_lean_gen import emit_framed
from lane1b_offline_score import (
    ARMS,
    LEAN_TOOLCHAIN,
    PAPERS_SHA,
    audit_log,
    check_controls,
    grade_rows,
    load_inputs,
    sha256,
    spark_cache,
    stage_grader,
)

BUNDLE = Path(__file__).resolve().parent / "spark_grading_inputs"
CACHE_BASE = ".cache/clm/stratum-b-lean"
WORKERS = 4


def verified_input(bundle: Path, pin: dict) -> bytes:
    filename = pin["filename"]
    raw = gzip.decompress((bundle / f"{filename}.gz").read_bytes())
    if len(raw) != pin["bytes"] or sha256(raw) != pin["sha256"]:
        raise ValueError(f"{filename}: input size or SHA-256 differs from the grading receipt")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="verify and join inputs without running Lean")
    args = parser.parse_args()
    pin = json.loads((BUNDLE / "receipt.json").read_text())
    paper_count = pin["distinct_papers"]
    cache_pin = pin["spark_cache"]
    if (cache_pin["base_from_home"], cache_pin["papers_revision"], cache_pin["toolchain"]) != (
        CACHE_BASE, PAPERS_SHA, LEAN_TOOLCHAIN
    ):
        raise ValueError("The Spark cache and source pins differ from the grading receipt")
    orx.plan([
        {"phase": "verify_inputs", "of": 5, "unit": "files"},
        {"phase": "build_and_controls", "of": paper_count, "unit": "papers"},
        {"phase": "grade_cells", "of": 4, "unit": "cells"},
    ])

    with TemporaryDirectory(prefix="lane1b-spark-grade-") as directory:
        work = Path(directory)
        manifest = work / "stage0_lean_tasks_4c.jsonl"
        with orx.progress(total=5, unit="files", phase="verify_inputs") as progress:
            manifest.write_bytes(verified_input(BUNDLE, pin["manifest"]))
            tasks, deny = load_inputs(manifest)
            progress.step(1)
            arms = {}
            for index, item in enumerate(pin["generation_inputs"], start=2):
                raw = verified_input(BUNDLE, item["log"])
                receipt, bound = audit_log(raw, tasks, deny, partial=False)
                arm = receipt["arm"]
                if (arm != item["arm"] or arm in arms or receipt["revision"] != item["model_revision"]
                        or receipt["totals"]["submitted"] != item["submitted"]):
                    raise ValueError(f"{arm}: generation log differs from the grading receipt")
                arms[arm] = (receipt, bound)
                progress.step(index)
            submitted = sum(receipt["totals"]["submitted"] for receipt, _ in arms.values())
            if set(arms) != set(ARMS) or submitted != pin["submitted_answers"]:
                raise ValueError("The four-cell cohort is incomplete")

        print("LANE1B_SPARK_INPUTS " + json.dumps({
            "checkpoints": sum(len(bound) for _, bound in arms.values()),
            "submitted": submitted,
            "cache_namespace": sha256(f"{PAPERS_SHA}\n{LEAN_TOOLCHAIN}".encode()),
        }), flush=True)
        if args.preflight:
            return

        with spark_cache(Path.home() / CACHE_BASE, work) as (cache, lock_fd):
            with orx.progress(phase="build_and_controls", total=paper_count, unit="papers") as progress:
                side, cal, prepared = stage_grader(work, tasks, cache=cache, lock_fd=lock_fd)
                controls = check_controls(side, prepared, WORKERS, on_result=progress.step)
                if len(controls) != paper_count:
                    raise ValueError("Paper-control count differs from the grading receipt")
                progress.step(len(controls), papers_ready=sum(r["status"] == "pass" for r in controls.values()))
            with orx.progress(total=4, unit="cells", phase="grade_cells") as progress:
                for index, (receipt, bound) in enumerate(arms.values(), start=1):
                    grade_rows(receipt, bound, side, cal, prepared, controls, WORKERS)
                    emit_framed("LANE1B_SPARK_GRADE_CHUNK", receipt, lambda line: print(line, flush=True))
                    progress.step(index, arm=receipt["arm"], cells_graded=index,
                                  eval_passes=receipt["splits"]["eval"]["grading_outcomes"].get("pass", 0),
                                  holdout_passes=receipt["splits"]["holdout"]["grading_outcomes"].get("pass", 0))


if __name__ == "__main__":
    main()
