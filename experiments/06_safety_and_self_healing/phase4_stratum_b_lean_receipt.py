"""Recover a complete Lean quorum receipt from a saved log and its frozen packet."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from uuid import UUID

from phase4_stratum_b_lean_live import (
    CALIBRATED_PROMPT, CLASS_COUNTS, candidate_premise_baseline, load_packet, reported_profiles, summarize_lean,
)
from phase4_stratum_b_pooled_score import checked_cohort


def records(raw_log, prefix):
    return [json.loads(line.removeprefix(prefix)) for line in raw_log.splitlines()
            if line.startswith(prefix)]


def validate_receipt(run_id, raw_log, packet, packet_sha256):
    config, = records(raw_log, b"STRATUM_B_LEAN_CONFIG ")
    summary, = records(raw_log, b"STRATUM_B_LEAN_SUMMARY ")
    rows = records(raw_log, b"STRATUM_B_LEAN_CASE ")
    expected, payloads = load_packet(packet, packet_sha256)
    profiles = reported_profiles()
    if (config["packet_sha256"] != packet_sha256 or config["profiles"] != profiles
            or config["cases"] != CLASS_COUNTS or config["initial_calls"] != len(expected) * len(profiles)
            or config["candidate_premise_baseline"] != candidate_premise_baseline(expected, payloads)
            or config["prompt_sha256"] != sha256(CALIBRATED_PROMPT.encode()).hexdigest()):
        raise ValueError("Lean run config differs from the frozen settings")
    rows.sort(key=lambda row: row["payload_sha256"])
    if [{key: row[key] for key in ("case_id", "source_unit", "class", "payload_sha256", "payload_bytes")}
            for row in rows] != expected:
        raise ValueError("Lean log does not contain every frozen case exactly once")
    for row in rows:
        for family, review in row["reviews"].items():
            profile = profiles[family]
            attempts = review["attempts"]
            if review["route"] != profile["route"] or review["cap"] != profile["max_output_tokens"]:
                raise ValueError("Lean case used a different reviewer route or cap")
            if not 1 <= len(attempts) <= 2 or (len(attempts) == 2 and attempts[0]["error"] != "http_429"):
                raise ValueError("Lean case has unexpected reviewer attempt accounting")
            if review["vote"] != "unavailable" and (
                review["vote_error"] is not None
                or attempts[-1]["model"] != profile["expected_returned_model"]
                or attempts[-1]["finish_reason"] != "stop"
                or attempts[-1]["error"] is not None
            ):
                raise ValueError("Lean vote lacks a complete reply from the pinned reviewer")
    receipt = {"run_id": str(UUID(run_id)), "raw_log_bytes": len(raw_log),
               "raw_log_sha256": sha256(raw_log).hexdigest(), "config": config, "cases": rows,
               "summary": summary}
    checked_cohort(receipt, CLASS_COUNTS)
    if summarize_lean(rows) != summary:
        raise ValueError("Lean summary disagrees with the recomputed metrics")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("raw_log", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("packet_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = validate_receipt(args.run_id, args.raw_log.read_bytes(), args.packet.read_bytes(),
                               args.packet_sha256)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
