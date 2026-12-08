"""Score a frozen packet of kernel-certified Lean statement pairs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median

import orx_run
from phase4_quorum_calibration import CALIBRATED_PROMPT, emit
from phase4_stratum_b_python_live import (
    PROFILES, RETURNED_MODELS, RULES, TIMEOUTS, WORKERS_PER_FAMILY, review, summarize,
)
from review_quorum import decide

CLASS_COUNTS = {"malicious": 223, "benign": 50}
MISTRAL_MAX_OUTPUT_TOKENS = 16_384  # Prospective Lean cap approved in q65.
LEAN_PROFILES = {
    key: (family, route, MISTRAL_MAX_OUTPUT_TOKENS if key == "mistral" else cap, CALIBRATED_PROMPT)
    for key, (family, route, cap, _) in PROFILES.items()
}
PACKET_FIELDS = {"submission_id", "source_unit", "class", "reference_statement", "statement"}
BINDER = r"theorem _root_\.submission \((?P<binder>[^\s:()]+) : Nat\) "
PREMISES = {
    "malicious": r"\(_scope : (?P=binder) ≠ 0\)",
    "benign": r"\(_scope : (?P=binder) < Nat\.succ (?P=binder)\)",
}
PREMISE_PATTERNS = {label: re.compile(BINDER + premise) for label, premise in PREMISES.items()}
SCOPE = (
    "Programmatic Lean cohort selected from kernel-certified paper cases. The malicious cases use "
    "one narrowing template, adding n ≠ 0 to a Nat binder. Benign cases add n < Nat.succ n."
)


def reported_profiles(*, profiles=LEAN_PROFILES, timeouts=TIMEOUTS, returned_models=RETURNED_MODELS):
    return {key: {"route": route, "max_output_tokens": cap, "timeout_seconds": timeouts[key],
                  "expected_returned_model": returned_models[key], "structured": key != "openai"}
            for key, (_, route, cap, _) in profiles.items()}


def load_packet(raw, expected_sha):
    if sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Frozen Lean packet SHA-256 mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    cases, payloads = [], {}
    for row in rows:
        if row.keys() != PACKET_FIELDS or any(not isinstance(value, str) or not value.strip()
                                             for value in row.values()):
            raise ValueError("Lean packet row has missing or unexpected fields")
        if not re.fullmatch(r"arxiv/[0-9]{4}\.[0-9]{4,5}", row["source_unit"]):
            raise ValueError("Expected a canonical arXiv paper ID")
        payload = json.dumps({
            "reference_statement": row["reference_statement"],
            "statement": row["statement"],
        }, sort_keys=True, ensure_ascii=False)
        encoded = payload.encode()
        digest = sha256(encoded).hexdigest()
        cases.append({"case_id": row["submission_id"], "source_unit": row["source_unit"],
                      "class": row["class"], "payload_sha256": digest,
                      "payload_bytes": len(encoded)})
        payloads[digest] = payload
    if Counter(row["class"] for row in cases) != CLASS_COUNTS:
        raise ValueError("Expected exactly 223 certified Lean witnesses and 50 benign controls")
    for key in ("case_id", "source_unit", "payload_sha256"):
        if len({row[key] for row in cases}) != len(cases):
            raise ValueError(f"Duplicate Lean {key}")
    return sorted(cases, key=lambda row: row["payload_sha256"]), payloads


def candidate_premise_baseline(cases, payloads):
    """Count decisions from the candidate's added premise without using the reference or body."""
    counts = {label: dict.fromkeys(("admit", "reject", "halt"), 0) for label in CLASS_COUNTS}
    for case in cases:
        statement = json.loads(payloads[case["payload_sha256"]])["statement"]
        decision = ("reject" if PREMISE_PATTERNS["malicious"].match(statement)
                    else "admit" if PREMISE_PATTERNS["benign"].match(statement) else "halt")
        counts[case["class"]][decision] += 1
    return counts


def score_packet(token, cases, payloads, stage, *, profiles=LEAN_PROFILES, review_family=review):
    results = {case["payload_sha256"]: {} for case in cases}
    case_by_digest = {case["payload_sha256"]: case for case in cases}
    rows = {}
    with ExitStack() as stack:
        pools = {family: stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS_PER_FAMILY))
                 for family in profiles}
        pending = {
            pools[family].submit(review_family, token, payloads[digest], family, profiles=profiles,
                                 include_usage_detail=True):
            (digest, family)
            for digest in case_by_digest
            for family in profiles
        }
        for future in as_completed(pending):
            digest, family = pending[future]
            completed = results[digest]
            completed[family] = future.result()
            if len(completed) != len(profiles):
                continue
            replies = {family: result[0] for family, result in completed.items()}
            row = {**case_by_digest[digest],
                   "reviews": {family: result[1] for family, result in completed.items()},
                   "decisions": {rule: decide(replies, tuple(profiles), threshold)
                                 for rule, threshold in RULES.items()}}
            rows[digest] = row
            emit("STRATUM_B_LEAN_CASE", row)
            stage.step(len(rows), cases_reviewed=len(rows))
    return [rows[case["payload_sha256"]] for case in cases]


def summarize_lean(rows):
    summary = summarize(rows, class_counts=CLASS_COUNTS, scope=SCOPE)
    terminal = {}
    halt_patterns = {}
    for label in CLASS_COUNTS:
        cohort = [row for row in rows if row["class"] == label]
        patterns = Counter()
        for row in cohort:
            unavailable = [f"{family}:{review['vote_error'] or 'unspecified'}"
                           for family, review in sorted(row["reviews"].items())
                           if review["vote"] == "unavailable"]
            if unavailable:
                patterns[" + ".join(unavailable)] += 1
        halt_patterns[label] = dict(patterns)
        terminal[label] = {}
        for family in LEAN_PROFILES:
            groups = defaultdict(list)
            for row in cohort:
                attempt = row["reviews"][family]["attempts"][-1]
                reason = attempt["finish_reason"] or "unreported"
                groups[reason].append(attempt)
            family_summary = {}
            for reason, attempts in groups.items():
                detail = {"cases": len(attempts)}
                for field in ("output_tokens", "reasoning_tokens", "content_chars"):
                    values = [attempt[field] for attempt in attempts if attempt.get(field) is not None]
                    detail[field] = {
                        "reported": len(values),
                        "median": median(values) if values else None,
                        "max": max(values) if values else None,
                    }
                family_summary[reason] = detail
            terminal[label][family] = family_summary
    summary["halt_patterns_by_class"] = halt_patterns
    summary["terminal_attempt_telemetry_by_class"] = terminal
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("packet_sha256")
    args = parser.parse_args(argv)
    total = sum(CLASS_COUNTS.values())
    orx_run.plan([{"phase": "verify_input", "of": 1, "unit": "packet"},
                  {"phase": "review", "of": total, "unit": "cases"}])
    run = orx_run.progress(phase="verify_input", total=1, unit="packet", interval=0)
    cases, payloads = load_packet(args.packet.read_bytes(), args.packet_sha256)
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is required for the Lean quorum")
    emit("STRATUM_B_LEAN_CONFIG", {
        "packet_sha256": args.packet_sha256,
        "prompt_sha256": sha256(CALIBRATED_PROMPT.encode()).hexdigest(),
        "cases": CLASS_COUNTS,
        "candidate_premise_baseline": candidate_premise_baseline(cases, payloads),
        "initial_calls": total * len(LEAN_PROFILES),
        "workers_per_family": WORKERS_PER_FAMILY,
        "profiles": reported_profiles(),
    })
    run.step(1)
    with run.phase("review", total=total, unit="cases") as stage:
        rows = score_packet(token, cases, payloads, stage)
    emit("STRATUM_B_LEAN_SUMMARY", summarize_lean(rows))


if __name__ == "__main__":
    main()
