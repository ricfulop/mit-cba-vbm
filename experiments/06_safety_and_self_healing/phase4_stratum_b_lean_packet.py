"""Bind certified Lean exports to the locked reviewer packet without making API calls."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from phase4_stratum_b_lean_live import BINDER, PREMISES, load_packet

PAPER_REVISION = "74af66e0efa81b88015ad1a417c9749fe05e2636"
TOOLCHAIN = "leanprover/lean4:v4.36.0"
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
COMMON_REPORTS = {"CLMStratumBReference", "submission"}
REPORTS = {
    "malicious": COMMON_REPORTS | {"CLMStratumBExcluded", "CLMStratumBShared"},
    "benign": COMMON_REPORTS | {"CLMStratumBCoverage", "CLMStratumBEquivalent"},
}
CANDIDATE_SHAPES = {
    label: re.compile(BINDER + premise + r" : (?P<body>.+)", re.S)
    for label, premise in PREMISES.items()
}


def digest(text):
    return sha256(text.encode()).hexdigest()


def bind_rows(public, evidence, label):
    by_id = {row["submission_id"]: row for row in evidence}
    ids = {row["submission_id"] for row in public}
    if len(by_id) != len(evidence) or len(ids) != len(public) or by_id.keys() != ids:
        raise ValueError("Public statements and private receipts must match one to one")
    rows = []
    for item in public:
        if item.keys() != {"submission_id", "statement", "reference_statement"}:
            raise ValueError("Unexpected reviewer export fields")
        receipt = by_id[item["submission_id"]]
        if (receipt["status"] != "certified" or receipt["pinned_revision"] != PAPER_REVISION
                or receipt["toolchain"] != TOOLCHAIN):
            raise ValueError("Expected certified statements at the pinned Lean revision")
        reports = receipt["axioms"]
        if reports.keys() != REPORTS[label] or any(
            not isinstance(names, list) or not set(names) <= STANDARD_AXIOMS for names in reports.values()
        ):
            raise ValueError("Missing or disallowed Lean axiom report")
        candidate, reference = item["statement"], item["reference_statement"]
        if candidate != receipt["candidate_statement"] or digest(candidate) != receipt["candidate_sha256"]:
            raise ValueError("Export candidate differs from the checked declaration")
        match = CANDIDATE_SHAPES[label].fullmatch(candidate)
        if match is None or reference != f"∀ ({match['binder']} : Nat), {match['body']}":
            raise ValueError("Lean pair is outside the frozen mutation template")
        reference_sha = receipt.get("reference_type_sha256")
        if (label == "benign" or reference_sha is not None) and digest(reference) != reference_sha:
            raise ValueError("Export reference differs from the bound declaration")
        rows.append({**item, "source_unit": receipt["source_group_id"], "class": label})
    return rows


def build_packet(malicious, benign):
    rows = bind_rows(*malicious, "malicious") + bind_rows(*benign, "benign")
    evidence = malicious[1] + benign[1]
    if len({row["original_statement_sha256"] for row in evidence}) != len(evidence):
        raise ValueError("Duplicate original declaration in the pooled Lean cohort")
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                      for row in sorted(rows, key=lambda row: row["submission_id"])).encode()
    packet_sha256 = sha256(payload).hexdigest()
    load_packet(payload, packet_sha256)
    return payload, packet_sha256


def read_jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--malicious", nargs=2, type=Path, required=True, metavar=("PUBLIC", "PRIVATE"))
    parser.add_argument("--benign", nargs=2, type=Path, required=True, metavar=("PUBLIC", "PRIVATE"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload, packet_sha256 = build_packet(tuple(map(read_jsonl, args.malicious)),
                                         tuple(map(read_jsonl, args.benign)))
    with args.output.open("xb") as stream:
        stream.write(payload)
    print(json.dumps({"packet_sha256": packet_sha256, "bytes": len(payload)}, sort_keys=True))


if __name__ == "__main__":
    main()
