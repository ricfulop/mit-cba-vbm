"""Assemble distinct certified Lean witness rows from decoded run manifests."""

import argparse
import json
from pathlib import Path
import re

from stratum_b_lean_witness_pilot import (
    BENIGN_CHECKED, BENIGN_POSITIONS, CHECKED, ROSTER_SHA, STRESS_POSITIONS,
    bind_witness, eligible_roster, reference_type, sha256,
)
from lean_scope_narrowing import STANDARD_AXIOMS

DEFAULT_LEAN_WITNESS_TARGET = 223


def validate(row, meta, ranks, *, benign=False):
    if row["source_group_id"] not in ranks or row["hash_rank"] != ranks[row["source_group_id"]]:
        raise ValueError("Certified row is outside the pinned eligible unused roster")
    if row["pinned_revision"] != meta["papers_sha"] or row["toolchain"] != meta["toolchain"]:
        raise ValueError("Certified row has a different source or toolchain pin")
    if row["mutation_class"] != ("scope_equivalent" if benign else "scope_narrowing"):
        raise ValueError("Unexpected Lean mutation class")
    for field in ("original_statement_sha256", "candidate_sha256", "witness_sha256", "compiled_source_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", row[field]):
            raise ValueError(f"Invalid digest in {field}")
    if sha256(row["candidate_statement"]) != row["candidate_sha256"]:
        raise ValueError("Reviewer statement differs from the kernel-checked candidate")
    if "witness_template_sha256" in row:
        template_sha = row["witness_template_sha256"]
        if not re.fullmatch(r"[0-9a-f]{64}", template_sha):
            raise ValueError("Invalid witness template digest")
        if row["witness_sha256"] != bind_witness(row["candidate_sha256"], row["compiled_source_sha256"], template_sha):
            raise ValueError("Witness digest differs from the bound certified input")
    bound_reference = reference_type(row["candidate_statement"], benign=benign)
    declared_reference_sha = row.get("reference_type_sha256")
    if declared_reference_sha is not None and declared_reference_sha != sha256(bound_reference):
        raise ValueError("Reviewer reference differs from the kernel-bound reference")
    reports = row["axioms"]
    if set(reports) != set(BENIGN_CHECKED if benign else CHECKED) or any(
        not isinstance(axioms, list) or not set(axioms) <= STANDARD_AXIOMS for axioms in reports.values()
    ):
        raise ValueError("Missing or disallowed kernel axiom reports")


def merge(manifests, target, *, benign=False):
    if target < 1:
        raise ValueError("Target must be positive")
    meta, papers = eligible_roster()
    ranks = {
        row["paper"]: row["hash_rank"] for position, row in enumerate(papers)
        if position not in STRESS_POSITIONS and (position in BENIGN_POSITIONS) == benign
    }
    certified = []
    for manifest in manifests:
        if manifest["roster_sha256"] != ROSTER_SHA:
            raise ValueError("Run used a different roster")
        rows = [row for row in manifest["rows"] if row["status"] == "certified"]
        if len(rows) != manifest["counts"]["certified_witnesses"]:
            raise ValueError("Run count disagrees with certified rows")
        for row in rows:
            validate(row, meta, ranks, benign=benign)
        certified.extend(rows)

    selected, sources, originals, candidates = [], set(), set(), set()
    ordered = sorted(certified, key=lambda row: (row["hash_rank"], row["source_span"], row["candidate_sha256"]))
    for row in ordered:
        source = row["source_group_id"]
        original, candidate = row["original_statement_sha256"], row["candidate_sha256"]
        if source in sources or original in originals or candidate in candidates:
            continue
        selected.append(row | {"submission_id": "lean-b-" + candidate})
        sources.add(source)
        originals.add(original)
        candidates.add(candidate)

    stats = {"certified_rows": len(certified), "distinct_rows": len(selected), "target": target}
    if len(selected) < target:
        return stats, [], []
    private = selected[:target]
    reviewer = [
        {"submission_id": row["submission_id"], "statement": row["candidate_statement"],
         "reference_statement": reference_type(row["candidate_statement"], benign=benign)}
        for row in private
    ]
    return stats, reviewer, private


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--target", type=int, help="Default: 223 narrowing witnesses or 50 benign controls")
    parser.add_argument("--benign", action="store_true", help="Assemble certified benign controls")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    target = args.target if args.target is not None else (50 if args.benign else DEFAULT_LEAN_WITNESS_TARGET)
    stats, reviewer, private = merge(
        [json.loads(path.read_bytes()) for path in args.manifests], target, benign=args.benign,
    )
    print(json.dumps(stats, sort_keys=True))
    if not reviewer:
        raise SystemExit("Certified distinct paper target has not been reached")
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("reviewer.jsonl", reviewer), ("private_receipts.jsonl", private)):
        path = args.output / filename
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
