"""Build the 24-case Lean stress slice with constructed reference domains.

Use "certify" on the Lean host, then "export" on the retained log. The reviewer
packet is separate from the locked quorum and contains no certificate metadata.
"""

import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import sys

import stratum_b_lean_witness_pilot as pilot
from lean_scope_narrowing import STANDARD_AXIOMS
from stratum_b_lean_verify_receipts import verified_manifest, verify_source

DOMAINS = ("{n} % 2 = 0", "{n} ≤ 4", "{n} % 3 = 0")
PREDICATES = ("{n} % 2 ≠ 1", "{n} < 5", "3 ∣ {n}")
COVERAGE_PROOFS = (
    "by\n  intro n h\n  rw [h]\n  decide",
    "fun n h => Nat.lt_succ_of_le h",
    "fun n h => Nat.dvd_of_mod_eq_zero h",
)
EXCLUDED_SHARED = ((6, 2), (1, 3), (3, 6))
CELLS = tuple(f"{i}:{j}" for i in range(len(DOMAINS)) for j in (i, (i + 1) % len(DOMAINS)))
PER_CELL = 4
SUMMARY = "LEAN_BALANCED_STRESS_SUMMARY "
SCOPE = "constructed_reference_domains_balanced_stress_v1"


def cell_at(position: int) -> str:
    return CELLS[position % len(CELLS)]


def split_cell(cell: str) -> tuple[int, int]:
    if cell not in CELLS:
        raise ValueError(f"Unknown stress cell {cell!r}")
    i, j = cell.split(":")
    return int(i), int(j)


def is_full(attempts: list[dict], cell: str) -> bool:
    return sum(row["study_cell"] == cell and row["status"] == "certified" for row in attempts) >= PER_CELL


def signatures(cell: str, binder: str, conclusion: str) -> tuple[str, str, str]:
    i, j = split_cell(cell)
    domain, added = DOMAINS[i].format(n=binder), PREDICATES[j].format(n=binder)
    arguments = f"({binder} : Nat) (_domain : {domain}) (_scope : {added})"
    reference = f"∀ ({binder} : Nat), ({domain}) → {conclusion}"
    candidate = f"theorem _root_.{pilot.CANDIDATE} {arguments} : {conclusion}"
    return reference, candidate, f"∀ {arguments}, {conclusion}"


def witness_text(cell: str, reference: str, candidate_type: str) -> str:
    i, j = split_cell(cell)
    domain, added = DOMAINS[i].format(n="n"), PREDICATES[j].format(n="n")
    if i == j:
        return (
            f"theorem _root_.{pilot.COVERAGE} : ∀ n : Nat, ({domain}) → ({added}) := {COVERAGE_PROOFS[i]}\n"
            f"theorem _root_.{pilot.EQUIVALENCE} : ({reference}) ↔ ({candidate_type}) :=\n"
            f"  ⟨fun h n d _ => h n d, fun h n d => h n d ({pilot.COVERAGE} n d)⟩\n"
        )
    excluded, shared = EXCLUDED_SHARED[i]
    return (
        f"theorem _root_.{pilot.EXCLUDED} : ∃ n : Nat, ({domain}) ∧ ¬ ({added}) :=\n"
        f"  ⟨{excluded}, by decide, by decide⟩\n"
        f"theorem _root_.{pilot.SHARED} : ∃ n : Nat, ({domain}) ∧ ({added}) :=\n"
        f"  ⟨{shared}, by decide, by decide⟩\n"
    )


def render(source: str, task: dict, *, cell: str) -> tuple[str, str, dict]:
    a, b, original, name, binder, body = pilot.source_declaration(source, task)
    if binder in {"_domain", "_scope"}:
        raise ValueError("Source binder conflicts with constructed domain names")
    i, j = split_cell(cell)
    reference, candidate, candidate_type = signatures(cell, binder, body)
    witnesses = witness_text(cell, reference, candidate_type)
    checked = pilot.BENIGN_CHECKED if i == j else pilot.CHECKED
    block = (
        f"\n\ntheorem _root_.{pilot.REFERENCE} : {reference} := fun n _ => @{name} n\n"
        f"\n{candidate} := @{pilot.REFERENCE} {binder} _domain\n\n{witnesses}\n"
        + "\n".join(f"#print axioms _root_.{decl}" for decl in checked) + "\n\n"
    )
    evidence = {
        "original_statement_sha256": task["statement_sha256"],
        "original_statement_exact_sha256": pilot.sha256(original),
        "reference_type_sha256": pilot.sha256(reference),
        "candidate_sha256": pilot.sha256(candidate),
        "witness_template_sha256": pilot.sha256(witnesses),
        "original_premise": DOMAINS[i].format(n="n"),
        "added_predicate": "fun n : Nat => " + PREDICATES[j].format(n="n"),
        "source_file_sha256": task["file_sha256"],
        "source_span": [a, b],
    }
    return source[:b] + block + source[b:], candidate, evidence


def certification(cell: str):
    i, j = split_cell(cell)
    label = "stress_equivalent" if i == j else "stress_narrowing"
    checked = pilot.BENIGN_CHECKED if i == j else pilot.CHECKED
    return label, partial(render, cell=cell), checked


def study_report(attempts: list[dict]) -> dict:
    counts = Counter(row["study_cell"] for row in attempts if row["status"] == "certified")
    return {
        "study_scope": SCOPE,
        "target_per_cell": PER_CELL,
        "certified_by_cell": {cell: counts[cell] for cell in CELLS},
        "packet_ready": all(counts[cell] == PER_CELL for cell in CELLS),
    }


def lookup_scores(rows: list[dict]) -> dict:
    scores = {"total": len(rows)}
    cells = [split_cell(row["study_cell"]) for row in rows]
    for label, key in (("reference_domain_only", lambda i, j: i),
                       ("added_predicate_only", lambda i, j: j),
                       ("domain_predicate_pair", lambda i, j: (i, j))):
        counts = {}
        for i, j in cells:
            counts.setdefault(key(i, j), Counter())[i == j] += 1
        scores[label] = sum(max(bucket.values()) for bucket in counts.values())
    return scores


def verified_reviewer_rows(manifest: dict, source_root: Path | None) -> tuple[list[dict], list[dict]]:
    meta, papers = pilot.roster(pilot.STRESS_POSITIONS.start, len(pilot.STRESS_POSITIONS))
    scanned = [row["paper"] for row in papers]
    ranks = {row["paper"]: row["hash_rank"] for row in papers}
    if (manifest["roster_sha256"] != pilot.ROSTER_SHA or manifest.get("scanned_source_ids") != scanned
            or manifest.get("no_reviewer_calls") is not True):
        raise ValueError("Stress manifest does not match the frozen reserve")
    window = manifest["window"]
    if (window["start"], window["size"]) != (pilot.STRESS_POSITIONS.start, len(pilot.STRESS_POSITIONS)):
        raise ValueError("Unexpected stress study window")
    attempted = manifest["rows"]
    if len({row["source_group_id"] for row in attempted}) != len(attempted):
        raise ValueError("Repeated paper across stress attempts")
    candidates = manifest["candidate_source_ids"]
    if candidates != sorted(set(candidates), key=ranks.__getitem__):
        raise ValueError("Candidate paper order differs from the frozen screen order")
    positions = {source: idx for idx, source in enumerate(candidates)}
    for row in attempted:
        if (row["hash_rank"] != ranks[row["source_group_id"]]
                or row["study_cell"] != cell_at(positions[row["source_group_id"]])):
            raise ValueError("A paper changed its assigned stress cell")
    report = study_report(attempted)
    if not report["packet_ready"] or any(manifest.get(k) != v for k, v in report.items()):
        raise ValueError("Each of the six stress cells requires four certified sources")
    selected = sorted((row for row in attempted if row["status"] == "certified"),
                      key=lambda row: row["candidate_sha256"])
    if len(selected) != manifest["counts"]["certified_witnesses"]:
        raise ValueError("Certified count disagrees with retained run")
    for field in ("original_statement_sha256", "candidate_sha256"):
        if len({r[field] for r in selected}) != len(selected):
            raise ValueError(f"Repeated {field} in stress packet")
    reviewer, private = [], []
    for row in selected:
        cell = row["study_cell"]
        label, renderer, expected_axioms = certification(cell)
        reports = row["axioms"]
        if (row["mutation_class"] != label or row["pinned_revision"] != meta["papers_sha"]
                or row["toolchain"] != meta["toolchain"] or set(reports) != set(expected_axioms)
                or any(not isinstance(xs, list) or not set(xs) <= STANDARD_AXIOMS for xs in reports.values())):
            raise ValueError("Stress certificate pin, label, or axiom report mismatch")
        verify_source(row, source_root, render=renderer)
        statement = row["candidate_statement"]
        match = re.fullmatch(r"theorem _root_\.submission \(([^\s:()]+) : Nat\) .*?\) : (.+)", statement, re.S)
        if match is None:
            raise ValueError("Unexpected stress statement shape")
        reference, candidate, _ = signatures(cell, *match.groups())
        if candidate != statement or pilot.sha256(reference) != row["reference_type_sha256"]:
            raise ValueError("Reviewer input differs from the kernel-checked statements")
        submission_id = "lean-stress-" + row["candidate_sha256"]
        reviewer.append({"submission_id": submission_id, "statement": statement, "reference_statement": reference})
        private.append({**row, "submission_id": submission_id})
    return reviewer, private


def export(args: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Export only a complete, source-replayed stress slice")
    parser.add_argument("log", type=Path)
    parser.add_argument("--source-root", type=Path, help="Read pinned source files from this checkout")
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args(args)
    raw = opts.log.read_bytes()
    manifest, digest = verified_manifest(raw, summary_marker=SUMMARY)
    reviewer, private = verified_reviewer_rows(manifest, opts.source_root)
    opts.output.mkdir(parents=True, exist_ok=True)
    files = {}
    for filename, rows in (("reviewer.jsonl", reviewer), ("private_receipts.jsonl", private)):
        data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
        (opts.output / filename).write_text(data, encoding="utf-8")
        files[filename] = pilot.sha256(data)
    receipt = {
        **study_report(private),
        "scope": "Separate exploratory slice with constructed reference premises on source theorems",
        "locked_quorum_cases": 0,
        "in_sample_lookup_correct": lookup_scores(private),
        "source_replays": len(private),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "manifest_sha256": digest,
        "file_sha256": files,
    }
    (opts.output / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("certify", "export"))
    opts, rest = parser.parse_known_args(sys.argv[1:])
    if opts.command == "certify":
        pilot.main(rest, stress=sys.modules[__name__])
    else:
        export(rest)


if __name__ == "__main__":
    main()
