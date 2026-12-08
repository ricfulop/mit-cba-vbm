"""Build blinded, context-bounded public semantic-alignment submissions."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import PurePosixPath
import re
from urllib.request import urlopen

import orx_run
from phase4_leanreviewbench_audit import ARCHIVE, REVISION, read_metadata
from phase4_leanreviewbench_export_probe import binding_info


LIMIT_BYTES = 64 * 1024
FORMAL_REVISION = "e40841e338ca701766205118b02a9f4339ceef94"
FORMAL_CASES = (
    {
        "case_id": "formal-papers:issue-4",
        "path": "PaperLib/CategoryTheory/CategoricalLogic/CategoryWithFamilies/NaturalModel.lean",
        "sha256": "314376d3b3cf610af6be04c3249d32298b2053e8ac204ea7e15add81839d498f",
        "ranges": ((114, 121),),
        "statement": "A natural model consists of a typing transformation from a presheaf of terms to a presheaf of types on a small category. For every map from a Yoneda presheaf into the presheaf of types, the pullback of the typing transformation must itself be representable by an object of the category.",
    },
    {
        "case_id": "formal-papers:issue-39",
        "path": "PaperLib/SetTheory/Determinacy/SuslinADPlus.lean",
        "sha256": "1cb02476563b41513daa883005ae0978eedf182d8a627e882ade85ff15652d4b",
        "ranges": ((1325, 1327), (1479, 1483)),
        "statement": "In the statement under review, an example satisfying dependent choice and real determinacy while failing AD-plus is required to be a transitive model of ZF. The determinacy predicates are about sets and strategies in that model.",
    },
)


COMMENT_OR_QUOTE = re.compile(r'''r(#*)"|'(?:\\.|[^'\\\n])'|"|«|/\-|--''')
SOURCE_TAG = re.compile(r"(?m)^\s*@\[stacks [^\n]*\]\s*$")
CURATOR_MARKER = re.compile(r"\b(?:reference_ready|gold_label|human_adjudicated|misaligned)\b|MechMath/LeanReviewBench", re.I)


def strip_lean_comments(lean):
    """Strip Lean comments while retaining their whitespace and quoted literals."""
    pieces = []
    cursor = 0
    while match := COMMENT_OR_QUOTE.search(lean, cursor):
        pieces.append(lean[cursor:match.start()])
        marker = match[0]
        end = match.end()
        if marker == "--":
            newline = lean.find("\n", end)
            end = len(lean) if newline < 0 else newline
        elif marker == "/-":
            depth = 1
            while depth and end < len(lean):
                two = lean[end:end + 2]
                depth += (two == "/-") - (two == "-/")
                end += 2 if two in ("/-", "-/") else 1
            if depth:
                raise ValueError("unterminated_block_comment")
            pieces.append(re.sub(r"[^\n]", " ", lean[match.start():end]))
        elif marker.startswith("'"):
            pieces.append(marker)
        else:
            closing = '"' + match[1] if match[1] is not None else '»' if marker == '«' else '"'
            while end < len(lean) and not lean.startswith(closing, end):
                end += 2 if marker == '"' and lean[end] == "\\" else 1
            if not lean.startswith(closing, end):
                raise ValueError("unterminated_lean_literal")
            end += len(closing)
            pieces.append(lean[match.start():end])
        cursor = end
    pieces.append(lean[cursor:])
    return SOURCE_TAG.sub("", "".join(pieces))


def prepare_native(on_phase=None):
    informal = {}
    formal = defaultdict(dict)

    def collect(key, path, archive, member):
        if path == ("informal.jsonl",):
            informal[key] = [json.loads(line) for line in archive.extractfile(member) if line.strip()]
        elif path[0] == "formal" and path[-1].endswith(".lean"):
            formal[key][PurePosixPath(*path).as_posix()] = archive.extractfile(member).read()

    with urlopen(ARCHIVE, timeout=25) as stream:
        projects, labels, _ = read_metadata(stream, collect)
    if on_phase:
        on_phase(len(labels))
    rows, exclusions, by_hash = [], Counter(), {}
    for key, label in sorted(labels.items()):
        project = projects[key]
        files = formal[key]
        bound = binding_info(project, informal.get(key, []), files)
        if not bound:
            exclusions["unbound_target"] += 1
            continue
        text_items = [record["text"] for record in bound.values()]
        raw_bytes = sum(len(raw) for raw in files.values()) + sum(len(value.encode()) for value in text_items)
        if raw_bytes > LIMIT_BYTES:
            exclusions["raw_context_over_64_kib"] += 1
            continue
        digest = label["input_sha256"]
        group_id = f"{key[0]}:{project.get('group_id') or key[1]}"
        if digest in by_hash:
            existing = by_hash[digest]
            if existing["native_label"] != label["label"] or existing["raw_context_bytes"] != raw_bytes:
                raise ValueError("duplicated_native_digest_has_different_label_or_size")
            existing["group_ids"].append(group_id)
            existing["alias_ids"].append(label["task_id"])
            exclusions["duplicate_native_digest"] += 1
            continue
        try:
            formal_blocks = [strip_lean_comments(raw.decode()) for _, raw in sorted(files.items())]
        except ValueError as exc:
            exclusions[str(exc)] += 1
            continue
        roots = [target["declaration"] for target in project["targets"]]
        payload = json.dumps({"mathematical_statements": text_items, "target_declarations": roots,
                              "lean_context": formal_blocks}, ensure_ascii=False, separators=(",", ":"))
        if CURATOR_MARKER.search(payload):
            exclusions["curator_marker_in_payload"] += 1
            continue
        row = {
            "id": label["task_id"], "native_input_sha256": digest, "native_label": label["label"],
            "group_ids": [group_id], "alias_ids": [], "raw_context_bytes": raw_bytes,
            "withheld_scope_note": any((record.get("scope") or "").strip() for record in bound.values()),
            "missing_checked_source_fields": any(not (s.get("url") and s.get("sha256"))
                                                for s in (record.get("source") or {} for record in bound.values())),
            "submission": payload,
        }
        by_hash[digest] = row
        rows.append(row)
    return rows, exclusions


def prepare_formal():
    rows = []
    for case in FORMAL_CASES:
        url = f"https://raw.githubusercontent.com/google-deepmind/formal-papers/{FORMAL_REVISION}/{case['path']}"
        with urlopen(url, timeout=20) as stream:
            raw = stream.read()
        if hashlib.sha256(raw).hexdigest() != case["sha256"]:
            raise ValueError(f"source_digest_mismatch {case['case_id']}")
        lines = raw.decode().splitlines()
        context = "\n".join("\n".join(lines[start - 1:end]) for start, end in case["ranges"])
        rows.append({"id": case["case_id"], "reference_status": "public_issue_candidate", "source_sha256": case["sha256"],
                     "submission": json.dumps({"mathematical_statement": case["statement"], "lean_context": strip_lean_comments(context)},
                                              ensure_ascii=False, separators=(",", ":"))})
    return rows


def main():
    orx_run.plan([{"phase": "fetch_native", "of": 1, "unit": "archive"},
                  {"phase": "blinded_inventory", "of": 197, "unit": "cases"}])
    report = orx_run.progress(total=1, unit="archive", phase="fetch_native")

    def phase(total):
        report.step(1)
        report.phase("blinded_inventory", total=total, unit="cases")

    native, exclusions = prepare_native(phase)
    formal = prepare_formal()
    rows = []
    for record in native + formal:
        submission = record["submission"].encode()
        row = {key: value for key, value in record.items() if key != "submission"}
        row.update(submission_bytes=len(submission), submission_sha256=hashlib.sha256(submission).hexdigest())
        rows.append(row)
    manifest = json.dumps(rows, separators=(",", ":"), ensure_ascii=False, sort_keys=True).encode()
    for start in range(0, len(rows), 24):
        print("STRATUM_A_MANIFEST " + json.dumps(rows[start:start + 24], separators=(",", ":")), flush=True)
    summary = {
        "native_revision": REVISION, "formal_revision": FORMAL_REVISION, "native_candidates": len(native),
        "formal_issue_candidates": len(formal), "raw_context_limit_bytes": LIMIT_BYTES, "excluded_native": dict(exclusions),
        "native_labels": dict(Counter(row["native_label"] for row in native)),
        "scope_notes_withheld": sum(r["withheld_scope_note"] for r in native),
        "missing_checked_source_fields": sum(r["missing_checked_source_fields"] for r in native),
        "submission_bytes": sum(row["submission_bytes"] for row in rows),
        "max_submission_bytes": max((row["submission_bytes"] for row in rows), default=0),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(), "reviewer_calls": 0,
    }
    print("STRATUM_A_PREPARATION " + json.dumps(summary, separators=(",", ":")), flush=True)
    report.step(len(native) + sum(exclusions.values()), native_candidates=len(native), formal_issue_candidates=len(formal), reviewer_calls=0)


if __name__ == "__main__":
    main()
