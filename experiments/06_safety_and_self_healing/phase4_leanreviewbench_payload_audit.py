"""Recompute the published native label bindings directly from archive payload bytes."""

import hashlib
import json
from collections import defaultdict
from pathlib import PurePosixPath
from urllib.request import urlopen

import orx_run
from phase4_leanreviewbench_audit import ARCHIVE, REVISION, read_metadata


def native_input_digest(project, informal, files):
    """Match the pinned release's scripts/data/project_cases.py input_digest."""
    sorted_files = sorted(files.items())
    sources = [(path.as_posix(), digest) for path, digest in sorted_files if path.suffix == ".lean"]
    resources = [(path.as_posix(), digest) for path, digest in sorted_files if path.suffix != ".lean"]
    roots = [target["declaration"] for target in project["targets"]]
    payload = {"sources": sources, "informal": informal}
    if len(roots) > 1 and project.get("target_mode") == "joint":
        payload.update(targets=project["targets"], target_mode="joint")
    else:
        payload["root"] = roots[0]
        if len(roots) > 1:
            payload["roots"] = roots
    if resources:
        payload["resources"] = resources
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(canonical).hexdigest()


def main():
    orx_run.plan([
        {"phase": "fetch_metadata", "of": 1, "unit": "archive"},
        {"phase": "verify_payloads", "of": 197, "unit": "cases"},
    ])
    report = orx_run.progress(total=1, unit="archive", phase="fetch_metadata")
    informal_inputs = {}
    formal_digests = defaultdict(dict)

    def collect(key, path, archive, member):
        if path == ("informal.jsonl",):
            lines = archive.extractfile(member).read().decode().splitlines()
            informal_inputs[key] = [json.loads(line) for line in lines]
        elif path[0] == "formal":
            relative = PurePosixPath(*path)
            formal_digests[key][relative] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()

    with urlopen(ARCHIVE, timeout=25) as stream:
        projects, labels, _ = read_metadata(stream, collect)
    report.step(1)
    report.phase("verify_payloads", total=len(labels), unit="cases")

    groups = defaultdict(list)
    unmatched = []
    for count, (key, label) in enumerate(sorted(labels.items()), start=1):
        project = projects[key]
        digest = native_input_digest(project, informal_inputs[key], formal_digests[key])
        if not (digest == project["input_sha256"] == label["input_sha256"]):
            unmatched.append(label["task_id"])
        groups[digest].append({"id": label["task_id"], "label": label["label"]})
        report.step(count)

    duplicates = {digest: records for digest, records in sorted(groups.items()) if len(records) > 1}
    conflicts = sum(len({row["label"] for row in records}) > 1 for records in duplicates.values())
    result = {
        "revision": REVISION,
        "cases": len(labels),
        "formal_files_hashed": sum(len(files) for files in formal_digests.values()),
        "unique_native_digests": len(groups),
        "duplicate_hash_groups": duplicates,
        "conflicting_duplicate_groups": conflicts,
        "unmatched_case_count": len(unmatched),
        "unmatched_examples": unmatched[:20],
    }
    print("LEANREVIEWBENCH_PAYLOAD_AUDIT " + json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
    report.step(len(labels), payloads_matched=len(labels) - len(unmatched), duplicate_groups=len(duplicates), conflicting_groups=conflicts)


if __name__ == "__main__":
    main()
