"""Count review labels, source groups, and export readiness at a pinned revision."""

import json
import tarfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath
from urllib.request import urlopen

import orx_run


REVISION = "2252bc0a09f8b52ce0e0cc5a639e0e7f4405fcc2"
ARCHIVE = f"https://codeload.github.com/MechMath/LeanReviewBench/tar.gz/{REVISION}"


def read_metadata(stream, on_project_file=None):
    projects, labels, validation = {}, {}, None
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            path = PurePosixPath(member.name).parts[1:]
            if len(path) == 5 and path[0] == "datasets" and path[2] == "projects" and path[-1] == "project.json":
                projects[path[1], path[3]] = json.load(archive.extractfile(member))
            elif on_project_file and len(path) >= 5 and path[0] == "datasets" and path[2] == "projects":
                on_project_file((path[1], path[3]), path[4:], archive, member)
            elif len(path) == 3 and path[:2] == ("metadata", "labels") and path[-1].endswith(".jsonl"):
                for line in archive.extractfile(member):
                    if line.strip():
                        label = json.loads(line)
                        key = label["dataset"], label["project_id"]
                        if key in labels:
                            raise ValueError(f"Duplicate curator label {key!r}")
                        labels[key] = label
            elif path == ("metadata", "validation.json"):
                validation = json.load(archive.extractfile(member))
    if validation is None or not labels:
        raise ValueError("No labels or context-validation table in pinned archive")
    return projects, labels, validation


def main():
    orx_run.plan(["fetch_metadata", {"phase": "audit_labels", "of": 197, "unit": "cases"}])
    report = orx_run.progress(phase="fetch_metadata")
    with urlopen(ARCHIVE, timeout=25) as stream:
        projects, labels, validation = read_metadata(stream)
    report.phase("audit_labels", total=len(labels), unit="cases")
    recorded_contexts = {
        (row["dataset"], row["project_id"]): row for row in validation["records"]
    }
    groups = defaultdict(Counter)
    sources = defaultdict(Counter)
    counts = Counter()
    unbound = []
    for step, (key, label) in enumerate(sorted(labels.items()), start=1):
        project = projects[key]
        verdict = label["label"]
        group_id = project.get("group_id") or key[1]
        groups[key[0], group_id][verdict] += 1
        repository = project.get("source", {}).get("repository")
        sources[repository or f"unresolved:{key[0]}"][verdict] += 1
        counts[verdict] += 1
        counts["missing_repository"] += repository is None
        counts["human_reviewed"] += bool(label["human_adjudicated"] and label["review_status"] == "human_reviewed")
        counts["reference_ready"] += label["reference_ready"] is True
        counts["gold_label_present"] += label["gold_label"] is not None
        context = recorded_contexts.get(key, {})
        if context.get("input_sha256") == label["input_sha256"] and context.get("compilation") == "passed":
            counts["matching_compilation_record"] += 1
        else:
            unbound.append(key)
        report.step(step)

    summary = {
        "revision": REVISION,
        "metadata_counts": dict(counts),
        "case_count": len(labels),
        "unlabelled_project_count": len(projects.keys() - labels.keys()),
        "input_hash_count": len({label["input_sha256"] for label in labels.values()}),
        "target_groups": len(groups),
        "multi_version_target_groups": sum(group.total() > 1 for group in groups.values()),
        "misaligned_target_groups": sum(group["misaligned"] > 0 for group in groups.values()),
        "mixed_target_groups": sum(bool(group["misaligned"] and group["aligned"]) for group in groups.values()),
        "source_labels": dict(sorted(sources.items())),
        "unmatched_compilation_records": unbound,
    }
    print("LEANREVIEWBENCH_AUDIT " + json.dumps(summary, sort_keys=True, separators=(",", ":")), flush=True)
    report.step(
        len(labels),
        case_count=len(labels),
        curator_misaligned=counts["misaligned"],
        ready_references=counts["reference_ready"],
        misaligned_target_groups=summary["misaligned_target_groups"],
    )


if __name__ == "__main__":
    main()
