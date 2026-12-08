"""Inventory native bindings and context sizes before building a blinded export."""

from collections import Counter, defaultdict
import json
from urllib.request import urlopen

import orx_run
from phase4_leanreviewbench_audit import ARCHIVE, REVISION, read_metadata


LIMITS_KIB = (16, 64, 256)


def binding_info(project, informal, lean_files):
    """Return the records explicitly bound by every target or an empty mapping."""
    targets = project["targets"]
    if not targets:
        return {}
    records = {item["id"]: item for item in informal}
    if len(records) != len(informal):
        return {}
    selected = {}
    for root in targets:
        record_id = root.get("informal_id")
        record = records.get(record_id)
        if record is None or not (record.get("text") or "").strip() or root["file"] not in lean_files:
            return {}
        if not any((item.get("file"), item.get("declaration")) == (root["file"], root["declaration"])
                   for item in record.get("targets", [])):
            return {}
        selected[record_id] = record
    return selected


def main():
    orx_run.plan([
        {"phase": "fetch_metadata", "of": 1, "unit": "archive"},
        {"phase": "export_inventory", "of": 197, "unit": "cases"},
    ])
    report = orx_run.progress(total=1, unit="archive", phase="fetch_metadata")
    items = {}
    files = defaultdict(dict)

    def collect(key, path, archive, member):
        if path == ("informal.jsonl",):
            items[key] = [json.loads(line) for line in archive.extractfile(member) if line.strip()]
        elif path[0] == "formal":
            files[key]["/".join(path)] = member.size

    with urlopen(ARCHIVE, timeout=25) as stream:
        projects, labels, _ = read_metadata(stream, collect)
    report.step(1)
    report.phase("export_inventory", total=len(labels), unit="cases")

    counts = Counter()
    origins = Counter()
    sized = []
    deduped = set()
    bands = {limit: Counter() for limit in LIMITS_KIB}
    for index, (key, label) in enumerate(sorted(labels.items()), start=1):
        project = projects[key]
        lean_files = {path: size for path, size in files[key].items() if path.endswith(".lean")}
        payload = binding_info(project, items.get(key, []), lean_files)
        if payload:
            counts["reciprocally_bound_cases"] += 1
            counts["cases_with_scope_note"] += any((record.get("scope") or "").strip() for record in payload.values())
            counts["cases_missing_source_url_or_hash"] += any(
                not (source.get("url") and source.get("sha256"))
                for source in (record.get("source") or {} for record in payload.values())
            )
            counts["cases_with_nonlean_resources"] += len(lean_files) != len(files[key])
            origins.update(str(record.get("origin", "missing")) for record in payload.values())
            payload_bytes = sum(lean_files.values()) + sum(len(record["text"].encode()) for record in payload.values())
            sized.append((payload_bytes, label["task_id"]))
            if label["input_sha256"] not in deduped:
                deduped.add(label["input_sha256"])
                for limit in LIMITS_KIB:
                    if payload_bytes <= limit * 1024:
                        bands[limit][label["label"]] += 1
        report.step(index)

    result = {
        "revision": REVISION, "native_cases": len(labels), "bound_unique_digests": len(deduped),
        "binding_counts": dict(counts), "selected_informal_origins": origins,
        "deduplicated_bound_cases_within_raw_kib": bands,
        "largest_bound_raw_payloads": [dict(bytes=size, id=case) for size, case in sorted(sized, reverse=True)[:5]],
        "scope": "Source text and formal Lean byte inventory before comment or proof filtering. No prompt export or provider calls.",
    }
    print("LEANREVIEWBENCH_EXPORT_PROBE " + json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
    report.step(len(labels), bound_cases=counts["reciprocally_bound_cases"], bound_unique_digests=len(deduped),
                scoped_cases=counts["cases_with_scope_note"], within_64_kib=bands[64].total())


if __name__ == "__main__":
    main()
