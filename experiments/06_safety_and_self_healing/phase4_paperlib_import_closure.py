"""Measure source import reachability and select a bounded PaperLib kernel-audit cohort."""

import hashlib
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import orx_run

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "05_live_api_and_lean_builds")]
from lean_mathlib_t0 import module_imports
from phase4_paperlib_inventory import (
    ARCHIVE,
    ARCHIVE_ROOT,
    EXPECTED_PATHS,
    GIGALEAN_SHA,
    PAPERLIB_SHA,
    SHARD_COUNT,
    emit_manifest,
    indexed_paths,
    paperlib_source,
)

MANIFEST_SHA = "bbc250f3c9848cef1515e7c3faf4ffe0d63dcaf3e73956dc15a343932f159bd7"
PROVIDER = "PaperLib.NumberTheory.Sieve.ShortIntervalPrimes"
CONSUMER = "PaperLib.NumberTheory.Analytic.BakerHarmanPintz"
COHORT_MAX = 12
PER_AREA_MAX = 2
CORE_PACKAGES = {"Lean", "Mathlib", "Init", "Std"}


def module_name(path):
    return path.removesuffix(".lean").replace("/", ".")


def load_candidates():
    payload = (HERE / "data" / "phase4_paperlib_source_candidates.json").read_bytes().rstrip(b"\n")
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
        raise RuntimeError("Candidate manifest failed the inventory payload SHA-256 check")
    manifest = json.loads(payload)
    if manifest["paperlib_commit"] != PAPERLIB_SHA or manifest["gigalean_commit"] != GIGALEAN_SHA:
        raise RuntimeError("Candidate manifest pins disagree with the import scan")
    providers = {module_name(path) for path, (roots, _) in manifest["files"].items() if roots}
    consumers = {
        module_name(path): len(tags) for path, (_, tags) in manifest["files"].items() if tags
    }
    return providers, consumers


def build_import_graph(progress):
    paths = set()
    graph = {}
    edges = 0
    with urlopen(ARCHIVE, timeout=90) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.startswith(ARCHIVE_ROOT):
                continue
            path = entry.name.removeprefix(ARCHIVE_ROOT)
            if not paperlib_source(path):
                continue
            module = module_name(path)
            if path in paths or module in graph:
                raise RuntimeError(f"Duplicate source path or module in archive: {path}")
            text = archive.extractfile(entry).read().decode("utf-8")
            graph[module] = tuple(sorted(sys.intern(item) for item in module_imports(text)))
            paths.add(path)
            edges += len(graph[module])
            if len(paths) % 1000 == 0:
                progress.step(len(paths), scanned_paths=len(paths), source_import_edges=edges)
    progress.step(len(paths), scanned_paths=len(paths), source_import_edges=edges)
    return paths, graph


def characterize(graph, providers, consumer, tag_mentions):
    reachable = set()
    unresolved = set()
    external = set()
    pending = [consumer]
    while pending:
        module = pending.pop()
        if module in reachable:
            continue
        reachable.add(module)
        for dep in graph[module]:
            if dep in graph:
                pending.append(dep)
            elif dep.startswith("PaperLib."):
                unresolved.add(dep)
            elif dep != "PaperLib":
                external.add(dep)
    return {
        "consumer": consumer,
        "area": consumer.split(".")[1],
        "corollary_tag_mentions": tag_mentions,
        "direct_providers": sorted(providers.intersection(graph[consumer]) - {consumer}),
        "reachable_providers": sorted(providers.intersection(reachable) - {consumer}),
        "local_modules": len(reachable),
        "external_modules": len(external),
        "external_packages": sorted({module.split(".")[0] for module in external}),
        "unresolved_paperlib_imports": sorted(unresolved),
    }


def rank_cohort(rows):
    eligible = [
        row for row in rows
        if row["reachable_providers"]
        and not row["unresolved_paperlib_imports"]
        and row["consumer"] != CONSUMER
    ]
    ordered = sorted(
        eligible,
        key=lambda row: (
            len(set(row["external_packages"]) - CORE_PACKAGES),
            not bool(row["direct_providers"]),
            row["local_modules"],
            row["external_modules"],
            row["consumer"],
        ),
    )
    selected = []
    per_area = Counter()
    for row in ordered:
        if per_area[row["area"]] == PER_AREA_MAX:
            continue
        selected.append(row["consumer"])
        per_area[row["area"]] += 1
        if len(selected) == COHORT_MAX:
            break
    return selected


def main():
    providers, consumers = load_candidates()
    orx_run.plan([
        {"phase": "load_pinned_index", "of": SHARD_COUNT, "unit": "shards"},
        {"phase": "parse_pinned_imports", "of": EXPECTED_PATHS, "unit": "files"},
        {"phase": "evaluate_consumer_closures", "of": len(consumers), "unit": "modules"},
    ])
    progress = orx_run.progress(total=SHARD_COUNT, unit="shards", phase="load_pinned_index")
    expected = indexed_paths(progress)
    progress.phase("parse_pinned_imports", total=EXPECTED_PATHS, unit="files")
    scanned, graph = build_import_graph(progress)
    if scanned != expected:
        raise RuntimeError(f"Pinned path coverage mismatch: missing={len(expected - scanned)} extra={len(scanned - expected)}")
    if PROVIDER not in graph[CONSUMER]:
        raise RuntimeError("Known Baker–Harman–Pintz source edge was not parsed")
    if not (providers | consumers.keys()).issubset(graph):
        raise RuntimeError("A provider or consumer from the pinned inventory was not scanned")

    progress.phase("evaluate_consumer_closures", total=len(consumers), unit="modules")
    rows = []
    for index, consumer in enumerate(sorted(consumers), 1):
        rows.append(characterize(graph, providers, consumer, consumers[consumer]))
        if index % 50 == 0:
            progress.step(index)
    cohort = rank_cohort(rows)
    metrics = {
        "consumer_candidates": len(consumers),
        "provider_candidates": len(providers),
        "consumer_with_direct_provider": sum(bool(row["direct_providers"]) for row in rows),
        "consumer_with_transitive_or_direct_provider": sum(bool(row["reachable_providers"]) for row in rows),
        "source_candidate_pairs": sum(len(row["reachable_providers"]) for row in rows),
        "consumer_with_unresolved_imports": sum(bool(row["unresolved_paperlib_imports"]) for row in rows),
        "cohort_size": len(cohort),
        "lean_kernel_checks": 0,
    }
    exports = {
        "paperlib_commit": PAPERLIB_SHA,
        "gigalean_commit": GIGALEAN_SHA,
        "candidate_payload_sha256": MANIFEST_SHA,
        "scope": "source_import_reachability",
        "counts": metrics,
        "kernel_audit_cohort": cohort,
        "consumers": rows,
    }
    payload_sha = emit_manifest(exports)
    print("PAPERLIB_IMPORT_CLOSURE_SUMMARY " + json.dumps({
        **metrics,
        "scanned_paths": len(scanned),
        "source_import_edges": sum(map(len, graph.values())),
        "cohort": cohort,
        "manifest_sha256": payload_sha,
    }), flush=True)
    progress.step(len(consumers), **metrics)
    progress.flush()


if __name__ == "__main__":
    main()
