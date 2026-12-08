"""Reconstruct certified Lean witness sources from a retained run log and pinned paper bytes."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
from urllib.parse import quote
from urllib.request import urlopen

from stratum_b_lean_batch_merge import merge
from stratum_b_lean_witness_pilot import PAPERS_SHA, ROSTER_SHA, benign_mutation, bind_witness, extract_tasks, mutation, sha256

RECEIPT_MARKER = "LEAN_WITNESS_RECEIPT "
SUMMARY_MARKER = "STRATUM_B_LEAN_WITNESS_SUMMARY "


class MissingManifestChunks(ValueError):
    """The manifest is incomplete, with no inconsistency among surviving chunks."""


def verified_manifest(log, *, summary_marker=SUMMARY_MARKER):
    lines = log.decode("utf-8").splitlines()

    def records(prefix):
        return [json.loads(line.removeprefix(prefix)) for line in lines if line.startswith(prefix)]

    summary, = records(summary_marker)
    chunks = sorted(records("PAPERLIB_MANIFEST_CHUNK "), key=lambda row: row["part"])
    if not chunks:
        raise MissingManifestChunks("No compressed manifest chunks survived")
    total = chunks[0]["total"]
    parts = {c["part"] for c in chunks}
    if len(parts) != len(chunks) or any(c["total"] != total or not 1 <= c["part"] <= total for c in chunks):
        raise ValueError("Inconsistent or duplicate compressed manifest chunks")
    if len(chunks) != total:
        raise MissingManifestChunks("Some compressed manifest chunks are missing")
    manifest_bytes = gzip.decompress(base64.b64decode("".join(c["gzip_base64"] for c in chunks), validate=True))
    if hashlib.sha256(manifest_bytes).hexdigest() != summary["manifest_sha256"]:
        raise ValueError("Manifest digest differs from the run summary")
    manifest = json.loads(manifest_bytes)
    if manifest["rows"] != records(RECEIPT_MARKER) or any(
        summary.get(name) != value for name, value in manifest["counts"].items()
    ):
        raise ValueError("Manifest differs from the per-paper receipts or run summary")
    if manifest["counts"]["attempted_papers"] != len(manifest["rows"]):
        raise ValueError("Run count differs from logged attempts")
    return manifest, summary["manifest_sha256"]


def recover_partial_manifest(log):
    """Recover per-paper records when the final manifest was not retained in full."""
    complete = log if log.endswith(b"\n") else log.rpartition(b"\n")[0]
    lines = complete.decode("utf-8").splitlines()
    summaries = [json.loads(line.removeprefix(SUMMARY_MARKER)) for line in lines if line.startswith(SUMMARY_MARKER)]
    if summaries:
        summary, = summaries
        try:
            return verified_manifest(complete)
        except MissingManifestChunks:
            pass
    rows = [json.loads(line.removeprefix(RECEIPT_MARKER)) for line in lines if line.startswith(RECEIPT_MARKER)]
    if not rows or len({row["source_group_id"] for row in rows}) != len(rows):
        raise ValueError("Expected complete receipts for distinct papers in the partial log")
    counts = {
        "attempted_papers": len(rows),
        "certified_witnesses": sum(row["status"] == "certified" for row in rows),
    }
    if summaries and any(summary.get(name) != value for name, value in counts.items()):
        raise ValueError("Surviving paper receipts disagree with the run summary")
    return {"partial_log": True, "roster_sha256": ROSTER_SHA, "counts": counts, "rows": rows}, None


def verify_source(row, source_root, *, render=None):
    path = PurePosixPath(row["file"])
    paper_id = PurePosixPath(row["source_group_id"])
    if path.is_absolute() or ".." in path.parts or path.suffix != ".lean" or not path.is_relative_to(paper_id):
        raise ValueError(f"Source file is outside its declared paper: {path}")
    if source_root is None:
        url = f"https://raw.githubusercontent.com/google-deepmind/formal-papers-2026/{PAPERS_SHA}/{quote(path.as_posix())}"
        with urlopen(url, timeout=30) as response:
            source_bytes = response.read()
    else:
        source_bytes = (source_root / path).read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != row["source_file_sha256"]:
        raise ValueError(f"Pinned source bytes differ for {path}")
    with tempfile.TemporaryDirectory(prefix="lean-witness-digest-") as tmp:
        root = Path(tmp)
        source_file = root / path
        source_file.parent.mkdir(parents=True)
        source_file.write_bytes(source_bytes)
        task, = (
            task for task in extract_tasks(root / paper_id, root)
            if task["name"] == row["reference"] and task["span"] == row["source_span"]
        )
        if render is None:
            render = benign_mutation if row["mutation_class"] == "scope_equivalent" else mutation
        rebuilt, candidate, evidence = render(source_file.read_text(encoding="utf-8"), task)
    compiled_sha = sha256(rebuilt)
    if "witness_template_sha256" in row:
        evidence["witness_sha256"] = bind_witness(
            evidence["candidate_sha256"], compiled_sha, evidence["witness_template_sha256"],
        )
    else:
        evidence["witness_sha256"] = evidence.pop("witness_template_sha256")
    if compiled_sha != row["compiled_source_sha256"] or candidate != row["candidate_statement"] or any(
        row.get(key) != value for key, value in evidence.items() if key != "reference_type_sha256" or key in row
    ):
        raise ValueError(f"Reconstructed Lean input or evidence digest differs for {path}")
    return row["source_group_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--source-root", type=Path, help="Read pinned files from this checkout instead of GitHub")
    parser.add_argument("--allow-partial", action="store_true", help="Recover intact receipts from an interrupted log or missing manifest chunks")
    parser.add_argument("--output-manifest", type=Path, help="Save the verified manifest for batch merging")
    parser.add_argument("--benign", action="store_true", help="Verify receipts from the frozen benign roster")
    args = parser.parse_args()
    raw_log = args.log.read_bytes()
    read_manifest = recover_partial_manifest if args.allow_partial else verified_manifest
    manifest, digest = read_manifest(raw_log)
    yield_counts, _, _ = merge([manifest], 1, benign=args.benign)
    certified = [row for row in manifest["rows"] if row["status"] == "certified"]
    with ThreadPoolExecutor(max_workers=8) as workers:
        verified = list(workers.map(lambda row: verify_source(row, args.source_root), certified))
    if args.output_manifest is not None:
        args.output_manifest.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "log_sha256": hashlib.sha256(raw_log).hexdigest(), "manifest_sha256": digest,
        "partial_log": bool(manifest.get("partial_log")),
        "counts": manifest["counts"], "distinct_certificates": yield_counts["distinct_rows"],
        "source_and_compiled_digest_verified": verified,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
