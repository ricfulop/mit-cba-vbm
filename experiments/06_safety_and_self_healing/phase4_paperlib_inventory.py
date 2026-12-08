"""Inventory source candidates for a pinned PaperLib kernel dependency audit."""

import base64
import gzip
import hashlib
import json
import re
import tarfile
from urllib.request import urlopen

import orx_run

GIGALEAN_SHA = "423f3d4973f31aac82f408780025cd1cc148026a"
PAPERLIB_SHA = "e40841e338ca701766205118b02a9f4339ceef94"
ARCHIVE = f"https://codeload.github.com/google-deepmind/formal-papers/tar.gz/{PAPERLIB_SHA}"
SHARD_ROOT = f"https://raw.githubusercontent.com/ricfulop/mit-cba-gigalean/{GIGALEAN_SHA}/index/repos"
ARCHIVE_ROOT = f"formal-papers-{PAPERLIB_SHA}/"
SHARD_COUNT = 4
EXPECTED_PATHS = 84_018
LOG_CHUNK_SIZE = 12_000

TRIVIA = re.compile(r'/\-|--[^\n]*|"(?:[^"\\]|\\.)*"')
BLOCK_DELIMITER = re.compile(r"/\-|-/")


def mask_trivia(source):
    """Preserve source line positions while masking strings and Lean comments."""
    pieces = []
    cursor = 0
    while token := TRIVIA.search(source, cursor):
        end = token.end()
        if token.group() == "/-":
            depth = 1
            while depth:
                delimiter = BLOCK_DELIMITER.search(source, end)
                if delimiter is None:
                    raise ValueError("Unterminated block comment")
                depth += 1 if delimiter.group() == "/-" else -1
                end = delimiter.end()
        pieces.append(source[cursor:token.start()])
        pieces.append(re.sub(r"[^\n]", " ", source[token.start():end]))
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


ROOT_COMMAND = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)?(?:public\s+)?megatheorem\s+([^\s({:\[]+)",
    re.MULTILINE,
)
ATTRIBUTES = re.compile(r"(?:@|\battribute\s+)\[([^\]]*)\]")
COROLLARY = re.compile(r"\bmegatheorem_corollary\b")


def candidates(source):
    if "megatheorem" not in source:
        return [], []
    code = mask_trivia(source)
    roots = [
        [code.count("\n", 0, match.start(1)) + 1, match.group(1)]
        for match in ROOT_COMMAND.finditer(code)
    ]
    corollaries = []
    for group in ATTRIBUTES.finditer(code):
        for match in COROLLARY.finditer(group.group(1)):
            corollaries.append(code.count("\n", 0, group.start(1) + match.start()) + 1)
    return roots, corollaries


def paperlib_source(path):
    return path.startswith("PaperLib/") and path.endswith(".lean")


def indexed_paths(progress):
    paths = set()
    for part in range(1, SHARD_COUNT + 1):
        url = f"{SHARD_ROOT}/google-deepmind__formal-papers__part{part:02d}.jsonl.gz"
        with urlopen(url, timeout=90) as response, gzip.open(response, "rt", encoding="utf-8") as shard:
            for line in shard:
                path = json.loads(line)["p"]
                if paperlib_source(path):
                    if path in paths:
                        raise ValueError(f"Duplicate PaperLib index path: {path}")
                    paths.add(path)
        progress.step(part, indexed_paths=len(paths))
    if len(paths) != EXPECTED_PATHS:
        raise ValueError(f"Pinned PaperLib shard count changed: {len(paths)}")
    return paths


def scan_archive(progress):
    paths = set()
    records = {}
    with urlopen(ARCHIVE, timeout=90) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
        for entry in archive:
            if not entry.isfile() or not entry.name.startswith(ARCHIVE_ROOT):
                continue
            path = entry.name.removeprefix(ARCHIVE_ROOT)
            if not paperlib_source(path):
                continue
            if path in paths:
                raise ValueError(f"Duplicate archive path: {path}")
            try:
                roots, corollaries = candidates(archive.extractfile(entry).read().decode("utf-8"))
            except (ValueError, UnicodeError) as error:
                raise ValueError(f"Could not scan {path}: {error}") from error
            paths.add(path)
            if roots or corollaries:
                records[path] = [roots, corollaries]
            if len(paths) % 1000 == 0:
                progress.step(len(paths), candidate_files=len(records))
    return paths, records


def emit_manifest(manifest, *, chunk_size=LOG_CHUNK_SIZE):
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    payload = base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")
    total = (len(payload) + chunk_size - 1) // chunk_size
    for offset in range(0, len(payload), chunk_size):
        print("PAPERLIB_MANIFEST_CHUNK " + json.dumps({
            "part": offset // chunk_size + 1,
            "total": total,
            "gzip_base64": payload[offset:offset + chunk_size],
        }), flush=True)
    return hashlib.sha256(raw).hexdigest()


def main():
    orx_run.plan([
        {"phase": "load_pinned_index", "of": SHARD_COUNT, "unit": "shards"},
        {"phase": "scan_pinned_archive", "of": EXPECTED_PATHS, "unit": "files"},
        {"phase": "check_coverage_and_export", "of": 1, "unit": "manifest"},
    ])
    progress = orx_run.progress(total=SHARD_COUNT, unit="shards", phase="load_pinned_index")
    expected = indexed_paths(progress)
    progress.phase("scan_pinned_archive", total=EXPECTED_PATHS, unit="files")
    scanned, records = scan_archive(progress)
    progress.step(len(scanned), candidate_files=len(records))
    progress.phase("check_coverage_and_export", total=1, unit="manifest")
    missing, extra = sorted(expected - scanned), sorted(scanned - expected)
    summary = {
        "indexed_paths": len(expected),
        "scanned_paths": len(scanned),
        "missing_paths": len(missing),
        "extra_paths": len(extra),
        "megatheorem_files": sum(bool(roots) for roots, _ in records.values()),
        "megatheorem_commands": sum(len(roots) for roots, _ in records.values()),
        "corollary_files": sum(bool(tags) for _, tags in records.values()),
        "corollary_attribute_mentions": sum(len(tags) for _, tags in records.values()),
        "lean_kernel_checks": 0,
    }
    manifest = {
        "paperlib_commit": PAPERLIB_SHA,
        "gigalean_commit": GIGALEAN_SHA,
        "scope": "source_candidate_locations",
        "record_shape": ["command_candidates_line_and_token", "corollary_attribute_lines"],
        "counts": summary,
        "missing_paths": missing,
        "extra_paths": extra,
        "files": records,
    }
    sha256 = emit_manifest(manifest)
    print("PAPERLIB_INVENTORY_SUMMARY " + json.dumps({**summary, "manifest_sha256": sha256}), flush=True)
    progress.step(1, **summary)
    progress.flush()
    if missing or extra:
        raise RuntimeError("Pinned source archive and GigaLean shard path sets differ")


if __name__ == "__main__":
    main()
