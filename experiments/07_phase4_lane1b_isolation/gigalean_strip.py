"""Strip every Stage 0 task paper from a GigaLean checkout before the env is built (#16827, #17038).

Record-level, fail-closed: `.jsonl.gz` shards are rewritten without any record whose JSON mentions a
denied paper id or path; plain text/JSON files that mention one are deleted (the env reads them only as
metadata); the FTS cache is removed so it is rebuilt from stripped shards. A rescan must then find 0
references anywhere in the tree, or `strip()` raises. Returns per-kind counts for the run log.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

from lane1b_denylist_env import Denylist

TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".toml", ".yaml", ".yml", ".csv", ".lean", ".py", ".html"}


def _record_denied(deny: Denylist, line: str) -> bool:
    return deny.text_denied(line) or any(deny.path_denied(p) for p in _paths(line))


def _paths(line: str) -> list[str]:
    try:
        rec = json.loads(line)
    except ValueError:
        return []
    return [str(v) for k, v in rec.items() if k in ("p", "path", "sample_path") and v] if isinstance(rec, dict) else []


class UnreadableInput(SystemExit):
    pass


def scan(root: Path, deny: Denylist, stats: dict[str, Any] | None = None) -> dict[str, int]:
    """Fail-closed: an unreadable shard or file is an error, never a silent skip (#17098)."""
    hits: dict[str, int] = {}
    stats = stats if stats is not None else {}
    stats.update(shards_read=0, files_read=0, unreadable=[])
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for f in files:
            p = Path(dirpath) / f
            try:
                if f.endswith(".gz"):
                    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                        n = sum(1 for line in fh if _record_denied(deny, line))
                    stats["shards_read"] += 1
                elif p.suffix in TEXT_SUFFIXES or not p.suffix:
                    n = int(deny.text_denied(p.read_text(encoding="utf-8", errors="replace")))
                    stats["files_read"] += 1
                else:
                    continue
            except (OSError, EOFError, UnicodeDecodeError, ValueError) as exc:
                stats["unreadable"].append(f"{p.relative_to(root)}: {type(exc).__name__}")
                continue
            if n or deny.path_denied(str(p.relative_to(root))):
                hits[str(p.relative_to(root))] = max(n, 1)
    return hits


def strip(root: Path | str, deny: Denylist) -> dict[str, Any]:
    root = Path(root)
    out = {"shards_rewritten": 0, "records_dropped": 0, "files_deleted": 0, "fts_cache_removed": False}
    pre: dict[str, Any] = {}
    hits = scan(root, deny, pre)
    if pre["unreadable"]:
        raise UnreadableInput(f"unreadable GigaLean inputs (strip refused): {pre['unreadable'][:5]}")
    out["pre_shards_read"], out["pre_files_read"] = pre["shards_read"], pre["files_read"]
    for rel, _ in sorted(hits.items()):
        p = root / rel
        if p.name.endswith(".jsonl.gz"):
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                lines = fh.readlines()
            kept = [ln for ln in lines if not _record_denied(deny, ln)]
            with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as fh:
                fh.writelines(kept)
            out["shards_rewritten"] += 1
            out["records_dropped"] += len(lines) - len(kept)
        else:
            p.unlink()
            out["files_deleted"] += 1
    db = root / ".cache" / "gigalean.db"
    if db.exists():
        db.unlink()
        out["fts_cache_removed"] = True
    blobs = root / ".cache" / "blobs"
    if blobs.exists():  # a warm blob cache could hold fetched gold; never reuse one
        raise SystemExit(f"refusing a pre-populated blob cache at {blobs}")
    post: dict[str, Any] = {}
    residual = scan(root, deny, post)
    if post["unreadable"]:
        raise UnreadableInput(f"unreadable GigaLean inputs after strip: {post['unreadable'][:5]}")
    out["post_shards_read"], out["post_files_read"] = post["shards_read"], post["files_read"]
    if out["post_shards_read"] != out["pre_shards_read"]:
        raise SystemExit(f"shard count changed across strip: {out['pre_shards_read']} -> {out['post_shards_read']}")
    out["residual_refs"] = len(residual)
    if residual:
        raise SystemExit(f"GigaLean strip left {len(residual)} references: {sorted(residual)[:5]}")
    return out
