"""Held-out denylist for the retrieval tools: a held-out paper never reaches the model.

Input: boop's compact artifact, subcall_denylist_source_only.json (run a64da902). It lists the source paths of
the holdout papers that appear in the GigaLean shard, the holdout paper directories, and the pinned SHAs.
load() checks the entries' hash, the count, and that every entry lies under a holdout directory.

A path is held out when, once canonicalized, it is one of the listed files or lies under a holdout paper
directory. The directory rule also covers the generated .lake paths that the compact list leaves out.
Matching ignores the repo string, so another name for the same formal-papers tree is still refused. It also
ignores case and Unicode form, because the mirror may sit on a case-insensitive filesystem.

Module names (the imports route) come from the same entries. A name is held out when a held-out paper token
(arxiv_<id> or arxiv.<id>) sits at a dot boundary in it, or when its first component is a held-out file stem.
The stem rule is fail-closed for bare names, which cannot be attributed to a paper. It can drop a visible module
with the same bare name; the 4C export has none.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any


class PathRefused(ValueError):
    """A tool path that may not be read. Its message never says whether a path is held out."""


class OutputRefused(ValueError):
    """A tool output that cannot be filtered safely, so it is not returned."""


def canonical(path: str) -> str:
    """Forward slashes, no leading slash, no `.` or doubled slashes, NFC. Case is kept, so the env reads the same file."""
    text = unicodedata.normalize("NFC", str(path).replace("\\", "/")).lstrip("/")
    out = posixpath.normpath(text) if text else ""
    return "" if out == "." else out


def _key(path: str) -> str:
    return canonical(path).casefold()


class Denylist:
    def __init__(self, paths: Iterable[str], papers: Iterable[str]) -> None:
        keys = [_key(p) for p in paths]
        self._files = frozenset(keys)
        self._dirs = tuple(sorted({_key(p) for p in papers}))
        if not self._dirs or "" in self._dirs:
            raise ValueError("a denylist needs holdout paper directories, none of them empty")
        # Module-name rules, derived from the same entries. Lean writes a paper's modules with the token arxiv_<id>,
        # and GigaLean's index writes the token arxiv.<id>. A held-out file stem is a bare name with no provenance.
        tokens: set[str] = set()
        for d in self._dirs:
            m = re.fullmatch(r"arxiv/(\d{4}\.\d{5})", d)
            if m is None:
                raise ValueError(f"holdout directory {d!r} is not an arXiv id directory")
            arx = m.group(1)
            tokens.add(f".arxiv_{arx.replace('.', '_')}.")
            tokens.add(f".arxiv.{arx}.")
        self._tokens = tuple(sorted(tokens))
        stems = {posixpath.basename(k)[: -len(".lean")] for k in keys if k.endswith(".lean")}
        self._stems = frozenset(s for s in stems if s)

    @classmethod
    def load(cls, artifact: str | Path) -> "Denylist":
        doc = json.loads(Path(artifact).read_text(encoding="utf-8"))
        entries, papers = doc["entries"], list(doc["holdout_papers"])
        canonical_entries = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(canonical_entries).hexdigest() != doc["entries_sha256"]:
            raise ValueError("entries do not match entries_sha256")
        if len(entries) != doc["indexed_entries"]:
            raise ValueError(f"{len(entries)} entries, but the artifact says {doc['indexed_entries']}")
        dirs = [_key(p) for p in papers]
        outside = [e["path"] for e in entries if not any(_key(e["path"]).startswith(d + "/") for d in dirs)]
        if outside:
            raise ValueError(f"{len(outside)} entries lie outside the holdout papers, e.g. {outside[0]!r}")
        return cls([e["path"] for e in entries], papers)

    @property
    def size(self) -> int:
        return len(self._files)

    def blocks(self, path: str) -> bool:
        key = _key(path)
        return key in self._files or any(key == d or key.startswith(d + "/") for d in self._dirs)

    def checked_path(self, path: str) -> str:
        """The canonical path a tool may read. Raises PathRefused for an empty path, an escape, or a held-out path."""
        clean = canonical(path)
        if not clean:
            raise PathRefused("no path given")
        if clean == ".." or clean.startswith("../"):
            raise PathRefused("path leaves the repository")
        if self.blocks(clean):
            raise PathRefused("path not available")
        return clean

    def filter_hits(self, hits: Iterable[Any]) -> list[dict[str, Any]]:
        """Drop each hit whose path is held out. A hit with no string path is dropped too: it cannot be attributed."""
        kept: list[dict[str, Any]] = []
        for hit in hits:
            path = hit.get("path") if isinstance(hit, dict) else None
            if isinstance(path, str) and not self.blocks(path):
                kept.append(hit)
        return kept

    def module_blocked(self, name: Any) -> bool:
        """True when a Lean module name carries a held-out paper token or starts with a held-out file stem.

        A name that is not text, or is blank, is blocked: it cannot be shown to be visible.
        """
        if not isinstance(name, str) or not name.strip():
            return True
        key = unicodedata.normalize("NFC", name).strip().casefold()
        if key.split(".", 1)[0] in self._stems:
            return True
        dotted = f".{key}."
        return any(token in dotted for token in self._tokens)

    def filter_imports(self, out: Any) -> dict[str, Any]:
        """Drop each import whose module is held out, then recount. An output of another shape is refused, not passed on."""
        if not isinstance(out, dict) or not isinstance(out.get("imports"), list):
            raise OutputRefused("imports output has an unexpected shape")
        kept = [e for e in out["imports"] if isinstance(e, dict) and not self.module_blocked(e.get("module"))]
        return {**out, "imports": kept, "import_count": len(kept)}
