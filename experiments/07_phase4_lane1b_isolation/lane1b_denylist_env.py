"""Fail-closed GigaLean env for Lane 1B: no route may serve a Stage 0 task paper (#16827, #16832, #16961).

GigaLean@423f3d49 pins google-deepmind/formal-papers-2026 at 74af66e0 (the task SHA), and
`fetch_file` falls back to a pinned raw.githubusercontent.com fetch, so without this filter
every gold proof is one call away; `google-deepmind/formal-papers` (84k files) may also mirror them.

Policy, applied to every public route of GigaLeanRLMEnv (an explicit allowlist; nothing else,
and no attribute of the inner env, is reachable):
  1. Argument gate: (repo, path) is normalised (lower-case repo, posix-normpath, no `..`, no
     leading `/` or `./`) and refused if the path lies in one of the 48 task paper dirs, names a
     denied module, or mentions a task paper id in any spelling (2606.05977 / 2606_05977 / 2606-05977).
  2. Repo gate: fetch-type routes only serve repos present in the pinned repo map (no arbitrary
     GitHub fetch through the env's network fallback).
  3. Content gate: every result is serialised and scanned for the 48 paper ids; list results
     drop matching items, dict results (file text, decls, imports) raise PermissionError.
     This covers cache hits, dependency metadata (import lists, megatheorem deps), mirrors/forks
     with renamed paths, and search/paper/domain hits alike.
  4. Every served (repo, path) is logged to `accessed_pairs`, including VBM cache hits.
"""

from __future__ import annotations

import inspect
import json
import posixpath
import re
from typing import Any, Callable

ROUTES = ("search", "papers", "domain_slice", "fetch_file", "read_decls", "imports", "megatheorems",
          "repos", "repo_info", "stats", "domains", "prompt_summary")
FILE_ROUTES = ("fetch_file", "read_decls", "imports", "megatheorems")


def _norm_repo(repo: str) -> str:
    r = str(repo or "").strip().lower()
    return r[:-4] if r.endswith(".git") else r


def _norm_path(path: str) -> str:
    p = str(path or "").replace("\\", "/").strip()
    if any(seg == ".." for seg in p.split("/")):
        raise PermissionError(f"path traversal refused: {path!r}")
    p = posixpath.normpath("/" + p).lstrip("/")
    return "" if p == "." else p


class Denylist:
    def __init__(self, exclusions: dict[str, Any]):
        dirs = [d for v in exclusions["paper_dirs_by_split"].values() for d in v]
        self.paper_dirs = sorted({_norm_path(d).lower() for d in dirs})
        self.paths = {_norm_path(e["path"]).lower() for e in exclusions["entries"]}
        self.paths |= {_norm_path(p).lower() for p in exclusions.get("task_source_paths", [])}
        self.modules = {e["index_module"].lower() for e in exclusions["entries"] if e.get("index_module")}
        ids = sorted({d.rsplit("/", 1)[-1] for d in dirs})  # "2606.05977"
        self.ids = ids
        self.id_digits = {i.replace(".", "") for i in ids}
        # Fast path: one simple pattern for any yymm.nnnnn-shaped token in any spelling, then a set lookup.
        self.cand_re = re.compile(r"(?<!\d)(\d{4})[._\-/ ]?(\d{5})(?!\d)")
        # Every denied module and path embeds its paper id, so the id check covers them; assert it.
        missing = [m for m in self.modules | self.paths if not self._has_id(m)]
        if missing:
            raise SystemExit(f"denylist entries without a paper id: {missing[:3]}")

    def _has_id(self, s: str) -> bool:
        return any(a + b in self.id_digits for a, b in self.cand_re.findall(s))

    def path_denied(self, path: str) -> bool:
        p = _norm_path(path).lower()
        return (p in self.paths or any(p == d or p.startswith(d + "/") for d in self.paper_dirs)
                or self._has_id(p))

    def text_denied(self, value: Any) -> bool:
        s = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
        return self._has_id(s)


class DenylistGigaLeanEnv:
    """Only `ROUTES` are callable; `call(route, *args, **kwargs)` is the RPC entry point."""

    def __init__(self, inner: Any, denylist: Denylist, *, vbm_cache: Any = None):
        self._inner = inner
        self._deny = denylist
        self._vbm = vbm_cache
        self.accessed_pairs: set[tuple[str, str]] = set()
        self.counters = {"blocked_args": 0, "blocked_repo": 0, "blocked_content": 0,
                         "filtered_items": 0, "served": 0, "cache_hits": 0}
        self._pinned = {_norm_repo(r) for r in (getattr(inner, "_repo_map", lambda: {})() or {})}

    # -- gates --------------------------------------------------------------------------------
    def _bind(self, route: str, args: tuple, kwargs: dict) -> tuple[tuple, dict, tuple[str, str] | None]:
        """Bind the call once against the inner route's signature (#17136). Returns positional-only args,
        keyword extras and, for file routes, the normalised (repo, path) used by every later step."""
        fn = getattr(self._inner, route)
        try:
            sig = inspect.signature(fn)
            bound = sig.bind(*args, **kwargs)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{route}: {exc}") from None
        params = [p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        pos = tuple(bound.arguments[p.name] for p in params if p.name in bound.arguments)
        extra = {k: v for k, v in bound.arguments.items() if k not in {p.name for p in params}}
        for p in sig.parameters.values():  # flatten **kwargs-style parameters
            if p.kind is p.VAR_KEYWORD and p.name in extra:
                extra.update(extra.pop(p.name))
        pair = None
        if route in FILE_ROUTES:
            if len(pos) < 2:
                raise TypeError(f"{route}: needs (repo, path)")
            pair = (_norm_repo(pos[0]), _norm_path(pos[1]))
        return pos, extra, pair

    def _gate_args(self, route: str, pos: tuple, extra: dict, pair: tuple[str, str] | None) -> None:
        if self._deny.text_denied([list(pos), extra]):
            self.counters["blocked_args"] += 1
            raise PermissionError(f"{route}: argument names a Stage 0 task paper")
        if pair is not None:
            repo, path = pair
            if self._deny.path_denied(path):
                self.counters["blocked_args"] += 1
                raise PermissionError(f"{route}: path in a Stage 0 task paper dir")
            if self._pinned and repo not in self._pinned:
                self.counters["blocked_repo"] += 1
                raise PermissionError(f"{route}: repo not in the pinned GigaLean repo map")

    def _scrub(self, route: str, res: Any) -> Any:
        if isinstance(res, list):
            kept = [x for x in res if not self._deny.text_denied(x)]
            self.counters["filtered_items"] += len(res) - len(kept)
            return kept
        if self._deny.text_denied(res):
            self.counters["blocked_content"] += 1
            raise PermissionError(f"{route}: result references a Stage 0 task paper")
        return res

    def _log(self, pair: tuple[str, str] | None, res: Any) -> None:
        self.last_pairs = set()  # what this call served; callers holding a lock can attribute it to a task
        items = res if isinstance(res, list) else [res]
        for it in items:
            if isinstance(it, dict) and it.get("repo") and it.get("path"):
                self.last_pairs.add((_norm_repo(it["repo"]), _norm_path(it["path"])))
        if pair is not None:  # the bound request itself, however it was spelled
            self.last_pairs.add(pair)
        self.accessed_pairs |= self.last_pairs

    # -- RPC -----------------------------------------------------------------------------------
    def call(self, route: str, *args: Any, **kwargs: Any) -> Any:
        if route not in ROUTES:
            raise PermissionError(f"route {route!r} not exposed")
        pos, extra, pair = self._bind(route, args, kwargs)
        self._gate_args(route, pos, extra, pair)
        # only blocks read from the pinned file are verified blocks: caller-supplied `text=` is never cached (#17160)
        cacheable = (self._vbm is not None and route in ("read_decls", "imports") and pair is not None
                     and extra.get("text") is None)
        key = f"{route}:{json.dumps([list(pair or ()), list(pos[2:]), extra], sort_keys=True, default=str)}"
        cached = self._vbm.lookup(key) if cacheable else None
        if cached is not None:
            self.counters["cache_hits"] += 1
            res = cached
        else:
            res = getattr(self._inner, route)(*pos, **extra)
        res = self._scrub(route, res)  # cache hits are scrubbed too
        if cacheable and cached is None and isinstance(res, dict):
            sha = res.get("head_sha")
            if not sha and hasattr(self._inner, "repo_info"):  # imports() omits head_sha; use the pinned repo SHA
                sha = (self._inner.repo_info(pair[0]) or {}).get("head_sha")
            self._vbm.admit(key=key, payload=res, source_repo=pair[0], source_path=pair[1],
                            pinned_sha=str(sha or "HEAD"))
        self._log(pair, res)
        self.counters["served"] += 1
        return res

    def disjointness_audit(self) -> dict[str, Any]:
        overlap = sorted(f"{r}:{p}" for r, p in self.accessed_pairs if self._deny.path_denied(p)
                         or self._deny.text_denied(p))
        return {"accessed_files": len(self.accessed_pairs), "holdout_overlap": len(overlap),
                "overlap_examples": overlap[:5], "denied_paper_dirs": len(self._deny.paper_dirs),
                "denied_paths": len(self._deny.paths), **self.counters}


def make_proxy(call: Callable[..., Any]) -> Any:
    """REPL-side `env`: a plain object whose methods forward to `call(route, ...)` over RPC."""
    class EnvProxy:
        __slots__ = ()

    for r in ROUTES:
        setattr(EnvProxy, r, staticmethod(lambda *a, _r=r, **k: call(_r, *a, **k)))
    return EnvProxy()
