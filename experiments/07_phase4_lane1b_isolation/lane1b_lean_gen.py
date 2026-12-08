"""Lane 1B Lean generation core: depth-1 RLM turn loop over the confined REPL (#16821, #16831, #16992).

Gold-free by construction:
  - each 4C row is reduced to GEN_FIELDS (task_id, split, prompt) before anything else sees it;
  - the model's code runs in `SandboxedREPL` (non-root uid + AF_UNIX-only seccomp, minimal env), and
    reaches GigaLean only through `DenylistGigaLeanEnv.call` over the unix-socket RPC;
  - the production self-check (paired, observed denials) must pass before the first task.
Output: one row per task (answer text + cost/turn telemetry + env audit), emitted as SHA-framed
gzip/base64 chunks of <= 3.8 KB (`LANE1B_GEN_CHUNK`) and written to a JSON artifact. Scoring
(LeanSide, formal-papers checkout) happens in a separate CPU run that never shares this box.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
import time
from typing import Any, Callable

from sandboxed_repl import SandboxedREPL

GEN_FIELDS = ("task_id", "split", "prompt")
CHUNK_BYTES = 3800
OUTPUT_CAP = 20_000
# The closing fence must sit alone at the start of a line: answers carry ```lean fences inside the code.
_REPL_RE = re.compile(r"```repl[ \t]*\n(.*?)\n```[ \t]*(?:\n|$)", re.DOTALL)
_PY_RE = re.compile(r"```python[ \t]*\n(.*?)\n```[ \t]*(?:\n|$)", re.DOTALL)

TASK_PROMPT = (
    "`context` holds a Lean 4 (Mathlib) file prefix that ends with one theorem statement whose proof is "
    "missing. Produce a complete tactic proof of that final theorem. Set answer['content'] to the proof "
    "inside one ```lean``` fence (tactic block only, no restated header) and answer['ready'] = True."
)
ENV_NOTE = (
    "`env` is a GigaLean retrieval environment over ~1.58M Lean 4 files: env.search(query, limit=25), "
    "env.papers(query), env.domain_slice(slug), env.fetch_file(repo, path), env.read_decls(repo, path), "
    "env.imports(repo, path), env.megatheorems(repo, path), env.repos(), env.repo_info(repo), env.stats(), "
    "env.domains(), env.prompt_summary(). Calls that touch evaluation sources raise PermissionError."
)


def gen_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reduce 4C rows to generation fields only; anything else never enters this process's task data."""
    out = []
    for r in rows:
        g = {k: r[k] for k in GEN_FIELDS}
        assert isinstance(g["prompt"], str) and g["split"] in ("eval", "holdout", "calibration"), g["task_id"]
        out.append(g)
    return out


def extract_code(text: str) -> str | None:
    m = _REPL_RE.search(text) or _PY_RE.search(text)
    return m.group(1) if m else None


def rollout(task: dict[str, Any], *, chat: Callable[..., dict[str, Any]], repl_factory: Callable[[], SandboxedREPL],
            system_prompt: str, with_env: bool, max_turns: int, root_max_tokens: int,
            require_boundary: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    repl = repl_factory()
    sc = repl.start()
    usage = {"root_in": 0, "root_out": 0, "turns": 0, "repl_errors": 0, "timeouts": 0, "root_length_stops": 0,
             "finish_reasons": []}
    try:
        if require_boundary and not sc["verdict"]["pass"]:
            raise SystemExit(f"REPL boundary self-check failed: {json.dumps(sc['verdict'])}")
        sys_prompt = system_prompt + ("\n\n" + ENV_NOTE if with_env else "")
        messages = [{"role": "system", "content": sys_prompt},
                    {"role": "user", "content": (f"Answer the following: {TASK_PROMPT}\nYour context is a str of "
                                                 f"{len(task['prompt'])} total characters.\n\nYou have not interacted "
                                                 f"with the REPL yet. Look at the context first.\nTurn 1/{max_turns}:")}]
        answer = {"content": "", "ready": False}
        first = True
        obs = ""
        for turn in range(1, max_turns + 1):
            usage["turns"] = turn
            res = chat(messages, max_tokens=root_max_tokens)
            usage["root_in"] += res.get("prompt_tokens", 0)
            usage["root_out"] += res.get("completion_tokens", 0)
            usage["finish_reasons"].append(res.get("finish_reason"))
            usage["root_length_stops"] += int(res.get("finish_reason") == "length")
            messages.append({"role": "assistant", "content": res["text"]})
            code = extract_code(res["text"])
            if code is None:
                obs = "No ```repl``` block found. Emit one ```repl``` block; set answer['ready'] = True when done."
                usage["repl_errors"] += 1
            else:
                out = repl.exec(code, {"context": task["prompt"]} if first else None)
                first = False
                if out.get("timeout") or out.get("worker_died"):
                    usage["timeouts"] += 1
                    obs = "REPL timed out or died; its state was lost."
                    repl.close()
                    repl = repl_factory()
                    sc2 = repl.start()
                    if require_boundary and not sc2["verdict"]["pass"]:
                        raise SystemExit("REPL boundary self-check failed on restart")
                    first = True
                else:
                    usage["repl_errors"] += int(bool(out.get("error")))
                    obs = (out.get("stdout") or "")[:OUTPUT_CAP] or "(no stdout)"
                    answer = out.get("answer") or answer
            if answer.get("ready"):
                break  # the terminal turn's stdout is never fed back; it is kept in `final_obs` (#17105)
            if turn < max_turns:
                messages.append({"role": "user", "content": f"REPL output:\n{obs}\n\nTurn {turn + 1}/{max_turns}:"})
    finally:
        rpc_calls = repl.rpc_calls
        repl.close()
    return {"task_id": task["task_id"], "split": task["split"], "answer": answer.get("content", ""),
            "submitted": bool(answer.get("ready")), "rpc_calls": rpc_calls, "final_obs": obs[-2000:],
            "self_check": sc["verdict"], "wall_s": round(time.perf_counter() - t0, 2), **usage}


def emit_framed(tag: str, payload: Any, emit: Callable[[str], None] = print) -> dict[str, Any]:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    sha = hashlib.sha256(raw).hexdigest()
    blob = base64.b64encode(gzip.compress(raw, mtime=0)).decode()
    parts = [blob[i:i + CHUNK_BYTES] for i in range(0, len(blob), CHUNK_BYTES)] or [""]
    for i, p in enumerate(parts, 1):
        emit(f"{tag} " + json.dumps({"part": i, "total": len(parts), "sha256": sha, "gzip_base64": p},
                                    separators=(",", ":")))
    return {"sha256": sha, "parts": len(parts), "raw_bytes": len(raw)}


def reassemble_all(lines: list[str], tag: str) -> list[Any]:
    """Every complete frame under `tag`, grouped by (tag, sha256) (#17148/#17152): per-task checkpoints all
    restart at part 1, so parts must never be keyed by number alone. An incomplete or corrupt frame raises."""
    groups: dict[str, dict[int, str]] = {}
    totals: dict[str, int] = {}
    order: list[str] = []
    for ln in lines:
        if ln.startswith(tag + " "):
            d = json.loads(ln[len(tag) + 1:])
            if d["sha256"] not in groups:
                groups[d["sha256"]], totals[d["sha256"]] = {}, d["total"]
                order.append(d["sha256"])
            groups[d["sha256"]][d["part"]] = d["gzip_base64"]
    out = []
    for sha in order:
        parts = groups[sha]
        if sorted(parts) != list(range(1, totals[sha] + 1)):
            raise ValueError(f"incomplete frame {sha[:12]}: parts {sorted(parts)} of {totals[sha]}")
        raw = gzip.decompress(base64.b64decode("".join(parts[i] for i in sorted(parts))))
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"sha mismatch for frame {sha[:12]}")
        out.append(json.loads(raw))
    return out


def recover_frames(lines: list[str], tag: str) -> dict[str, Any]:
    """Partial-log recovery (#17190): every complete, SHA-verified frame, plus an explicit record for each
    incomplete or corrupt frame instead of failing the whole tag. Use `reassemble_all` for completed runs."""
    seen: dict[str, dict[int, str]] = {}
    totals: dict[str, int] = {}
    order: list[str] = []
    for ln in lines:
        if ln.startswith(tag + " "):
            try:
                d = json.loads(ln[len(tag) + 1:])
            except ValueError:
                continue  # a torn final log line
            if d["sha256"] not in seen:
                seen[d["sha256"]], totals[d["sha256"]] = {}, d["total"]
                order.append(d["sha256"])
            seen[d["sha256"]][d["part"]] = d["gzip_base64"]
    frames, incomplete = [], []
    for sha in order:
        parts = seen[sha]
        try:
            if sorted(parts) != list(range(1, totals[sha] + 1)):
                raise ValueError("missing parts")
            raw = gzip.decompress(base64.b64decode("".join(parts[i] for i in sorted(parts))))
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("sha mismatch")
            frames.append(json.loads(raw))
        except (ValueError, OSError, EOFError) as exc:
            incomplete.append({"sha256": sha, "parts_seen": sorted(parts), "total": totals[sha], "reason": str(exc)})
    return {"frames": frames, "incomplete": incomplete}


def reassemble(lines: list[str], tag: str) -> Any:
    """Exactly one frame under `tag` (final summaries); use `reassemble_all` for per-task checkpoints."""
    frames = reassemble_all(lines, tag)
    if len(frames) != 1:
        raise ValueError(f"{tag}: expected 1 frame, found {len(frames)}")
    return frames[0]

