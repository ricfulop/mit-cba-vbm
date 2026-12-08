"""Lane 1B B200 generation run: one arm, 456 eval + 120 holdout Lean tasks, gold-free box (#16821, #17038).

Arms (config `arm`):
  rlm27b      a1zhang/RLM-27B, depth-1 RLM REPL, no retrieval env
  qwen38_vbm  Qwen/Qwen3.8-27B, depth-1 RLM REPL + stripped GigaLean env (`DenylistGigaLeanEnv`)
              + a pinned-SHA verified-block cache over read_decls/imports
Pipeline (each stage fails closed):
  1. setup      `repl` uid; pinned GigaLean@423f3d49 tarball; `gigalean_strip.strip()` (record-level, rescan = 0,
                unreadable shard = refusal); FTS index built from the stripped shards
  2. serve      vLLM BF16 on 127.0.0.1 (parent only; the worker has no TCP)
  3. lock_down  chmod 0700 the snapshot, /root, the HF cache and the GigaLean clone
  4. generate   per task, a fresh `SandboxedREPL` (repl uid -> seccomp AF_UNIX-only -> unix-socket RPC);
                the paired self-check must pass for every worker (`require_boundary=True`)
  5. emit       rows (answer + telemetry, no gold) as SHA-framed <=3.8 KB `LANE1B_GEN_CHUNK`s, plus the env
                audit and every served (repo, path) as `LANE1B_ACCESS_CHUNK`s for the live 0/N claim
There is no Lean toolchain and no formal-papers checkout here; scoring is a separate CPU LeanSide run.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import orx_run as orx  # noqa: E402
from gigalean_strip import strip  # noqa: E402
from lane1b_denylist_env import Denylist, DenylistGigaLeanEnv  # noqa: E402
from lane1b_lean_gen import emit_framed, gen_rows, rollout  # noqa: E402
from sandboxed_repl import SandboxedREPL, lock_down, production_launcher  # noqa: E402

GIGALEAN_REPO = "ricfulop/mit-cba-gigalean"
GIGALEAN_SHA = "423f3d4973f31aac82f408780025cd1cc148026a"
TASKS_FILE = os.path.join(HERE, "lane1b_tasks_gen.jsonl.gz")
TASKS_SHA256 = "b49dcf65f3885ecd14cecf6ce1c72e2d92761384a813416a096317c95b86f8eb"
ARMS = {
    # Checkpoints pinned to the HF main commit read on 2026-12-08 (#17136). Each arm is a full system (model,
    # retrieval access and prompt addendum change together), so the comparison estimates system vs system.
    "rlm27b": {"model": "a1zhang/RLM-27B", "revision": "f0b3b27db57c211234cb55ec512d87f45dabdc4c", "with_env": False},
    "qwen38_vbm": {"model": "Qwen/Qwen3.8-27B", "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "with_env": True},
}
DEFAULTS = {"arm": "qwen38_vbm", "splits": ["eval", "holdout"], "limit": 0, "workers": 16, "max_turns": 8,
            "root_max_tokens": 2048, "sub_max_tokens": 1024, "temperature": 0.0, "exec_timeout": 120,
            "max_model_len": 65536}
VLLM_PORT = 8000
SYSTEM_PROMPT_NOTE = "(verbatim MIT CSAIL RLM system prompt, arXiv:2611.28298 A.1)"


def load_config() -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    p = os.path.join(HERE, "lane1b_gen_config.json")
    if os.path.exists(p):
        cfg.update(json.load(open(p)))
    assert cfg["arm"] in ARMS, cfg["arm"]
    return cfg


# -- stage helpers -----------------------------------------------------------------------------------
def download_gigalean(dest: Path) -> Path:
    tar_path = Path(tempfile.mkdtemp()) / "gl.tar.gz"
    url = f"https://github.com/{GIGALEAN_REPO}/archive/{GIGALEAN_SHA}.tar.gz"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "vbm-lane1b"}), timeout=300) as r, \
            tar_path.open("wb") as fh:
        shutil.copyfileobj(r, fh)
    ext = Path(tempfile.mkdtemp())
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(ext, filter="data")
    shutil.move(str(next(p for p in ext.iterdir() if p.is_dir())), str(dest))
    tar_path.unlink()
    return dest


def start_vllm(model: str, max_len: int, revision: str) -> tuple[subprocess.Popen, float]:
    log = open(f"/tmp/vllm_{model.replace('/', '_')}.log", "w")
    cmd = ["vllm", "serve", model, "--revision", revision, "--tokenizer-revision", revision, "--dtype", "bfloat16", "--max-model-len", str(max_len),
           "--gpu-memory-utilization", "0.88", "--host", "127.0.0.1", "--port", str(VLLM_PORT),
           "--max-num-seqs", "64", "--language-model-only"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while time.perf_counter() - t0 < 1500:
        if proc.poll() is not None:
            raise RuntimeError("vLLM exited: " + open(log.name).read()[-2000:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{VLLM_PORT}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return proc, round(time.perf_counter() - t0, 1)
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise RuntimeError("vLLM not ready in 1500 s: " + open(log.name).read()[-2000:])


def make_chat(model: str, cfg: dict[str, Any]):
    def post(messages, max_tokens):
        body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": cfg["temperature"],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(f"http://127.0.0.1:{VLLM_PORT}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            raw = json.loads(r.read())
        u = raw.get("usage") or {}
        return {"text": raw["choices"][0]["message"].get("content") or "",
                "prompt_tokens": int(u.get("prompt_tokens", 0)), "completion_tokens": int(u.get("completion_tokens", 0)),
                "finish_reason": raw["choices"][0].get("finish_reason")}
    return post


class PinnedBlockCache:
    """VBM verified-block store for env lookups: admitted only with a pinned head SHA, keyed by route+args."""

    def __init__(self):
        self._d: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.admits = self.hits = 0

    def lookup(self, key):
        with self._lock:
            v = self._d.get(key)
            self.hits += v is not None
            return v

    def admit(self, key, payload, source_repo, source_path, pinned_sha):
        if not pinned_sha or pinned_sha == "HEAD":
            return
        with self._lock:
            self._d[key] = payload
            self.admits += 1


# -- main ------------------------------------------------------------------------------------------------
def main() -> None:
    cfg = load_config()
    arm = ARMS[cfg["arm"]]
    raw = gzip.open(TASKS_FILE, "rb").read()
    tasks_sha = hashlib.sha256(raw).hexdigest()
    if TASKS_SHA256 != "__FILLED_AT_COMMIT__" and tasks_sha != TASKS_SHA256:
        raise SystemExit(f"task file sha mismatch {tasks_sha}")
    tasks = [t for t in gen_rows([json.loads(x) for x in raw.decode().splitlines() if x.strip()])
             if t["split"] in cfg["splits"]]
    if cfg["limit"]:
        tasks = tasks[: cfg["limit"]]
    orx.plan([{"phase": "setup", "of": 3, "unit": "steps"}, {"phase": "serve", "of": 1, "unit": "server"},
              {"phase": "generate", "of": len(tasks), "unit": "tasks"}])
    print("LANE1B_CONFIG " + json.dumps({**cfg, **arm, "tasks": len(tasks), "tasks_sha256": tasks_sha,
                                          "gigalean_sha": GIGALEAN_SHA}, sort_keys=True), flush=True)

    with orx.progress(total=3, unit="steps", phase="setup", interval=0.0) as run:
        subprocess.run("id repl >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin repl", shell=True, check=True)
        exc = json.load(open(os.path.join(HERE, "lane1b_task_source_exclusions.json")))
        deny = Denylist(exc)
        env_call, env, cache = None, None, None
        gl_dir = Path("/tmp/gigalean")
        if arm["with_env"]:
            download_gigalean(gl_dir)
            run.step(1)
            s = strip(gl_dir, deny)
            print("LANE1B_STRIP " + json.dumps(s, sort_keys=True), flush=True)
            sys.path.insert(0, str(gl_dir))
            from gigalean.indexer import build_sqlite_fts
            from gigalean.rlm_env import GigaLeanRLMEnv
            build_sqlite_fts(gl_dir, gl_dir / ".cache" / "gigalean.db", force=True)
            cache = PinnedBlockCache()
            env = DenylistGigaLeanEnv(GigaLeanRLMEnv(gl_dir), deny, vbm_cache=cache)
            lock = threading.Lock()

            def env_call(route, *a, **k):  # serialise counters/accessed_pairs updates
                with lock:
                    return env.call(route, *a, **k)
            run.step(2, records_dropped=s["records_dropped"], residual_refs=s["residual_refs"])
        shared = tempfile.mkdtemp(prefix="isotools-")
        os.chmod(shared, 0o755)
        shutil.copy(os.path.join(HERE, "seccomp_netdeny.py"), os.path.join(shared, "seccomp_netdeny.py"))
        os.chmod(os.path.join(shared, "seccomp_netdeny.py"), 0o644)
        run.step(3)

    with orx.progress(total=1, unit="server", phase="serve", interval=0.0) as run:
        proc, ready_s = start_vllm(arm["model"], cfg["max_model_len"], arm["revision"])
        run.step(1, vllm_ready_s=ready_s)

    snapshot = os.path.dirname(os.path.dirname(HERE))
    locked = lock_down([snapshot, "/root", os.path.expanduser("~/.cache/huggingface"), str(gl_dir)])
    print("LANE1B_LOCKDOWN " + json.dumps({"locked": locked}), flush=True)
    chat = make_chat(arm["model"], cfg)

    def sub_handlers(counter: dict[str, int]):
        """Per-task sub-call handlers that account their own tokens and length stops (#17130)."""
        lock = threading.Lock()

        def sub_query(prompt, model=None, **_):
            r = chat([{"role": "user", "content": str(prompt)}], cfg["sub_max_tokens"])
            with lock:
                counter["sub_calls"] += 1
                counter["sub_in"] += r["prompt_tokens"]
                counter["sub_out"] += r["completion_tokens"]
                counter["sub_length_stops"] += int(r.get("finish_reason") == "length")
            return r["text"]

        def sub_batch(prompts, model=None, **_):
            with concurrent.futures.ThreadPoolExecutor(8) as ex:
                return list(ex.map(sub_query, prompts))
        return {"llm_query": sub_query, "llm_query_batched": sub_batch, "rlm_query": sub_query,
                "rlm_query_batched": sub_batch}

    from rlm_prompt import RLM_SYSTEM_PROMPT  # verbatim, shared with the Lane 1B parity arms

    def task_env_call(task_pairs: set, counter: dict[str, int]):
        """Per-task env RPC: the shared lock serialises env.call, so `last_pairs` is exactly this call's output."""
        if env_call is None:
            return None

        def f(route, *a, **k):
            with lock:
                try:
                    return env.call(route, *a, **k)
                except (PermissionError, TypeError):
                    raise  # policy refusals and bad calls are the model's to see
                except Exception:
                    counter["env_internal_errors"] += 1  # launcher/env faults must be visible in the record
                    raise
                finally:
                    task_pairs.update(getattr(env, "last_pairs", set()))  # mutate; `|=` would rebind locally
                    env.last_pairs = set()
        return f

    def make_factory(handlers, task_call):
        return lambda: SandboxedREPL(handlers=handlers, env_call=task_call, launcher=production_launcher(shared), worker_user="repl",
                             exec_timeout=cfg["exec_timeout"], canary_names=("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"),
                             probe_paths=(os.path.join(snapshot, "README.md"),))

    rows: list[dict[str, Any]] = []
    emitted_pairs: set = set()
    with orx.progress(total=len(tasks), unit="tasks", phase="generate", interval=0.0) as run:
        def one(t):
            counter = {"sub_calls": 0, "sub_in": 0, "sub_out": 0, "sub_length_stops": 0, "env_internal_errors": 0}
            task_pairs: set = set()
            try:
                r = rollout(t, chat=chat, repl_factory=make_factory(sub_handlers(counter), task_env_call(task_pairs, counter)),
                            system_prompt=RLM_SYSTEM_PROMPT, with_env=arm["with_env"], max_turns=cfg["max_turns"],
                            root_max_tokens=cfg["root_max_tokens"], require_boundary=True)
            except SystemExit:
                raise  # a failed boundary self-check stops the whole run
            except Exception as exc:  # noqa: BLE001 - one task's HTTP error/timeout must not lose the others
                r = {"task_id": t["task_id"], "split": t["split"], "answer": "", "submitted": False,
                     "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            return {**r, **counter, "accessed_pairs": sorted(map(list, task_pairs))}  # attributed to this task
        with concurrent.futures.ThreadPoolExecutor(cfg["workers"]) as ex:
            futs = [ex.submit(one, t) for t in tasks]
            for i, f in enumerate(concurrent.futures.as_completed(futs), 1):
                r = f.result()
                rows.append(r)
                # bounded per-task checkpoints: the row, and the (repo, path) pairs served since the last one
                emit_framed("LANE1B_ROW_CHUNK", r)
                if env is not None:
                    with lock:
                        new = sorted(map(list, env.accessed_pairs - emitted_pairs))
                        emitted_pairs |= env.accessed_pairs
                    if new:
                        # run-wide snapshot under concurrency: emission order only, not attribution
                        # (per-task attribution is the row's own `accessed_pairs`)
                        emit_framed("LANE1B_ACCESS_DELTA", {"scope": "run_wide", "emitted_after": r["task_id"],
                                                            "pairs": new})
                run.step(i, submitted=sum(x["submitted"] for x in rows), errors=sum("error" in x for x in rows),
                         turns=r.get("turns", 0))
    proc.terminate()

    meta = emit_framed("LANE1B_GEN_CHUNK", {"arm": cfg["arm"], "model": arm["model"], "tasks_sha256": tasks_sha,
                                            "rows": rows})
    audit = env.disjointness_audit() if env else {"env": "none"}
    if cache:
        audit.update(vbm_admits=cache.admits, vbm_hits=cache.hits)
    acc = emit_framed("LANE1B_ACCESS_CHUNK", sorted(map(list, env.accessed_pairs)) if env else [])
    tot = {k: sum(r.get(k, 0) for r in rows) for k in ("root_in", "root_out", "sub_calls", "sub_in", "sub_out",
                                                         "root_length_stops", "sub_length_stops", "env_internal_errors")}
    print("LANE1B_SUMMARY " + json.dumps({"rows": len(rows), "submitted": sum(r["submitted"] for r in rows),
                                           "errors": sum("error" in r for r in rows), "tokens": tot,
                                           "gen": meta, "access": acc, "audit": audit}, sort_keys=True), flush=True)
    if env and audit["holdout_overlap"]:
        raise SystemExit("served a denied (repo, path)")


if __name__ == "__main__":
    main()
