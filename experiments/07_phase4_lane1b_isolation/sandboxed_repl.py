"""Out-of-process RLM REPL for Lane 1B: the model's code runs in a confined worker (#16961, #16964, #16966).

Parent (holds the env, the model client, tokens, the checkout):
    repl = SandboxedREPL(handlers={"llm_query": f, "llm_query_batched": g}, env_call=denylist_env.call,
                         launcher=production_launcher(helper_dir))
    repl.start(); out = repl.exec(code, {"context": ctx}); repl.close()

Worker (`python3 -I sandboxed_repl.py --worker SOCK`), started through the launcher
  setpriv --reuid=repl --regid=repl --clear-groups -- python3 seccomp_netdeny.py python3 -I sandboxed_repl.py --worker SOCK
holds nothing but one unix socket. `llm_query*` and `env.<route>` are stubs that send an RPC frame;
the parent answers from `handlers` / `env_call` (DenylistGigaLeanEnv.call). The worker's environment
is a minimal allowlist (no tokens, no HF/Modal/AWS names), cwd is a private scratch dir, and before
the first exec it runs `boundary_self_check()`, whose policy denials must be *observed* (EACCES /
PermissionError) against a paired parent-side baseline, else the run refuses to start.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "PYTHONHASHSEED")
CREDENTIAL_MARKERS = ("TOKEN", "KEY", "SECRET", "PASSWORD", "HF_", "HUGGING", "MODAL", "AWS", "OPENAI",
                      "ANTHROPIC", "GITHUB", "WANDB", "ORX_", "CANARY")
OUTPUT_CAP = 20_000


# -- framing -------------------------------------------------------------------------------------
def send(sock: socket.socket, obj: Any) -> None:
    data = json.dumps(obj, default=repr).encode()
    sock.sendall(struct.pack("!I", len(data)) + data)


def recv(sock: socket.socket) -> Any:
    hdr = _exact(sock, 4)
    return json.loads(_exact(sock, struct.unpack("!I", hdr)[0]))


def _exact(sock: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return buf


# -- launchers -----------------------------------------------------------------------------------
def production_launcher(helper_dir: str, user: str = "repl") -> list[str]:
    """Non-root uid, then the AF_UNIX-only seccomp filter (d0088888: the only boundary that holds on gVisor)."""
    return ["setpriv", f"--reuid={user}", f"--regid={user}", "--clear-groups", "--",
            sys.executable, os.path.join(helper_dir, "seccomp_netdeny.py")]


def lock_down(paths: list[str]) -> list[str]:
    """chmod 0700 everything the worker must not read (snapshot, /root, HF cache, GigaLean clone)."""
    done = []
    for p in paths:
        if os.path.exists(p):
            os.chmod(p, 0o700)
            done.append(p)
    return done


# -- parent --------------------------------------------------------------------------------------
class SandboxedREPL:
    def __init__(self, *, handlers: dict[str, Callable[..., Any]], env_call: Callable[..., Any] | None,
                 launcher: list[str], worker_user: str | None = None, exec_timeout: float = 120.0,
                 canary_names: tuple[str, ...] = (), probe_paths: tuple[str, ...] = ()):
        self.handlers = handlers
        self.env_call = env_call
        self.launcher = launcher
        self.worker_user = worker_user
        self.exec_timeout = exec_timeout
        self.canary_names = canary_names
        self.probe_paths = list(probe_paths)  # locked-down files the worker must fail to read (non-empty in production)
        self.proc: subprocess.Popen | None = None
        self.conn: socket.socket | None = None
        self.rpc_calls = 0

    def _worker_env(self, workdir: str) -> dict[str, str]:
        env = {k: os.environ[k] for k in ENV_ALLOW if k in os.environ}
        env.update(HOME=workdir, TMPDIR=workdir, PYTHONDONTWRITEBYTECODE="1")
        assert not any(m in k.upper() for k in env for m in CREDENTIAL_MARKERS if k != "PYTHONHASHSEED"), env
        return env

    def start(self) -> dict[str, Any]:
        self.dir = tempfile.mkdtemp(prefix="repl-")
        os.chmod(self.dir, 0o755)
        self.workdir = os.path.join(self.dir, "work")
        os.mkdir(self.workdir, 0o700)
        if self.worker_user:
            shutil.chown(self.workdir, user=self.worker_user, group=self.worker_user)
        self.worker_py = os.path.join(self.dir, "sandboxed_repl.py")
        shutil.copy(os.path.abspath(__file__), self.worker_py)
        os.chmod(self.worker_py, 0o644)
        sock_path = os.path.join(self.dir, "repl.sock")
        srv = socket.socket(socket.AF_UNIX)
        srv.bind(sock_path)
        os.chmod(sock_path, 0o666)
        srv.listen(1)
        srv.settimeout(30)
        self._log = open(os.path.join(self.dir, "worker.log"), "wb")  # never a pipe: a chatty REPL must not block
        self.proc = subprocess.Popen(self.launcher + [sys.executable, "-I", self.worker_py, "--worker", sock_path],
                                     cwd=self.workdir, env=self._worker_env(self.workdir), start_new_session=True,
                                     stdout=self._log, stderr=subprocess.STDOUT, close_fds=True)
        try:
            self.conn, _ = srv.accept()
        except socket.timeout:
            out = open(os.path.join(self.dir, "worker.log"), "rb").read()[-2000:]
            self.close()
            raise RuntimeError(f"REPL worker did not connect: {out!r}")
        finally:
            srv.close()
        return self.self_check()

    def self_check(self) -> dict[str, Any]:
        """Paired: the parent must succeed where the worker must be *denied by policy* (#16964)."""
        parent = {"inet_socket": _try_inet(), "pid": os.getpid()}
        send(self.conn, {"op": "self_check", "ppid": os.getpid(), "canaries": list(self.canary_names),
                         "probe_paths": self.probe_paths})
        worker = self._serve()
        verdict = {
            "parent_inet_ok": parent["inet_socket"] == "ok",
            "worker_inet_denied": worker.get("inet_socket") == "EACCES",
            "worker_unix_ok": worker.get("unix_socket") == "ok",
            "worker_parent_environ_denied": worker.get("parent_environ") in ("EACCES", "EPERM", "ENOENT_PROC"),
            "worker_env_clean": not worker.get("credential_like_env") and not worker.get("canaries_present"),
            # vacuous truth is a fail: production must name at least one locked-down path (#16964)
            "worker_probe_paths_denied": bool(worker.get("probe_paths")) and all(
                v in ("EACCES", "EPERM") for v in worker["probe_paths"].values()),
        }
        verdict["pass"] = all(verdict.values())
        return {"verdict": verdict, "worker": worker}

    def exec(self, code: str, globals_: dict[str, Any] | None = None) -> dict[str, Any]:
        send(self.conn, {"op": "exec", "code": code, "globals": globals_ or {}})
        return self._serve()

    def _serve(self) -> dict[str, Any]:
        deadline = time.monotonic() + self.exec_timeout
        self.conn.settimeout(max(1.0, self.exec_timeout))
        while True:
            if time.monotonic() > deadline:
                self.close()
                return {"stdout": "", "error": True, "timeout": True, "answer": None}
            try:
                msg = recv(self.conn)
            except (socket.timeout, ConnectionError) as exc:
                self.close()
                return {"stdout": "", "error": True, "timeout": isinstance(exc, socket.timeout), "answer": None,
                        "worker_died": True}
            if msg.get("op") != "rpc":
                return msg
            self.rpc_calls += 1
            name, args, kwargs = msg["name"], msg.get("args", []), msg.get("kwargs", {})
            try:
                if name.startswith("env.") and self.env_call is not None:
                    value = self.env_call(name[4:], *args, **kwargs)
                elif name in self.handlers:
                    value = self.handlers[name](*args, **kwargs)
                else:
                    raise PermissionError(f"rpc {name!r} not exposed")
                send(self.conn, {"op": "rpc_result", "ok": True, "value": value})
            except Exception as exc:  # noqa: BLE001 - surfaced to the model as an exception
                send(self.conn, {"op": "rpc_result", "ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def close(self) -> None:
        if self.conn is not None:
            with contextlib.suppress(OSError):
                self.conn.close()
            self.conn = None
        if self.proc is not None and self.proc.poll() is None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=5)


def _try_inet() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.close()
        return "ok"
    except PermissionError:
        return "EACCES"
    except OSError as exc:
        return f"OSError:{exc.errno}"


def _try_read(path: str) -> str:
    try:
        with open(path, "rb") as fh:
            fh.read(1)
        return "READABLE"
    except PermissionError:
        return "EACCES"
    except FileNotFoundError:
        return "ENOENT_PROC" if path.startswith("/proc/") else "ENOENT"
    except OSError as exc:
        return f"OSError:{exc.errno}"


# -- worker --------------------------------------------------------------------------------------
class RemoteError(Exception):
    pass


def worker_main(sock_path: str) -> None:
    conn = socket.socket(socket.AF_UNIX)
    conn.connect(sock_path)
    lock = threading.Lock()

    def rpc(name: str, *args: Any, **kwargs: Any) -> Any:
        with lock:
            send(conn, {"op": "rpc", "name": name, "args": list(args), "kwargs": kwargs})
            res = recv(conn)
        if not res.get("ok"):
            err = str(res.get("error"))
            # keep the policy signal legible to the model: a denied route is a PermissionError
            raise (PermissionError if err.startswith("PermissionError") else RemoteError)(err)
        return res.get("value")

    class Env:
        __slots__ = ()

        def __getattr__(self, route: str) -> Callable[..., Any]:
            if route.startswith("_"):
                raise AttributeError(route)
            return lambda *a, **k: rpc("env." + route, *a, **k)

    ns: dict[str, Any] = {"__builtins__": __builtins__, "env": Env(),
                          "llm_query": lambda *a, **k: rpc("llm_query", *a, **k),
                          "llm_query_batched": lambda *a, **k: rpc("llm_query_batched", *a, **k)}
    ns["rlm_query"], ns["rlm_query_batched"] = ns["llm_query"], ns["llm_query_batched"]
    ns["answer"] = {"content": "", "ready": False}
    while True:
        try:
            msg = recv(conn)
        except ConnectionError:
            return
        if msg["op"] == "self_check":
            env_names = sorted(os.environ)
            send(conn, {
                "inet_socket": _try_inet(),
                "unix_socket": "ok",  # we are talking over it
                "parent_environ": _try_read(f"/proc/{msg['ppid']}/environ"),
                "credential_like_env": [k for k in env_names if any(m in k.upper() for m in CREDENTIAL_MARKERS)
                                        and k != "PYTHONHASHSEED"],
                "canaries_present": [c for c in msg.get("canaries", []) if c in os.environ],
                "probe_paths": {p: _try_read(p) for p in msg.get("probe_paths", [])},
                "uid": os.getuid(), "cwd": os.getcwd(),
            })
        elif msg["op"] == "exec":
            ns.update(msg.get("globals") or {})
            buf, err = io.StringIO(), False
            with contextlib.redirect_stdout(buf):
                try:
                    exec(compile(msg["code"], "<rlm_turn>", "exec"), ns, ns)
                except Exception as exc:  # noqa: BLE001
                    err = True
                    print(f"{type(exc).__name__}: {exc}")
            ans = ns.get("answer") if isinstance(ns.get("answer"), dict) else {"content": str(ns.get("answer")), "ready": False}
            send(conn, {"op": "exec_done", "stdout": buf.getvalue()[-OUTPUT_CAP:], "error": err,
                        "answer": {"content": str(ans.get("content", "")), "ready": bool(ans.get("ready"))}})


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    worker_main(sys.argv[2])
