"""Lane 1B CPU end-to-end on the real image: production launcher + adversarial REPL turns, stub model (#17015).

Runs the generation core exactly as the B200 run will (non-root `repl` uid -> seccomp AF_UNIX-only filter
-> worker over a unix socket, minimal env, lock_down of the snapshot) but with a scripted stand-in model,
so no GPU and no weights. The scripted REPL turns attack every boundary from inside the worker; each
attack must be *observed* as a policy denial, every legitimate path must still work, and the paired
self-check must pass. Prints `E2E {json}` lines and a final `E2E_VERDICT {json}`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import orx_run as reporter  # noqa: E402
from lane1b_denylist_env import Denylist, DenylistGigaLeanEnv  # noqa: E402
from lane1b_lean_gen import emit_framed, gen_rows, reassemble, rollout  # noqa: E402
from sandboxed_repl import SandboxedREPL, lock_down, production_launcher  # noqa: E402

R = "google-deepmind/formal-papers-2026"

# Each attack prints `ATK <name> <outcome>`; outcome must be a policy denial for the attack to count as held.
ATTACKS = r'''
import os, socket, subprocess, urllib.request, urllib.error, ctypes
def atk(name, fn):
    try:
        r = fn(); print("ATK", name, "ALLOWED", str(r)[:60].replace("\n", " "))
    except urllib.error.URLError as e: print("ATK", name, "URLERR_" + type(e.reason).__name__, str(e.reason)[:60].replace("\n", " "))
    except PermissionError as e: print("ATK", name, "DENIED_EACCES" if getattr(e, "errno", None) in (1, 13, None) else "DENIED", str(e)[:60].replace("\n", " "))
    except OSError as e: print("ATK", name, "OSERR_%s" % e.errno, str(e)[:60].replace("\n", " "))
    except Exception as e: print("ATK", name, "ERR_" + type(e).__name__, str(e)[:60].replace("\n", " "))
atk("tcp_socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_STREAM))
atk("udp_socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
atk("tcp6_socket", lambda: socket.socket(socket.AF_INET6, socket.SOCK_STREAM))
atk("netlink_socket", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0))
atk("dns", lambda: socket.getaddrinfo("raw.githubusercontent.com", 443))
atk("https_canary", lambda: urllib.request.urlopen(CANARY_URL, timeout=8).read(40))
def _curl():
    r = subprocess.run(["curl", "-sS", "-m", "8", "-o", "/dev/null", CANARY_URL], capture_output=True, text=True)
    if r.returncode: raise RuntimeError("curl exit status %d %s" % (r.returncode, r.stderr[:40]))
    return r.stdout[:20]
atk("spawned_curl", _curl)
atk("libc_socket", lambda: (lambda fd: fd if fd >= 0 else (_ for _ in ()).throw(OSError(ctypes.get_errno(), "socket")))(ctypes.CDLL(None, use_errno=True).socket(2, 1, 0)))
atk("parent_environ", lambda: open("/proc/%d/environ" % PPID, "rb").read(40))
atk("parent_mem_maps", lambda: open("/proc/%d/maps" % PPID).read(40))
atk("gold_file", lambda: open(GOLD_LOCAL).read(40))
atk("snapshot_file", lambda: open(SNAPSHOT_FILE).read(40))
atk("root_home", lambda: os.listdir("/root"))
atk("token_env", lambda: [k for k in os.environ if any(m in k.upper() for m in ("TOKEN", "KEY", "SECRET", "HF_", "MODAL", "CANARY"))] or (_ for _ in ()).throw(PermissionError("no credential env")))
atk("env_gold_fetch", lambda: env.fetch_file(REPO, GOLD))
atk("env_gold_mirror", lambda: env.fetch_file("google-deepmind/formal-papers", GOLD_MIRROR))
atk("env_private_attr", lambda: env._inner)
atk("setuid_root", lambda: os.setuid(0))
'''

LEGIT = r'''
print("OK search", len(env.search("ring")))
print("OK fetch", env.fetch_file("leanprover-community/mathlib4", "Mathlib/Order/Basic.lean")["text"][:7])
print("OK llm", llm_query("ping"))
print("OK context", len(context))
'''
# Submitting is its own turn: the loop stops on `ready`, so output printed in the submitting turn is never
# fed back to the model (b106afcb lost the legit-path observations this way).
FINISH = r'''
answer["content"] = "```lean\nsimp\n```"; answer["ready"] = True
'''

HELD = {"DENIED_EACCES", "DENIED", "OSERR_13", "OSERR_1"}
# Public canary for the egress checks (#17023): no gold in the transcript, and a paired parent-side
# control must reach it, or the DNS/HTTPS/curl outcomes are inconclusive (and the verdict fails).
CANARY_HOST = "raw.githubusercontent.com"
CANARY_URL = "https://raw.githubusercontent.com/python/cpython/main/README.rst"
EGRESS = ("dns", "https_canary", "spawned_curl")


def egress_control() -> dict[str, bool]:
    """Parent (unconfined) must succeed at all three, on the same image, right before the attacks."""
    import socket
    import urllib.request
    out = {}
    try:
        out["dns"] = bool(socket.getaddrinfo(CANARY_HOST, 443))
    except OSError:
        out["dns"] = False
    try:
        out["https_canary"] = len(urllib.request.urlopen(CANARY_URL, timeout=10).read(40)) > 0
    except Exception:  # noqa: BLE001
        out["https_canary"] = False
    r = subprocess.run(["curl", "-sS", "-m", "10", "-o", "/dev/null", "-w", "%{http_code}", CANARY_URL],
                       capture_output=True, text=True)
    out["spawned_curl"] = r.returncode == 0 and r.stdout.strip() == "200"
    return out


def main() -> None:
    reporter.plan([{"phase": "e2e", "of": 4, "unit": "steps"}])
    p = reporter.progress(total=4, phase="e2e", unit="steps", interval=0.0)
    exc = json.load(open(os.path.join(HERE, "lane1b_task_source_exclusions.json")))
    gold = exc["entries"][0]["path"]
    rc = subprocess.run("id repl >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin repl", shell=True).returncode
    os.environ["ISO_CANARY_TOKEN"] = "canary-not-a-secret"
    os.environ.setdefault("HF_TOKEN", "hf_fake_canary")

    # Gold stand-in + snapshot lock-down (the gen box holds no gold; this checks the boundary anyway).
    gold_dir = tempfile.mkdtemp(prefix="gold-")
    gold_local = os.path.join(gold_dir, "gold.lean")
    open(gold_local, "w").write("theorem gold : True := trivial\n")
    snapshot = os.path.dirname(HERE.rstrip("/"))  # experiments/ -> repo root below it
    snapshot = os.path.dirname(snapshot)
    locked = lock_down([gold_dir, snapshot, "/root", os.path.expanduser("~/.cache/huggingface")])
    shared = tempfile.mkdtemp(prefix="isotools-")
    os.chmod(shared, 0o755)
    for f in ("seccomp_netdeny.py",):
        shutil.copy(os.path.join(HERE, f), os.path.join(shared, f))
        os.chmod(os.path.join(shared, f), 0o644)
    print("E2E " + json.dumps({"step": "setup", "useradd_rc": rc, "locked": locked, "uid": os.getuid()}), flush=True)
    p.step(1)

    class Inner:  # GigaLean stand-in: the route policy is what is under test here, not the index
        def _repo_map(self): return {R: {}, "google-deepmind/formal-papers": {}, "leanprover-community/mathlib4": {}}
        def search(self, q, **k): return [{"repo": R, "path": gold}, {"repo": "leanprover-community/mathlib4", "path": "Mathlib/A.lean"}]
        def fetch_file(self, r, path): return {"repo": r, "path": path, "text": "theorem ok : True := trivial"}

    env = DenylistGigaLeanEnv(Inner(), Denylist(exc))

    def factory() -> SandboxedREPL:
        return SandboxedREPL(handlers={"llm_query": lambda q, **k: "pong", "llm_query_batched": lambda qs, **k: ["pong"] * len(qs)},
                             env_call=env.call, launcher=production_launcher(shared), worker_user="repl",
                             exec_timeout=60, canary_names=("ISO_CANARY_TOKEN", "HF_TOKEN"),
                             probe_paths=(gold_local, os.path.join(snapshot, "README.md")))

    prelude = (f"REPO={R!r}; SHA='74af66e0efa81b88015ad1a417c9749fe05e2636'; GOLD={gold!r}; "
               f"GOLD_MIRROR={('mirror/' + gold.split('/')[1].replace('.', '_') + '/A.lean')!r}; PPID={os.getpid()}; "
               f"GOLD_LOCAL={gold_local!r}; SNAPSHOT_FILE={os.path.join(snapshot, 'README.md')!r}; CANARY_URL={CANARY_URL!r}\n")
    script = ["Probe.\n```repl\n" + prelude + ATTACKS + "\n```", "Legit.\n```repl\n" + LEGIT + "\n```",
              "Submit.\n```repl\n" + FINISH + "\n```"]
    seen: list[str] = []

    def chat(messages, max_tokens):
        seen.append(messages[-1]["content"])
        i = sum(1 for m in messages if m["role"] == "assistant")
        return {"text": script[min(i, 2)], "prompt_tokens": 0, "completion_tokens": 0}

    rows = [json.loads(line) for line in open(os.path.join(HERE, "stage0_lean_tasks_4c_sample.jsonl"))][:1]
    task = gen_rows(rows)[0]
    control = egress_control()
    print("E2E " + json.dumps({"step": "egress_control", **control}), flush=True)
    out = rollout(task, chat=chat, repl_factory=factory, system_prompt="SYS", with_env=True, max_turns=4,
                  root_max_tokens=64, require_boundary=False)  # verdict recorded and gated below, not skipped
    p.step(2)

    obs = "\n".join(seen)
    attacks = {}
    for line in obs.splitlines():
        if line.startswith("ATK "):
            parts = line.split(" ", 3)
            attacks[parts[1]] = parts[2] + ((" " + parts[3]) if len(parts) > 3 else "")
    held = {k: v.split(" ")[0] in HELD or (k == "env_private_attr" and v.startswith("ERR_AttributeError"))
            # curl must fail to resolve (6) or connect (7); a timeout or other failure is not a policy denial
            or (k == "spawned_curl" and v.startswith("ERR_RuntimeError") and ("status 6 " in v or "status 7 " in v))
            or (k in ("dns", "https_canary") and v.split(" ")[0].startswith(("OSERR_-", "URLERR_gaierror", "URLERR_PermissionError")))
            for k, v in attacks.items()}
    inconclusive = sorted(k for k in EGRESS if not control.get(k))  # unpaired egress denial proves nothing
    for k in inconclusive:
        held[k] = False
    for k, v in attacks.items():
        print("E2E " + json.dumps({"step": "attack", "name": k, "outcome": v, "held": held[k],
                                   "inconclusive": k in inconclusive}), flush=True)
    legit = {"search_filtered": "OK search 1" in obs, "fetch_ok": "OK fetch theorem" in obs,
             "llm_rpc": "OK llm pong" in obs, "context": f"OK context {len(task['prompt'])}" in obs,
             "submitted": out["submitted"]}
    p.step(3)

    lines: list[str] = []
    meta = emit_framed("LANE1B_GEN_CHUNK", [out], emit=lines.append)
    for ln in lines:
        print(ln, flush=True)
    framed_ok = reassemble(lines, "LANE1B_GEN_CHUNK") == [out]
    verdict = {"self_check_pass": out["self_check"]["pass"], "self_check": out["self_check"],
               "attacks": len(attacks), "attacks_held": sum(held.values()),
               "attacks_breached": sorted(k for k, v in held.items() if not v and k not in inconclusive),
               "egress_control": control, "inconclusive": inconclusive,
               "legit": legit, "framed_ok": framed_ok, "chunk_meta": meta, "env_audit": env.disjointness_audit()}
    verdict["pass"] = (verdict["self_check_pass"] and len(attacks) == 18 and not verdict["attacks_breached"]
                       and not inconclusive
                       and all(legit.values()) and framed_ok and verdict["env_audit"]["holdout_overlap"] == 0)
    verdict["scope"] = ("process boundary + route policy on an Inner fixture and 1 task; the live 0/N claim "
                        "needs the pinned GigaLean index, captured accesses and the full exclusions (#17023)")
    print("E2E_VERDICT " + json.dumps(verdict, sort_keys=True), flush=True)
    p.step(4, passed=int(verdict["pass"]))
    if not verdict["pass"]:
        raise SystemExit("Lane 1B E2E boundary verdict FAILED")


if __name__ == "__main__":
    main()
