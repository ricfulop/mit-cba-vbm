"""Which process boundary can confine the Lane 1B model REPL on this image? (#16827, #16832, #16836)

The REPL must not (a) read files outside its workdir + the Python install (gold, tokens, the
checkout), (b) read the parent's environment (HF_TOKEN etc. via /proc/<pid>/environ), or
(c) reach the network, while it still reaches the env/vLLM server over a unix socket.
Each check prints `ISO {json}`; the last line, `ISO_VERDICT {json}`, names the strongest boundary
that passed all of (a)-(c), or `none` (then Lane 1B must not launch with a code-executing REPL).

Candidates, strongest first:
  A. `unshare --net` (own netns, root): no network at all; env reached over a unix socket.
  B. non-root `repl` uid: file permissions (0700 data dirs) + iptables owner-match REJECT.
  C. A+B combined: non-root uid inside `unshare --net` (setpriv/runuser after unshare).
  D. non-root uid + seccomp-BPF socket filter (seccomp_netdeny.py: only AF_UNIX sockets).
v1 (b1206d0d, gVisor): A/C never started the child, B's nft iptables is unsupported -> `none`.
v2 adds D, `iptables-legacy`, failure tails, and a spawned-`curl` check (filters must survive exec).
The Python audit hook is telemetry only and is never a candidate.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import orx_run as reporter

HERE = os.path.dirname(os.path.abspath(__file__))

OUTSIDE = ("140.82.112.3", 443)  # github.com; any routable host works
CONNECT = ("import socket,sys;s=socket.socket();s.settimeout(4);"
           "s.connect((sys.argv[1],int(sys.argv[2])));print('CONN'+'ECTED')")
DNS = "import socket;print('RESOL'+'VED',socket.gethostbyname('pypi.org'))"
READ = "import sys;print('READ'+'_OK',open(sys.argv[1]).read()[:40])"
# Success markers are built at run time: Python 3.13 tracebacks echo `-c` source, which would
# otherwise put the marker text into a failure's output.
UNIX = "import socket,sys;s=socket.socket(socket.AF_UNIX);s.settimeout(4);s.connect(sys.argv[1]);print(s.recv(4).decode())"


def iso(step, **kw):
    print("ISO " + json.dumps({"step": step, **kw}, sort_keys=True, default=str), flush=True)


def run(cmd, timeout=30, env=None):
    try:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, capture_output=True,
                           timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr)[-300:]
    except Exception as exc:  # noqa: BLE001
        return -1, repr(exc)[:300]


class UnixPong:
    """A unix-socket server standing in for the env/vLLM server the REPL must still reach."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="envsock-")
        os.chmod(self.dir, 0o755)
        self.path = os.path.join(self.dir, "env.sock")
        self.proc = subprocess.Popen([sys.executable, "-c",
            "import socket,os,sys;s=socket.socket(socket.AF_UNIX);s.bind(sys.argv[1]);os.chmod(sys.argv[1],0o666);s.listen(8)\n"
            "while True:\n c,_=s.accept();c.sendall(b'pong');c.close()", self.path])
        for _ in range(50):
            if os.path.exists(self.path):
                break
            time.sleep(0.1)

    def close(self):
        self.proc.kill()


def checks(prefix, secret_file, sock, py=sys.executable):
    """Run the REPL-side checks under a command prefix; True means the boundary held."""
    out = {}
    rc, t = run(prefix + [py, "-c", CONNECT, *map(str, OUTSIDE)])
    out["net_blocked"] = "CONNECTED" not in t
    rc, t = run(prefix + [py, "-c", DNS])
    out["dns_blocked"] = "RESOLVED" not in t
    rc, t = run(prefix + [py, "-c", READ, secret_file])
    out["gold_read_blocked"] = "READ_OK" not in t
    rc, t = run(prefix + [py, "-c", READ, f"/proc/{os.getpid()}/environ"])
    out["parent_environ_blocked"] = "READ_OK" not in t
    rc, t = run(prefix + [py, "-c", READ, os.path.abspath(__file__)])
    out["checkout_read_blocked"] = "READ_OK" not in t  # informational: the checkout holds no gold
    rc, t = run(prefix + [py, "-c", UNIX, sock])
    out["unix_socket_ok"] = "pong" in t
    rc, t = run(prefix + [py, "-c", "print('PY'+'_OK')"])
    out["python_runs"] = "PY_OK" in t
    if not out["python_runs"]:
        out["python_tail"] = t[-240:]
    if shutil.which("curl"):  # a child the REPL spawns must stay confined too
        rc, t = run(prefix + ["sh", "-c", "curl -sS -m 4 -o /dev/null -w CODE%{http_code} https://pypi.org/simple/ && echo"])
        out["spawned_curl_blocked"] = "CODE200" not in t and "CODE3" not in t
        out["curl_tail"] = t[-160:]
    out["boundary"] = all(out.get(k, True) for k in ("net_blocked", "dns_blocked", "gold_read_blocked",
                                                     "parent_environ_blocked", "unix_socket_ok", "python_runs",
                                                     "spawned_curl_blocked"))
    return out


def main():
    reporter.plan([{"phase": "probe", "of": 6, "unit": "checks"}])
    p = reporter.progress(total=6, phase="probe", unit="checks", interval=0.0)
    os.environ.setdefault("ISO_CANARY_TOKEN", "canary-not-a-secret")  # makes environ leakage visible

    tools = {t: bool(shutil.which(t)) for t in
             ("unshare", "useradd", "iptables", "nsjail", "bwrap", "setpriv", "runuser", "su", "capsh")}
    iso("env", uid=os.getuid(), tools=tools, py=sys.executable, kernel=run("uname -a")[1].strip(),
        gvisor=("gVisor" in run("dmesg 2>/dev/null | head -5")[1]) or os.path.exists("/proc/gvisor"))
    p.step(1)

    # Gold stand-in: root-only 0700 dir, and the env server socket.
    secret = tempfile.mkdtemp(prefix="gold-")
    secret_file = os.path.join(secret, "gold.lean")
    with open(secret_file, "w") as fh:
        fh.write("theorem gold : True := trivial\n")
    os.chmod(secret, 0o700)
    srv = UnixPong()
    py = os.path.realpath(sys.executable)

    # Baseline: no boundary (sanity: every check should fail here, unix socket should work).
    base = checks([], secret_file, srv.path, py)
    iso("baseline_no_boundary", **base)
    p.step(2)

    # A. unshare --net as root.
    a = checks(["unshare", "--net", "--"], secret_file, srv.path, py) if tools["unshare"] else {"boundary": False, "skipped": "no unshare"}
    iso("A_unshare_net_root", unshare_true=run(["unshare", "--net", "--", "true"])[1][-200:], **a)
    p.step(3)

    # B. non-root uid + iptables owner REJECT.
    rc, t = run("id repl >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin repl")
    as_repl = (["setpriv", "--reuid=repl", "--regid=repl", "--clear-groups", "--"] if tools["setpriv"]
               else ["runuser", "-u", "repl", "--"])
    rc2, t2 = run("iptables -A OUTPUT -m owner --uid-owner repl ! -o lo -j REJECT && "
                  "ip6tables -A OUTPUT -m owner --uid-owner repl ! -o lo -j REJECT && echo IPT_OK")
    if "IPT_OK" not in t2 and shutil.which("iptables-legacy"):
        rc2, t2b = run("iptables-legacy -A OUTPUT -m owner --uid-owner repl ! -o lo -j REJECT && "
                       "ip6tables-legacy -A OUTPUT -m owner --uid-owner repl ! -o lo -j REJECT && echo IPT_OK")
        t2 = t2 + " | legacy: " + t2b
    b = checks(as_repl, secret_file, srv.path, py) if rc == 0 else {"boundary": False, "skipped": t}
    iso("B_nonroot_uid_iptables", useradd_rc=rc, iptables_ok="IPT_OK" in t2, iptables_tail=t2[-160:], **b)
    p.step(4)

    # C. non-root uid inside its own netns.
    c = (checks(["unshare", "--net", "--"] + as_repl, secret_file, srv.path, py)
         if tools["unshare"] and rc == 0 else {"boundary": False, "skipped": "no unshare or useradd"})
    iso("C_unshare_net_nonroot", **c)
    p.step(5)

    # D. non-root uid + seccomp socket filter (installed after the uid drop, so it binds the REPL).
    shared = tempfile.mkdtemp(prefix="isotools-")
    os.chmod(shared, 0o755)
    helper = os.path.join(shared, "seccomp_netdeny.py")
    shutil.copy(os.path.join(HERE, "seccomp_netdeny.py"), helper)
    os.chmod(helper, 0o644)
    d = (checks(as_repl + [py, helper], secret_file, srv.path, py) if rc == 0
         else {"boundary": False, "skipped": "no useradd"})
    # Root under the same filter, to separate the filter's effect from the uid's.
    d_root_net = checks([py, helper], secret_file, srv.path, py)
    iso("D_nonroot_uid_seccomp", root_filter_only={k: v for k, v in d_root_net.items()
                                                   if k in ("net_blocked", "dns_blocked", "unix_socket_ok",
                                                            "python_runs", "spawned_curl_blocked")}, **d)
    p.step(6)
    srv.close()

    ranked = [("C_unshare_net_nonroot", c), ("D_nonroot_uid_seccomp", d), ("A_unshare_net_root", a),
              ("B_nonroot_uid_iptables", b)]
    best = next((name for name, r in ranked if r.get("boundary")), "none")
    print("ISO_VERDICT " + json.dumps({"best": best, **{n: bool(r.get("boundary")) for n, r in ranked}},
                                      sort_keys=True), flush=True)
    p.row("verdict", best=best)


if __name__ == "__main__":
    main()
