"""Can Lanes 1/2 score Lean proofs inside vllm/vllm-openai:amazon-fmr-ergo (no `git` binary)?

Steps, each timed and reported as a `PROBE {json}` line:
  1. tool inventory (git, curl, apt-get, tar, zstd, python) and whether we are root;
  2. `apt-get install -y git` (the fallback if git is missing);
  3. elan + Lean `v4.36.0` install via urllib (no git needed);
  4. a minimal Lake project requiring mathlib `fc4f59e` (Lake clones via git), `lake exe cache get`;
  5. elaborate one correct and one wrong proof of a Mathlib statement with `lake env lean`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from urllib.request import urlretrieve

import orx_run as reporter

ELAN = ("https://github.com/leanprover/elan/releases/download/v4.1.2/"
        "elan-x86_64-unknown-linux-gnu.tar.gz")
TOOLCHAIN = "leanprover/lean4:v4.36.0"
MATHLIB_REV = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"


def probe(tag, **kw):
    print("PROBE " + json.dumps({"step": tag, **kw}, sort_keys=True), flush=True)


def sh(cmd, cwd=None, env=None, timeout=1800):
    t = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout, shell=isinstance(cmd, str))
        return p.returncode, p.stdout, round(time.perf_counter() - t, 1)
    except Exception as exc:  # noqa: BLE001
        return -1, repr(exc), round(time.perf_counter() - t, 1)


def main():
    reporter.plan([{"phase": "probe", "of": 5, "unit": "steps"}])
    p = reporter.progress(total=5, phase="probe", unit="steps", interval=0.0)
    tools = {t: shutil.which(t) for t in ("git", "curl", "wget", "apt-get", "tar", "zstd", "python3", "uv")}
    rc, osr, _ = sh("cat /etc/os-release | head -3")
    probe("inventory", tools=tools, uid=os.getuid(), cpus=os.cpu_count(), os=osr.strip().splitlines()[:2],
          disk_free_gb=round(shutil.disk_usage("/").free / 1e9, 1))
    p.step(1, has_git=int(bool(tools["git"])))

    if not tools["git"]:
        rc, out, dt = sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git curl ca-certificates",
                         timeout=900)
        probe("apt_git", rc=rc, seconds=dt, tail=out[-400:], git=shutil.which("git"))
    p.step(2, git_ok=int(bool(shutil.which("git"))))

    root = Path("/tmp/leanprobe")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    env = os.environ | {"ELAN_HOME": str(root / "elan"), "XDG_CACHE_HOME": str(root / "xdg")}
    t = time.perf_counter()
    urlretrieve(ELAN, root / "elan.tgz")
    with tarfile.open(root / "elan.tgz") as b:
        b.extract("elan-init", path=root, filter="data")
    rc1, o1, _ = sh([str(root / "elan-init"), "--default-toolchain", "none", "--no-modify-path", "-y"], env=env)
    binp = Path(env["ELAN_HOME"]) / "bin"
    env["PATH"] = f"{binp}:{env['PATH']}"
    rc2, o2, _ = sh([str(binp / "elan"), "toolchain", "install", TOOLCHAIN], env=env)
    probe("elan", rc=[rc1, rc2], seconds=round(time.perf_counter() - t, 1), tail=(o1 + o2)[-300:])
    p.step(3)

    proj = root / "proj"
    proj.mkdir()
    (proj / "lean-toolchain").write_text(TOOLCHAIN + "\n")
    (proj / "lakefile.toml").write_text(
        'name = "probe"\n\n[[require]]\nname = "mathlib"\ngit = "https://github.com/leanprover-community/mathlib4"\n'
        f'rev = "{MATHLIB_REV}"\n')
    lake = str(binp / "lake")
    rc3, o3, d3 = sh([lake, "update"], cwd=proj, env=env, timeout=1800)
    rc4, o4, d4 = sh([lake, "exe", "cache", "get"], cwd=proj, env=env, timeout=1800)
    probe("mathlib", update_rc=rc3, update_s=d3, cache_rc=rc4, cache_s=d4, tail=(o3[-300:] + o4[-300:]),
          disk_free_gb=round(shutil.disk_usage("/").free / 1e9, 1))
    p.step(4, cache_get_s=d4)

    good = "import Mathlib.Data.Int.NatAbs\nexample (a b : Int) : Int.natAbs (a * b) = Int.natAbs a * Int.natAbs b := by\n  exact Int.natAbs_mul a b\n"
    bad = good.replace("exact Int.natAbs_mul a b", "rfl")
    res = {}
    for name, src in (("good", good), ("bad", bad)):
        f = proj / f"{name}.lean"
        f.write_text(src)
        rc, out, dt = sh([lake, "env", "lean", str(f)], cwd=proj, env=env, timeout=600)
        res[name] = {"rc": rc, "seconds": dt, "errors": out.count(": error")}
    probe("elaborate", **res, scorer_ok=res["good"]["rc"] == 0 and res["bad"]["rc"] != 0)
    p.step(5, scorer_ok=int(res["good"]["rc"] == 0 and res["bad"]["rc"] != 0), good_s=res["good"]["seconds"])


if __name__ == "__main__":
    main()
