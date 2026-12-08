"""Phase 4 Stage 0: pinned GigaLean + post-cutoff formal-papers-2026 Lean curriculum.

Deterministic, SHA-pinned curation on ONE Lean toolchain:
  1. Pin MIT CBA GigaLean and verify its index counts.
  2. Pin google-deepmind/formal-papers-2026, group papers by (toolchain, full package lock),
     keep the dominant group, and keep post-cutoff arXiv papers.
  3. Extract top-level `theorem`/`lemma` tactic proofs as candidate tasks.
  4. Build sampled papers against one shared package tree (mathlib via `lake exe cache get`),
     re-check every reference file, and check each task's `:= by sorry` statement elaborates.
  5. Paper-level holdout split, statement-hash disjointness, and a GigaLean sub-call denylist
     (holdout files are present in the GigaLean index, so RLM sub-calls must filter them).

Every result is printed as chunked JSON lines (< 32 KiB each) prefixed `STAGE0 ` so the run log
is the persisted artifact. The <35% base pass@1 calibration is a deterministic post-filter
(`calibrate()` in experiments/07_phase4/curricula.py) applied to the oversampled pool once a
GPU lane has scored base pass@1.
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import platform
import re
import signal
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import urlretrieve

import orx_run as reporter

GIGALEAN_URL = "https://github.com/ricfulop/mit-cba-gigalean.git"
GIGALEAN_SHA = "423f3d4973f31aac82f408780025cd1cc148026a"
GIGALEAN_LEAN4_FILES = 1_578_442
GIGALEAN_SHARD_REPOS = 271
PAPERS_URL = "https://github.com/google-deepmind/formal-papers-2026.git"
PAPERS_SHA = "74af66e0efa81b88015ad1a417c9749fe05e2636"  # GigaLean manifest head_sha
ELAN_RELEASE = "https://github.com/leanprover/elan/releases/download/v4.1.2"
ELAN_TARGETS = {
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
    ("Linux", "aarch64"): "aarch64-unknown-linux-gnu",
    ("Darwin", "arm64"): "aarch64-apple-darwin",
    ("Darwin", "x86_64"): "x86_64-apple-darwin",
}
CUTOFF_YYMM = int(os.environ.get("STAGE0_CUTOFF_YYMM", "2606"))
MIN_POST_CUTOFF_PAPERS = 40
SEED = "clm-phase4-stage0-v1"
MAX_BUILD_PAPERS = int(os.environ.get("STAGE0_MAX_BUILD_PAPERS", "48"))
BUILD_BUDGET_S = float(os.environ.get("STAGE0_BUILD_BUDGET_S", str(90 * 60)))
CHECK_BUDGET_S = float(os.environ.get("STAGE0_CHECK_BUDGET_S", str(60 * 60)))
PER_PAPER_BUILD_S = 20 * 60
TASKS_PER_PAPER = 12
HOLDOUT_FRACTION = 0.2
CHUNK = 24_000

DECL = re.compile(
    r"(?m)^(?P<attrs>(?:@\[[^\]]*\]\s*\n)*)(?P<mods>(?:private |protected |noncomputable )*)"
    r"(?P<kind>theorem|lemma)\s+(?P<name>[^\s:({\[]+)")
TOP_LEVEL = re.compile(r"(?m)^(?:@\[|theorem |lemma |def |abbrev |instance |structure |class |"
                       r"inductive |namespace |end |section |open |variable |noncomputable |"
                       r"private |protected |set_option |attribute |example |/--|/-|--|#|universe )")


def h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def task_key(t: dict) -> str:
    """Unique task id: bare names repeat across namespaces in one file (Glivenko.lean, #16366),
    so the declaration's start offset is part of the key."""
    return "lean26:" + h(f"{t['file']}::{t['name']}::{t['span'][0]}")[:12]


def legacy_task_key(t: dict) -> str:
    return "lean26:" + h(t["file"] + "::" + t["name"])[:12]


def rank(key: str) -> str:
    return h(f"{SEED}:{key}")


def emit(tag: str, payload) -> None:
    """Print payload as <32 KiB JSON lines; lists are chunked, other values printed whole."""
    if isinstance(payload, list):
        chunk, size, part = [], 0, 0
        for item in payload:
            enc = json.dumps(item, sort_keys=True, separators=(",", ":"))
            if chunk and size + len(enc) > CHUNK:
                print(f"STAGE0 {tag} {part} " + json.dumps(chunk, separators=(",", ":")), flush=True)
                chunk, size, part = [], 0, part + 1
            chunk.append(item)
            size += len(enc) + 1
        print(f"STAGE0 {tag} {part} " + json.dumps(chunk, separators=(",", ":")), flush=True)
        print(f"STAGE0 {tag}_DONE " + json.dumps({"parts": part + 1, "items": len(payload)}), flush=True)
    else:
        print(f"STAGE0 {tag} " + json.dumps(payload, sort_keys=True, separators=(",", ":")), flush=True)


def sh(cmd, cwd=None, env=None, timeout=None, check=True, *, lock_fd=None):
    """Run cmd in its own session; on timeout kill the whole group (lake's download/lean children
    otherwise keep writing into dirs we are about to delete: f2a63844 #16573), then re-raise."""
    start = time.perf_counter()
    with subprocess.Popen(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, start_new_session=True,
                          pass_fds=(() if lock_fd is None else (lock_fd,))) as proc:
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            raise subprocess.TimeoutExpired(cmd, timeout, output=out) from None
    if check and proc.returncode:
        raise RuntimeError(f"command failed rc={proc.returncode}: {cmd}\n{out[-4000:]}")
    return proc.returncode, out, time.perf_counter() - start


def pinned_clone(url: str, sha: str, dest: Path) -> None:
    dest.mkdir(parents=True)
    for cmd in (["git", "init", "--quiet"], ["git", "remote", "add", "origin", url],
                ["git", "fetch", "--quiet", "--depth=1", "origin", sha],
                ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"]):
        sh(cmd, cwd=dest)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if actual != sha:
        raise RuntimeError(f"{url}: expected {sha}, got {actual}")


# ----------------------------------------------------------------------------- GigaLean


def pin_gigalean(root: Path) -> dict:
    repo = root / "gigalean"
    pinned_clone(GIGALEAN_URL, GIGALEAN_SHA, repo)
    manifest = json.loads((repo / "index" / "manifest.json").read_text())
    shards = manifest["shards"]
    index_hash = hashlib.sha256()
    for path in sorted((repo / "index").rglob("*")):
        if path.is_file():
            index_hash.update(path.relative_to(repo).as_posix().encode())
            index_hash.update(hashlib.sha256(path.read_bytes()).digest())
    readme = (repo / "README.md").read_text()
    mega = re.search(r"@\[megatheorem\]` Axioms\*\* \| \*\*([\d,]+)\*\*.*?`([\d,]+)` corollary", readme)
    pin = {
        "sha": GIGALEAN_SHA,
        "lean4_total_files": manifest["lean4_total_files"],
        "total_formal_files": manifest["total_formal_files"],
        "total_papers": manifest["total_papers"],
        "shard_repos": len(shards),
        "megatheorem_axiom_files": int(mega[1].replace(",", "")) if mega else None,
        "megatheorem_corollary_files": int(mega[2].replace(",", "")) if mega else None,
        "index_sha256": index_hash.hexdigest(),
        "formal_papers_2026_head": next(s["head_sha"] for s in shards
                                         if s["repo"] == "google-deepmind/formal-papers-2026"),
        "checks": {
            "lean4_files_match": manifest["lean4_total_files"] == GIGALEAN_LEAN4_FILES,
            "shard_repos_match": len(shards) == GIGALEAN_SHARD_REPOS,
        },
    }
    if pin["formal_papers_2026_head"] != PAPERS_SHA:
        raise RuntimeError("GigaLean pins a different formal-papers-2026 head")
    return pin


def gigalean_paths(root: Path, repo_name: str) -> set[str]:
    manifest = json.loads((root / "gigalean" / "index" / "manifest.json").read_text())
    shard = next(s for s in manifest["shards"] if s["repo"] == repo_name)
    paths = set()
    for rel in shard["files"]:
        with gzip.open(root / "gigalean" / rel, "rt") as fh:
            for line in fh:
                paths.add(json.loads(line)["p"])
    return paths


# ----------------------------------------------------------------------------- papers


def paper_dirs(repo: Path) -> list[Path]:
    return sorted(p.parent for p in repo.glob("*/*/lakefile.toml"))


def paper_key(paper: Path) -> tuple[str, str]:
    toolchain = (paper / "lean-toolchain").read_text().strip()
    lock = json.loads((paper / "lake-manifest.json").read_text())
    pkgs = sorted((p["name"], p.get("rev", "")) for p in lock["packages"])
    return toolchain, h(json.dumps(pkgs))


def arxiv_yymm(paper: Path) -> int | None:
    m = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}", paper.name)
    return int(m[1] + m[2]) if paper.parent.name == "arxiv" and m else None


COMMENT_TOKEN = re.compile(r"/-|-/|--[^\n]*")


def strip_comments(src: str) -> str:
    """Blank out (nested) block and line comments, preserving offsets and newlines."""
    out, depth, last = [], 0, 0
    for m in COMMENT_TOKEN.finditer(src):
        tok = m[0]
        if depth == 0 and tok == "-/":
            continue
        seg = src[last:m.start()]
        out.append(re.sub(r"[^\n]", " ", seg) if depth else seg)
        if tok == "/-":
            depth += 1
        elif tok == "-/":
            depth -= 1
        elif depth == 0:
            pass  # line comment outside blocks: blanked below
        out.append(re.sub(r"[^\n]", " ", tok) if (depth or tok in ("/-", "-/") or tok.startswith("--"))
                   else tok)
        last = m.end()
    seg = src[last:]
    out.append(re.sub(r"[^\n]", " ", seg) if depth else seg)
    return "".join(out)


def extract_tasks(paper: Path, repo_root: Path) -> list[dict]:
    """Top-level tactic proofs: statement ends in `:= by`, proof is the indented block after it."""
    tasks = []
    for file in sorted(paper.rglob("*.lean")):
        if ".lake" in file.parts:
            continue
        src = file.read_text(encoding="utf-8", errors="replace")
        clean = strip_comments(src)
        if len(clean) != len(src):
            continue
        for m in DECL.finditer(clean):
            if "megatheorem" in m["attrs"]:
                continue
            start = m.start("mods")
            nxt = TOP_LEVEL.search(clean, m.end())
            end = nxt.start() if nxt else len(clean)
            body = clean[start:end].rstrip()
            sep = body.find(":= by")
            if sep < 0 or ":=" in body[:sep]:
                continue
            proof = body[sep + len(":= by"):]
            proof_lines = [ln for ln in proof.splitlines() if ln.strip()]
            statement = body[:sep].rstrip()
            if not (2 <= len(proof_lines) <= 30) or "sorry" in body or len(statement) > 2500:
                continue
            if any(ln and not ln[0].isspace() for ln in proof.splitlines()[1:] if ln.strip()):
                continue
            # End at the last code character: `src[start:end].rstrip()` kept the NEXT declaration's
            # docstring, which the checker then indented into the reference proof (33/48 ref controls
            # failed in dd5ab1ce).
            abs_end = start + len(body)
            tasks.append({
                "paper": paper.relative_to(repo_root).as_posix(),
                "file": file.relative_to(repo_root).as_posix(),
                "name": m["name"],
                "kind": m["kind"],
                "line": src.count("\n", 0, start) + 1,
                "span": [start, abs_end],
                "statement": statement,
                "statement_sha256": h(re.sub(r"\s+", " ", statement.split(m["name"], 1)[-1]).strip()),
                "proof_lines": len(proof_lines),
                "proof_sha256": h(proof.strip()),
                "file_sha256": h(src),
            })
    return tasks


# ----------------------------------------------------------------------------- Lean


def install_lean(scratch: Path, env: dict, toolchain: str, *, lock_fd=None) -> Path:
    bin_dir = Path(env["ELAN_HOME"]) / "bin"
    if not all((bin_dir / name).is_file() for name in ("elan", "lake")):
        host = platform.system(), platform.machine()
        target = ELAN_TARGETS.get(host)
        if target is None:
            raise RuntimeError(f"No pinned elan installer for {host}")
        archive = scratch / "elan.tar.gz"
        urlretrieve(f"{ELAN_RELEASE}/elan-{target}.tar.gz", archive)
        with tarfile.open(archive) as bundle:
            bundle.extract("elan-init", path=scratch, filter="data")
        sh([str(scratch / "elan-init"), "--default-toolchain", "none", "--no-modify-path", "-y"],
           env=env, lock_fd=lock_fd)
    env["PATH"] = os.pathsep.join((str(bin_dir), env["PATH"]))
    _, version, _ = sh([str(bin_dir / "elan"), "run", "--install", toolchain, "lake", "--version"],
                       env=env, lock_fd=lock_fd)
    emit("LEAN_TOOLCHAIN", {"pin": toolchain, "lake_version": version.strip()})
    return bin_dir / "lake"


def lean_options(paper: Path) -> list[str]:
    """Non-linter [leanOptions] from the paper's lakefile, as `-D` flags (warnings stay warnings)."""
    text = (paper / "lakefile.toml").read_text()
    block = re.search(r"(?ms)^\[leanOptions\]\n(.*?)(?:^\[|\Z)", text)
    flags = []
    for line in (block[1].splitlines() if block else []):
        m = re.fullmatch(r"\s*([A-Za-z][\w.]*)\s*=\s*(\S+)\s*", line)
        if not m or m[1].startswith(("weak.", "linter.")) or m[1] in {"warningAsError", "warn.sorry"}:
            continue
        flags.append(f"-D{m[1]}={m[2].strip('\"')}")
    return flags


STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
AXIOMS_LINE = re.compile(r"depends on axioms: \[(.*?)\]", re.S)


def axioms_report(out: str) -> list[str] | None:
    """Axioms named by the single `#print axioms` we append; [] if none; None unless exactly one
    report is present (an earlier `#print axioms` in the file must not be read as this task's)."""
    reports = AXIOMS_LINE.findall(out)
    none = out.count("does not depend on any axioms")
    if len(reports) + none != 1:
        return None
    if reports:
        return sorted(x.strip() for x in reports[0].replace("\n", " ").split(",") if x.strip())
    return []


def with_axiom_probe(src: str, a: int, b: int, decl_text: str, name: str) -> str:
    """Replace src[a:b] by decl_text and print its axioms right after it (same scope)."""
    return src[:a] + decl_text.rstrip() + f"\n\n#print axioms {name}\n" + src[b:]


def check_sorry_variant(lake: Path, paper: Path, env: dict, repo_root: Path, task: dict,
                        lean_path: str, work: Path, deadline: float) -> dict:
    if time.perf_counter() > deadline:
        return {"ok": False, "first_error": "skipped_check_budget", "seconds": 0.0}
    src = (repo_root / task["file"]).read_text(encoding="utf-8")
    a, b = task["span"]
    # Whether `lean` emits a "declaration uses 'sorry'" warning here is unverified (ddf5ea08 kept only
    # parsed fields, #16650), so the gate never relies on warning text: the statement elaborates iff
    # rc 0, no errors, and the kernel axiom report includes sorryAx.
    variant = with_axiom_probe(src, a, b, task["statement"] + " := by\n  sorry", task["name"])
    tmp = work / f"{task_key(task)[7:]}.lean"
    tmp.write_text(variant, encoding="utf-8")
    lean = str(lake.with_name("lean"))
    rc, out, dt = sh([lean, *lean_options(paper), str(tmp)], cwd=paper, env=env | {"LEAN_PATH": lean_path},
                     timeout=600, check=False)
    tmp.unlink(missing_ok=True)
    errors = [ln for ln in out.splitlines() if ": error" in ln]
    axioms = axioms_report(out)
    ok = rc == 0 and not errors and axioms is not None and "sorryAx" in axioms
    first = errors[0][:300] if errors else (None if ok else f"axioms_report={axioms}")
    return {"rc": rc, "errors": len(errors), "axioms": axioms, "seconds": round(dt, 2), "ok": ok,
            "first_error": first}


def run(repo_root_dir: Path) -> None:
    reporter.plan([
        {"phase": "gigalean_pin", "of": 1, "unit": "repos"},
        {"phase": "paper_scan", "of": 1, "unit": "repos"},
        {"phase": "lean_setup", "of": 1, "unit": "workspaces"},
        {"phase": "paper_build", "of": MAX_BUILD_PAPERS, "unit": "papers"},
        {"phase": "task_check", "of": 1, "unit": "tasks"},
        {"phase": "splits", "of": 1, "unit": "audits"},
    ])
    t0 = time.perf_counter()
    root = Path(os.environ.get("STAGE0_WORK", "/tmp/clm-stage0"))
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    p = reporter.progress(total=1, phase="gigalean_pin", unit="repos", interval=0.0)
    pin = pin_gigalean(root)
    emit("GIGALEAN_PIN", pin)
    p.step(1, gigalean_lean4_files=pin["lean4_total_files"], gigalean_shards=pin["shard_repos"])

    p.phase("paper_scan", total=1, unit="repos")
    repo = root / "formal-papers-2026"
    pinned_clone(PAPERS_URL, PAPERS_SHA, repo)
    papers = paper_dirs(repo)
    groups = collections.Counter(paper_key(pp) for pp in papers)
    (toolchain, lock_key), group_n = groups.most_common(1)[0]
    emit("TOOLCHAIN_GROUPS", [{"toolchain": t, "lock": k[:16], "papers": n} for (t, k), n in groups.most_common()])
    pinned = [pp for pp in papers if paper_key(pp) == (toolchain, lock_key)]
    cutoff = CUTOFF_YYMM
    post = [pp for pp in pinned if (arxiv_yymm(pp) or 0) >= cutoff]
    while len(post) < MIN_POST_CUTOFF_PAPERS and cutoff > 2601:
        cutoff -= 1
        post = [pp for pp in pinned if (arxiv_yymm(pp) or 0) >= cutoff]
    yymm_hist = collections.Counter(arxiv_yymm(pp) for pp in pinned)
    lock = json.loads((pinned[0] / "lake-manifest.json").read_text())
    pinned_lock = {pk["name"]: pk.get("rev") for pk in lock["packages"]}
    # Extract only along the deterministic hash order until enough usable papers are found.
    candidates = {}
    for pp in sorted(post, key=lambda q: rank(q.relative_to(repo).as_posix())):
        candidates[pp] = extract_tasks(pp, repo)
        if sum(len(v) >= 3 for v in candidates.values()) >= 3 * MAX_BUILD_PAPERS:
            break
    scan = {
        "papers_total": len(papers), "toolchain": toolchain, "lock_key": lock_key,
        "pinned_group_papers": group_n, "cutoff_yymm": cutoff, "post_cutoff_papers": len(post),
        "papers_scanned": len(candidates),
        "post_cutoff_with_tasks": sum(1 for v in candidates.values() if v),
        "candidate_tasks": sum(len(v) for v in candidates.values()),
        "yymm_hist": {str(k): v for k, v in sorted(yymm_hist.items(), key=lambda kv: kv[0] or 0)},
        "package_lock": pinned_lock,
    }
    emit("PAPER_SCAN", scan)
    p.step(1, post_cutoff_papers=len(post), candidate_tasks=scan["candidate_tasks"])

    # Deterministic paper order; holdout assignment by hash rank, fixed before any build outcome.
    usable = sorted((pp for pp, v in candidates.items() if len(v) >= 3),
                    key=lambda pp: rank(pp.relative_to(repo).as_posix()))
    order = usable[:MAX_BUILD_PAPERS]
    n_hold = max(1, round(HOLDOUT_FRACTION * len(order)))
    holdout_ids = {pp.relative_to(repo).as_posix() for pp in order[:n_hold]}

    p.phase("lean_setup", total=1, unit="workspaces")
    env = os.environ | {"ELAN_HOME": str(root / "elan"), "LAKE_CACHE_DIR": str(root / "lake-cache"),
                        "LAKE_ARTIFACT_CACHE": "true", "LAKE_RESTORE_ARTIFACTS": "true",
                        "XDG_CACHE_HOME": str(root / "xdg")}
    lake = install_lean(root, env, toolchain)
    canonical = order[0]
    _, _, dt_pkg = sh([str(lake), "--no-ansi", "exe", "cache", "get"], cwd=canonical, env=env, timeout=3600)
    packages = canonical / ".lake" / "packages"
    emit("LEAN_SETUP", {"cpus": os.cpu_count(), "canonical": canonical.relative_to(repo).as_posix(), "cache_get_s": round(dt_pkg, 1),
                        "packages": sorted(x.name for x in packages.iterdir())})
    p.step(1, cache_get_s=round(dt_pkg, 1))

    p.phase("paper_build", total=len(order), unit="papers")
    built, build_rows = [], []
    build_start = time.perf_counter()
    for i, pp in enumerate(order, 1):
        pid = pp.relative_to(repo).as_posix()
        if time.perf_counter() - build_start > BUILD_BUDGET_S:
            build_rows.append({"paper": pid, "status": "skipped_budget"})
            p.step(i)
            continue
        if pp is not canonical:
            (pp / ".lake").mkdir(exist_ok=True)
            if not (pp / ".lake" / "packages").exists():
                (pp / ".lake" / "packages").symlink_to(packages, target_is_directory=True)
        try:
            rc, out, dt = sh([str(lake), "--no-ansi", "build"], cwd=pp, env=env,
                             timeout=PER_PAPER_BUILD_S, check=False)
        except subprocess.TimeoutExpired:
            rc, out, dt = -9, "timeout", PER_PAPER_BUILD_S
        status = "built" if rc == 0 else "failed"
        row = {"paper": pid, "status": status, "build_s": round(dt, 1), "holdout": pid in holdout_ids,
               "candidates": len(candidates[pp])}
        if rc:
            row["tail"] = out[-600:]
        build_rows.append(row)
        if rc == 0:
            built.append(pp)
        p.row("paper_build", paper=pid, ok=int(rc == 0), build_s=round(dt, 1))
        p.step(i, built=len(built))
    emit("PAPER_BUILDS", build_rows)

    p.phase("task_check", total=1, unit="tasks")
    sel = []
    for pp in built:
        tasks = sorted(candidates[pp], key=lambda t: rank(t["file"] + "::" + t["name"]))
        sel.extend(tasks[:TASKS_PER_PAPER])
    lean_path = subprocess.check_output([str(lake), "env", "printenv", "LEAN_PATH"], cwd=canonical,
                                        env=env, text=True).strip()
    work = root / "variants"
    work.mkdir()
    checked = []
    p.phase("task_check", total=len(sel), unit="tasks")
    workers = max(2, os.cpu_count() or 4)
    deadline = time.perf_counter() + CHECK_BUDGET_S
    with cf.ThreadPoolExecutor(workers) as pool:
        futs = {}
        for t in sel:
            paper_dir = repo / t["paper"]
            paper_lp = os.pathsep.join([str(paper_dir / ".lake" / "build" / "lib" / "lean"), lean_path])
            futs[pool.submit(check_sorry_variant, lake, paper_dir, env, repo, t, paper_lp, work, deadline)] = t
        for n, fut in enumerate(cf.as_completed(futs), 1):
            t = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "first_error": repr(exc)[:300]}
            checked.append(t | {"check": res})
            p.step(n, verified=sum(c["check"]["ok"] for c in checked))

    p.phase("splits", total=1, unit="audits")
    ok = [c for c in checked if c["check"]["ok"]]
    for c in ok:
        c["split"] = "holdout" if c["paper"] in holdout_ids else "curriculum"
        c["task_id"] = task_key(c)
        # Order stays on the pre-#16366 key so the calibration order and max_tasks truncation of
        # runs launched before the id fix are reproduced exactly (equal-key ties break by id).
        c["base_rank"] = rank(legacy_task_key(c))
    if len({c["task_id"] for c in ok}) != len(ok):
        raise SystemExit("duplicate task_id in Stage 0 output")
    cur = [c for c in ok if c["split"] == "curriculum"]
    hold = [c for c in ok if c["split"] == "holdout"]
    stmt_overlap = {c["statement_sha256"] for c in cur} & {c["statement_sha256"] for c in hold}
    proof_overlap = {c["proof_sha256"] for c in cur} & {c["proof_sha256"] for c in hold}
    giga_paths = gigalean_paths(root, "google-deepmind/formal-papers-2026")
    hold_files = sorted({c["file"] for c in hold} | {
        f.relative_to(repo).as_posix() for pid in holdout_ids for f in (repo / pid).rglob("*.lean")
        if ".lake" not in f.relative_to(repo).parts})  # build deps are shared packages, not holdout content
    in_index = sum(f in giga_paths for f in hold_files)
    audit = {
        "verified_tasks": len(ok), "checked_tasks": len(checked), "curriculum_tasks": len(cur),
        "holdout_tasks": len(hold), "curriculum_papers": len({c["paper"] for c in cur}),
        "holdout_papers": len({c["paper"] for c in hold}),
        "holdout_statement_overlap": len(stmt_overlap), "holdout_proof_overlap": len(proof_overlap),
        "holdout_files": len(hold_files), "holdout_files_in_gigalean_index": in_index,
        "subcall_denylist_required": in_index > 0,
        "toolchain": toolchain, "papers_sha": PAPERS_SHA, "gigalean_sha": GIGALEAN_SHA,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    emit("SPLIT_AUDIT", audit)
    emit("SUBCALL_DENYLIST", [{"repo": "google-deepmind/formal-papers-2026", "path": f} for f in hold_files])
    keep = ("task_id", "split", "paper", "file", "name", "kind", "line", "span", "statement_sha256",
            "proof_sha256", "file_sha256", "proof_lines", "base_rank")
    tasks_out = sorted(({k: c[k] for k in keep} | {"check_s": c["check"]["seconds"],
                                                    "axioms": c["check"]["axioms"]} for c in ok),
                       key=lambda c: c["base_rank"])
    emit("LEAN_TASKS", tasks_out)
    fails = collections.Counter((c["check"].get("first_error") or "no_sorryAx_report")[:80]
                                for c in checked if not c["check"]["ok"])
    emit("CHECK_FAILURES", [{"error": k, "n": v} for k, v in fails.most_common(15)])
    p.step(1, verified_tasks=len(ok), holdout_overlap=len(stmt_overlap) + len(proof_overlap),
           curriculum_tasks=len(cur), holdout_tasks=len(hold))


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2])
