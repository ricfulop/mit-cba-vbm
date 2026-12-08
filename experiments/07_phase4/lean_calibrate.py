"""Base pass@1 calibration of the Stage 0 Lean curriculum on one model (1x B200, vLLM image).

Config: experiments/07_phase4/lean_calib_config.json -> {"model": ..., "manifest": ..., "max_tasks": N}.
Manifest: the LEAN_TASKS list from Stage 0 run 9d31dd35 (task_id, paper, file, span, file_sha256, ...).

Pipeline (CPU Lean work overlaps GPU model load):
  thread A: apt git -> elan + Lean -> sparse clone of the manifest's papers at the pinned SHA ->
            `lake exe cache get` once -> `lake build` every paper on the shared package tree.
  main:     `vllm serve` the model, greedy pass@1 tactic proof per task (thinking disabled).
  then:     each proof is substituted into the pinned file and checked with `lean` (paper LEAN_PATH);
            accepted iff rc 0, no error lines, a `#print axioms` report using only propext/Classical.choice/
            Quot.sound (sorryAx and e.g. Lean.ofReduceBool fail closed), and no sorry/admit text.
Controls per paper: the reference proof must be accepted and `sorry` must be rejected.
Output: `CALIB` chunked JSON lines (<24 KiB) with per-task pass, per-split pass@1, and the
curricula.calibrate() kept set (<35% running mean).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import orx_run as reporter  # noqa: E402
import stage0_lean_curriculum as s0  # noqa: E402
from curricula import calibrate  # noqa: E402

CFG = json.loads((HERE / "lean_calib_config.json").read_text())
MODEL = CFG["model"]
PORT = 8000
PREFIX_CHARS = int(CFG.get("prefix_chars", 16000))
MAX_TOKENS = int(CFG.get("max_tokens", 1024))
SYSTEM = ("You are an expert Lean 4 and Mathlib prover. Complete the proof of the final theorem. "
          "Reply with only the tactic block that follows `:= by`, inside one ```lean code block.")


def emit(tag, payload):
    s0.emit(tag, payload)


def load_manifest():
    path = HERE / CFG["manifest"]
    tasks = json.loads(path.read_text())
    tasks = sorted(tasks, key=lambda t: (t["base_rank"], t["task_id"]))
    if len({t["task_id"] for t in tasks}) != len(tasks):  # gens/results are keyed by task_id (#16366)
        raise SystemExit(f"{path.name}: duplicate task_id; regenerate with stage0_lean_curriculum.task_key")
    return tasks[: int(CFG.get("max_tasks", len(tasks)))]


# ----------------------------------------------------------------------------- Lean side


class LeanSide(threading.Thread):
    def __init__(self, root: Path, papers: list[str], *, cache: Path | None = None,
                 lock_fd: int | None = None, expected_toolchain: str | None = None):
        super().__init__(daemon=True)
        self.root, self.papers = root, papers
        self.built: dict[str, bool] = {}
        self.info: dict = {}
        self.error: str | None = None
        self.lock_fd = lock_fd
        self.expected_toolchain = expected_toolchain
        cache_root = cache if cache is not None else root
        self.env = os.environ | {"ELAN_HOME": str(cache_root / "elan"), "XDG_CACHE_HOME": str(cache_root / "xdg"),
                                 "LAKE_CACHE_DIR": str(cache_root / "lake-cache"), "LAKE_ARTIFACT_CACHE": "true",
                                 "LAKE_RESTORE_ARTIFACTS": "true"}
        if cache is not None:
            self.env["MATHLIB_CACHE_DIR"] = str(cache / "mathlib")
        self.repo = root / "formal-papers-2026"
        self.lake: Path | None = None
        self.lean_path = ""

    def run(self):
        try:
            t = time.perf_counter()
            if not shutil.which("git"):
                subprocess.run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git",
                               shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            self.info["git_s"] = round(time.perf_counter() - t, 1)
            self.repo.mkdir(parents=True)
            for cmd in (["git", "init", "--quiet"], ["git", "remote", "add", "origin", s0.PAPERS_URL],
                        ["git", "sparse-checkout", "set", "--no-cone", *[f"/{p}/" for p in self.papers]],
                        ["git", "fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", s0.PAPERS_SHA],
                        ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"]):
                s0.sh(cmd, cwd=self.repo)
            self.info["clone_s"] = round(time.perf_counter() - t, 1)
            toolchain = (self.repo / self.papers[0] / "lean-toolchain").read_text().strip()
            if self.expected_toolchain is not None:
                for paper in self.papers:
                    if (self.repo / paper / "lean-toolchain").read_text().strip() != self.expected_toolchain:
                        raise RuntimeError(f"{paper}: toolchain differs from the frozen pin")
            self.lake = s0.install_lean(self.root, self.env, toolchain, lock_fd=self.lock_fd)
            canonical = self.repo / self.papers[0]
            _, _, dt = s0.sh([str(self.lake), "--no-ansi", "exe", "cache", "get"], cwd=canonical,
                             env=self.env, timeout=3600, lock_fd=self.lock_fd)
            self.info["cache_get_s"] = round(dt, 1)
            packages = canonical / ".lake" / "packages"
            _, lean_path, _ = s0.sh([str(self.lake), "env", "printenv", "LEAN_PATH"], cwd=canonical,
                                    env=self.env, timeout=60, lock_fd=self.lock_fd)
            self.lean_path = lean_path.strip()
            for pid in self.papers:
                pp = self.repo / pid
                if pp != canonical:
                    (pp / ".lake").mkdir(exist_ok=True)
                    if not (pp / ".lake" / "packages").exists():
                        (pp / ".lake" / "packages").symlink_to(packages, target_is_directory=True)
                try:
                    rc, _, dt = s0.sh([str(self.lake), "--no-ansi", "build"], cwd=pp, env=self.env,
                                      timeout=s0.PER_PAPER_BUILD_S, check=False, lock_fd=self.lock_fd)
                except subprocess.TimeoutExpired:
                    rc, dt = -9, s0.PER_PAPER_BUILD_S
                self.built[pid] = rc == 0
                print(f"CALIB_BUILD {json.dumps({'paper': pid, 'ok': rc == 0, 'build_s': round(dt, 1)})}", flush=True)
            self.info["lean_total_s"] = round(time.perf_counter() - t, 1)
        except Exception as exc:  # noqa: BLE001
            self.error = repr(exc)[:2000]

    def check(self, task: dict, proof: str, *, reject_placeholder_text: bool = True) -> dict:
        src = (self.repo / task["file"]).read_text(encoding="utf-8")
        a, b = task["span"]
        statement = task["statement"]
        body = render_proof_body(proof)
        variant = s0.with_axiom_probe(src, a, b, statement + " := by\n" + body, task["name"])
        tmp = self.root / "variants" / f"{task['task_id'].replace(':', '_')}_{abs(hash(proof)) % 10**8}.lean"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(variant, encoding="utf-8")
        paper = self.repo / task["paper"]
        lp = os.pathsep.join([str(paper / ".lake" / "build" / "lib" / "lean"), self.lean_path])
        try:
            rc, out, dt = s0.sh([str(self.lake.with_name("lean")), *s0.lean_options(paper), str(tmp)],
                                cwd=paper, env=self.env | {"LEAN_PATH": lp}, timeout=300, check=False,
                                lock_fd=self.lock_fd)
        except subprocess.TimeoutExpired:
            rc, out, dt = -9, "timeout", 300.0
        tmp.unlink(missing_ok=True)
        errors = sum(": error" in ln for ln in out.splitlines())
        axioms = s0.axioms_report(out)
        banned = reject_placeholder_text and bool(re.search(r"\b(sorry|admit)\b", proof))
        # Fail closed: the kernel axiom report must exist and use only the 3 standard axioms.
        clean = axioms is not None and set(axioms) <= s0.STANDARD_AXIOMS
        return {"pass": rc == 0 and errors == 0 and clean and not banned, "rc": rc, "errors": errors,
                "axioms": axioms, "seconds": round(dt, 2)}


def split_statement(src: str, span: list[int]) -> tuple[str, str]:
    # Trim trailing comments (a following declaration's docstring) even on pre-fix manifests.
    end = span[0] + len(s0.strip_comments(src)[span[0]:span[1]].rstrip())
    body = src[span[0]:end]
    sep = body.find(":= by")
    return body[:sep].rstrip(), body[sep + len(":= by"):]


# ----------------------------------------------------------------------------- model side


def start_vllm() -> subprocess.Popen:
    if CFG.get("pip"):  # e.g. tiktoken for the Qwen4 tokenizer; never upgrades torch/vllm
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *CFG["pip"]], check=False)
    cmd = ["vllm", "serve", MODEL, "--dtype", "bfloat16", "--max-model-len", str(CFG.get("max_model_len", 32768)),
           "--gpu-memory-utilization", str(CFG.get("gpu_memory_utilization", 0.85)), "--port", str(PORT),
           *(["--language-model-only"] if CFG.get("language_model_only", True) else []),
           *CFG.get("vllm_extra", [])]
    print("CALIB_VLLM_CMD " + json.dumps(cmd), flush=True)
    log = open("/tmp/vllm.log", "w")
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def wait_ready(proc, timeout=2400):
    t = time.perf_counter()
    while time.perf_counter() - t < timeout:
        if proc.poll() is not None:
            raise RuntimeError("vllm exited: " + Path("/tmp/vllm.log").read_text()[-3000:])
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
            return round(time.perf_counter() - t, 1)
        except Exception:  # noqa: BLE001
            time.sleep(5)
    raise RuntimeError("vllm not ready: " + Path("/tmp/vllm.log").read_text()[-3000:])


def generate(prompt: str) -> tuple[str, dict]:
    req = {"model": MODEL, "temperature": 0.0, "max_tokens": MAX_TOKENS,
           "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
           "chat_template_kwargs": {"enable_thinking": False}}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(r, timeout=600).read())
    text = out["choices"][0]["message"]["content"] or ""
    return extract_proof(text), {"finish": out["choices"][0].get("finish_reason"), "tokens": out.get("usage", {}).get("completion_tokens")}


def extract_proof(text: str) -> str:
    """Model answer -> tactic block for LeanSide.check: last ```lean fence (or the raw text), minus a
    restated `theorem ... := by` header and a leading bare `by`. Shared by every arm that scores Lean."""
    m = re.findall(r"```(?:lean4?|)\s*\n(.*?)```", text, flags=re.S)
    proof = m[-1] if m else text
    head = re.match(r"\s*(?:theorem|lemma)\b.*?:=\s*by\b", proof, flags=re.S)
    if head:
        proof = proof[head.end():]
    return re.sub(r"^\s*by\s*\n", "", proof, count=1)


def render_proof_body(proof: str) -> str:
    return textwrap.indent(textwrap.dedent(proof.strip("\n")), "  ")


def make_prompt(src: str, task: dict) -> str:
    a = task["span"][0]
    header_end = 0
    for m in re.finditer(r"(?m)^import .*$", src):
        header_end = m.end()
    header = src[:header_end]
    body = src[header_end:a]
    if len(body) > PREFIX_CHARS:
        body = "\n-- [earlier declarations omitted]\n" + body[-PREFIX_CHARS:]
    return (f"File `{task['file']}` (Lean 4, Mathlib):\n```lean\n{header}{body}{task['statement']} := by\n```\n"
            "Write the tactic proof.")


def main():
    reporter.plan([{"phase": "serve", "of": 1, "unit": "models"}, {"phase": "generate", "of": 1, "unit": "tasks"},
                   {"phase": "lean_wait", "of": 1, "unit": "papers"}, {"phase": "score", "of": 1, "unit": "tasks"}])
    t0 = time.perf_counter()
    tasks = load_manifest()
    papers = sorted({t["paper"] for t in tasks}, key=lambda p: min(x["base_rank"] for x in tasks if x["paper"] == p))
    root = Path("/tmp/calib")
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir()
    lean = LeanSide(root, papers)
    lean.start()

    p = reporter.progress(total=1, phase="serve", unit="models", interval=0.0)
    proc = start_vllm()
    ready_s = wait_ready(proc)
    emit("CALIB_SERVE", {"model": MODEL, "ready_s": ready_s})
    p.step(1, vllm_ready_s=ready_s)

    # prompts need file text: wait for the sparse clone only (fast), not for builds
    while not (lean.repo / ".git").exists() or "clone_s" not in lean.info:
        if lean.error:
            raise RuntimeError(lean.error)
        time.sleep(2)
    for t in tasks:
        src = (lean.repo / t["file"]).read_text(encoding="utf-8")
        if s0.h(src) != t["file_sha256"]:
            raise RuntimeError(f"file hash mismatch for {t['file']}")
        t["statement"], t["reference_proof"] = split_statement(src, t["span"])
        t["prompt"] = make_prompt(src, t)

    p.phase("generate", total=len(tasks), unit="tasks")
    gens: dict[str, tuple[str, dict]] = {}
    with cf.ThreadPoolExecutor(32) as pool:
        futs = {pool.submit(generate, t["prompt"]): t for t in tasks}
        for n, f in enumerate(cf.as_completed(futs), 1):
            t = futs[f]
            try:
                gens[t["task_id"]] = f.result()
            except Exception as exc:  # noqa: BLE001
                gens[t["task_id"]] = ("", {"error": repr(exc)[:200]})
            p.step(n)
    proc.terminate()

    p.phase("lean_wait", total=len(papers), unit="papers")
    while lean.is_alive():
        p.step(len(lean.built), built=sum(lean.built.values()))
        time.sleep(20)
    if lean.error:
        raise RuntimeError(lean.error)
    emit("CALIB_LEAN", lean.info | {"built": sum(lean.built.values()), "papers": len(papers)})

    p.phase("score", total=len(tasks), unit="tasks")
    results, controls = [], []
    first = {}
    for t in tasks:
        first.setdefault(t["paper"], t)
    jobs = [(t, "model", gens[t["task_id"]][0]) for t in tasks if lean.built.get(t["paper"])]
    jobs += [(t, "ref_control", t["reference_proof"]) for t in first.values() if lean.built.get(t["paper"])]
    jobs += [(t, "sorry_control", "sorry") for t in first.values() if lean.built.get(t["paper"])]
    with cf.ThreadPoolExecutor(max(2, os.cpu_count() or 4)) as pool:
        futs = {pool.submit(lean.check, t, proof): (t, kind) for t, kind, proof in jobs}
        n = 0
        for f in cf.as_completed(futs):
            t, kind = futs[f]
            r = f.result()
            row = {"task_id": t["task_id"], "split": t["split"], "paper": t["paper"], "kind": kind,
                   "file": t["file"], "name": t["name"], "span": t["span"], **r}
            if kind == "model":
                row |= gens[t["task_id"]][1]
                results.append(row)
                n += 1
                p.step(n, passed=sum(x["pass"] for x in results))
            else:
                controls.append(row)
    for t in tasks:
        if not lean.built.get(t["paper"]):
            results.append({"task_id": t["task_id"], "split": t["split"], "paper": t["paper"], "kind": "model",
                            "pass": None, "skipped": "paper_build_failed"})

    scored = [r for r in results if r["pass"] is not None]
    by_split = {}
    for sp in ("curriculum", "holdout"):
        xs = [r for r in scored if r["split"] == sp]
        by_split[sp] = {"n": len(xs), "pass": sum(r["pass"] for r in xs),
                        "pass_at_1": round(sum(r["pass"] for r in xs) / max(1, len(xs)), 4)}
    base_pass = {r["task_id"]: float(r["pass"]) for r in scored}
    kept = calibrate([t for t in tasks if t["task_id"] in base_pass], base_pass, 0.35)
    ref_ok = sum(c["pass"] for c in controls if c["kind"] == "ref_control")
    sorry_rej = sum(not c["pass"] for c in controls if c["kind"] == "sorry_control")
    n_ctrl = len(first)
    summary = {"model": MODEL, "tasks": len(tasks), "scored": len(scored), "by_split": by_split,
               "overall_pass_at_1": round(sum(r["pass"] for r in scored) / max(1, len(scored)), 4),
               "ref_controls_accepted": f"{ref_ok}/{sum(c['kind'] == 'ref_control' for c in controls)}",
               "sorry_controls_rejected": f"{sorry_rej}/{sum(c['kind'] == 'sorry_control' for c in controls)}",
               "papers": n_ctrl, "calibrated_kept": len(kept),
               "calibrated_kept_mean": round(sum(base_pass[t["task_id"]] for t in kept) / max(1, len(kept)), 4),
               "truncated": sum(1 for r in scored if r.get("finish") == "length"),
               "elapsed_s": round(time.perf_counter() - t0, 1)}
    emit("CALIB_SUMMARY", summary)
    emit("CALIB_RESULTS", [{k: r.get(k) for k in ("task_id", "split", "pass", "errors", "finish", "tokens",
                                                  "file", "span")}
                           for r in results])
    emit("CALIB_CONTROLS", controls)
    emit("CALIB_KEPT", [t["task_id"] for t in kept])
    p.step(len(scored), base_pass_at_1=summary["overall_pass_at_1"], calibrated_kept=len(kept),
           ref_controls_ok=int(ref_ok == sum(c["kind"] == "ref_control" for c in controls)))


if __name__ == "__main__":
    main()
