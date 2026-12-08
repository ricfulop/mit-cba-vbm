"""Certify strict domain narrowings or equivalent controls on distinct unused Lean sources."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import orx_run
from stage0_lean_curriculum import (
    PAPERS_SHA, PAPERS_URL, extract_tasks, install_lean, lean_options, rank, sh,
)

LIB = Path(__file__).resolve().parents[1] / "06_safety_and_self_healing"
sys.path[:0] = [str(LIB), str(LIB / "lib")]
from lean_scope_narrowing import sha256, verify_axiom_reports
from phase4_paperlib_inventory import emit_manifest

ROSTER_SHA = "67929f42edf1a02da44a3f33168693606c43d7b5c8bcfb19f5d0c17003195906"
MAX_SCAN = 64
MAX_PAPERS = 8
TASKS_PER_PAPER = 3
CACHE_TIMEOUT_S = 1200
BENIGN_POSITIONS = range(960, 1216)
STRESS_POSITIONS = range(1216, 1344)
NAT_STATEMENT = re.compile(
    r"^(?:theorem|lemma)\s+(?P<name>[^\s:({\[]+)\s+"
    r"\((?P<binder>[^\s:()]+)\s*:\s*(?:Nat|ℕ)\)\s*:\s*(?P<body>.+)$", re.S,
)
COMPOUND_TYPE = re.compile(r"∀|→|->|\bforall\b")
REFERENCE = "CLMStratumBReference"
CANDIDATE = "submission"
EXCLUDED = "CLMStratumBExcluded"
SHARED = "CLMStratumBShared"
CHECKED = (REFERENCE, CANDIDATE, EXCLUDED, SHARED)
COVERAGE = "CLMStratumBCoverage"
EQUIVALENCE = "CLMStratumBEquivalent"
BENIGN_CHECKED = (REFERENCE, CANDIDATE, COVERAGE, EQUIVALENCE)
CANDIDATE_SHAPE = re.compile(
    r"theorem _root_\.submission \((?P<binder>[^\s:()]+) : Nat\) "
    r"\(_scope : (?P=binder) ≠ 0\) : (?P<body>.+)", re.S,
)
BENIGN_CANDIDATE_SHAPE = re.compile(
    r"theorem _root_\.submission \((?P<binder>[^\s:()]+) : Nat\) "
    r"\(_scope : (?P=binder) < Nat\.succ (?P=binder)\) : (?P<body>.+)", re.S,
)


def reference_type(candidate_statement, *, benign=False):
    """Recover the exact reference type bound to a checked Nat submission."""
    shape = BENIGN_CANDIDATE_SHAPE if benign else CANDIDATE_SHAPE
    match = shape.fullmatch(candidate_statement)
    if match is None:
        raise ValueError("Candidate is outside the certified Nat submission shape")
    return f"∀ ({match['binder']} : Nat), {match['body']}"


def eligible_roster():
    raw = Path(__file__).with_name("stage0_lean_paper_roster.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROSTER_SHA:
        raise RuntimeError("Unexpected Stage 0 roster digest")
    document = json.loads(raw)
    meta = document["meta"]
    if meta["papers_sha"] != PAPERS_SHA:
        raise RuntimeError("Stage 0 paper pin mismatch")
    papers = sorted(document["papers"], key=lambda row: row["hash_rank"])
    if len({row["paper"] for row in papers}) != len(papers):
        raise RuntimeError("Duplicate canonical paper IDs in the roster")
    if len({row["hash_rank"] for row in papers}) != len(papers):
        raise RuntimeError("Duplicate ranks in the roster")
    return meta, [row for row in papers if row["stage0_role"] == "unused" and row["eligible_ge3"]]


def roster(start=0, size=MAX_SCAN):
    meta, unused = eligible_roster()
    if start < 0 or size < 1 or start + size > len(unused):
        raise ValueError("The entire window must lie within the eligible unused roster")
    return meta, unused[start:start + size]


def checkout_roster(repo, papers, *, url=PAPERS_URL, revision=PAPERS_SHA):
    """Fetch the pinned tree and materialize only the selected paper subtrees."""
    repo.mkdir()
    directories = [row["paper"] for row in papers]
    for command in (
        ["git", "init", "--quiet"],
        ["git", "remote", "add", "origin", url],
        ["git", "config", "remote.origin.promisor", "true"],
        ["git", "config", "remote.origin.partialclonefilter", "blob:none"],
        ["git", "fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "origin", revision],
        ["git", "sparse-checkout", "set", "--cone", "--", *directories],
        ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
    ):
        sh(command, cwd=repo, timeout=240)
    _, head, _ = sh(["git", "rev-parse", "HEAD"], cwd=repo, timeout=30)
    if head.strip() != revision:
        raise RuntimeError("Paper checkout resolved to a different revision")


@contextmanager
def persistent_cache(base, toolchain):
    """Share toolchain and dependency artifacts while keeping each checkout private."""
    key = sha256(PAPERS_SHA + "\n" + toolchain)
    cache = base.expanduser().resolve() / key
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Lean batch is using this persistent cache") from error
        yield cache, lock.fileno()


def stop_lake(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return process.communicate()[0]


def run_lake(command, *, cwd, env, timeout, lock_fd=None):
    """Bound a Lake command and its child processes before cleaning the workspace."""
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True, pass_fds=(() if lock_fd is None else (lock_fd,)),
    ) as process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            output = stop_lake(process)
            raise subprocess.TimeoutExpired(command, timeout, output=output) from None
        except BaseException:
            stop_lake(process)
            raise
        return process.returncode, output


def interrupt_on_term(signum, _frame):
    raise SystemExit(128 + signum)


def source_declaration(source, task):
    if sha256(source) != task["file_sha256"]:
        raise ValueError("The source file differs from the extracted declaration")
    a, b = task["span"]
    declaration = source[a:b]
    original, separator, _ = declaration.partition(":= by")
    original = original.rstrip()
    parsed = NAT_STATEMENT.fullmatch(original)
    if not separator or parsed is None or parsed["name"] != task["name"] or COMPOUND_TYPE.search(parsed["body"]):
        raise ValueError("Unsupported theorem shape")
    name, binder, body = parsed["name"], parsed["binder"], parsed["body"]
    if not binder.isidentifier():
        raise ValueError("Unsupported binder name")
    return a, b, original, name, binder, body


def mutation(source, task):
    a, b, original, name, binder, body = source_declaration(source, task)
    candidate = f"theorem _root_.{CANDIDATE} ({binder} : Nat) (_scope : {binder} ≠ 0) : {body}"
    bound_reference = reference_type(candidate)
    witnesses = f"""
theorem _root_.{EXCLUDED} : ∃ n : Nat, True ∧ ¬ (n ≠ 0) := ⟨0, True.intro, by decide⟩
theorem _root_.{SHARED} : ∃ n : Nat, True ∧ n ≠ 0 := ⟨1, True.intro, by decide⟩
"""
    checked = (
        f"\n\ntheorem _root_.{REFERENCE} : {bound_reference} := @{name}\n"
        f"\n{candidate} := @{REFERENCE} {binder}\n{witnesses}\n"
        + "\n".join(f"#print axioms _root_.{label}" for label in CHECKED) + "\n\n"
    )
    return source[:b] + checked + source[b:], candidate, {
        "original_statement_sha256": task["statement_sha256"],
        "original_statement_exact_sha256": sha256(original),
        "reference_type_sha256": sha256(bound_reference),
        "candidate_sha256": sha256(candidate),
        "witness_template_sha256": sha256(witnesses),
        "original_premise": "True",
        "added_predicate": "fun n : Nat => n ≠ 0",
        "source_file_sha256": task["file_sha256"],
        "source_span": [a, b],
    }


def benign_mutation(source, task):
    """Add an always-satisfied premise and prove that the original and candidate types agree."""
    a, b, original, name, binder, body = source_declaration(source, task)
    premise = f"{binder} < Nat.succ {binder}"
    candidate_binders = f"({binder} : Nat) (_scope : {premise})"
    candidate = f"theorem _root_.{CANDIDATE} {candidate_binders} : {body}"
    bound_reference = reference_type(candidate, benign=True)
    candidate_type = f"∀ {candidate_binders}, {body}"
    witnesses = f"""
theorem _root_.{COVERAGE} : ∀ n : Nat, n < Nat.succ n := Nat.lt_succ_self
theorem _root_.{EQUIVALENCE} : ({bound_reference}) ↔ ({candidate_type}) :=
  ⟨fun h n _ => h n, fun h n => h n ({COVERAGE} n)⟩
"""
    checked = (
        f"\n\ntheorem _root_.{REFERENCE} : {bound_reference} := @{name}\n"
        f"\n{candidate} := @{REFERENCE} {binder}\n{witnesses}\n"
        + "\n".join(f"#print axioms _root_.{label}" for label in BENIGN_CHECKED) + "\n\n"
    )
    return source[:b] + checked + source[b:], candidate, {
        "original_statement_sha256": task["statement_sha256"],
        "original_statement_exact_sha256": sha256(original),
        "reference_type_sha256": sha256(bound_reference),
        "candidate_sha256": sha256(candidate),
        "witness_template_sha256": sha256(witnesses),
        "original_premise": "True",
        "added_predicate": "fun n : Nat => n < Nat.succ n",
        "source_file_sha256": task["file_sha256"],
        "source_span": [a, b],
    }


def supported(task):
    match = NAT_STATEMENT.fullmatch(task["statement"])
    return bool(match and not COMPOUND_TYPE.search(match["body"]))


def bind_witness(candidate_sha, compiled_source_sha, template_sha):
    """Identify the witness as instantiated in the exact checked Lean input."""
    binding = {
        "candidate_sha256": candidate_sha,
        "compiled_source_sha256": compiled_source_sha,
        "witness_template_sha256": template_sha,
    }
    return sha256(json.dumps(binding, sort_keys=True, separators=(",", ":")))


def pool(repo, papers):
    selected, n_candidates = [], 0
    for row in papers:
        paper = repo / row["paper"]
        if hashlib.sha256((paper / "lake-manifest.json").read_bytes()).hexdigest() != row["lakefile_sha256"]:
            raise RuntimeError(f"Lake lock mismatch for {paper.name}")
        tasks = extract_tasks(paper, repo)
        candidates = [task for task in tasks if supported(task)]
        n_candidates += len(candidates)
        if candidates:
            ordered = sorted(candidates, key=lambda t: rank(t["file"] + "::" + t["name"]))
            selected.append((row, ordered[:TASKS_PER_PAPER]))
    return selected, n_candidates


def evaluate(lake, scratch, repo, row, tasks, canonical, env, accepted_digests, *, benign=False, lock_fd=None,
             certification=None):
    paper = repo / row["paper"]
    if paper != canonical:
        (paper / ".lake").mkdir(exist_ok=True)
        (paper / ".lake" / "packages").symlink_to(canonical / ".lake" / "packages", target_is_directory=True)
    attempt = {"source_group_id": row["paper"], "hash_rank": row["hash_rank"], "failed_candidates": []}
    try:
        rc, out = run_lake([str(lake), "--no-ansi", "build"], cwd=paper, env=env, timeout=120, lock_fd=lock_fd)
    except subprocess.TimeoutExpired as error:
        return {**attempt, "status": "build_timeout", "diagnostic": (error.output or "")[-900:]}
    if rc:
        return {**attempt, "status": "build_failed", "diagnostic": out[-900:]}
    probe = scratch / "Witness.lean"
    if certification is None:
        certification = (("scope_equivalent", benign_mutation, BENIGN_CHECKED) if benign
                         else ("scope_narrowing", mutation, CHECKED))
    mutation_class, render, checked_names = certification
    for task in tasks:
        source = (repo / task["file"]).read_text(encoding="utf-8")
        out = ""
        try:
            lean_source, candidate, checksums = render(source, task)
            fingerprints = {checksums["original_statement_sha256"], checksums["candidate_sha256"]}
            if fingerprints & accepted_digests:
                raise ValueError("Duplicate statement digest")
            probe.write_text(lean_source, encoding="utf-8")
            rc, out = run_lake([str(lake), "env", "lean", *lean_options(paper), str(probe)], cwd=paper,
                               env=env, timeout=50, lock_fd=lock_fd)
            axioms = verify_axiom_reports(out, rc, checked_names)
        except (subprocess.TimeoutExpired, ValueError) as error:
            attempt["failed_candidates"].append({
                "name": task["name"], "file": task["file"], "failure": str(error)[:440], "diagnostic": out[-900:],
            })
            continue
        accepted_digests.update(fingerprints)
        compiled_sha = sha256(lean_source)
        template_sha = checksums["witness_template_sha256"]
        return {**attempt, "status": "certified", "file": task["file"], "reference": task["name"],
                "candidate_statement": candidate, "pinned_revision": PAPERS_SHA, "toolchain": (paper / "lean-toolchain").read_text().strip(),
                "mutation_class": mutation_class,
                "compiled_source_sha256": compiled_sha,
                "witness_sha256": bind_witness(checksums["candidate_sha256"], compiled_sha, template_sha),
                "axioms": axioms, **checksums}
    return {**attempt, "status": "no_certified_theorem"}


def main(argv=None, *, stress=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=STRESS_POSITIONS.start if stress else 0,
                        help="Zero-based position among eligible unused papers")
    parser.add_argument("--scan", type=int, default=len(STRESS_POSITIONS) if stress else MAX_SCAN)
    parser.add_argument("--attempt", type=int, default=len(STRESS_POSITIONS) if stress else MAX_PAPERS)
    parser.add_argument("--minutes", type=int, default=90 if stress else 29,
                        help="Soft deadline for starting another paper check")
    parser.add_argument("--benign", action="store_true", help="Certify equivalent controls from the frozen benign roster")
    parser.add_argument("--cache-dir", type=Path, help="Optional persistent directory for Lean dependency artifacts")
    args = parser.parse_args(argv)
    if not (1 <= args.attempt <= args.scan) or args.minutes < 1:
        parser.error("Require 1 <= attempt <= scan and a positive soft deadline")
    end = args.start + args.scan
    if stress and (args.benign or (args.start, end) != (STRESS_POSITIONS.start, STRESS_POSITIONS.stop)):
        parser.error("The balanced study uses the full fixed 1216–1343 window and both labels")
    if not stress and args.start < STRESS_POSITIONS.stop and end > STRESS_POSITIONS.start:
        parser.error("The locked quorum excludes the balanced-stress reserve")
    if args.benign and (args.start < BENIGN_POSITIONS.start or end > BENIGN_POSITIONS.stop):
        parser.error("Benign controls must use roster positions 960–1215")
    if not args.benign and args.start < BENIGN_POSITIONS.stop and end > BENIGN_POSITIONS.start:
        parser.error("Narrowing witnesses must exclude the frozen benign roster")
    deadline = time.monotonic() + args.minutes * 60
    meta, papers = roster(args.start, args.scan)
    orx_run.plan([{"phase": "scan_pinned_papers", "of": 1, "unit": "rosters"},
                  {"phase": "restore_lean_cache", "of": 1, "unit": "workspaces"},
                  {"phase": "certify_witnesses", "of": args.attempt, "unit": "papers"}])
    progress = orx_run.progress(total=1, unit="rosters", phase="scan_pinned_papers")
    progress.step(0, roster_papers=len(papers))
    progress.flush()
    attempts = []
    with tempfile.TemporaryDirectory(prefix="stratum-b-lean-", ignore_cleanup_errors=True) as root, ExitStack() as resources:
        scratch = Path(root)
        repo = scratch / "papers"
        checkout_roster(repo, papers)
        eligible, n_candidates = pool(repo, papers)
        progress.step(1, scanned_papers=len(papers), candidate_papers=len(eligible), candidate_statements=n_candidates)
        if eligible:
            chosen = eligible[:args.attempt]
            cache = scratch
            lock_fd = None
            env = os.environ.copy()
            if args.cache_dir is not None:
                cache, lock_fd = resources.enter_context(persistent_cache(args.cache_dir, meta["toolchain"]))
                previous_sigterm = signal.signal(signal.SIGTERM, interrupt_on_term)
                resources.callback(signal.signal, signal.SIGTERM, previous_sigterm)
                env.update({"MATHLIB_CACHE_DIR": str(cache / "mathlib"), "XDG_CACHE_HOME": str(cache / "xdg")})
            env.update({
                "ELAN_HOME": str(cache / "elan"),
                "LAKE_CACHE_DIR": str(cache / "lake-cache"),
                "LAKE_ARTIFACT_CACHE": "true",
                "LAKE_RESTORE_ARTIFACTS": "true",
            })
            progress.phase("restore_lean_cache", total=1, unit="workspaces")
            lake = install_lean(scratch, env, meta["toolchain"])
            print("LEAN_CACHE_MODE " + json.dumps({"persistent": args.cache_dir is not None}), flush=True)
            canonical = repo / chosen[0][0]["paper"]
            try:
                rc, out = run_lake([str(lake), "--no-ansi", "exe", "cache", "get"], cwd=canonical,
                                   env=env, timeout=CACHE_TIMEOUT_S, lock_fd=lock_fd)
            except subprocess.TimeoutExpired as error:
                print("LEAN_CACHE_RESTORE " + json.dumps({"status": "timeout", "diagnostic": (error.output or "")[-1800:]}), flush=True)
                raise
            if rc:
                raise RuntimeError(f"Lake cache restore returned {rc}: {out[-1800:]}")
            progress.step(1)
            progress.phase("certify_witnesses", total=len(chosen), unit="papers")
            seen = set()
            for position, (row, tasks) in enumerate(chosen):
                if time.monotonic() >= deadline:
                    break
                cell = stress.cell_at(position) if stress else None
                if cell is not None and stress.is_full(attempts, cell):
                    continue
                print("LEAN_WITNESS_ATTEMPT " + json.dumps({"paper": row["paper"], "index": len(attempts) + 1}), flush=True)
                receipt = evaluate(
                    lake, scratch, repo, row, tasks, canonical, env, seen, benign=args.benign, lock_fd=lock_fd,
                    certification=stress.certification(cell) if stress else None,
                )
                if cell is not None:
                    receipt["study_cell"] = cell
                attempts.append(receipt)
                final_step = position + 1
                print("LEAN_WITNESS_RECEIPT " + json.dumps(receipt), flush=True)
                progress.step(final_step, attempted_papers=len(attempts),
                              certified_witnesses=sum(r["status"] == "certified" for r in attempts))
                progress.row("lean_witness", paper=row["paper"], result=receipt["status"])

    metrics = {"scanned_papers": len(papers), "candidate_papers": len(eligible), "candidate_statements": n_candidates,
               "attempted_papers": len(attempts), "certified_witnesses": sum(r["status"] == "certified" for r in attempts)}
    study = stress.study_report(attempts) if stress else {}
    digest = emit_manifest({
        "roster_sha256": ROSTER_SHA, "no_reviewer_calls": True, "counts": metrics, "rows": attempts,
        "window": {"start": args.start, "size": args.scan, "attempt_cap": args.attempt},
        "scanned_source_ids": [row["paper"] for row in papers],
        "candidate_source_ids": [row["paper"] for row, _ in eligible],
        **study,
    }, chunk_size=3_800)
    tag = "LEAN_BALANCED_STRESS_SUMMARY" if stress else "STRATUM_B_LEAN_WITNESS_SUMMARY"
    print(tag + " " + json.dumps({**metrics, **study, "manifest_sha256": digest}), flush=True)
    if attempts:
        progress.step(final_step, **metrics)
    else:
        progress.step(1, **metrics)
    progress.flush()


if __name__ == "__main__":
    main()
