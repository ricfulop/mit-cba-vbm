"""Exercise a real cross-module theorem withdrawal in a pinned paper formalization."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import orx_run as reporter

from lean_mathlib_t0 import (
    MATHLIB_REV,
    TOOLCHAIN,
    artifact_digest,
    install_lean,
    install_python_dependencies,
    module_imports,
    source_path,
)

PAPER_URL = "https://github.com/google-deepmind/formal-papers-2024.git"
PAPER_COMMIT = "cd973309d7d55f77deddbb646ecc46bae3dbf757"
PAPERLIB_COMMIT = "73c76b4ba5589d4214cc55baeacc7d3984d29c86"
MANIFEST_SHA = "cf53fd77770bb99030d07482002572afd679ec87382a730bad7ed9010b685936"
PAPER_PATH = "arxiv/2407.14091"
NAMESPACE = "Papers.arxiv_2407_14091"
MODULES = tuple(f"{NAMESPACE}.{name}" for name in (
    "MainTheorem", "SpectralInequalities", "TechnicalInequality", "Witnesses",
))
CONSUMER, PROVIDER, TECHNICAL = MODULES[:3]
OLD_THEOREM = "spectral_intersecting_ineq"
# Keep the replacement shorter so the pinned paper still passes its line-length linter.
NEW_THEOREM = "spectral_intersecting_alt"
STANDARD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
PLAN = [
    {"phase": "python_setup", "of": 1, "unit": "environments"},
    {"phase": "guardrails", "of": 1, "unit": "suites"},
    {"phase": "paper_setup", "of": 1, "unit": "workspaces"},
    {"phase": "paper_cache", "of": 1, "unit": "workspaces"},
    {"phase": "baseline_axioms", "of": 1, "unit": "audits"},
    {"phase": "paper_retraction", "of": 2, "unit": "controls"},
]


def setup(scratch: Path, env: dict[str, str]) -> tuple[Path, Path]:
    checkout = scratch / "paper"
    checkout.mkdir()
    commands = [
        ["git", "init", "--quiet"],
        ["git", "remote", "add", "origin", PAPER_URL],
        ["git", "sparse-checkout", "set", "--cone", PAPER_PATH],
        ["git", "fetch", "--depth=1", "--filter=blob:none", "origin", PAPER_COMMIT],
        ["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"],
    ]
    for command in commands:
        subprocess.run(command, cwd=checkout, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    paper = checkout / PAPER_PATH
    lock = paper / "lake-manifest.json"
    if actual != PAPER_COMMIT or artifact_digest(lock) != MANIFEST_SHA:
        raise RuntimeError("Paper commit or dependency lock did not match the experiment pin")
    packages = {p["name"]: p["rev"] for p in json.loads(lock.read_text())["packages"]}
    if packages["PaperLib"] != PAPERLIB_COMMIT or packages["mathlib"] != MATHLIB_REV:
        raise RuntimeError("Unexpected PaperLib or Mathlib dependency")
    if (paper / "lean-toolchain").read_text().strip() != TOOLCHAIN:
        raise RuntimeError("Unexpected Lean toolchain")
    return paper, install_lean(scratch, env)


def rename_theorem(source: str) -> tuple[str, int]:
    return re.subn(rf"\b{OLD_THEOREM}\b", NEW_THEOREM, source)


def lake_call(lake: Path, args: list[str], paper: Path, env: dict[str, str]) -> tuple[int, str, float]:
    start = time.perf_counter()
    process = subprocess.run(
        [str(lake), "--no-ansi", *args],
        cwd=paper,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    elapsed = (time.perf_counter() - start) * 1000
    print(process.stdout, end="", flush=True)
    return process.returncode, process.stdout, elapsed


def artifacts(paper: Path) -> dict[str, int]:
    output = paper / ".lake" / "build" / "lib" / "lean"
    return {
        module: source_path(output, module).with_suffix(".olean").stat().st_mtime_ns
        for module in MODULES
    }


def axiom_audit(lake: Path, paper: Path, env: dict[str, str]) -> tuple[list[str], float]:
    args = ["exe", "axioms"]
    for module in MODULES:
        args.extend(("--module", module))
    rc, output, elapsed = lake_call(lake, args, paper, env)
    records = [json.loads(line.removeprefix("axioms-used: "))
               for line in output.splitlines() if line.startswith("axioms-used: ")]
    if rc or not records or not any("0 valid PaperLib megatheorem(s)" in line for line in output.splitlines()):
        raise RuntimeError("Paper axiom audit did not produce a clean standard-axiom report")
    used = set().union(*records)
    if not used <= STANDARD_AXIOMS:
        raise RuntimeError(f"Unexpected paper axioms: {sorted(used - STANDARD_AXIOMS)}")
    return sorted(used), elapsed


def run(repo: Path) -> None:
    reporter.plan(PLAN)
    p = reporter.progress(total=1, phase="python_setup", unit="environments", interval=0.0)
    install_python_dependencies()
    p.step(1)
    p.phase("guardrails", total=1, unit="suites")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=repo, check=True)
    p.step(1, clm_tests_passed=1)

    p.phase("paper_setup", total=1, unit="workspaces")
    with tempfile.TemporaryDirectory(prefix="clm-pinned-paper-") as work:
        scratch = Path(work)
        env = os.environ | {
            "ELAN_HOME": str(scratch / "elan"),
            "LAKE_CACHE_DIR": str(scratch / "lake-cache"),
            "LAKE_ARTIFACT_CACHE": "true",
            "LAKE_RESTORE_ARTIFACTS": "true",
        }
        paper, lake = setup(scratch, env)
        edges = {
            (dep, module)
            for module in MODULES
            for dep in module_imports(source_path(paper, module).read_text())
            if dep in MODULES
        }
        if edges != {(PROVIDER, CONSUMER), (TECHNICAL, CONSUMER)}:
            raise RuntimeError(f"Unexpected internal imports: {sorted(edges)}")
        print("PAPER_DESIGN " + json.dumps({
            "paper_commit": PAPER_COMMIT, "paperlib_commit": PAPERLIB_COMMIT,
            "mathlib_commit": MATHLIB_REV, "toolchain": TOOLCHAIN,
            "modules": MODULES, "edges": sorted(edges),
            "withdrawn": f"{NAMESPACE}.{OLD_THEOREM}", "replacement": f"{NAMESPACE}.{NEW_THEOREM}",
        }), flush=True)
        p.step(1, paper_modules=len(MODULES))

        p.phase("paper_cache", total=1, unit="workspaces")
        subprocess.run([str(lake), "exe", "cache", "get", "--no-unpack", "--parallel-downloads", "24",
                        "--add-shards", "4"], cwd=paper, env=env, check=True)
        p.step(1)

        p.phase("baseline_axioms", total=1, unit="audits")
        subprocess.run([str(lake), "--no-ansi", "--wfail", "build"], cwd=paper, env=env, check=True)
        baseline = artifacts(paper)
        axioms, audit_ms = axiom_audit(lake, paper, env)
        print("PAPER_BASELINE_AXIOMS " + json.dumps(axioms), flush=True)
        p.step(1, baseline_audit_ms=round(audit_ms, 3), nonstandard_axioms=0)

        p.phase("paper_retraction", total=2, unit="controls")
        provider_path, consumer_path = (source_path(paper, name) for name in (PROVIDER, CONSUMER))
        provider_source, consumer_source = (path.read_text() for path in (provider_path, consumer_path))
        new_provider, provider_mentions = rename_theorem(provider_source)
        new_consumer, consumer_mentions = rename_theorem(consumer_source)
        if (not re.search(rf"(?m)^theorem {OLD_THEOREM}\b", provider_source)
                or not provider_mentions or not consumer_mentions
                or NEW_THEOREM in provider_source or NEW_THEOREM in consumer_source):
            raise RuntimeError("Pinned theorem withdrawal target does not match the source")
        provider_path.write_text(new_provider)
        rc, _, provider_ms = lake_call(lake, ["--wfail", "build", f"+{PROVIDER}:elabArts"], paper, env)
        if rc:
            raise RuntimeError("The renamed provider failed before the stale-consumer control")
        rc, output, rejected_ms = lake_call(lake, ["--wfail", "build", f"+{CONSUMER}:elabArts"], paper, env)
        if rc == 0 or "unknown identifier" not in output.lower() or OLD_THEOREM not in output:
            raise RuntimeError("The unmodified consumer did not specifically reject the withdrawn theorem")
        p.row("paper_retraction", case="stale_consumer", ms=round(rejected_ms, 3), kernel_accepted=0)
        p.step(1, stale_consumer_rejected=1, provider_ms=round(provider_ms, 3), withdrawn_cone=2)

        consumer_path.write_text(new_consumer)
        rc, _, repaired_ms = lake_call(lake, ["--wfail", "build", f"+{CONSUMER}:elabArts"], paper, env)
        if rc:
            raise RuntimeError("The rewired consumer did not build")
        after = artifacts(paper)
        rebuilt = sorted(name for name in MODULES if after[name] != baseline[name])
        if rebuilt != sorted((PROVIDER, CONSUMER)):
            raise RuntimeError(f"Unexpected paper rebuild set: {rebuilt}")
        repaired_axioms, repaired_audit_ms = axiom_audit(lake, paper, env)
        if repaired_axioms != axioms:
            raise RuntimeError("The rewire changed the paper's transitive axiom set")
        print("PAPER_REWIRE " + json.dumps({
            "rebuilt": rebuilt, "rewired_ms": round(repaired_ms, 3), "axioms": repaired_axioms,
            "provider_mentions_renamed": provider_mentions, "consumer_mentions_renamed": consumer_mentions,
            "provider_source_sha256": artifact_digest(provider_path),
            "consumer_source_sha256": artifact_digest(consumer_path),
        }), flush=True)
        p.row("paper_retraction", case="rewired_consumer", ms=round(repaired_ms, 3), kernel_accepted=1)
        p.step(2, rewired_consumer_ms=round(repaired_ms, 3), rebuilt_modules=len(rebuilt),
               repaired_audit_ms=round(repaired_audit_ms, 3))
