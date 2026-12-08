"""Measure warm Lake rebuilds of a pinned Mathlib module closure."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from urllib.request import urlretrieve

import orx_run as reporter

MATHLIB_URL = "https://github.com/leanprover-community/mathlib4.git"
MATHLIB_REV = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"
TOOLCHAIN = "leanprover/lean4:v4.36.0"
ELAN_ARCHIVE = (
    "https://github.com/leanprover/elan/releases/download/v4.1.2/"
    "elan-x86_64-unknown-linux-gnu.tar.gz"
)
MANIFEST_SHA = "11887e45895bc6c521059db7957e78e9fd7aec1884e8c931db4a42be6c1af9b5"
GRAPH_SHA = "f2ccf502770ccf1a0f9a1241bf1efb3bde15db4fcb8690bfa5abf7eec0d76b9a"
TARGET = "Mathlib.Data.Int.NatAbs"
CASES = {
    "noop": None,
    "leaf": TARGET,
    "algebra_upstream": "Mathlib.Algebra.Group.Defs",
    "header_hub": "Mathlib.Tactic.Linter.Header",
}
IMPORT = re.compile(r"(?:public\s+)?(?:meta\s+)?import\s+(?:all\s+)?([A-Za-z0-9_.' ]+)")
COMMENT = re.compile(r"(/-|-\/|--)")


def module_imports(source: str) -> set[str]:
    """Read only header commands and ignore imports inside nested comments."""
    depth = 0
    dependencies = set()
    for line in source.splitlines():
        content = []
        for part in COMMENT.split(line):
            if part == "/-":
                depth += 1
            elif depth:
                if part == "-/":
                    depth -= 1
            elif part == "--":
                break
            else:
                content.append(part)
        command = "".join(content).strip()
        if not command or command in {"module", "prelude"}:
            continue
        match = IMPORT.fullmatch(command)
        if match is None:
            break
        dependencies.update(match[1].split())
    return dependencies


def source_path(workspace: Path, module: str) -> Path:
    return workspace.joinpath(*module.split(".")).with_suffix(".lean")


def import_graph(workspace: Path) -> dict[str, set[str]]:
    imports = {}
    pending = {TARGET}
    while pending:
        module = pending.pop()
        deps = module_imports(source_path(workspace, module).read_text(encoding="utf-8"))
        deps = {dep for dep in deps if dep.startswith("Mathlib.")}
        imports[module] = deps
        pending.update(deps.difference(imports))
    return imports


def graph_digest(imports: Mapping[str, set[str]]) -> str:
    edges = sorted((dep, consumer) for consumer, deps in imports.items() for dep in deps)
    graph = {"root": TARGET, "modules": sorted(imports), "edges": edges}
    encoded = json.dumps(graph, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def expected_cone(imports: Mapping[str, set[str]], changed: str | None) -> set[str]:
    if changed is None:
        return set()
    consumers = defaultdict(set)
    for module, deps in imports.items():
        for dep in deps:
            consumers[dep].add(module)
    reached = set()
    pending = {changed}
    while pending:
        module = pending.pop()
        reached.add(module)
        pending.update(consumers[module].difference(reached))
    return reached


def setup(workspace: Path, scratch: Path, env: dict[str, str]) -> Path:
    workspace.mkdir()
    subprocess.run(["git", "init", "--quiet", str(workspace)], check=True)
    subprocess.run(["git", "remote", "add", "origin", MATHLIB_URL], cwd=workspace, check=True)
    subprocess.run(["git", "fetch", "--depth=1", "origin", MATHLIB_REV], cwd=workspace, check=True)
    subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=workspace, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    if actual != MATHLIB_REV:
        raise RuntimeError(f"Expected Mathlib {MATHLIB_REV}, got {actual}")
    if (workspace / "lean-toolchain").read_text().strip() != TOOLCHAIN:
        raise RuntimeError("Unexpected Lean toolchain")
    if hashlib.sha256((workspace / "lake-manifest.json").read_bytes()).hexdigest() != MANIFEST_SHA:
        raise RuntimeError("Unexpected Mathlib dependency manifest")

    archive = scratch / "elan.tar.gz"
    urlretrieve(ELAN_ARCHIVE, archive)
    with tarfile.open(archive) as bundle:
        bundle.extract("elan-init", path=scratch, filter="data")
    subprocess.run(
        [str(scratch / "elan-init"), "--default-toolchain", "none", "--no-modify-path", "-y"],
        check=True, env=env,
    )
    bin_dir = Path(env["ELAN_HOME"]) / "bin"
    env["PATH"] = os.pathsep.join((str(bin_dir), env["PATH"]))
    subprocess.run([str(bin_dir / "elan"), "toolchain", "install", TOOLCHAIN], check=True, env=env)
    return bin_dir / "lake"


def observed_artifacts(workspace: Path, modules: Mapping[str, set[str]]) -> dict[str, int]:
    output = workspace / ".lake" / "build" / "lib" / "lean"
    return {
        module: output.joinpath(*module.split(".")).with_suffix(".olean").stat().st_mtime_ns
        for module in modules
    }


def timed_build(lake: Path, workspace: Path, env: dict[str, str]) -> float:
    command = [str(lake), "--no-cache", "--wfail", "--no-ansi", "build", f"+{TARGET}:elabArts"]
    start = time.perf_counter()
    subprocess.run(command, cwd=workspace, env=env, check=True)
    return 1000 * (time.perf_counter() - start)


def run(repo: Path) -> None:
    reporter.plan([
        {"phase": "python_setup", "of": 1, "unit": "environments"},
        {"phase": "guardrails", "of": 1, "unit": "suites"},
        {"phase": "lean_setup", "of": 1, "unit": "workspaces"},
        {"phase": "mathlib_cache", "of": 1, "unit": "closures"},
        {"phase": "lake_warmup", "of": 1, "unit": "builds"},
        {"phase": "proof_variants", "of": 2, "unit": "retraction cases"},
        {"phase": "incremental_rebuild", "of": len(CASES), "unit": "build cases"},
    ])
    progress = reporter.progress(total=1, unit="environments", phase="python_setup", interval=0.0)
    pip = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.9.1"], check=True)
    subprocess.run(
        pip + ["networkx==3.5", "numpy==2.3.3", "pytest==8.4.2", "sympy==1.14.0", "z3-solver==4.15.4.0"],
        check=True,
    )
    progress.step(1)
    progress.phase("guardrails", total=1, unit="suites")
    subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_clm.py"], cwd=repo, check=True)
    progress.step(1, clm_tests_passed=1)

    progress.phase("lean_setup", total=1, unit="workspaces")
    with tempfile.TemporaryDirectory(prefix="clm-mathlib-") as directory:
        scratch = Path(directory)
        workspace = scratch / "mathlib"
        env = os.environ | {"ELAN_HOME": str(scratch / "elan")}
        lake = setup(workspace, scratch, env)
        subprocess.run([str(lake), "--version"], cwd=workspace, env=env, check=True)
        imports = import_graph(workspace)
        fingerprint = graph_digest(imports)
        if fingerprint != GRAPH_SHA:
            raise RuntimeError(f"Unexpected import graph digest {fingerprint}")
        print("MATHLIB_DESIGN " + json.dumps({
            "mathlib_commit": MATHLIB_REV,
            "lean_toolchain": TOOLCHAIN,
            "manifest_sha256": MANIFEST_SHA,
            "graph_sha256": fingerprint,
            "target": TARGET,
            "modules": len(imports),
            "edges": sum(map(len, imports.values())),
            "cases": {case: sorted(expected_cone(imports, module)) for case, module in CASES.items()},
        }), flush=True)
        progress.step(1, mathlib_modules=len(imports))
        progress.phase("mathlib_cache", total=1, unit="closures")
        subprocess.run([str(lake), "exe", "cache", "get", TARGET], cwd=workspace, env=env, check=True)
        progress.step(1)
        progress.phase("lake_warmup", total=1, unit="builds")
        warmup_ms = timed_build(lake, workspace, env)
        observed_artifacts(workspace, imports)
        progress.step(1, warmup_ms=round(warmup_ms, 3))
        progress.phase("proof_variants", total=2, unit="retraction cases")
        check_proof_variants(lake, workspace, env, scratch / "proof_control", imports, progress)
        progress.phase("incremental_rebuild", total=len(CASES), unit="build cases")
        for step, (case, changed) in enumerate(CASES.items(), 1):
            before = observed_artifacts(workspace, imports)
            if changed is None:
                elapsed_ms = timed_build(lake, workspace, env)
                after = observed_artifacts(workspace, imports)
            else:
                source = source_path(workspace, changed)
                original = source.read_bytes()
                source.write_bytes(original + (
                    b"\n/-- Revision marker for the CLM rebuild benchmark. -/\n"
                    b"public theorem clmBenchmarkRevision : True := True.intro\n"
                ))
                try:
                    elapsed_ms = timed_build(lake, workspace, env)
                    after = observed_artifacts(workspace, imports)
                finally:
                    source.write_bytes(original)
            rebuilt = {module for module in imports if before[module] != after[module]}
            expected = expected_cone(imports, changed)
            exact = rebuilt == expected
            progress.row(
                "mathlib_rebuild",
                case=case,
                edited_module=changed or "",
                elapsed_ms=round(elapsed_ms, 3),
                rebuilt_modules=len(rebuilt),
                expected_modules=len(expected),
                exact_match=int(exact),
            )
            print("MATHLIB_REBUILT " + json.dumps({"case": case, "modules": sorted(rebuilt)}), flush=True)
            if rebuilt - expected:
                raise RuntimeError(f"Unexpected rebuild outside predicted cone: {sorted(rebuilt - expected)}")
            if changed is not None and changed not in rebuilt:
                raise RuntimeError(f"Edited module {changed} did not rebuild")
            if changed is not None and step < len(CASES):
                timed_build(lake, workspace, env)
            progress.step(step, **{f"{case}_ms": round(elapsed_ms, 3), f"{case}_rebuilt": len(rebuilt)})


def artifact_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_proof_variants(lake, workspace, env, control, imports, progress) -> None:
    """Check two independent proofs of one Mathlib statement and retract their providers."""
    control.mkdir()
    lean_path = subprocess.check_output(
        [str(lake), "env", "printenv", "LEAN_PATH"], cwd=workspace, env=env, text=True,
    ).strip()
    lean = str(lake.with_name("lean"))
    statement = "(a b : Int) : Int.natAbs (a * b) = Int.natAbs a * Int.natAbs b"
    providers = ("CLMBenchProviderA", "CLMBenchProviderB")
    claim = "CLMBenchClaim"
    consumer = "CLMBenchConsumer"

    def check(folder, module, code, *, rejected_provider=None):
        folder.mkdir(exist_ok=True)
        source = folder / f"{module}.lean"
        artifact = source.with_suffix(".olean")
        artifact.unlink(missing_ok=True)
        source.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            [lean, f"+{TOOLCHAIN}", "-DwarningAsError=true", "-o", artifact.name, source.name],
            cwd=folder,
            env=env | {"LEAN_PATH": os.pathsep.join((str(folder), str(control), lean_path))},
            check=False, capture_output=True, text=True,
        )
        output = proc.stdout + proc.stderr
        print("LEAN_PROOF_CHECK " + json.dumps({"case": folder.name, "module": module,
                                               "status": proc.returncode, "output": output}), flush=True)
        if rejected_provider:
            if proc.returncode == 0 or rejected_provider not in output or artifact.exists():
                raise RuntimeError(f"Stale proof did not fail closed for {rejected_provider}")
            return None
        if proc.returncode or not artifact.is_file():
            raise RuntimeError(f"Lean rejected {folder.name}/{module}: {output}")
        axioms = re.search(r"depends on axioms: \[([^\]]*)\]", output)
        if axioms:
            used = {name.strip() for name in axioms[1].split(",")}
            if not used <= {"propext", "Classical.choice", "Quot.sound"}:
                raise RuntimeError(f"Unapproved axioms in {folder.name}/{module}: {used}")
        elif "does not depend on any axioms" not in output:
            raise RuntimeError(f"No axiom report for {folder.name}/{module}")
        return artifact

    for module in providers:
        check(control, module,
              f"import {TARGET}\ntheorem {module.lower()} {statement} := Int.natAbs_mul a b\n"
              f"#print axioms {module.lower()}\n")

    library = workspace / ".lake" / "build" / "lib" / "lean"
    context = {
        "mathlib_commit": MATHLIB_REV,
        "toolchain": TOOLCHAIN,
        "manifest": MANIFEST_SHA,
        "graph": GRAPH_SHA,
        "pinned_artifacts": {
            module: artifact_digest(library.joinpath(*module.split(".")).with_suffix(".olean"))
            for module in sorted(imports)
        },
    }
    context_sha = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()

    def code_for(modules, term):
        headers = "".join(f"import {m}\n" for m in modules)
        return headers + f"theorem clmClaim {statement} := {term}\n#print axioms clmClaim\n"

    first, second = (f"{m.lower()} a b" for m in providers)
    primary = code_for(providers, f"({first}).trans (({second}).symm.trans ({second}))")
    client = f"import {claim}\ntheorem clmConsumer {statement} := clmClaim a b\n#print axioms clmConsumer\n"
    primary_dir = control / "primary"
    check(primary_dir, claim, primary)
    check(primary_dir, consumer, client)
    variants = {}
    for provider in providers:
        folder = control / f"variant_{provider}"
        code = code_for((provider,), f"{provider.lower()} a b")
        artifact = check(folder, claim, code)
        variants[provider] = (artifact, code, {
            "logical_module": claim,
            "provider": provider,
            "provider_sha256": artifact_digest(control / f"{provider}.olean"),
            "source_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "artifact_sha256": artifact_digest(artifact),
            "mathlib_context_sha256": context_sha,
        })

    # Calibrate on retracting A. Hold out B. Both variants were available before this selection.
    certified = {providers[1]: variants[providers[1]][2]}
    print("FROZEN_PROOF_CERTIFICATES " + json.dumps({
        "module_union": len({receipt["logical_module"] for _, _, receipt in variants.values()}),
        "lean_checked_variants": len(variants),
        "certified_module_union": len({receipt["logical_module"] for receipt in certified.values()}),
        "certified_variants": len(certified),
        "receipts": list(certified.values()),
    }, sort_keys=True), flush=True)
    worst = 0
    for step, retracted in enumerate(providers, 1):
        live = providers[2 - step]
        folder = control / f"retract_{retracted}"
        removed = control / f"{retracted}.olean"
        hidden = removed.with_suffix(".withdrawn")
        removed.rename(hidden)
        try:
            check(folder, claim, primary, rejected_provider=retracted)
            prebuilt, code, receipt = variants[live]
            usable = (
                certified.get(live) == receipt
                and artifact_digest(prebuilt) == receipt["artifact_sha256"]
                and artifact_digest(control / f"{live}.olean") == receipt["provider_sha256"]
            )
            # Count the retracted provider and both downstream modules blocked before recovery.
            blast = 1 if usable else 3
            if usable:
                shutil.copyfile(prebuilt, folder / f"{claim}.olean")
            else:
                check(folder, claim, code)
            check(folder, consumer, client)
            progress.row("proof_variants", retracted=retracted, surviving_provider=live,
                         prerecertification_blast=blast, overlay_modules=4, used_certificate=int(usable),
                         kernel_recovery_ok=1)
            worst = max(worst, blast)
            progress.step(step, overlay_worst_blast=worst, lean_checked_variants=len(variants))
        finally:
            hidden.rename(removed)
