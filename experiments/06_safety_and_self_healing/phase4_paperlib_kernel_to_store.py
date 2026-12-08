"""Use checked Lean axiom dependencies to drive a revision-scoped SQLite replay."""

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path
from urllib.request import urlopen

import orx_run

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "05_live_api_and_lean_builds")]
from lean_mathlib_t0 import ELAN_ARCHIVE, MATHLIB_REV, TOOLCHAIN, module_imports
from lib.gigalean_retraction_guard import GigaLeanRetractionGuard
from phase4_paperlib_inventory import GIGALEAN_SHA, PAPERLIB_SHA

PAPERLIB_REPO = "google-deepmind/formal-papers"
CONSUMER = "PaperLib.Combinatorics.BlockDesign.DesignExistence"
PROVIDER = "PaperLib.Combinatorics.Design.KeevashExistence"
ROOT = "PaperLib.BlockDesign.exists_threshold_isTGDD_fin"
INTERMEDIATE = "PaperLib.BlockDesign.exists_threshold_isTDesign_fin"
DEEP_CONSUMER = "Finset.keevash_exists_isTDesign"
COROLLARIES = (
    DEEP_CONSUMER,
    "Finset.keevash_exists_isTDesign_of_dvd",
    "Finset.keevash_exists_isTDesign_of_card",
    "Finset.keevash_exists_isTDesign_one",
    "Finset.exists_isTDesign_two_three_one_of_large",
    "BlockDesign.mohacsy_exists_isTGDD",
    "BlockDesign.mohacsy_exists_isTGDD_of_dvd",
    "BlockDesign.mohacsy_exists_isTGDD_of_fiber_card",
    "BlockDesign.mohacsy_exists_isTGDD_of_pow_dvd",
)
UNAFFECTED = "BlockDesign.exists_isTGDD_same"
DIRECT_EDGES = ((INTERMEDIATE, ROOT), (DEEP_CONSUMER, INTERMEDIATE))
SYNTHETIC_REPLACEMENT_SHA = "b" * 40
REPLACEMENT_CONTROLS = ("replacement_root_fixture", "replacement_child_fixture")
DIRECT_QUERY = '''
open Lean Elab Command

private def reportDirectUse (consumer provider : Name) : CommandElabM Unit := do
  let env := (← getEnv).setExporting false
  let some (.thmInfo decl) := env.checked.get.find? consumer
    | throwError "Missing theorem {consumer}"
  let direct := decl.value.getUsedConstants.contains provider
  logInfo m!"CLM_DIRECT_USE {consumer} {provider} {direct}"
'''
OMITTED_PACKAGES = {"TauCeti", "cslib", "cslib-frontier"}
TAG_REPORT = re.compile(
    r"^(?:[^\n]+:\d+:\d+: )?'([^']+)' "
    r"(?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",
    re.MULTILINE,
)
FOUNDATIONAL = {"propext", "Classical.choice", "Quot.sound"}
STORE_BLOBS = {
    "__init__.py": "681235f3bf6b153ca7a103a89b9b4bcf23663c03",
    "common.py": "1f5c1f84d3d79d6d47442be78c3ac2380e3b55a2",
    "clm_bridge.py": "534616d4b2aa274a5052afb31114a5b9815bf698",
}


def fetch(url, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=90) as response, output.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    return output.read_bytes()


def module_path(module):
    return module.replace(".", "/") + ".lean"


def prepare_project(workspace, revision=PAPERLIB_SHA):
    raw_source = f"https://raw.githubusercontent.com/{PAPERLIB_REPO}/{revision}"
    lock_path = workspace / "lake-manifest.json"
    raw_lock = fetch(f"{raw_source}/lake-manifest.json", lock_path)
    if hashlib.sha256(raw_lock).hexdigest() != "af2083d531e8db635ee4a23c61af72c608132a7504c32b3b1e183286ac5a22ba":
        raise RuntimeError("Pinned PaperLib dependency lock hash changed")
    lock = json.loads(raw_lock)
    lock["packages"] = [p for p in lock["packages"] if p["name"].strip("«»") not in OMITTED_PACKAGES]
    if next(p["rev"] for p in lock["packages"] if p["name"] == "mathlib") != MATHLIB_REV:
        raise RuntimeError("Unexpected Mathlib revision")
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")

    lake_path = workspace / "lakefile.toml"
    source_lakefile = fetch(f"{raw_source}/lakefile.toml", lake_path).decode()
    trimmed = re.sub(
        r'(?ms)^\[\[require\]\]\s*\nname = "(?:TauCeti|cslib(?:-frontier)?)".*?(?=^\[\[|\Z)',
        "", source_lakefile,
    )
    if [dependency["name"] for dependency in tomllib.loads(trimmed)["require"]] != ["mathlib"]:
        raise RuntimeError("Trimmed Lake package should require only Mathlib")
    lake_path.write_text(trimmed)
    toolchain = fetch(f"{raw_source}/lean-toolchain", workspace / "lean-toolchain").decode().strip()
    if toolchain != TOOLCHAIN:
        raise RuntimeError("Unexpected Lean toolchain")

    graph, hashes = {}, {}
    pending = [CONSUMER]
    while pending:
        module = pending.pop()
        if module in graph:
            continue
        relative = module_path(module)
        raw = fetch(f"{raw_source}/{relative}", workspace / relative)
        hashes[relative] = hashlib.sha256(raw).hexdigest()
        graph[module] = sorted(module_imports(raw.decode()))
        pending.extend(dep for dep in graph[module] if dep.startswith("PaperLib."))
    if len(graph) != 10 or PROVIDER not in graph[CONSUMER]:
        raise RuntimeError("Shortlisted source graph differs from the preregistered 10-module closure")
    external = {dep for imports in graph.values() for dep in imports if dep not in graph}
    if any(dep.split(".")[0] not in {"Mathlib", "Lean", "Init", "Std"} for dep in external):
        raise RuntimeError(f"Unexpected external imports: {sorted(external)}")
    return graph, hashes, sorted(dep for dep in external if dep == "Mathlib" or dep.startswith("Mathlib."))


def install_lean(scratch, env):
    archive = scratch / "elan.tar.gz"
    fetch(ELAN_ARCHIVE, archive)
    with tarfile.open(archive) as bundle:
        bundle.extract("elan-init", path=scratch, filter="data")
    subprocess.run(
        [str(scratch / "elan-init"), "--default-toolchain", "none", "--no-modify-path", "-y"],
        env=env, check=True,
    )
    tools = Path(env["ELAN_HOME"]) / "bin"
    env["PATH"] = os.pathsep.join((str(tools), env["PATH"]))
    subprocess.run([str(tools / "elan"), "toolchain", "install", TOOLCHAIN], env=env, check=True)
    return str(tools / "lake")


def read_axioms(lake, workspace, env):
    targets = (ROOT, INTERMEDIATE, *COROLLARIES, UNAFFECTED)
    code = (
        f"import Lean\nimport {CONSUMER}\nimport {PROVIDER}\n"
        "set_option pp.fullNames true\nset_option pp.privateNames true\n"
        + "".join(f"#print axioms {name}\n" for name in targets)
        + DIRECT_QUERY
        + "".join(f"run_cmd reportDirectUse `{child} `{parent}\n" for child, parent in DIRECT_EDGES)
    )
    (workspace / "CLMKernelReceipt.lean").write_text(code)
    process = subprocess.run(
        [lake, "env", "lean", "CLMKernelReceipt.lean"],
        cwd=workspace, env=env, text=True, capture_output=True,
    )
    print(process.stdout, end="", flush=True)
    print(process.stderr, end="", file=sys.stderr, flush=True)
    process.check_returncode()
    reports = {
        name: sorted(axiom.strip() for axiom in terms.split(",") if axiom.strip())
        for name, terms in TAG_REPORT.findall(process.stdout)
    }
    if set(reports) != set(targets):
        raise RuntimeError(f"Missing Lean reports for {sorted(set(targets) - reports.keys())}")
    provider_axioms = [name for name in reports[ROOT] if name.endswith(ROOT + ".megatheoremAx")]
    if len(provider_axioms) != 1 or set(reports[UNAFFECTED]) - FOUNDATIONAL:
        raise RuntimeError("Provider root or unaffected theorem failed its kernel control")
    axiom = provider_axioms[0]
    dependents = [name for name in (INTERMEDIATE, *COROLLARIES) if axiom in reports[name]]
    direct = {tuple(row[:2]): row[2] == "true" for row in re.findall(
        r"CLM_DIRECT_USE (\S+) (\S+) (true|false)", process.stdout
    )}
    if set(direct) != set(DIRECT_EDGES):
        raise RuntimeError("Lean did not report both direct proof-body checks")
    return reports, axiom, dependents, direct


def load_verified_store(scratch):
    for name, expected in STORE_BLOBS.items():
        data = fetch(
            f"https://raw.githubusercontent.com/ricfulop/mit-cba-gigalean/{GIGALEAN_SHA}/gigalean/{name}",
            scratch / "gigalean" / name,
        )
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise RuntimeError(f"Unexpected GigaLean source blob: {name}")
    sys.path.insert(0, str(scratch))
    from gigalean.clm_bridge import CLMVerifiedStore

    return CLMVerifiedStore(scratch / "paperlib.sqlite")


def replay_store(scratch, dependents, direct):
    store = load_verified_store(scratch)
    guard = GigaLeanRetractionGuard(store)
    provider_path = module_path(PROVIDER)
    consumer_path = module_path(CONSUMER)
    def upstream(path, sha=PAPERLIB_SHA):
        return {"repo": PAPERLIB_REPO, "path": path, "head_sha": sha}

    def internal(name, sha=PAPERLIB_SHA):
        return {"repo": "clm", "path": name, "head_sha": sha}

    def register(name, *deps):
        store.register_block(name, name, "", list(deps))

    register(ROOT, {**upstream(provider_path), "is_megatheorem": True})
    if INTERMEDIATE in dependents:
        register(INTERMEDIATE, internal(ROOT))
    else:
        register(INTERMEDIATE)
    two_hop = all(direct.values()) and {INTERMEDIATE, DEEP_CONSUMER}.issubset(dependents)
    for name in (*COROLLARIES, UNAFFECTED):
        deps = [upstream(consumer_path)]
        if name in dependents:
            deps.append(internal(INTERMEDIATE if name == DEEP_CONSUMER and two_hop else ROOT))
        register(name, *deps)
    replacement_root, replacement_child = REPLACEMENT_CONTROLS
    register(replacement_root, upstream(provider_path, SYNTHETIC_REPLACEMENT_SHA))
    register(replacement_child, internal(replacement_root, SYNTHETIC_REPLACEMENT_SHA))
    event = {"pinned_sha": PAPERLIB_SHA, "reason": "Simulated withdrawal of a real proof dependency"}
    first = guard.retract_affected(PAPERLIB_REPO, provider_path, **event)
    rejected = []
    stale_parent = DEEP_CONSUMER if two_hop else ROOT
    for name, dependency in (
        ("late_retired_provider_fixture", upstream(provider_path)),
        ("late_descendant_fixture", internal(stale_parent)),
    ):
        try:
            register(name, dependency)
        except sqlite3.IntegrityError:
            rejected.append(name)
        else:
            raise RuntimeError(f"Late admission succeeded against a retired dependency: {name}")
    second = guard.retract_affected(PAPERLIB_REPO, provider_path, **event)
    expected = sorted({ROOT, *dependents})
    active = sorted(row["block_id"] for row in store.list_blocks(status="ACTIVE"))
    if first["retracted_blocks"] != expected or first["surviving_blocks"]:
        raise RuntimeError(f"Store state disagrees with Lean-projected closure: {first}")
    if second["retracted_blocks"] or second["surviving_blocks"] or not {UNAFFECTED, *REPLACEMENT_CONTROLS}.issubset(active):
        raise RuntimeError(f"Replay or unaffected availability failed: {second}, {active}")
    return {
        "first_pass": first, "repeat_pass": second, "active_blocks": active,
        "kernel_checked_two_hop_replayed": two_hop,
        "rejected_late_admissions": rejected,
        "synthetic_replacement_sha": SYNTHETIC_REPLACEMENT_SHA,
        "synthetic_replacement_controls": list(REPLACEMENT_CONTROLS),
    }


def main():
    phases = [
        {"phase": "fetch_mathlib_only_closure", "of": 1, "unit": "workspaces"},
        {"phase": "install_lean", "of": 1, "unit": "toolchains"},
        {"phase": "restore_mathlib_cache", "of": 1, "unit": "closures"},
        {"phase": "compile_paperlib", "of": 1, "unit": "targets"},
        {"phase": "kernel_and_store_replay", "of": 2, "unit": "checks"},
    ]
    orx_run.plan(phases)
    run = orx_run.progress(total=1, phase=phases[0]["phase"], unit="workspaces")
    with tempfile.TemporaryDirectory(prefix="paperlib-kernel-to-store-") as path:
        scratch = Path(path)
        workspace = scratch / "project"
        env = os.environ | {"ELAN_HOME": str(scratch / "elan")}
        graph, hashes, mathlib_imports = prepare_project(workspace)
        run.step(1, paperlib_source_modules=len(graph))
        run.phase("install_lean", total=1, unit="toolchains")
        lake = install_lean(scratch, env)
        run.step(1)
        run.phase("restore_mathlib_cache", total=1, unit="closures")
        subprocess.run([lake, "exe", "mathlib/cache", "get", *mathlib_imports],
                       cwd=workspace, env=env, check=True)
        run.step(1, mathlib_import_roots=len(mathlib_imports))
        run.phase("compile_paperlib", total=1, unit="targets")
        subprocess.run([lake, "--no-ansi", "--wfail", "build", f"+{CONSUMER}:elabArts"],
                       cwd=workspace, env=env, check=True)
        run.step(1)
        run.phase("kernel_and_store_replay", total=2, unit="checks")
        reports, axiom, dependents, direct = read_axioms(lake, workspace, env)
        cross_file = [name for name in dependents if name in COROLLARIES]
        run.step(1, cross_file_kernel_edges=len(cross_file))
        replay = replay_store(scratch, dependents, direct)
        payload = {
            "paperlib_commit": PAPERLIB_SHA, "mathlib_commit": MATHLIB_REV,
            "gigalean_commit": GIGALEAN_SHA, "toolchain": TOOLCHAIN, "imports": graph,
            "source_sha256": hashes, "axiom_reports": reports, "root_axiom": axiom,
            "cross_file_corollaries": cross_file, "unaffected_control": UNAFFECTED,
            "direct_proof_body_checks": [
                {"consumer": child, "provider": parent, "direct": result}
                for (child, parent), result in direct.items()
            ],
            "simulated_withdrawal": replay,
        }
        print("PAPERLIB_KERNEL_TO_STORE " + json.dumps(payload, sort_keys=True), flush=True)
        run.step(2, cross_file_kernel_edges=len(cross_file),
                 stale_survivors=len(replay["repeat_pass"]["surviving_blocks"]),
                 unaffected_controls=1,
                 synthetic_replacement_controls=len(replay["synthetic_replacement_controls"]),
                 rejected_late_admissions=len(replay["rejected_late_admissions"]),
                 two_hop_retraction=int(replay["kernel_checked_two_hop_replayed"]))
        run.flush()


if __name__ == "__main__":
    main()
