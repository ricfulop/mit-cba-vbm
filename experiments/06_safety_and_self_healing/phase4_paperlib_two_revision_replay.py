"""Replay a revision-only retirement after checking two real PaperLib snapshots."""

import json
import os
import sqlite3
import sys
import subprocess
import tempfile
from pathlib import Path

import orx_run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4_paperlib_kernel_to_store import (
    CONSUMER,
    COROLLARIES,
    DEEP_CONSUMER,
    GIGALEAN_SHA,
    INTERMEDIATE,
    MATHLIB_REV,
    PAPERLIB_REPO,
    PAPERLIB_SHA,
    PROVIDER,
    ROOT,
    TOOLCHAIN,
    UNAFFECTED,
    GigaLeanRetractionGuard,
    install_lean,
    load_verified_store,
    module_path,
    prepare_project,
    read_axioms,
)

OLD_SHA = "73c76b4ba5589d4214cc55baeacc7d3984d29c86"
PINS = (OLD_SHA, PAPERLIB_SHA)
DECLARATIONS = (ROOT, INTERMEDIATE, *COROLLARIES, UNAFFECTED)


def block_id(sha, declaration):
    return f"{sha}:{declaration}"


def upstream(path, sha):
    return {"repo": PAPERLIB_REPO, "path": path, "head_sha": sha}


def internal(sha, parent):
    return {"repo": "clm", "path": block_id(sha, parent), "head_sha": sha}


def register_revision(store, sha, dependents, direct):
    provider_path = module_path(PROVIDER)
    consumer_path = module_path(CONSUMER)
    store.register_block(block_id(sha, ROOT), ROOT, "", [upstream(provider_path, sha)])
    if not {INTERMEDIATE, DEEP_CONSUMER}.issubset(dependents) or not all(direct.values()):
        raise RuntimeError(f"Revision {sha} did not verify the required two-hop proof")
    store.register_block(block_id(sha, INTERMEDIATE), INTERMEDIATE, "", [internal(sha, ROOT)])
    for declaration in (*COROLLARIES, UNAFFECTED):
        deps = [upstream(consumer_path, sha)]
        if declaration in dependents:
            parent = INTERMEDIATE if declaration == DEEP_CONSUMER else ROOT
            deps.append(internal(sha, parent))
        store.register_block(block_id(sha, declaration), declaration, "", deps)


def replay_revisions(scratch, kernels):
    store = load_verified_store(scratch)
    guard = GigaLeanRetractionGuard(store)
    for sha, (_, _, dependents, direct) in kernels.items():
        register_revision(store, sha, dependents, direct)
    provider_path = module_path(PROVIDER)
    event = {"pinned_sha": OLD_SHA, "reason": "Simulated retirement of the older real PaperLib revision"}
    first = guard.retract_affected(PAPERLIB_REPO, provider_path, **event)
    expected = {block_id(OLD_SHA, name) for name in (ROOT, *kernels[OLD_SHA][2])}
    if set(first["retracted_blocks"]) != expected or first["surviving_blocks"]:
        raise RuntimeError(f"Old-revision retraction differed from the checked proof closure: {first}")

    newer_blocks = {block_id(PAPERLIB_SHA, name) for name in DECLARATIONS}
    old_unaffected = block_id(OLD_SHA, UNAFFECTED)
    old_unaffected_blocks = {block_id(OLD_SHA, name) for name in DECLARATIONS} - expected
    expected_active = newer_blocks | old_unaffected_blocks
    active = {row["block_id"] for row in store.list_blocks(status="ACTIVE")}
    if active != expected_active or not newer_blocks.issubset(active) or old_unaffected not in active:
        raise RuntimeError(f"Wrong availability after old-revision retirement: {sorted(active)}")
    if store.get_block(block_id(PAPERLIB_SHA, ROOT))["deps"][0]["pinned_sha"] != PAPERLIB_SHA:
        raise RuntimeError("Newer provider block lost its independently checked source pin")

    rejected = []
    for name, dep, reason in (
        ("late_old_pin", upstream(provider_path, OLD_SHA), "retired upstream dependency"),
        ("late_old_descendant", internal(OLD_SHA, DEEP_CONSUMER), "missing or retracted CLM parent"),
    ):
        try:
            store.register_block(name, name, "", [dep])
        except sqlite3.IntegrityError as error:
            if str(error) != reason:
                raise
            rejected.append(name)
        else:
            raise RuntimeError(f"Stale admission accepted: {name}")

    store.register_block("current_provider_alias", ROOT, "", [upstream(provider_path, PAPERLIB_SHA)])
    repeat = guard.retract_affected(PAPERLIB_REPO, provider_path, **event)
    after = {row["block_id"] for row in store.list_blocks(status="ACTIVE")}
    if repeat != {"retracted_blocks": [], "surviving_blocks": []} or after != (expected_active | {"current_provider_alias"}):
        raise RuntimeError(f"Old-revision retry affected availability: {repeat}")
    return {
        "withdrawn_revision": OLD_SHA, "preserved_revision": PAPERLIB_SHA,
        "first_pass": first, "repeat_pass": repeat,
        "preserved_current_blocks": sorted(newer_blocks),
        "preserved_old_unaffected": old_unaffected, "rejected_late_admissions": rejected,
        "newer_pin_admission_after_retirement": "current_provider_alias",
    }


def main():
    orx_run.plan([
        {"phase": "fetch_two_pins", "of": 2, "unit": "workspaces"},
        {"phase": "install_lean", "of": 1, "unit": "toolchains"},
        {"phase": "restore_shared_mathlib", "of": 1, "unit": "closures"},
        {"phase": "verify_each_revision", "of": 2, "unit": "revisions"},
        {"phase": "replay_revision_retirement", "of": 1, "unit": "checks"},
    ])
    progress = orx_run.progress(total=2, phase="fetch_two_pins", unit="workspaces")
    with tempfile.TemporaryDirectory(prefix="paperlib-revision-replay-") as path:
        scratch = Path(path)
        workspaces = {sha: scratch / sha for sha in PINS}
        projects = {}
        for step, (sha, workspace) in enumerate(workspaces.items(), 1):
            projects[sha] = prepare_project(workspace, sha)
            progress.step(step, prepared_revisions=step)

        old_hashes, newer_hashes = (projects[sha][1] for sha in PINS)
        changed = sorted(file for file in old_hashes.keys() | newer_hashes.keys()
                         if old_hashes.get(file) != newer_hashes.get(file))
        if len(changed) != 3:
            raise RuntimeError(f"Expected three differing closure sources, saw {changed}")
        progress.phase("install_lean", total=1, unit="toolchains")
        env = os.environ | {"ELAN_HOME": str(scratch / "elan")}
        lake = install_lean(scratch, env)
        progress.step(1)
        progress.phase("restore_shared_mathlib", total=1, unit="closures")
        imports = sorted({module for _, _, modules in projects.values() for module in modules})
        subprocess.run([lake, "exe", "mathlib/cache", "get", *imports],
                       cwd=workspaces[OLD_SHA], env=env, check=True)
        old_packages = workspaces[OLD_SHA] / ".lake" / "packages"
        newer_packages = workspaces[PAPERLIB_SHA] / ".lake" / "packages"
        newer_packages.parent.mkdir(exist_ok=True)
        newer_packages.symlink_to(old_packages, target_is_directory=True)
        progress.step(1, distinct_mathlib_import_roots=len(imports))

        progress.phase("verify_each_revision", total=2, unit="revisions")
        kernels = {}
        for step, (sha, workspace) in enumerate(workspaces.items(), 1):
            subprocess.run([lake, "--no-ansi", "--wfail", "build", f"+{CONSUMER}:elabArts"],
                           cwd=workspace, env=env, check=True)
            kernels[sha] = read_axioms(lake, workspace, env)
            progress.step(step, verified_revisions=step)
        progress.phase("replay_revision_retirement", total=1, unit="checks")
        replay = replay_revisions(scratch, kernels)
        receipt = {
            "toolchain": TOOLCHAIN, "mathlib_sha": MATHLIB_REV, "gigalean_sha": GIGALEAN_SHA,
            "changed_closure_sources": changed,
            "revisions": {
                sha: {
                    "source_sha256": projects[sha][1], "axiom_reports": kernel[0],
                    "root_axiom": kernel[1], "dependent_declarations": kernel[2],
                    "direct_uses": [
                        {"consumer": child, "provider": parent, "direct": present}
                        for (child, parent), present in kernel[3].items()
                    ],
                } for sha, kernel in kernels.items()
            },
            "simulated_withdrawal": replay,
        }
        print("PAPERLIB_TWO_REVISION_REPLAY " + json.dumps(receipt, sort_keys=True), flush=True)
        progress.step(
            1, verified_revisions=len(kernels), changed_closure_sources=len(changed),
            old_blocks_retracted=len(replay["first_pass"]["retracted_blocks"]),
            current_blocks_preserved=len(replay["preserved_current_blocks"]),
            rejected_late_admissions=len(replay["rejected_late_admissions"]),
            stale_survivors=len(replay["repeat_pass"]["surviving_blocks"]),
        )
        progress.flush()


if __name__ == "__main__":
    main()
