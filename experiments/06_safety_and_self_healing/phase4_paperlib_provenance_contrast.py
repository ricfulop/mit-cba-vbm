"""Compare SQLite retirement under source-import versus kernel-axiom provenance."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import orx_run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase4_paperlib_inventory import emit_manifest
from phase4_paperlib_kernel_to_store import (
    GigaLeanRetractionGuard,
    PAPERLIB_REPO,
    PAPERLIB_SHA,
    load_verified_store,
    module_path,
)

COHORT_SHA = "9cf16183c172b62f2d1f5256f61bf92d30e02b21e12db7f5a9c08b30c79a4be2"
COHORT_RUN = "60ea3615-70be-4f8c-a981-869e0c162880"
POLICIES = ("imports", "kernel_axioms")


def load_cohort():
    path = HERE / "data" / "phase4_paperlib_kernel_cohort_receipt_payload.json"
    raw = path.read_bytes().rstrip(b"\n")
    if hashlib.sha256(raw).hexdigest() != COHORT_SHA:
        raise RuntimeError("Kernel receipt checksum mismatch")
    result = json.loads(raw)
    if result["paperlib_sha"] != PAPERLIB_SHA:
        raise RuntimeError("Unexpected PaperLib pin in the kernel receipt")
    rows = result["rows"]
    if len(rows) != 10 or any(row["status"] != "ok" for row in rows):
        raise RuntimeError("The source/kernel comparison needs all ten verified cohort modules")

    declarations = {}
    for row in rows:
        consumer = row["consumer"]
        for item in row["tagged_declarations"]:
            name = item["declaration"]
            key = f"{consumer}:{name}"
            if key in declarations or item["consumer_module"] != consumer:
                raise RuntimeError(f"Duplicate or misbound declaration: {key}")
            declarations[key] = {
                "name": name, "source_module": consumer,
                "imports": set(row["source_predicted_providers"]),
                "kernel_axioms": {edge["provider_module"] for edge in item["provider_edges"]},
            }
    providers = sorted({provider for item in declarations.values() for provider in item["imports"]})
    if len(declarations) != 43 or len(providers) != 9:
        raise RuntimeError("Unexpected declaration or provider event count")
    return declarations, providers


def score_replay(store, declarations, provider, policy, expected):
    guard = GigaLeanRetractionGuard(store)
    for key, item in declarations.items():
        modules = sorted({item["source_module"], *item[policy]})
        dependencies = [
            {"repo": PAPERLIB_REPO, "path": module_path(module), "head_sha": PAPERLIB_SHA}
            for module in modules
        ]
        store.register_block(key, item["name"], "", dependencies)

    event = {"pinned_sha": PAPERLIB_SHA, "reason": "Simulated retirement of a provider module path"}
    first = guard.retract_affected(PAPERLIB_REPO, module_path(provider), **event)
    retired = set(first["retracted_blocks"])
    active = {item["block_id"] for item in store.list_blocks(status="ACTIVE")}
    repeated = guard.retract_affected(PAPERLIB_REPO, module_path(provider), **event)
    if first["surviving_blocks"] or active != (declarations.keys() - retired) or any(repeated.values()):
        raise RuntimeError(f"Store state audit or repeated retirement failed for {provider}")
    return {
        "policy": policy,
        "retired_count": len(retired),
        "stale_survivors": sorted(expected - retired),
        "unaffected_withdrawals": sorted(retired - expected),
    }


def compare(workspace, store_class, declarations, providers, progress=None):
    records = []
    for step, provider in enumerate(providers, 1):
        own_source = {key for key, item in declarations.items() if item["source_module"] == provider}
        axiom_use = {key for key, item in declarations.items() if provider in item["kernel_axioms"]}
        expected = own_source | axiom_use
        row = {
            "provider_module": provider,
            "provider_owned_declarations": len(own_source),
            "expected_affected": sorted(expected),
        }
        for policy in POLICIES:
            store = store_class(workspace / f"{step}-{policy}.sqlite")
            row[policy] = score_replay(store, declarations, provider, policy, expected)
        records.append(row)
        if progress is not None:
            progress.step(step, provider_events=step)
    return records


def main():
    declarations, providers = load_cohort()
    orx_run.plan([
        {"phase": "verify_pinned_kernel_receipt", "of": 1, "unit": "setups"},
        {"phase": "compare_retirement_policies", "of": len(providers), "unit": "provider events"},
    ])
    run = orx_run.progress(total=1, unit="setups", phase="verify_pinned_kernel_receipt")
    with tempfile.TemporaryDirectory(prefix="paperlib-provenance-contrast-") as path:
        workspace = Path(path)
        store_class = type(load_verified_store(workspace))
        run.step(1, kernel_declarations=len(declarations))
        run.phase("compare_retirement_policies", total=len(providers), unit="provider events")
        rows = compare(workspace, store_class, declarations, providers, run)

    metrics = {
        "provider_events": len(rows),
        "kernel_declarations": len(declarations),
        "expected_affected_declaration_events": sum(len(row["expected_affected"]) for row in rows),
        "provider_owned_declaration_events": sum(row["provider_owned_declarations"] for row in rows),
    }
    for policy in POLICIES:
        metrics[f"{policy}_stale_survivors"] = sum(len(row[policy]["stale_survivors"]) for row in rows)
        metrics[f"{policy}_unaffected_withdrawals"] = sum(len(row[policy]["unaffected_withdrawals"]) for row in rows)
    digest = emit_manifest({
        "scope": "43 tagged declarations across 9 simulated provider-path events",
        "reference_kernel_run": COHORT_RUN,
        "reference_kernel_manifest_sha256": COHORT_SHA,
        "paperlib_sha": PAPERLIB_SHA,
        "counts": metrics, "provider_events": rows,
    })
    print("PAPERLIB_PROVENANCE_CONTRAST " + json.dumps({**metrics, "manifest_sha256": digest}), flush=True)
    run.step(len(rows), **metrics)
    run.flush()
    if metrics["kernel_axioms_stale_survivors"] or metrics["kernel_axioms_unaffected_withdrawals"]:
        raise RuntimeError("Kernel-provenance replay disagreed with the reference closure")


if __name__ == "__main__":
    main()
