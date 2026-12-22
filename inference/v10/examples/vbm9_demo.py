"""Offline end-to-end VBM v9 example with native Lean probe and read-only preview."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile

from vbm_v9 import (
    LEAN_COMMIT, IncrementalVbmStore, ProbeItem, PublicEntry, TieredPublicCatalog,
    VbmLeanVerifierPool, VbmV9Controller, compute_manifest_sha256,
    resolve_bin_dir, resolve_sysroot,
)
from vbm_v9.preview import (
    BuildIdentity, ReadOnlyPreviewAdapter, ReadOnlySqliteView, ScopePolicy, SessionContext,
)

FAMILY = "demo"
LEAF_STMT = "∀ m n : Nat, m + n = n + m"
CLIENT_STMT = "∀ m n : Nat, n + m = m + n"
HELD = ("DemoFixture.leaf_add", "DemoFixture.client_symm")
PROBE_SCRIPT = "(exact Stored.client_symm)"
FIXTURE_LEAN = (
    f"import Init\nnamespace DemoFixture\n"
    f"theorem leaf_add : {LEAF_STMT} := Nat.add_comm\n"
    f"theorem client_symm : {CLIENT_STMT} := fun m n => (Nat.add_comm m n).symm\n"
    f"end DemoFixture\n"
)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _compile_fixture(fixture_dir: Path, sysroot: Path) -> None:
    src = fixture_dir / "DemoFixture.lean"
    src.write_text(FIXTURE_LEAN, encoding="utf-8")
    env = {
        "PATH": f"{sysroot / 'bin'}:{os.defpath}", "HOME": str(Path.home()),
        "LEAN_SYSROOT": str(sysroot), "LEAN_PATH": str(fixture_dir), "LEAN_NUM_THREADS": "1",
    }
    subprocess.run(
        [str(sysroot / "bin" / "lean"), "-o", str(fixture_dir / "DemoFixture.olean"), str(src)],
        cwd=fixture_dir, env=env, check=True, capture_output=True, text=True, timeout=60,
    )


def run_demo() -> dict[str, object]:
    sysroot, bin_dir = resolve_sysroot(), resolve_bin_dir()

    with tempfile.TemporaryDirectory(prefix="vbm9-demo-") as tmp:
        root = Path(tmp)
        fixture_dir, stored_dir, db_path = root / "fixture", root / "stored", root / "bank.db"
        fixture_dir.mkdir()
        _compile_fixture(fixture_dir, sysroot)
        lean_paths = [stored_dir, fixture_dir, sysroot / "lib" / "lean"]
        manifest_sha = compute_manifest_sha256(lean_paths, ["Init", "DemoFixture"])
        l0 = [PublicEntry(name="Nat.add_comm", statement=LEAF_STMT)]

        with (
            IncrementalVbmStore(db_path, stored_dir) as store,
            VbmLeanVerifierPool(
                elab_mod="DemoFixture", kernel_base_mods=["Init"], manifest_sha256=manifest_sha,
                lean_paths=lean_paths, bin_dir=bin_dir, sysroot=sysroot,
                lean_commit=LEAN_COMMIT, cwd=fixture_dir,
            ) as pool,
            TieredPublicCatalog(l0, mode="sealed_offline") as catalog,
        ):
            ctrl = VbmV9Controller(pool=pool, store=store, catalog=catalog)
            leaf = ctrl.prove_and_admit(
                raw="DemoFixture.leaf_add", ident="Stored.leaf_add", family_id=FAMILY, slot=0,
                statement=LEAF_STMT, base_import="Init", visible_names=(), held=HELD,
                allowed_public=("Nat.add_comm",), candidate_scripts=("(exact Nat.add_comm)",),
                include_quick_tactics=False,
            )
            client = ctrl.prove_and_admit(
                raw="DemoFixture.client_symm", ident="Stored.client_symm", family_id=FAMILY,
                slot=1, statement=CLIENT_STMT, base_import="Init",
                visible_names=("Stored.leaf_add",), held=HELD,
                candidate_scripts=("(intro m n; exact Eq.symm (Stored.leaf_add m n))",),
                include_quick_tactics=False,
            )
            _check(leaf.ok and client.ok and client.block is not None, "admission failed")
            _check(client.block.verdict["deps"] == ["Stored.leaf_add"], "missing leaf dependency")
            recheck = ctrl.offline_recheck(family_id=FAMILY, held=HELD)
            _check(recheck["ok"] is True, "offline recheck failed")

            policy = ScopePolicy(family_id=FAMILY, max_slot=2, held_names=frozenset(HELD))
            build = BuildIdentity(lean_commit=LEAN_COMMIT, base_manifest_sha256=manifest_sha)
            ctx = SessionContext(session_id="demo-s1", recipient_id="demo-r1", goal_type=CLIENT_STMT)
            with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as view:
                adapter = ReadOnlyPreviewAdapter(view, worker_id="demo-ro")
                freeze = adapter.authorize_freeze("Stored.client_symm", policy=policy, build=build, context=ctx)
                _check(freeze.authorized and freeze.key is not None, "freeze rejected")
                serve_key, key_payload = adapter.serve(freeze.key, policy=policy, build=build, context=ctx)
                _check(
                    serve_key.authorized and key_payload is not None
                    and key_payload.get("statement") == CLIENT_STMT and "step" not in key_payload,
                    "default key serve must return statement without step",
                )
                reuse_ok, handoff = adapter.authorize_reuse(freeze.key, policy=policy, build=build, context=ctx)
                _check(
                    reuse_ok.authorized and handoff is not None and not handoff.grants_proof_acceptance,
                    "reuse gate must succeed without credit before probe RPC",
                )

                # preview=True requires 1..4 open subgoals, so a closed check uses an ordinary probe.
                probes, _ = pool.probe_batch(
                    [ProbeItem(raw="DemoFixture.client_symm", script=PROBE_SCRIPT,
                               allowed=("Stored.client_symm",), held=HELD)],
                    handoff.closure_refs,
                )
                probe = probes[0]
                _check(probe.ok and "Stored.client_symm" in probe.deps, "native probe failed")
                advisory_status = "closed" if probe.ok else "no_match"
                preview = adapter.build_hypothetical_preview(
                    freeze, status=advisory_status, target_goal=CLIENT_STMT,
                    step=PROBE_SCRIPT, used_hyps=(),
                )
                _check(preview.grants_proof_acceptance is False, "preview must not grant credit")

                default_ok, default_payload = adapter.serve(
                    preview, policy=policy, build=build, context=ctx, details=False
                )
                _check(
                    default_ok.authorized and default_payload is not None
                    and default_payload.get("statement") == CLIENT_STMT
                    and "step" not in default_payload and not default_payload.get("grants_proof_acceptance"),
                    "default preview serve must omit step and credit",
                )
                detail_ok, detail_payload = adapter.serve(
                    preview, policy=policy, build=build, context=ctx, details=True
                )
                _check(
                    detail_ok.authorized and detail_payload is not None
                    and detail_payload.get("statement") == CLIENT_STMT
                    and detail_payload.get("step") == PROBE_SCRIPT
                    and not detail_payload.get("grants_proof_acceptance"),
                    "detail serve must include statement and probed step without credit",
                )
                active_after_probe = len(store.list_active(family_id=FAMILY))
                _check(active_after_probe == 2, "probe and preview must not admit new blocks")

                withdrawn = ctrl.withdraw("Stored.leaf_add", family_id=FAMILY)
                _check(
                    set(withdrawn.retired_const_names) == {"Stored.leaf_add", "Stored.client_symm"},
                    "withdrawal cascade mismatch",
                )
                recheck_after = ctrl.offline_recheck(family_id=FAMILY, held=HELD)
                _check(
                    recheck_after["ok"] is True
                    and set(recheck_after["absent"]) == {"Stored.leaf_add", "Stored.client_symm"},
                    "post-withdrawal recheck failed",
                )
                stale_serve, stale_payload = adapter.serve(
                    preview, policy=policy, build=build, context=ctx, details=False
                )
                stale_reuse, stale_handoff = adapter.authorize_reuse(
                    preview, policy=policy, build=build, context=ctx
                )
                _check(not stale_serve.authorized and stale_payload is None, "stale serve allowed")
                _check(not stale_reuse.authorized and stale_handoff is None, "stale reuse allowed")

        return {
            "admitted": ["Stored.leaf_add", "Stored.client_symm"],
            "client_deps": client.block.verdict["deps"],
            "offline_recheck_ok": recheck["ok"],
            "default_serve_omits_step": "step" not in key_payload and "step" not in default_payload,
            "probe_status": advisory_status,
            "probe_deps": list(probe.deps),
            "detail_serve_step": detail_payload["step"],
            "active_blocks_after_probe": active_after_probe,
            "grants_proof_acceptance": preview.grants_proof_acceptance,
            "withdrawn": list(withdrawn.retired_const_names),
            "post_withdraw_recheck_ok": recheck_after["ok"],
            "stale_serve_reasons": [r.value for r in stale_serve.reasons],
            "stale_reuse_reasons": [r.value for r in stale_reuse.reasons],
        }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2, ensure_ascii=False))
