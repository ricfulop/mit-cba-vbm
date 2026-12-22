"""Tests for revocation, cache mutation defenses, v8 store compatibility, WorkerScopeGuard, and multi-process WAL."""

from __future__ import annotations

from dataclasses import replace
import hmac
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import pytest

from conftest import file_sha256, seed_synthetic_block, subprocess_python_env
from vbm_v9 import store as vbm_store
from vbm_v9.preview import (
    ReadOnlyPreviewAdapter,
    ReadOnlySqliteView,
    RejectionCode,
    SharedPreviewCache,
    WorkerScopeGuard,
    canonical_sha256,
)


def test_revocation_between_freeze_serve_details_and_reuse(
    disposable_chain, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    a, b, c = disposable_chain["a"], disposable_chain["b"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-main")

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert freeze.authorized is True
    preview = adapter.build_hypothetical_preview(
        freeze,
        status="closed",
        target_goal="m ≤ n",
        step=f"apply _root_.{c.const_name} <;> try assumption",
        used_hyps=("hn", "hd"),
    )

    v_before, p_before = adapter.serve(
        preview, policy=default_policy, build=default_build, context=default_context
    )
    assert v_before.authorized and p_before is not None
    assert p_before["statement"] == c.statement

    report = store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)
    assert set(report.retired_const_names) == {a.const_name, b.const_name, c.const_name}
    assert report.surviving_active_count == 0

    tc_after_withdraw = store.conn.total_changes

    for details_flag in (False, True):
        v_serve, p_serve = adapter.serve(
            preview,
            policy=default_policy,
            build=default_build,
            context=default_context,
            details=details_flag,
        )
        assert not v_serve.authorized and p_serve is None
        assert v_serve.statement is None
        assert RejectionCode.SCOPE_MISMATCH in v_serve.reasons
        assert RejectionCode.BLOCK_INACTIVE in v_serve.reasons
        assert RejectionCode.DEPENDENCY_INACTIVE in v_serve.reasons

    v_reuse, handoff = adapter.authorize_reuse(
        preview, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_reuse.authorized and handoff is None
    assert RejectionCode.SCOPE_MISMATCH in v_reuse.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_reuse.reasons

    new_scope = store.scope_sha256(family_id="pilot", max_slot=4)
    v_fresh, fresh_handoff = adapter.authorize_fresh_reuse(
        c.const_name,
        policy=default_policy,
        build=default_build,
        context=default_context,
        expected_scope_sha256=new_scope,
    )
    assert not v_fresh.authorized and fresh_handoff is None
    assert RejectionCode.BLOCK_INACTIVE in v_fresh.reasons
    assert store.conn.total_changes == tc_after_withdraw


def test_readmission_under_same_const_name_does_not_revive_stale_preview(
    disposable_chain, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    old_freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert old_freeze.authorized is True
    old_preview = adapter.build_hypothetical_preview(
        old_freeze, status="closed", target_goal="m ≤ n"
    )

    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)

    replacement = seed_synthetic_block(
        store,
        const_name=c.const_name,
        family_id="pilot",
        slot=3,
        statement=c.statement,
        proof="Nat.le_of_dvd hn hd -- replacement",
    )
    assert replacement.block_id != c.block_id

    v_old_serve, p_old_serve = adapter.serve(
        old_preview, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_old_serve.authorized and p_old_serve is None
    assert RejectionCode.BLOCK_IDENTITY_MISMATCH in v_old_serve.reasons
    assert RejectionCode.SCOPE_MISMATCH in v_old_serve.reasons

    v_old_reuse, handoff = adapter.authorize_reuse(
        old_preview, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_old_reuse.authorized and handoff is None

    new_freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert new_freeze.authorized is True and new_freeze.key is not None
    assert new_freeze.key.candidate_block_id == replacement.block_id
    assert new_freeze.key.key_sha256 != old_preview.key.key_sha256


def test_readonly_sqlite_view_enforces_os_ro_and_existing_v8_store_compatibility(
    disposable_chain, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    db_path: Path = disposable_chain["db_path"]
    stored_dir: Path = disposable_chain["stored_dir"]
    c = disposable_chain["c"]

    assert store.policy == vbm_store.STORE_POLICY_V8
    tc_before = store.conn.total_changes

    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro_view:
        with pytest.raises(sqlite3.OperationalError):
            ro_view.conn.execute("DELETE FROM blocks")

        adapter_live = ReadOnlyPreviewAdapter(store, worker_id="live")
        adapter_ro = ReadOnlyPreviewAdapter(ro_view, worker_id="ro-worker")

        v_live, p_live = adapter_live.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        v_ro, p_ro = adapter_ro.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert v_live.authorized and v_ro.authorized
        assert v_live.scope_sha256 == v_ro.scope_sha256
        assert v_live.key == v_ro.key
        assert p_live == p_ro
        assert p_ro is not None and p_ro["statement"] == c.statement
        assert ro_view.reload_count == 1

        v_ro2, p_ro2 = adapter_ro.serve(
            v_ro.key, policy=default_policy, build=default_build, context=default_context
        )
        assert v_ro2.authorized and p_ro2 == p_ro
        assert ro_view.cache_hit_count >= 1
        assert ro_view.reload_count == 1
        assert store.conn.total_changes == tc_before


def test_disposable_raw_v8_schema_store_fixture_reads_without_mutation(
    tmp_path: Path, default_policy, default_build, default_context
):
    """Proves direct read-only compatibility with an existing v8-schema SQLite fixture."""
    db_path = tmp_path / "legacy_v8.sqlite"
    stored_dir = tmp_path / "legacy_stored"
    (stored_dir / "Stored").mkdir(parents=True)

    key = b"\x42" * 32
    Path(f"{db_path}.receipt-key").write_bytes(key)

    stmt = "theorem Legacy.v8Bound : True"
    bid = vbm_store.make_block_id(vbm_store.compute_content_hash(stmt, "trivial", ()))
    mod_name = vbm_store.mod_name_for_block_id(bid)
    olean_path = stored_dir / vbm_store.relative_olean_for_block_id(bid)
    olean_path.write_bytes(b"LEGACY-V8-OLEAN-BYTES")
    olean_sha = file_sha256(olean_path)
    stmt_sha = vbm_store.compute_statement_sha256(stmt)
    verdict_json = '{"axioms":[],"ok":true}'
    recipe_json = '{"proof":"trivial"}'
    direct_deps_json = "[]"
    axioms_json = "[]"
    policy_tag = "vbm-v8-olean-dag-v1"

    id_mac = hmac.digest(
        key,
        json.dumps(["vbm_v8_store_identity", policy_tag, default_build.lean_commit], separators=(",", ":")).encode("utf-8"),
        "sha256",
    )
    row_mac = hmac.digest(
        key,
        json.dumps(
            [
                policy_tag,
                default_build.lean_commit,
                bid,
                "Legacy.v8Bound",
                mod_name,
                "pilot",
                1,
                stmt,
                stmt_sha,
                str(olean_path),
                olean_sha,
                verdict_json,
                recipe_json,
                direct_deps_json,
                axioms_json,
                "active",
            ],
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8"),
        "sha256",
    )

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
    conn.execute(
        """
        CREATE TABLE blocks (
            block_id TEXT PRIMARY KEY,
            const_name TEXT NOT NULL,
            mod_name TEXT NOT NULL UNIQUE,
            family_id TEXT NOT NULL,
            slot INTEGER NOT NULL,
            statement TEXT NOT NULL,
            statement_sha256 TEXT NOT NULL,
            olean_path TEXT NOT NULL,
            olean_sha256 TEXT NOT NULL,
            verdict_json TEXT NOT NULL,
            recipe_json TEXT NOT NULL,
            direct_deps_json TEXT NOT NULL,
            axioms_json TEXT NOT NULL,
            lean_commit TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at_ns INTEGER NOT NULL,
            mac BLOB NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE TABLE edges (parent_id TEXT NOT NULL, child_id TEXT NOT NULL, PRIMARY KEY (parent_id, child_id))"
    )
    conn.execute("INSERT INTO meta(key, value) VALUES ('identity_mac', ?)", (id_mac,))
    conn.execute(
        """
        INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            bid,
            "Legacy.v8Bound",
            mod_name,
            "pilot",
            1,
            stmt,
            stmt_sha,
            str(olean_path),
            olean_sha,
            verdict_json,
            recipe_json,
            direct_deps_json,
            axioms_json,
            default_build.lean_commit,
            "active",
            1,
            row_mac,
        ),
    )
    conn.commit()
    conn.close()

    db_sha_before = file_sha256(db_path)
    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro_view:
        adapter = ReadOnlyPreviewAdapter(ro_view, worker_id="v8-compat-worker")
        freeze = adapter.authorize_freeze(
            "Legacy.v8Bound", policy=default_policy, build=default_build, context=default_context
        )
        assert freeze.authorized and freeze.key is not None
        v_serve, payload = adapter.serve(
            freeze.key, policy=default_policy, build=default_build, context=default_context
        )
        assert v_serve.authorized and payload is not None
        assert payload["statement"] == stmt
        assert payload["grants_proof_acceptance"] is False
        v_reuse, handoff = adapter.authorize_reuse(
            freeze.key, policy=default_policy, build=default_build, context=default_context
        )
        assert v_reuse.authorized and handoff is not None
        assert handoff.grants_proof_acceptance is False
    assert file_sha256(db_path) == db_sha_before


def test_cache_mutation_cannot_inject_statement_or_bypass_fresh_auth(
    disposable_chain, tmp_path: Path, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-cache")
    cache = SharedPreviewCache(tmp_path / "cache")

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    preview = adapter.build_hypothetical_preview(
        freeze,
        status="no_match",
        target_goal="0 = 1",
        failure_reason="head mismatch",
    )

    entry_path = cache.put(preview)
    v_ok, p_ok = cache.serve(
        adapter,
        preview.key.key_sha256,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert v_ok.authorized and p_ok is not None
    assert p_ok["statement"] == c.statement
    assert "status" not in p_ok and "failure_reason" not in p_ok

    v_det, p_det = cache.serve(
        adapter,
        preview.key.key_sha256,
        policy=default_policy,
        build=default_build,
        context=default_context,
        details=True,
    )
    assert v_det.authorized and p_det is not None
    assert p_det["statement"] == c.statement
    assert p_det["status"] == "no_match"
    assert p_det["failure_reason"] == "head mismatch"

    raw_valid = json.loads(entry_path.read_text(encoding="utf-8"))
    for recompute_hash in (False, True):
        cache.put(preview)
        injected = dict(raw_valid)
        injected["statement"] = "theorem Forged.injected : False"
        if recompute_hash:
            body = {k: v for k, v in injected.items() if k != "entry_sha256"}
            injected["entry_sha256"] = canonical_sha256(body)
        entry_path.write_text(json.dumps(injected), encoding="utf-8")

        v_inj, p_inj = cache.serve(
            adapter,
            preview.key.key_sha256,
            policy=default_policy,
            build=default_build,
            context=default_context,
            details=True,
        )
        assert not v_inj.authorized and p_inj is None
        assert RejectionCode.PREVIEW_KEY_TAMPERED in v_inj.reasons
        assert cache.has_entry(preview.key.key_sha256) is False

    for field_name, bad_val in (
        ("step", "apply _root_.Evil"),
        ("grants_proof_acceptance", True),
        ("status", "closed"),
    ):
        cache.put(preview)
        mutated = dict(raw_valid)
        mutated[field_name] = bad_val
        entry_path.write_text(json.dumps(mutated), encoding="utf-8")

        v_mut, p_mut = cache.serve(
            adapter,
            preview.key.key_sha256,
            policy=default_policy,
            build=default_build,
            context=default_context,
            details=True,
        )
        assert not v_mut.authorized and p_mut is None
        assert RejectionCode.PREVIEW_KEY_TAMPERED in v_mut.reasons
        assert cache.has_entry(preview.key.key_sha256) is False

    cache.put(preview)
    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)
    v_stale, p_stale = cache.serve(
        adapter,
        preview.key.key_sha256,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert not v_stale.authorized and p_stale is None
    assert RejectionCode.SCOPE_MISMATCH in v_stale.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_stale.reasons
    assert cache.has_entry(preview.key.key_sha256) is False


def test_worker_scope_guard_honors_session_context_build_held_and_never_signals_pid(
    disposable_chain, default_policy, default_build, default_context, monkeypatch
):
    store = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-guard")

    kill_calls: list[tuple[int, int]] = []

    def _forbid_kill(pid: int, sig: int) -> None:
        kill_calls.append((pid, sig))
        raise AssertionError(f"WorkerScopeGuard must never signal PID {pid} with {sig}")

    monkeypatch.setattr(os, "kill", _forbid_kill)

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert freeze.authorized and freeze.key is not None
    lease = WorkerScopeGuard.create_lease(
        freeze,
        worker_id="w-guard",
        policy=default_policy,
        build=default_build,
        worker_pid=os.getpid(),
    )
    assert lease.session_digest == freeze.key.session_digest
    assert lease.context_digest == freeze.key.context_digest

    assert WorkerScopeGuard.check_lease(
        adapter, lease, policy=default_policy, build=default_build, context=default_context
    ).authorized

    for overrides, expected_reason in (
        ({"context": replace(default_context, session_id="sess-other")}, RejectionCode.SESSION_MISMATCH),
        (
            {"context": replace(default_context, recipient_id="paper-other")},
            RejectionCode.SESSION_MISMATCH,
        ),
        ({"context": replace(default_context, goal_type="0 = 1")}, RejectionCode.CONTEXT_MISMATCH),
        (
            {"context": replace(default_context, local_decls=(("hn", "0 < n"),))},
            RejectionCode.CONTEXT_MISMATCH,
        ),
        (
            {"build": replace(default_build, base_manifest_sha256="f" * 64)},
            RejectionCode.BUILD_IDENTITY_MISMATCH,
        ),
        (
            {"policy": replace(default_policy, held_names=frozenset({"Other.secret"}))},
            RejectionCode.POLICY_MISMATCH,
        ),
    ):
        call_kwargs = {
            "policy": default_policy,
            "build": default_build,
            "context": default_context,
            **overrides,
        }
        v_drift = WorkerScopeGuard.check_lease(adapter, lease, **call_kwargs)
        assert not v_drift.authorized
        assert RejectionCode.WORKER_STALE in v_drift.reasons
        assert expected_reason in v_drift.reasons

    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)
    v_withdrawn = WorkerScopeGuard.check_lease(
        adapter, lease, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_withdrawn.authorized
    assert RejectionCode.WORKER_STALE in v_withdrawn.reasons
    assert RejectionCode.SCOPE_MISMATCH in v_withdrawn.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_withdrawn.reasons
    assert kill_calls == []


def test_cross_process_withdrawal_invalidates_sibling_workers_cache_and_leases(
    disposable_chain, tmp_path: Path, default_policy, default_build, default_context
):
    """Real multi-process WAL test across 3 independent OS processes/workers."""
    db_path: Path = disposable_chain["db_path"]
    stored_dir: Path = disposable_chain["stored_dir"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    cache_dir = tmp_path / "shared_preview_cache"
    cache = SharedPreviewCache(cache_dir)
    child_env = subprocess_python_env()

    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro1:
        adapter1 = ReadOnlyPreviewAdapter(ro1, worker_id="worker-1")
        freeze1 = adapter1.authorize_freeze(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert freeze1.authorized and freeze1.key is not None
        preview = adapter1.build_hypothetical_preview(
            freeze1,
            status="closed",
            target_goal="m ≤ n",
            step=f"apply _root_.{c.const_name} <;> try assumption",
            used_hyps=("hn", "hd"),
        )
        cache.put(preview)
        lease1 = WorkerScopeGuard.create_lease(
            freeze1,
            worker_id="worker-1",
            policy=default_policy,
            build=default_build,
            worker_pid=101,
        )
        assert WorkerScopeGuard.check_lease(
            adapter1,
            lease1,
            policy=default_policy,
            build=default_build,
            context=default_context,
            cache=cache,
        ).authorized

        other_ctx = replace(default_context, session_id="sess-other")
        v_other, p_other = cache.serve(
            adapter1,
            preview.key.key_sha256,
            policy=default_policy,
            build=default_build,
            context=other_ctx,
        )
        assert not v_other.authorized and p_other is None
        assert RejectionCode.SESSION_MISMATCH in v_other.reasons
        assert cache.has_entry(preview.key.key_sha256) is True

        worker2_script = f"""
import json
from vbm_v9.preview import (
    BuildIdentity, ReadOnlyPreviewAdapter, ReadOnlySqliteView,
    ScopePolicy, SessionContext, SharedPreviewCache,
)
with ReadOnlySqliteView({str(db_path)!r}, stored_dir={str(stored_dir)!r}) as view:
    adapter = ReadOnlyPreviewAdapter(view, worker_id="worker-2")
    cache = SharedPreviewCache({str(cache_dir)!r})
    policy = ScopePolicy(family_id="pilot", max_slot=4)
    build = BuildIdentity(
        lean_commit={default_build.lean_commit!r},
        toolchain={default_build.toolchain!r},
        base_manifest_sha256={default_build.base_manifest_sha256!r},
        imported_builds=(("Init.Data.Nat.Dvd", {"b" * 64!r}),),
    )
    ctx = SessionContext(
        session_id="sess-pilot-01",
        recipient_id="paper-fresh-01",
        goal_type="m ≤ n",
        local_decls=(("hn", "0 < n"), ("hd", "m ∣ n")),
        local_instances=("instLENat",),
        options=(("pp.universes", "false"),),
        checkpoint_id="intro-0",
    )
    v_srv, payload = cache.serve(
        adapter, {preview.key.key_sha256!r}, policy=policy, build=build, context=ctx
    )
    v_reu, prev, handoff = cache.get_authorized(
        adapter, {preview.key.key_sha256!r}, policy=policy, build=build, context=ctx, stage="reuse"
    )
    print(json.dumps({{
        "serve_ok": v_srv.authorized,
        "serve_has_statement": payload is not None and payload.get("statement") == {c.statement!r},
        "serve_hides_step": payload is None or "step" not in payload,
        "authorized": v_reu.authorized,
        "reasons": [r.value for r in v_srv.reasons],
        "has_preview": prev is not None,
        "has_handoff": handoff is not None,
        "sql_changes": v_srv.store_sql_changes + v_reu.store_sql_changes,
        "cache_entry_remains": cache.has_entry({preview.key.key_sha256!r}),
    }}))
"""
        before_out = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-c", worker2_script], env=child_env, text=True
            )
        )
        assert before_out == {
            "serve_ok": True,
            "serve_has_statement": True,
            "serve_hides_step": True,
            "authorized": True,
            "reasons": [],
            "has_preview": True,
            "has_handoff": True,
            "sql_changes": 0,
            "cache_entry_remains": True,
        }

        withdraw_script = f"""
import json
from vbm_v9.store import IncrementalVbmStore
with IncrementalVbmStore(db_path={str(db_path)!r}, stored_dir={str(stored_dir)!r}) as st:
    rep = st.withdraw({a.const_name!r}, family_id="pilot", include_script_mentions=False)
    print(json.dumps({{"retired": list(rep.retired_const_names), "active": rep.surviving_active_count}}))
"""
        w_out = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-c", withdraw_script], env=child_env, text=True
            )
        )
        assert w_out["active"] == 0
        assert len(w_out["retired"]) == 3

        after_out = json.loads(
            subprocess.check_output(
                [sys.executable, "-B", "-c", worker2_script], env=child_env, text=True
            )
        )
        assert after_out["serve_ok"] is False
        assert after_out["serve_has_statement"] is False
        assert after_out["authorized"] is False
        assert after_out["has_preview"] is False
        assert after_out["has_handoff"] is False
        assert after_out["sql_changes"] == 0
        assert after_out["cache_entry_remains"] is False
        assert "scope_mismatch" in after_out["reasons"]
        assert "block_inactive" in after_out["reasons"]

        assert cache.has_entry(preview.key.key_sha256) is False
        marker = cache.read_invalidation_marker("pilot")
        assert marker is not None
        assert marker["evicted_key_sha256"] == preview.key.key_sha256
        assert marker["worker_id"] == "worker-2"

        lease_verdict = WorkerScopeGuard.check_lease(
            adapter1,
            lease1,
            policy=default_policy,
            build=default_build,
            context=default_context,
            cache=cache,
        )
        assert not lease_verdict.authorized
        assert RejectionCode.WORKER_STALE in lease_verdict.reasons
        assert RejectionCode.SCOPE_MISMATCH in lease_verdict.reasons
        assert RejectionCode.BLOCK_INACTIVE in lease_verdict.reasons
        assert ro1.reload_count == 2


def test_diamond_dag_topological_closure_and_tampered_shared_cache_rejection(
    tmp_path: Path, default_policy, default_build, default_context
):
    db_path = tmp_path / "diamond.sqlite"
    stored_dir = tmp_path / "stored"
    with vbm_store.IncrementalVbmStore(db_path=db_path, stored_dir=stored_dir) as store:
        root = seed_synthetic_block(
            store,
            const_name="Demo.diamondRoot",
            family_id="pilot",
            slot=1,
            statement="theorem Demo.diamondRoot : True",
            proof="trivial",
        )
        left = seed_synthetic_block(
            store,
            const_name="Demo.diamondLeft",
            family_id="pilot",
            slot=2,
            statement="theorem Demo.diamondLeft : True",
            proof="Demo.diamondRoot",
            dep_ids=(root.block_id,),
        )
        right = seed_synthetic_block(
            store,
            const_name="Demo.diamondRight",
            family_id="pilot",
            slot=2,
            statement="theorem Demo.diamondRight : True",
            proof="Demo.diamondRoot -- right",
            dep_ids=(root.block_id,),
        )
        top = seed_synthetic_block(
            store,
            const_name="Demo.diamondTop",
            family_id="pilot",
            slot=3,
            statement="theorem Demo.diamondTop : True",
            proof="by have _ := Demo.diamondLeft; exact Demo.diamondRight",
            dep_ids=(left.block_id, right.block_id),
        )

        adapter = ReadOnlyPreviewAdapter(store)
        freeze = adapter.authorize_freeze(
            top.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert freeze.authorized is True
        assert [s.const_name for s in freeze.closure] == [
            "Demo.diamondRoot",
            "Demo.diamondLeft",
            "Demo.diamondRight",
            "Demo.diamondTop",
        ]

        cache = SharedPreviewCache(tmp_path / "cache")
        preview = adapter.build_hypothetical_preview(freeze, status="closed", target_goal="True")
        entry_path = cache.put(preview)

        tampered = json.loads(entry_path.read_text(encoding="utf-8"))
        tampered["grants_proof_acceptance"] = True
        entry_path.write_text(json.dumps(tampered), encoding="utf-8")

        v_bad, p_bad = cache.serve(
            adapter,
            preview.key.key_sha256,
            policy=default_policy,
            build=default_build,
            context=default_context,
        )
        assert not v_bad.authorized and p_bad is None
        assert RejectionCode.PREVIEW_KEY_TAMPERED in v_bad.reasons
        assert cache.has_entry(preview.key.key_sha256) is False


def test_readonly_sqlite_view_detects_tampered_row_and_wrong_key(
    disposable_chain, default_policy, default_build, default_context
):
    db_path = disposable_chain["db_path"]
    stored_dir = disposable_chain["stored_dir"]
    a, c = disposable_chain["a"], disposable_chain["c"]

    with pytest.raises(vbm_store.TamperedReceiptError):
        ReadOnlySqliteView(db_path, stored_dir=stored_dir, receipt_key=b"\x11" * 32)

    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro_view:
        adapter = ReadOnlyPreviewAdapter(ro_view)
        assert adapter.authorize_freeze(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        ).authorized

        ext = sqlite3.connect(str(db_path))
        ext.execute(
            "UPDATE blocks SET statement = 'theorem Demo.rootBound : False' WHERE block_id = ?",
            (a.block_id,),
        )
        ext.commit()
        ext.close()

        verdict, payload = adapter.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not verdict.authorized and payload is None
        assert RejectionCode.RECEIPT_TAMPERED in verdict.reasons


def test_concurrent_four_worker_processes_during_live_withdrawal(
    disposable_chain, tmp_path: Path, default_policy, default_build, default_context
):
    """Four parallel OS read-only workers hit the shared cache while a fifth process withdraws A."""
    db_path: Path = disposable_chain["db_path"]
    stored_dir: Path = disposable_chain["stored_dir"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    cache_dir = tmp_path / "race_cache"
    cache = SharedPreviewCache(cache_dir)
    ready_dir = tmp_path / "ready"
    ready_dir.mkdir()
    withdrawn_flag = tmp_path / "withdrawn.flag"
    child_env = subprocess_python_env()

    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro_init:
        adapter_init = ReadOnlyPreviewAdapter(ro_init, worker_id="init")
        freeze = adapter_init.authorize_freeze(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert freeze.authorized and freeze.key is not None
        preview = adapter_init.build_hypothetical_preview(
            freeze, status="closed", target_goal="m ≤ n"
        )
        cache.put(preview)
        key_sha = preview.key.key_sha256

    worker_code = f"""
import json, sys, time
from pathlib import Path
from vbm_v9.preview import (
    BuildIdentity, ReadOnlyPreviewAdapter, ReadOnlySqliteView,
    ScopePolicy, SessionContext, SharedPreviewCache,
)
wid = sys.argv[1]
ready_file = Path({str(ready_dir)!r}) / f"{{wid}}.ready"
withdrawn_flag = Path({str(withdrawn_flag)!r})
policy = ScopePolicy(family_id="pilot", max_slot=4)
build = BuildIdentity(
    lean_commit={default_build.lean_commit!r},
    toolchain={default_build.toolchain!r},
    base_manifest_sha256={default_build.base_manifest_sha256!r},
    imported_builds=(("Init.Data.Nat.Dvd", {"b" * 64!r}),),
)
ctx = SessionContext(
    session_id="sess-pilot-01",
    recipient_id="paper-fresh-01",
    goal_type="m ≤ n",
    local_decls=(("hn", "0 < n"), ("hd", "m ∣ n")),
    local_instances=("instLENat",),
    options=(("pp.universes", "false"),),
    checkpoint_id="intro-0",
)
cache = SharedPreviewCache({str(cache_dir)!r})
pre_ok = 0
post_ok = 0
post_denied = 0
sql_changes_total = 0
with ReadOnlySqliteView({str(db_path)!r}, stored_dir={str(stored_dir)!r}) as view:
    adapter = ReadOnlyPreviewAdapter(view, worker_id=wid)
    v0, p0, h0 = cache.get_authorized(
        adapter, {key_sha!r}, policy=policy, build=build, context=ctx, stage="reuse"
    )
    assert v0.authorized and p0 is not None and h0 is not None
    v0s, pay0 = cache.serve(
        adapter, {key_sha!r}, policy=policy, build=build, context=ctx
    )
    assert v0s.authorized and pay0 is not None and pay0["statement"] == {c.statement!r}
    pre_ok += 1
    ready_file.write_text("ok", encoding="utf-8")
    deadline = time.monotonic() + 30.0
    while not withdrawn_flag.exists() and time.monotonic() < deadline:
        v, _ = cache.serve(
            adapter, {key_sha!r}, policy=policy, build=build, context=ctx
        )
        sql_changes_total += v.store_sql_changes
        if v.authorized:
            pre_ok += 1
        time.sleep(0.005)
    assert withdrawn_flag.exists(), "timed out waiting for withdrawal"
    for _ in range(5):
        v_c, pay_c = cache.serve(
            adapter, {key_sha!r}, policy=policy, build=build, context=ctx
        )
        sql_changes_total += v_c.store_sql_changes
        if v_c.authorized or pay_c is not None:
            post_ok += 1
        else:
            post_denied += 1
        v_d, h_d = adapter.authorize_reuse(
            p0, policy=policy, build=build, context=ctx
        )
        sql_changes_total += v_d.store_sql_changes
        if v_d.authorized or h_d is not None:
            post_ok += 1
        else:
            post_denied += 1
print(json.dumps({{
    "worker": wid,
    "pre_ok": pre_ok,
    "post_ok": post_ok,
    "post_denied": post_denied,
    "sql_changes_total": sql_changes_total,
}}))
"""
    procs = [
        subprocess.Popen(
            [sys.executable, "-B", "-c", worker_code, f"w{i}"],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(4)
    ]
    try:
        deadline = time.monotonic() + 20.0
        while len(list(ready_dir.glob("*.ready"))) < 4 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(list(ready_dir.glob("*.ready"))) == 4

        withdraw_script = f"""
from vbm_v9.store import IncrementalVbmStore
with IncrementalVbmStore(db_path={str(db_path)!r}, stored_dir={str(stored_dir)!r}) as st:
    rep = st.withdraw({a.const_name!r}, family_id="pilot", include_script_mentions=False)
    assert rep.surviving_active_count == 0
"""
        subprocess.check_call([sys.executable, "-B", "-c", withdraw_script], env=child_env)
        withdrawn_flag.write_text("done", encoding="utf-8")

        results = []
        for proc in procs:
            out, err = proc.communicate(timeout=30)
            assert proc.returncode == 0, f"worker failed: {err}\n{out}"
            results.append(json.loads(out))

        assert len(results) == 4
        assert all(r["pre_ok"] >= 1 for r in results), results
        assert all(r["post_ok"] == 0 for r in results), results
        assert all(r["post_denied"] == 10 for r in results), results
        assert all(r["sql_changes_total"] == 0 for r in results), results
        assert cache.has_entry(key_sha) is False
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
