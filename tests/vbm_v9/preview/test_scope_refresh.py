"""Regression tests for scope refresh, marker authority, _root_ held mentions, and RO init snapshots."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from conftest import seed_synthetic_block
from vbm_v9 import IncrementalVbmStore, TamperedReceiptError
from vbm_v9.preview import (
    ReadOnlyPreviewAdapter,
    ReadOnlySqliteView,
    RejectionCode,
    ScopePolicy,
    SharedPreviewCache,
    WorkerScopeGuard,
    store_view as preview_store_view,
)


class _ConnProxy:
    def __init__(
        self,
        real_conn: sqlite3.Connection,
        *,
        after_sql_prefix: str | None = None,
        callback: Callable[[], None] | None = None,
    ) -> None:
        self._real = real_conn
        self._after_sql_prefix = after_sql_prefix
        self._callback = callback
        self.fired = False
        self.in_transaction_when_fired: bool | None = None

    def execute(self, sql: str, *args: Any, **kwargs: Any) -> Any:
        result = self._real.execute(sql, *args, **kwargs)
        normalized = " ".join(sql.split()).upper()
        if (
            not self.fired
            and self._after_sql_prefix is not None
            and self._callback is not None
            and normalized.startswith(self._after_sql_prefix)
        ):
            self.fired = True
            self.in_transaction_when_fired = bool(self._real.in_transaction)
            self._callback()
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {
            "_real",
            "_after_sql_prefix",
            "_callback",
            "fired",
            "in_transaction_when_fired",
        }:
            object.__setattr__(self, name, value)
        else:
            setattr(self._real, name, value)


def test_fresh_worker_lease_valid_after_eviction_and_new_admission(
    disposable_chain, tmp_path: Path, default_policy, default_build, default_context
):
    store: IncrementalVbmStore = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    cache = SharedPreviewCache(tmp_path / "cache")
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-refresh")

    old_freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert old_freeze.authorized and old_freeze.key is not None
    old_preview = adapter.build_hypothetical_preview(old_freeze, status="closed")
    cache.put(old_preview)
    old_lease = WorkerScopeGuard.create_lease(
        old_freeze, worker_id="w-old", policy=default_policy, build=default_build
    )

    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)

    v_evict, p_evict = cache.serve(
        adapter,
        old_preview.key.key_sha256,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert not v_evict.authorized and p_evict is None
    assert cache.has_entry(old_preview.key.key_sha256) is False
    marker = cache.read_invalidation_marker("pilot")
    assert marker is not None
    assert marker["evicted_key_sha256"] == old_preview.key.key_sha256

    v_old_lease = WorkerScopeGuard.check_lease(
        adapter,
        old_lease,
        policy=default_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert not v_old_lease.authorized
    assert RejectionCode.WORKER_STALE in v_old_lease.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_old_lease.reasons

    fresh_blk = seed_synthetic_block(
        store,
        const_name="Demo.freshAfterWithdraw",
        family_id="pilot",
        slot=1,
        statement="theorem Demo.freshAfterWithdraw : True",
        proof="trivial",
    )
    fresh_freeze = adapter.authorize_freeze(
        fresh_blk.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert fresh_freeze.authorized and fresh_freeze.key is not None
    assert fresh_freeze.scope_sha256 != marker["live_scope_sha256"]

    fresh_lease = WorkerScopeGuard.create_lease(
        fresh_freeze, worker_id="w-fresh", policy=default_policy, build=default_build
    )
    v_fresh_lease = WorkerScopeGuard.check_lease(
        adapter,
        fresh_lease,
        policy=default_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert v_fresh_lease.authorized is True
    assert v_fresh_lease.reasons == ()

    store.withdraw(fresh_blk.const_name, family_id="pilot", include_script_mentions=False)
    v_fresh_revoked = WorkerScopeGuard.check_lease(
        adapter,
        fresh_lease,
        policy=default_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert not v_fresh_revoked.authorized
    assert RejectionCode.WORKER_STALE in v_fresh_revoked.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_fresh_revoked.reasons


def test_worker_lease_unaffected_by_invalidation_marker_from_different_scope(
    disposable_chain, tmp_path: Path, default_build, default_context
):
    store: IncrementalVbmStore = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    cache = SharedPreviewCache(tmp_path / "cache")
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-scopes")

    slot5 = seed_synthetic_block(
        store,
        const_name="Demo.slotFive",
        family_id="pilot",
        slot=5,
        statement="theorem Demo.slotFive : True",
        proof="trivial",
    )
    shared_parent = seed_synthetic_block(
        store,
        const_name="Shared.helper",
        family_id="shared",
        slot=1,
        statement="theorem Shared.helper : True",
        proof="trivial",
    )
    shared_child = seed_synthetic_block(
        store,
        const_name="Demo.usesShared",
        family_id="pilot",
        slot=2,
        statement="theorem Demo.usesShared : True",
        proof="Shared.helper",
        dep_ids=(shared_parent.block_id,),
    )

    narrow_policy = ScopePolicy(family_id="pilot", max_slot=4)
    wide_policy = ScopePolicy(family_id="pilot", max_slot=6)
    multi_policy = ScopePolicy(
        family_id="pilot", max_slot=4, extra_allowed_dep_families=frozenset({"shared"})
    )

    narrow_freeze = adapter.authorize_freeze(
        c.const_name, policy=narrow_policy, build=default_build, context=default_context
    )
    assert narrow_freeze.authorized
    narrow_preview = adapter.build_hypothetical_preview(narrow_freeze, status="closed")
    cache.put(narrow_preview)

    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)
    v_evict, _ = cache.serve(
        adapter,
        narrow_preview.key.key_sha256,
        policy=narrow_policy,
        build=default_build,
        context=default_context,
    )
    assert not v_evict.authorized
    assert cache.read_invalidation_marker("pilot") is not None

    wide_freeze = adapter.authorize_freeze(
        slot5.const_name, policy=wide_policy, build=default_build, context=default_context
    )
    assert wide_freeze.authorized
    wide_lease = WorkerScopeGuard.create_lease(
        wide_freeze, worker_id="w-wide", policy=wide_policy, build=default_build
    )
    v_wide = WorkerScopeGuard.check_lease(
        adapter,
        wide_lease,
        policy=wide_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert v_wide.authorized is True

    multi_freeze = adapter.authorize_freeze(
        shared_child.const_name, policy=multi_policy, build=default_build, context=default_context
    )
    assert multi_freeze.authorized
    multi_lease = WorkerScopeGuard.create_lease(
        multi_freeze, worker_id="w-multi", policy=multi_policy, build=default_build
    )
    v_multi = WorkerScopeGuard.check_lease(
        adapter,
        multi_lease,
        policy=multi_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert v_multi.authorized is True

    store.withdraw(shared_parent.const_name, family_id="shared", include_script_mentions=False)
    v_multi_stale = WorkerScopeGuard.check_lease(
        adapter,
        multi_lease,
        policy=multi_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    )
    assert not v_multi_stale.authorized
    assert RejectionCode.WORKER_STALE in v_multi_stale.reasons
    assert RejectionCode.SCOPE_MISMATCH in v_multi_stale.reasons
    assert RejectionCode.DEPENDENCY_INACTIVE in v_multi_stale.reasons


def test_mismatched_policy_build_context_cache_access_rejects_without_evicting_owner(
    disposable_chain, tmp_path: Path, default_policy, default_build, default_context
):
    store: IncrementalVbmStore = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    seed_synthetic_block(
        store,
        const_name="Demo.slotFiveExtra",
        family_id="pilot",
        slot=5,
        statement="theorem Demo.slotFiveExtra : True",
        proof="trivial",
    )
    seed_synthetic_block(
        store,
        const_name="Shared.otherFamily",
        family_id="shared",
        slot=1,
        statement="theorem Shared.otherFamily : True",
        proof="trivial",
    )
    cache = SharedPreviewCache(tmp_path / "cache")
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-owner")

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert freeze.authorized and freeze.key is not None
    preview = adapter.build_hypothetical_preview(
        freeze, status="closed", target_goal="m ≤ n", step=f"apply _root_.{c.const_name}"
    )
    cache.put(preview)
    owner_lease = WorkerScopeGuard.create_lease(
        freeze, worker_id="w-owner", policy=default_policy, build=default_build
    )
    key_sha = preview.key.key_sha256

    mismatches = (
        (
            {"policy": ScopePolicy(family_id="other", max_slot=4)},
            RejectionCode.FAMILY_MISMATCH,
        ),
        (
            {"policy": ScopePolicy(family_id="pilot", max_slot=2)},
            RejectionCode.SLOT_OUT_OF_RANGE,
        ),
        (
            {"policy": ScopePolicy(family_id="pilot", max_slot=6)},
            RejectionCode.SLOT_OUT_OF_RANGE,
        ),
        (
            {
                "policy": ScopePolicy(
                    family_id="pilot",
                    max_slot=4,
                    extra_allowed_dep_families=frozenset({"shared"}),
                )
            },
            RejectionCode.POLICY_MISMATCH,
        ),
        (
            {
                "policy": ScopePolicy(
                    family_id="pilot",
                    max_slot=4,
                    held_names=frozenset({"Unrelated.secret"}),
                )
            },
            RejectionCode.POLICY_MISMATCH,
        ),
        (
            {"build": replace(default_build, base_manifest_sha256="f" * 64)},
            RejectionCode.BUILD_IDENTITY_MISMATCH,
        ),
        (
            {"context": replace(default_context, session_id="sess-foreign")},
            RejectionCode.SESSION_MISMATCH,
        ),
        (
            {"context": replace(default_context, goal_type="0 = 1")},
            RejectionCode.CONTEXT_MISMATCH,
        ),
    )

    for overrides, expected_reason in mismatches:
        kwargs = {
            "policy": default_policy,
            "build": default_build,
            "context": default_context,
            **overrides,
        }
        v_srv, p_srv = cache.serve(adapter, key_sha, **kwargs)
        assert not v_srv.authorized and p_srv is None
        assert expected_reason in v_srv.reasons
        assert RejectionCode.SCOPE_MISMATCH not in v_srv.reasons

        v_reu, prev_reu, handoff_reu = cache.get_authorized(
            adapter, key_sha, stage="reuse", **kwargs
        )
        assert not v_reu.authorized and prev_reu is None and handoff_reu is None
        assert expected_reason in v_reu.reasons
        assert RejectionCode.SCOPE_MISMATCH not in v_reu.reasons

        assert cache.has_entry(key_sha) is True
        assert cache.read_invalidation_marker("pilot") is None

    v_owner_srv, p_owner_srv = cache.serve(
        adapter,
        key_sha,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert v_owner_srv.authorized and p_owner_srv is not None
    assert p_owner_srv["statement"] == c.statement
    assert WorkerScopeGuard.check_lease(
        adapter,
        owner_lease,
        policy=default_policy,
        build=default_build,
        context=default_context,
        cache=cache,
    ).authorized

    store.withdraw(a.const_name, family_id="pilot", include_script_mentions=False)
    v_revoked, p_revoked = cache.serve(
        adapter,
        key_sha,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert not v_revoked.authorized and p_revoked is None
    assert RejectionCode.SCOPE_MISMATCH in v_revoked.reasons
    assert RejectionCode.BLOCK_INACTIVE in v_revoked.reasons
    assert cache.has_entry(key_sha) is False
    assert cache.read_invalidation_marker("pilot") is not None


def test_held_script_mentions_detects_root_prefix_without_substring_false_positives(
    tmp_path: Path, default_build, default_context
):
    db_path = tmp_path / "held_mentions.sqlite"
    stored_dir = tmp_path / "stored"
    with IncrementalVbmStore(db_path=db_path, stored_dir=stored_dir) as store:
        adapter = ReadOnlyPreviewAdapter(store)
        policy = ScopePolicy(
            family_id="pilot",
            max_slot=20,
            held_names=frozenset({"Target.secretTheorem"}),
        )

        rejected_cases = (
            ("Demo.rootApply", "by apply _root_.Target.secretTheorem <;> try assumption"),
            ("Demo.rootAt", "exact @_root_.Target.secretTheorem"),
            ("Demo.rootParens", "exact (_root_.Target.secretTheorem)"),
            ("Demo.bareRef", "exact Target.secretTheorem"),
        )
        for idx, (cname, proof_text) in enumerate(rejected_cases, start=1):
            seed_synthetic_block(
                store,
                const_name=cname,
                family_id="pilot",
                slot=idx,
                statement=f"theorem {cname} : True",
                proof=proof_text,
            )
            verdict, payload = adapter.serve(
                cname, policy=policy, build=default_build, context=default_context
            )
            assert not verdict.authorized and payload is None, cname
            assert RejectionCode.HELD_SCRIPT_MENTION in verdict.reasons, cname

        root_policy = ScopePolicy(
            family_id="pilot",
            max_slot=20,
            held_names=frozenset({"_root_.Target.secretTheorem"}),
        )
        v_root_held, p_root_held = adapter.serve(
            "Demo.bareRef", policy=root_policy, build=default_build, context=default_context
        )
        assert not v_root_held.authorized and p_root_held is None
        assert RejectionCode.HELD_SCRIPT_MENTION in v_root_held.reasons

        allowed_cases = (
            ("Demo.otherNamespace", "exact Other.Target.secretTheorem"),
            ("Demo.prefixWordRoot", "exact My_root_.Target.secretTheorem"),
            ("Demo.nestedRoot", "exact Foo._root_.Target.secretTheorem"),
            ("Demo.suffixDigit", "exact _root_.Target.secretTheorem2"),
            ("Demo.suffixDot", "exact _root_.Target.secretTheorem.aux"),
            ("Demo.suffixUnderscore", "exact _root_.Target.secretTheorem_helper"),
            ("Demo.suffixQuestion", "exact Target.secretTheorem?"),
            ("Demo.suffixBang", "exact Target.secretTheorem!"),
            ("Demo.suffixPrime", "exact Target.secretTheorem'"),
            ("Demo.rootSuffixQuestion", "exact _root_.Target.secretTheorem?"),
            ("Demo.rootSuffixBang", "exact _root_.Target.secretTheorem!"),
            ("Demo.rootSuffixPrime", "exact _root_.Target.secretTheorem'"),
            ("Demo.metavarQuestion", "exact ?Target.secretTheorem"),
            ("Demo.identBangPrefix", "exact foo!Target.secretTheorem"),
            ("Demo.suffixSubscript", "exact Target.secretTheorem₁"),
            ("Demo.prefixWordBare", "exact XTarget.secretTheorem"),
        )
        for idx, (cname, proof_text) in enumerate(allowed_cases, start=10):
            seed_synthetic_block(
                store,
                const_name=cname,
                family_id="pilot",
                slot=idx,
                statement=f"theorem {cname} : True",
                proof=proof_text,
            )
            verdict, payload = adapter.serve(
                cname,
                policy=ScopePolicy(
                    family_id="pilot",
                    max_slot=40,
                    held_names=frozenset({"Target.secretTheorem"}),
                ),
                build=default_build,
                context=default_context,
            )
            assert verdict.authorized and payload is not None, cname
            assert payload["statement"] == f"theorem {cname} : True"


def test_withdraw_script_only_root_mentions_and_near_misses_without_dep_edges(
    tmp_path: Path,
):
    db_path = tmp_path / "script_withdraw.sqlite"
    stored_dir = tmp_path / "stored"
    with IncrementalVbmStore(db_path=db_path, stored_dir=stored_dir) as store:
        root = seed_synthetic_block(
            store,
            const_name="Demo.secretRoot",
            family_id="pilot",
            slot=1,
            statement="theorem Demo.secretRoot : True",
            proof="trivial",
        )
        genuine_root = seed_synthetic_block(
            store,
            const_name="Demo.usesRootScript",
            family_id="pilot",
            slot=2,
            statement="theorem Demo.usesRootScript : True",
            proof="trivial",
            dep_ids=(),
            recipe_extra={"script": "(apply _root_.Demo.secretRoot <;> try assumption)"},
        )
        genuine_root_child = seed_synthetic_block(
            store,
            const_name="Demo.childOfRootScript",
            family_id="pilot",
            slot=3,
            statement="theorem Demo.childOfRootScript : True",
            proof="Demo.usesRootScript",
            dep_ids=(genuine_root.block_id,),
            recipe_extra={"script": "(exact True.intro)"},
        )
        genuine_bare = seed_synthetic_block(
            store,
            const_name="Demo.usesBareScript",
            family_id="pilot",
            slot=4,
            statement="theorem Demo.usesBareScript : True",
            proof="trivial",
            dep_ids=(),
            recipe_extra={"script": "(exact Demo.secretRoot)"},
        )

        near_misses = (
            ("Demo.missOtherNs", "(exact Other.Demo.secretRoot)"),
            ("Demo.missQuestion", "(exact Demo.secretRoot?)"),
            ("Demo.missBang", "(exact Demo.secretRoot!)"),
            ("Demo.missPrime", "(exact Demo.secretRoot')"),
            ("Demo.missRootQuestion", "(exact _root_.Demo.secretRoot?)"),
            ("Demo.missRootBang", "(exact _root_.Demo.secretRoot!)"),
            ("Demo.missRootPrime", "(exact _root_.Demo.secretRoot')"),
            ("Demo.missDigit", "(exact Demo.secretRoot2)"),
            ("Demo.missUnderscore", "(exact Demo.secretRoot_aux)"),
            ("Demo.missDot", "(exact Demo.secretRoot.aux)"),
            ("Demo.missPrefixRoot", "(exact My_root_.Demo.secretRoot)"),
            ("Demo.missNestedRoot", "(exact Foo._root_.Demo.secretRoot)"),
        )
        surviving_blocks = []
        for idx, (cname, script_text) in enumerate(near_misses, start=10):
            surviving_blocks.append(
                seed_synthetic_block(
                    store,
                    const_name=cname,
                    family_id="pilot",
                    slot=idx,
                    statement=f"theorem {cname} : True",
                    proof="trivial",
                    dep_ids=(),
                    recipe_extra={"script": script_text},
                )
            )

        report = store.withdraw(root.const_name, family_id="pilot", include_script_mentions=True)
        assert set(report.retired_const_names) == {
            root.const_name,
            genuine_root.const_name,
            genuine_root_child.const_name,
            genuine_bare.const_name,
        }
        assert set(report.extra_script_retired) == {
            genuine_root.const_name,
            genuine_root_child.const_name,
            genuine_bare.const_name,
        }
        assert report.surviving_active_count == len(surviving_blocks)
        for blk in surviving_blocks:
            assert store.is_authorized([blk.block_id], verify_olean_on_disk=True) is True

    db_path_opt = tmp_path / "script_withdraw_disabled.sqlite"
    with IncrementalVbmStore(db_path=db_path_opt, stored_dir=tmp_path / "stored_opt") as store2:
        root2 = seed_synthetic_block(
            store2,
            const_name="Demo.secretRoot",
            family_id="pilot",
            slot=1,
            statement="theorem Demo.secretRoot : True",
            proof="trivial",
        )
        script_only = seed_synthetic_block(
            store2,
            const_name="Demo.usesRootScriptOnly",
            family_id="pilot",
            slot=2,
            statement="theorem Demo.usesRootScriptOnly : True",
            proof="trivial",
            dep_ids=(),
            recipe_extra={"script": "(apply _root_.Demo.secretRoot)"},
        )
        rep2 = store2.withdraw(root2.const_name, family_id="pilot", include_script_mentions=False)
        assert rep2.retired_const_names == (root2.const_name,)
        assert rep2.extra_script_retired == ()
        assert store2.is_authorized([script_only.block_id], verify_olean_on_disk=True) is True


def test_readonly_sqlite_view_init_reads_consistent_snapshot_and_closes_on_error(
    disposable_chain, default_policy, default_build, default_context, monkeypatch
):
    db_path: Path = disposable_chain["db_path"]
    stored_dir: Path = disposable_chain["stored_dir"]
    writer_store: IncrementalVbmStore = disposable_chain["store"]
    c = disposable_chain["c"]

    real_connect = sqlite3.connect
    created_proxies: list[_ConnProxy] = []

    def _admit_concurrent_child() -> None:
        seed_synthetic_block(
            writer_store,
            const_name="Demo.concurrentChild",
            family_id="pilot",
            slot=4,
            statement="theorem Demo.concurrentChild : True",
            proof="Demo.leafConsequence",
            dep_ids=(c.block_id,),
        )

    def _wrapped_connect(*args: Any, **kwargs: Any) -> Any:
        conn = real_connect(*args, **kwargs)
        proxy = _ConnProxy(
            conn,
            after_sql_prefix="SELECT * FROM BLOCKS",
            callback=_admit_concurrent_child,
        )
        created_proxies.append(proxy)
        return proxy

    monkeypatch.setattr(preview_store_view.sqlite3, "connect", _wrapped_connect)

    with ReadOnlySqliteView(db_path, stored_dir=stored_dir) as ro_view:
        assert len(created_proxies) == 1
        proxy = created_proxies[0]
        assert proxy.fired is True
        assert proxy.in_transaction_when_fired is True
        assert proxy._real.in_transaction is False
        assert ro_view.reload_count == 1

        wide_policy = ScopePolicy(family_id="pilot", max_slot=6)
        adapter = ReadOnlyPreviewAdapter(ro_view, worker_id="w-init-race")
        verdict, payload = adapter.serve(
            "Demo.concurrentChild",
            policy=wide_policy,
            build=default_build,
            context=default_context,
        )
        assert verdict.authorized and payload is not None
        assert payload["statement"] == "theorem Demo.concurrentChild : True"
        assert ro_view.reload_count == 2

    raw_conns: list[sqlite3.Connection] = []

    def _recording_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        conn = real_connect(*args, **kwargs)
        raw_conns.append(conn)
        return conn

    monkeypatch.setattr(preview_store_view.sqlite3, "connect", _recording_connect)
    with pytest.raises(TamperedReceiptError):
        ReadOnlySqliteView(db_path, stored_dir=stored_dir, receipt_key=b"\x22" * 32)
    assert len(raw_conns) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        raw_conns[0].execute("SELECT 1")
