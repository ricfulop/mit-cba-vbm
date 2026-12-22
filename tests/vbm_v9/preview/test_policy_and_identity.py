"""Behavioral tests for vbm_v9.preview defaults, details, policy, containment, corruption, and deep chains."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import pytest

from conftest import file_sha256, seed_synthetic_block
from vbm_v9 import (
    LEAN_COMMIT,
    AuditRequest,
    AuditResult,
    BlockAdmission,
    IncrementalVbmStore,
    LeanDaemonProcess,
    OleanIntegrityError,
    ProbeItem,
    ProbeResult,
    RecheckItemResult,
    RecheckResult,
    StoredRef,
    VbmLeanVerifierPool,
    execute_trial_local_path,
    store as vbm_store,
)
from vbm_v9.preview import (
    AuditEvent,
    AuthorizationVerdict,
    HypotheticalPreview,
    LiveStoreView,
    ReadOnlyPreviewAdapter,
    ReadOnlySqliteView,
    RejectionCode,
    ReuseHandoff,
    ScopePolicy,
    StoreSnapshot,
)


@pytest.fixture
def adversarial_inputs() -> dict[str, Any]:
    raw = json.loads(
        '{"bad_details": 1, "bad_target": 123, '
        '"disable_disk_verify": {"verify_olean_on_disk": false}, '
        '"disable_root_containment": {"require_olean_within_stored_dir": false}, '
        '"grant_acceptance": {"grants_proof_acceptance": true}}'
    )
    assert isinstance(raw, dict)
    return raw


class _StubDaemon(LeanDaemonProcess):
    def __init__(self, *, is_running: bool = True) -> None:
        self._running = is_running

    @property
    def is_running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._running = False


class _SpyPool(VbmLeanVerifierPool):
    """Offline spy verifier pool proving pre-probe failure stops before any RPC."""

    def __init__(self, *, probe_deps: tuple[str, ...] = ()) -> None:
        self.lean_commit = LEAN_COMMIT
        self.probe_daemon = _StubDaemon(is_running=True)
        self.audit_daemon = _StubDaemon(is_running=True)
        self.probe_deps = probe_deps
        self.calls: list[str] = []

    def discard_stale_workers(
        self,
        *,
        eligible_blocks: Iterable[tuple[str, str]] | None = None,
        retired_block_ids: Iterable[str] | None = None,
    ) -> tuple[bool, bool]:
        return (False, False)

    def probe_batch(
        self,
        items: Sequence[ProbeItem],
        authorized_stored: Sequence[StoredRef] = (),
        *,
        stop_on_first_ok: bool = True,
        deadline: float | None = None,
    ) -> tuple[list[ProbeResult], int]:
        self.calls.append("probe_batch")
        return (
            [
                ProbeResult(
                    ok=True,
                    deps=self.probe_deps,
                    direct=self.probe_deps,
                    transitive=self.probe_deps,
                    axioms=(),
                    closure=len(self.probe_deps) + 1,
                    type_hash="101",
                    body_hash="202",
                    elapsed_ns=100,
                )
            ],
            100,
        )

    def audit_and_emit(
        self, request: AuditRequest, *, deadline: float | None = None
    ) -> AuditResult:
        self.calls.append("audit_and_emit")
        out_path = Path(request.out_olean)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"spy-emitted:{request.ident}:{request.script}".encode("utf-8")
        out_path.write_bytes(payload)
        osha = hashlib.sha256(payload).hexdigest()
        deps = sorted(request.expected_deps or ())
        verdict: dict[str, Any] = {
            "ok": True,
            "key": request.ident,
            "direct": deps,
            "deps": deps,
            "transitive": deps,
            "axioms": [],
            "closure": len(deps) + 1,
            "type_hash": request.expected_type_hash or "101",
            "body_hash": request.expected_body_hash or "202",
        }
        return AuditResult(
            ok=True,
            verdict=verdict,
            olean_sha256=osha,
            overlay_size=len(request.authorized_stored),
            elab_ns=100,
            kernel_ns=100,
            emit_ns=100,
            elapsed_ns=300,
            lean_commit=self.lean_commit,
        )

    def recheck_batch(
        self,
        authorized_stored: Sequence[StoredRef],
        keys: Sequence[str],
        *,
        held: Sequence[str] = (),
        retired: Sequence[str] = (),
        permitted_prefix: Sequence[str] = (),
        permitted_prefix_prefixes: Sequence[str] | None = None,
        enable_case_support: bool | None = None,
        deadline: float | None = None,
    ) -> RecheckResult:
        self.calls.append("recheck_batch")
        items = tuple(
            RecheckItemResult(
                ok=True,
                key=k,
                verdict={"ok": True, "key": k, "axioms": []},
                overlay_size=len(authorized_stored),
                kernel_ns=100,
            )
            for k in keys
        )
        return RecheckResult(
            ok=True,
            results=items,
            absent=tuple(sorted(retired)),
            elapsed_ns=100,
            lean_commit=self.lean_commit,
        )


def test_valid_three_hop_freeze_serve_reuse_and_zero_sql_mutations(
    disposable_chain, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    a, b, c = disposable_chain["a"], disposable_chain["b"], disposable_chain["c"]
    audit_events: list[AuditEvent] = []
    adapter = ReadOnlyPreviewAdapter(store, worker_id="w-1", audit_sink=audit_events)

    tc_before = store.conn.total_changes
    freeze = adapter.authorize_freeze(
        c.const_name,
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert freeze.authorized is True
    assert freeze.reasons == ()
    assert freeze.store_sql_changes == 0
    assert freeze.key is not None
    assert freeze.statement == c.statement
    assert [s.block_id for s in freeze.closure] == [a.block_id, b.block_id, c.block_id]
    assert freeze.scope_sha256 == store.scope_sha256(family_id="pilot", max_slot=4)

    key_verdict, key_payload = adapter.serve(
        freeze.key, policy=default_policy, build=default_build, context=default_context
    )
    assert key_verdict.authorized is True
    assert key_payload == {
        "preview_key_sha256": freeze.key.key_sha256,
        "candidate": c.const_name,
        "module": c.mod_name,
        "statement": c.statement,
        "grants_proof_acceptance": False,
    }

    preview = adapter.build_hypothetical_preview(
        freeze,
        status="closed",
        target_goal="m ≤ n",
        step=f"apply _root_.{c.const_name} <;> try assumption",
        used_hyps=("hn", "hd"),
        remaining_goals=(),
    )
    assert isinstance(preview, HypotheticalPreview)
    assert preview.grants_proof_acceptance is False
    assert not hasattr(preview, "to_visible_dict")
    assert not hasattr(preview, "render")
    assert not hasattr(preview, "statement")

    serve_default, default_payload = adapter.serve(
        preview, policy=default_policy, build=default_build, context=default_context
    )
    assert serve_default.authorized is True
    assert serve_default.store_sql_changes == 0
    assert default_payload == key_payload
    for hidden_key in (
        "status",
        "target",
        "step",
        "failure_reason",
        "used",
        "remaining",
        "worker_id",
        "store_data_version",
    ):
        assert hidden_key not in default_payload

    serve_details, detailed_payload = adapter.serve(
        preview,
        policy=default_policy,
        build=default_build,
        context=default_context,
        details=True,
    )
    assert serve_details.authorized is True
    assert detailed_payload is not None
    assert detailed_payload["statement"] == c.statement
    assert detailed_payload["status"] == "closed"
    assert detailed_payload["target"] == "m ≤ n"
    assert detailed_payload["step"] == f"apply _root_.{c.const_name} <;> try assumption"
    assert detailed_payload["failure_reason"] is None
    assert detailed_payload["used"] == ["hn", "hd"]
    assert detailed_payload["remaining"] == []
    assert detailed_payload["grants_proof_acceptance"] is False

    reuse_verdict, handoff = adapter.authorize_reuse(
        preview, policy=default_policy, build=default_build, context=default_context
    )
    assert reuse_verdict.authorized is True
    assert isinstance(handoff, ReuseHandoff)
    assert handoff.grants_proof_acceptance is False
    assert [r.block_id for r in handoff.closure_refs] == [a.block_id, b.block_id, c.block_id]
    assert store.conn.total_changes == tc_before
    assert [e.stage for e in audit_events] == ["freeze", "serve", "serve", "serve", "reuse"]
    assert all(e.authorized and e.store_sql_changes == 0 for e in audit_events)


def test_serve_preserves_statement_on_no_match_and_allows_zero_upfront_args(
    disposable_chain,
    default_policy,
    default_build,
    default_context,
    adversarial_inputs: dict[str, Any],
):
    store = disposable_chain["store"]
    c = disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    v_name, p_name = adapter.serve(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert v_name.authorized is True
    assert p_name is not None
    assert p_name["statement"] == c.statement
    assert p_name["grants_proof_acceptance"] is False
    assert "status" not in p_name and "step" not in p_name

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    bare_preview = adapter.build_hypothetical_preview(freeze)
    assert bare_preview.status is None
    assert bare_preview.target_goal is None
    v_bare, p_bare = adapter.serve(
        bare_preview, policy=default_policy, build=default_build, context=default_context
    )
    assert v_bare.authorized and p_bare is not None
    assert p_bare["statement"] == c.statement
    assert "status" not in p_bare

    no_match = adapter.build_hypothetical_preview(
        freeze,
        status="no_match",
        target_goal="0 = 1",
        failure_reason="head mismatch",
    )
    v_nm_default, p_nm_default = adapter.serve(
        no_match, policy=default_policy, build=default_build, context=default_context
    )
    assert v_nm_default.authorized and p_nm_default is not None
    assert p_nm_default["statement"] == c.statement
    assert "status" not in p_nm_default
    assert "failure_reason" not in p_nm_default
    assert "step" not in p_nm_default

    v_nm_details, p_nm_details = adapter.serve(
        no_match,
        policy=default_policy,
        build=default_build,
        context=default_context,
        details=True,
    )
    assert v_nm_details.authorized and p_nm_details is not None
    assert p_nm_details["statement"] == c.statement
    assert p_nm_details["status"] == "no_match"
    assert p_nm_details["failure_reason"] == "head mismatch"
    assert p_nm_details["step"] is None
    assert p_nm_details["used"] == []
    assert p_nm_details["remaining"] == []
    assert p_nm_details["grants_proof_acceptance"] is False

    v_bad_flag, p_bad_flag = adapter.serve(
        no_match,
        policy=default_policy,
        build=default_build,
        context=default_context,
        details=adversarial_inputs["bad_details"],
    )
    assert not v_bad_flag.authorized and p_bad_flag is None
    assert RejectionCode.INVALID_INPUT in v_bad_flag.reasons

    v_bad_target, p_bad_target = adapter.serve(
        adversarial_inputs["bad_target"],
        policy=default_policy,
        build=default_build,
        context=default_context,
    )
    assert not v_bad_target.authorized and p_bad_target is None
    assert RejectionCode.INVALID_INPUT in v_bad_target.reasons

    object.__setattr__(no_match, "statement", "theorem Forged : False")
    v_still_live, p_still_live = adapter.serve(
        no_match, policy=default_policy, build=default_build, context=default_context
    )
    assert v_still_live.authorized and p_still_live is not None
    assert p_still_live["statement"] == c.statement

    tampered_preview = adapter.build_hypothetical_preview(freeze, status="closed")
    object.__setattr__(tampered_preview, "grants_proof_acceptance", True)
    v_tamp, p_tamp = adapter.serve(
        tampered_preview, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_tamp.authorized and p_tamp is None
    assert RejectionCode.PREVIEW_KEY_TAMPERED in v_tamp.reasons


def test_family_mismatch_and_cross_family_dependency_leak_rejected(
    disposable_chain, default_build, default_context
):
    store = disposable_chain["store"]
    c = disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    wrong_family = ScopePolicy(family_id="other", max_slot=4)
    v_wrong, p_wrong = adapter.serve(
        c.const_name, policy=wrong_family, build=default_build, context=default_context
    )
    assert not v_wrong.authorized and p_wrong is None
    assert RejectionCode.FAMILY_MISMATCH in v_wrong.reasons

    secret_parent = seed_synthetic_block(
        store,
        const_name="Secret.privateLemma",
        family_id="secret",
        slot=1,
        statement="theorem Secret.privateLemma : True",
        proof="trivial",
    )
    cross_child = seed_synthetic_block(
        store,
        const_name="Demo.crossFamilyChild",
        family_id="pilot",
        slot=2,
        statement="theorem Demo.crossFamilyChild : True",
        proof="Secret.privateLemma",
        dep_ids=(secret_parent.block_id,),
    )
    strict_policy = ScopePolicy(family_id="pilot", max_slot=4)
    v_leak = adapter.authorize_freeze(
        cross_child.const_name, policy=strict_policy, build=default_build, context=default_context
    )
    assert not v_leak.authorized
    assert RejectionCode.DEPENDENCY_FAMILY_MISMATCH in v_leak.reasons

    explicit_policy = ScopePolicy(
        family_id="pilot", max_slot=4, extra_allowed_dep_families=frozenset({"secret"})
    )
    v_allowed = adapter.authorize_freeze(
        cross_child.const_name,
        policy=explicit_policy,
        build=default_build,
        context=default_context,
    )
    assert v_allowed.authorized is True
    assert [s.family_id for s in v_allowed.closure] == ["secret", "pilot"]


def test_slot_cutoff_enforced_on_candidate_and_transitive_ancestor(
    disposable_chain, default_build, default_context
):
    store = disposable_chain["store"]
    c = disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    v_cand = adapter.authorize_freeze(
        c.const_name,
        policy=ScopePolicy(family_id="pilot", max_slot=3),
        build=default_build,
        context=default_context,
    )
    assert not v_cand.authorized
    assert RejectionCode.SLOT_OUT_OF_RANGE in v_cand.reasons

    future_parent = seed_synthetic_block(
        store,
        const_name="Demo.futureAncestor",
        family_id="pilot",
        slot=5,
        statement="theorem Demo.futureAncestor : True",
        proof="trivial",
    )
    backdated_child = seed_synthetic_block(
        store,
        const_name="Demo.backdatedChild",
        family_id="pilot",
        slot=2,
        statement="theorem Demo.backdatedChild : True",
        proof="Demo.futureAncestor",
        dep_ids=(future_parent.block_id,),
    )
    v_dep_slot = adapter.authorize_freeze(
        backdated_child.const_name,
        policy=ScopePolicy(family_id="pilot", max_slot=4),
        build=default_build,
        context=default_context,
    )
    assert not v_dep_slot.authorized
    assert RejectionCode.DEPENDENCY_SLOT_OUT_OF_RANGE in v_dep_slot.reasons


def test_held_candidate_transitive_dependency_alias_and_script_mention_rejected(
    disposable_chain, default_build, default_context
):
    store = disposable_chain["store"]
    a, b, c = disposable_chain["a"], disposable_chain["b"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    v_held_cand = adapter.authorize_freeze(
        c.const_name,
        policy=ScopePolicy(family_id="pilot", max_slot=4, held_names=frozenset({c.const_name})),
        build=default_build,
        context=default_context,
    )
    assert not v_held_cand.authorized
    assert RejectionCode.HELD_CANDIDATE in v_held_cand.reasons

    v_held_dep = adapter.authorize_freeze(
        c.const_name,
        policy=ScopePolicy(family_id="pilot", max_slot=4, held_names=frozenset({a.const_name})),
        build=default_build,
        context=default_context,
    )
    assert not v_held_dep.authorized
    assert RejectionCode.HELD_DEPENDENCY in v_held_dep.reasons

    for pol in (
        ScopePolicy(family_id="pilot", max_slot=4, held_block_ids=frozenset({a.block_id})),
        ScopePolicy(family_id="pilot", max_slot=4, held_mod_names=frozenset({b.mod_name})),
    ):
        verdict = adapter.authorize_freeze(
            c.const_name, policy=pol, build=default_build, context=default_context
        )
        assert not verdict.authorized
        assert RejectionCode.HELD_DEPENDENCY in verdict.reasons

    alias = seed_synthetic_block(
        store,
        const_name="Demo.renamedCopy",
        family_id="pilot",
        slot=1,
        statement=a.statement,
        proof="by exact Nat.le_of_dvd hn hd",
    )
    assert alias.block_id != a.block_id
    assert alias.statement_sha256 == a.statement_sha256
    v_alias = adapter.authorize_freeze(
        alias.const_name,
        policy=ScopePolicy(
            family_id="pilot",
            max_slot=4,
            held_statement_sha256s=frozenset({a.statement_sha256}),
        ),
        build=default_build,
        context=default_context,
    )
    assert not v_alias.authorized
    assert RejectionCode.HELD_STATEMENT_ALIAS in v_alias.reasons

    alias_child = seed_synthetic_block(
        store,
        const_name="Demo.dependsOnAlias",
        family_id="pilot",
        slot=2,
        statement="theorem Demo.dependsOnAlias {m n : Nat} (hn : 0 < n) (hd : m ∣ n) : m ≤ n",
        proof="Demo.renamedCopy hn hd",
        dep_ids=(alias.block_id,),
    )
    v_alias_dep = adapter.authorize_freeze(
        alias_child.const_name,
        policy=ScopePolicy(
            family_id="pilot",
            max_slot=4,
            held_statement_sha256s=frozenset({a.statement_sha256}),
        ),
        build=default_build,
        context=default_context,
    )
    assert not v_alias_dep.authorized
    assert RejectionCode.HELD_STATEMENT_ALIAS in v_alias_dep.reasons

    sneaky = seed_synthetic_block(
        store,
        const_name="Demo.scriptMention",
        family_id="pilot",
        slot=1,
        statement="theorem Demo.scriptMention : True",
        proof="by exact Target.secretTheorem",
    )
    v_script = adapter.authorize_freeze(
        sneaky.const_name,
        policy=ScopePolicy(
            family_id="pilot",
            max_slot=4,
            held_names=frozenset({"Target.secretTheorem"}),
        ),
        build=default_build,
        context=default_context,
    )
    assert not v_script.authorized
    assert RejectionCode.HELD_SCRIPT_MENTION in v_script.reasons


def test_build_axiom_session_and_context_identity_binding(
    disposable_chain, default_policy, default_build, default_context
):
    store = disposable_chain["store"]
    c = disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    bad_commit_build = replace(default_build, lean_commit="0" * 40)
    v_commit = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=bad_commit_build, context=default_context
    )
    assert not v_commit.authorized
    assert RejectionCode.LEAN_COMMIT_MISMATCH in v_commit.reasons

    axiom_free_build = replace(default_build, allowed_axioms=frozenset())
    v_ax = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=axiom_free_build, context=default_context
    )
    assert not v_ax.authorized
    assert RejectionCode.AXIOM_DISALLOWED in v_ax.reasons

    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert freeze.authorized is True
    preview = adapter.build_hypothetical_preview(freeze, status="closed", target_goal="m ≤ n")

    for kwargs, expected_reason in (
        (
            {"build": replace(default_build, base_manifest_sha256="f" * 64)},
            RejectionCode.BUILD_IDENTITY_MISMATCH,
        ),
        (
            {"build": replace(default_build, imported_builds=(("Init.Data.Nat.Dvd", "c" * 64),))},
            RejectionCode.BUILD_IDENTITY_MISMATCH,
        ),
        (
            {"context": replace(default_context, session_id="sess-pilot-02")},
            RejectionCode.SESSION_MISMATCH,
        ),
        (
            {"context": replace(default_context, recipient_id="paper-fresh-99")},
            RejectionCode.SESSION_MISMATCH,
        ),
        (
            {"context": replace(default_context, goal_type="3 ≤ 5")},
            RejectionCode.CONTEXT_MISMATCH,
        ),
        (
            {"context": replace(default_context, local_decls=(("hn", "0 < n"),))},
            RejectionCode.CONTEXT_MISMATCH,
        ),
        (
            {"context": replace(default_context, local_instances=("instLENat", "instOther"))},
            RejectionCode.CONTEXT_MISMATCH,
        ),
        (
            {"policy": replace(default_policy, held_names=frozenset({"Unrelated.lemma"}))},
            RejectionCode.POLICY_MISMATCH,
        ),
    ):
        call_kwargs = {
            "policy": default_policy,
            "build": default_build,
            "context": default_context,
            **kwargs,
        }
        verdict, payload = adapter.serve(preview, **call_kwargs)
        assert not verdict.authorized and payload is None
        assert verdict.statement is None
        assert expected_reason in verdict.reasons

    tampered_key = replace(preview.key, scope_sha256="0" * 64)
    v_tampered, p_tampered = adapter.serve(
        tampered_key, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_tampered.authorized and p_tampered is None
    assert RejectionCode.PREVIEW_KEY_TAMPERED in v_tampered.reasons


def test_scope_policy_mandatory_disk_and_root_containment_and_read_errors(
    disposable_chain,
    tmp_path: Path,
    default_policy,
    default_build,
    default_context,
    adversarial_inputs: dict[str, Any],
):
    with pytest.raises(ValueError, match="verify_olean_on_disk"):
        ScopePolicy(
            family_id="pilot",
            max_slot=4,
            **adversarial_inputs["disable_disk_verify"],
        )
    with pytest.raises(ValueError, match="require_olean_within_stored_dir"):
        ScopePolicy(
            family_id="pilot",
            max_slot=4,
            **adversarial_inputs["disable_root_containment"],
        )

    mutated_policy = ScopePolicy(family_id="pilot", max_slot=4)
    object.__setattr__(mutated_policy, "verify_olean_on_disk", False)
    object.__setattr__(mutated_policy, "require_olean_within_stored_dir", False)
    assert mutated_policy.held_digest() == default_policy.held_digest()

    db_path: Path = disposable_chain["db_path"]
    stored_dir: Path = disposable_chain["stored_dir"]
    c = disposable_chain["c"]

    with ReadOnlySqliteView(db_path, stored_dir=None) as ro_no_root:
        adapter_no_root = ReadOnlyPreviewAdapter(ro_no_root)
        v_none, p_none = adapter_no_root.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_none.authorized and p_none is None
        assert RejectionCode.OLEAN_PATH_OUTSIDE_STORE in v_none.reasons

    with IncrementalVbmStore(db_path=db_path, stored_dir=None) as live_no_root:
        adapter_live_no_root = ReadOnlyPreviewAdapter(LiveStoreView(live_no_root))
        v_live_none, p_live_none = adapter_live_no_root.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_live_none.authorized and p_live_none is None
        assert RejectionCode.OLEAN_PATH_OUTSIDE_STORE in v_live_none.reasons

    with ReadOnlySqliteView(db_path, stored_dir=tmp_path / "missing_root") as ro_missing_root:
        v_miss_root, p_miss_root = ReadOnlyPreviewAdapter(ro_missing_root).serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_miss_root.authorized and p_miss_root is None
        assert RejectionCode.OLEAN_PATH_OUTSIDE_STORE in v_miss_root.reasons

    outside_olean = tmp_path / "outside.olean"
    outside_olean.write_bytes(b"OUTSIDE-OLEAN")
    db2 = tmp_path / "escape.sqlite"
    stored2 = tmp_path / "stored2"
    with IncrementalVbmStore(db_path=db2, stored_dir=stored2) as store2:
        bid = vbm_store.make_block_id(
            vbm_store.compute_content_hash("theorem Demo.escape : True", "trivial", ())
        )
        store2.admit(
            BlockAdmission(
                const_name="Demo.escape",
                family_id="pilot",
                slot=1,
                statement="theorem Demo.escape : True",
                block_id=bid,
                verdict={"ok": True, "axioms": []},
                recipe={"proof": "trivial"},
                olean_path=outside_olean,
                olean_sha256=file_sha256(outside_olean),
            ),
            verify_olean_on_disk=False,
        )
        v_esc, p_esc = ReadOnlyPreviewAdapter(store2).serve(
            "Demo.escape", policy=mutated_policy, build=default_build, context=default_context
        )
        assert not v_esc.authorized and p_esc is None
        assert RejectionCode.OLEAN_PATH_OUTSIDE_STORE in v_esc.reasons

        sym_bid = vbm_store.make_block_id(
            vbm_store.compute_content_hash("theorem Demo.symEscape : True", "trivial", ())
        )
        sym_path = store2.olean_path_for(sym_bid)
        sym_path.parent.mkdir(parents=True, exist_ok=True)
        sym_path.symlink_to(outside_olean)
        store2.admit(
            BlockAdmission(
                const_name="Demo.symEscape",
                family_id="pilot",
                slot=1,
                statement="theorem Demo.symEscape : True",
                block_id=sym_bid,
                verdict={"ok": True, "axioms": []},
                recipe={"proof": "trivial"},
                olean_path=sym_path,
                olean_sha256=file_sha256(outside_olean),
            ),
            verify_olean_on_disk=False,
        )
        v_sym, p_sym = ReadOnlyPreviewAdapter(store2).serve(
            "Demo.symEscape", policy=default_policy, build=default_build, context=default_context
        )
        assert not v_sym.authorized and p_sym is None
        assert RejectionCode.OLEAN_PATH_OUTSIDE_STORE in v_sym.reasons

    c_path = Path(c.olean_path)
    orig_c_bytes = c_path.read_bytes()
    adapter = ReadOnlyPreviewAdapter(disposable_chain["store"])
    c_path.unlink()
    c_path.mkdir()
    try:
        v_dir, p_dir = adapter.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_dir.authorized and p_dir is None
        assert RejectionCode.STORE_INTEGRITY_ERROR in v_dir.reasons
    finally:
        c_path.rmdir()
        c_path.write_bytes(orig_c_bytes)

    if os.geteuid() != 0:
        c_path.chmod(0o000)
        try:
            v_perm, p_perm = adapter.serve(
                c.const_name, policy=default_policy, build=default_build, context=default_context
            )
            assert not v_perm.authorized and p_perm is None
            assert RejectionCode.STORE_INTEGRITY_ERROR in v_perm.reasons
        finally:
            c_path.chmod(0o644)

    v_ok, p_ok = adapter.serve(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert v_ok.authorized and p_ok is not None
    assert p_ok["statement"] == c.statement


def test_warm_auth_memo_ancestor_corruption_and_missing_binary_strictly_rejected(
    disposable_chain, default_policy, default_build, default_context
):
    """Strict v9 check: both core store and preview reject corrupt/missing warm ancestors."""
    store: IncrementalVbmStore = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    orig_a_bytes = Path(a.olean_path).read_bytes()
    assert store.get_active_by_name(c.const_name, family_id="pilot") is not None
    hmacs_warm = store.hmac_verify_count

    Path(a.olean_path).write_bytes(b"CORRUPTED-ANCESTOR-OLEAN")

    assert store.is_authorized([c.block_id], verify_olean_on_disk=False) is True
    assert store.hmac_verify_count == hmacs_warm

    with pytest.raises(OleanIntegrityError):
        store.is_authorized([c.block_id], verify_olean_on_disk=True)
    with pytest.raises(OleanIntegrityError):
        store.authorized_closure_refs([c.const_name], family_id="pilot", verify_olean_on_disk=True)
    assert store.hmac_verify_count == hmacs_warm

    child_bid = vbm_store.make_block_id(
        vbm_store.compute_content_hash("theorem Demo.childCorrupt : True", "trivial", (c.block_id,))
    )
    child_path = store.olean_path_for(child_bid)
    child_path.write_bytes(b"SYNTHETIC-CHILD")
    with pytest.raises(OleanIntegrityError):
        store.admit(
            BlockAdmission(
                const_name="Demo.childCorrupt",
                family_id="pilot",
                slot=4,
                statement="theorem Demo.childCorrupt : True",
                block_id=child_bid,
                direct_dep_ids=(c.block_id,),
                verdict={"ok": True, "axioms": []},
                recipe={"proof": "trivial"},
                olean_path=child_path,
                olean_sha256=file_sha256(child_path),
            ),
            verify_olean_on_disk=True,
        )
    assert store.get_block(child_bid) is None

    v_corrupt, p_corrupt = adapter.serve(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_corrupt.authorized and p_corrupt is None
    assert v_corrupt.store_sql_changes == 0
    assert RejectionCode.OLEAN_DIGEST_MISMATCH in v_corrupt.reasons

    Path(a.olean_path).unlink()
    with pytest.raises(OleanIntegrityError):
        store.is_authorized([c.block_id], verify_olean_on_disk=True)
    with pytest.raises(OleanIntegrityError):
        store.authorized_closure_refs([c.const_name], family_id="pilot", verify_olean_on_disk=True)
    v_missing, p_missing = adapter.serve(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert not v_missing.authorized and p_missing is None
    assert v_missing.store_sql_changes == 0
    assert RejectionCode.OLEAN_MISSING in v_missing.reasons

    Path(a.olean_path).write_bytes(orig_a_bytes)
    assert store.is_authorized([c.block_id], verify_olean_on_disk=True) is True
    v_ok, p_ok = adapter.serve(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert v_ok.authorized is True and p_ok is not None
    assert p_ok["statement"] == c.statement
    assert v_ok.store_sql_changes == 0


def test_preprobe_trial_path_blocks_warm_corrupt_or_missing_ancestor_and_matches_adapter(
    disposable_chain, default_policy, default_build, default_context
):
    """Pre-probe disk check stops before probe_batch even with verify_disk_readback=False."""
    store: IncrementalVbmStore = disposable_chain["store"]
    a, c = disposable_chain["a"], disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)

    orig_a_bytes = Path(a.olean_path).read_bytes()
    assert store.get_active_by_name(c.const_name, family_id="pilot") is not None

    for mode, mutate in (
        ("corrupt", lambda p: p.write_bytes(b"CORRUPT-PREPROBE")),
        ("missing", lambda p: p.unlink()),
    ):
        mutate(Path(a.olean_path))
        tc_before = store.conn.total_changes
        for verify_disk_readback in (False, True):
            pool = _SpyPool(probe_deps=())
            with pytest.raises(OleanIntegrityError):
                execute_trial_local_path(
                    pool,
                    store,
                    raw=f"Demo.goal_{mode}_{int(verify_disk_readback)}",
                    ident=f"Stored.blocked_{mode}_{int(verify_disk_readback)}",
                    family_id="pilot",
                    slot=4,
                    statement="theorem Stored.blocked : True",
                    base_import="Init",
                    visible_names=[c.const_name],
                    held=[f"Demo.goal_{mode}_{int(verify_disk_readback)}"],
                    candidate_scripts=["(exact True.intro)"],
                    include_quick_tactics=False,
                    verify_disk_readback=verify_disk_readback,
                )
            assert pool.calls == []
        assert store.conn.total_changes == tc_before
        verdict, payload = adapter.serve(
            c.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not verdict.authorized and payload is None
        expected_code = (
            RejectionCode.OLEAN_DIGEST_MISMATCH if mode == "corrupt" else RejectionCode.OLEAN_MISSING
        )
        assert expected_code in verdict.reasons

    Path(a.olean_path).write_bytes(orig_a_bytes)
    clean_pool = _SpyPool(probe_deps=(c.const_name,))
    out = execute_trial_local_path(
        clean_pool,
        store,
        raw="Demo.goal_clean",
        ident="Demo.trialChild",
        family_id="pilot",
        slot=4,
        statement="theorem Demo.trialChild : True",
        base_import="Init",
        visible_names=[c.const_name],
        held=["Demo.goal_clean"],
        candidate_scripts=["(exact True.intro)"],
        include_quick_tactics=False,
        verify_disk_readback=False,
    )
    assert out.ok is True and out.block is not None
    assert clean_pool.calls == ["probe_batch", "audit_and_emit"]
    v_new, p_new = adapter.serve(
        "Demo.trialChild",
        policy=ScopePolicy(family_id="pilot", max_slot=5),
        build=default_build,
        context=default_context,
    )
    assert v_new.authorized is True and p_new is not None
    assert p_new["statement"] == "theorem Demo.trialChild : True"
    assert [s.const_name for s in v_new.closure] == [
        "Demo.rootBound",
        "Demo.midStep",
        "Demo.leafConsequence",
        "Demo.trialChild",
    ]


def test_sqlite_receipt_tampering_and_corrupt_json_rejected(
    tmp_path: Path, default_policy, default_build, default_context
):
    db_path = tmp_path / "tamper.sqlite"
    stored_dir = tmp_path / "stored"
    with IncrementalVbmStore(db_path=db_path, stored_dir=stored_dir) as store:
        blk = seed_synthetic_block(
            store,
            const_name="Demo.honest",
            family_id="pilot",
            slot=1,
            statement="theorem Demo.honest : True",
            proof="trivial",
        )
        adapter = ReadOnlyPreviewAdapter(store)
        v0, p0 = adapter.serve(
            blk.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert v0.authorized and p0 is not None and p0["statement"] == blk.statement

        ext = sqlite3.connect(str(db_path))
        ext.execute(
            "UPDATE blocks SET statement = 'theorem Demo.honest : False' WHERE block_id = ?",
            (blk.block_id,),
        )
        ext.commit()
        ext.close()

        v_tamper, p_tamper = adapter.serve(
            blk.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_tamper.authorized and p_tamper is None
        assert RejectionCode.RECEIPT_TAMPERED in v_tamper.reasons

        ext = sqlite3.connect(str(db_path))
        ext.execute(
            "UPDATE blocks SET verdict_json = '{not-json' WHERE block_id = ?",
            (blk.block_id,),
        )
        ext.commit()
        ext.close()

        v_json, p_json = adapter.serve(
            blk.const_name, policy=default_policy, build=default_build, context=default_context
        )
        assert not v_json.authorized and p_json is None
        assert RejectionCode.STORE_INTEGRITY_ERROR in v_json.reasons


def test_hypothetical_preview_and_verdict_cannot_represent_proof_acceptance(
    disposable_chain,
    default_policy,
    default_build,
    default_context,
    adversarial_inputs: dict[str, Any],
):
    store = disposable_chain["store"]
    c = disposable_chain["c"]
    adapter = ReadOnlyPreviewAdapter(store)
    freeze = adapter.authorize_freeze(
        c.const_name, policy=default_policy, build=default_build, context=default_context
    )
    assert freeze.authorized and freeze.key is not None

    with pytest.raises(ValueError, match="proof acceptance"):
        HypotheticalPreview(
            key=freeze.key,
            candidate_const_name=c.const_name,
            candidate_mod_name=c.mod_name,
            status="closed",
            target_goal="m ≤ n",
            **adversarial_inputs["grant_acceptance"],
        )

    with pytest.raises(ValueError, match="statement"):
        AuthorizationVerdict(
            authorized=False,
            stage="serve",
            reasons=(RejectionCode.BLOCK_MISSING,),
            detail="missing",
            key=None,
            closure=(),
            scope_sha256="",
            store_data_version=0,
            store_sql_changes=0,
            statement="theorem Leaked : True",
        )

    bad_verdict = adapter.authorize_freeze(
        "Demo.nonexistent", policy=default_policy, build=default_build, context=default_context
    )
    assert not bad_verdict.authorized
    assert bad_verdict.statement is None
    with pytest.raises(ValueError, match="unauthorized"):
        adapter.build_hypothetical_preview(bad_verdict, status="closed", target_goal="m ≤ n")


def test_deep_1250_chain_iterative_closure_and_cycle_detection(
    tmp_path: Path, default_build, default_context
):
    """Iterative closure walk handles 1250-block chains without touching recursion limit and still detects cycles."""
    stored_dir = tmp_path / "stored_deep"
    (stored_dir / "Stored").mkdir(parents=True)
    olean_path = stored_dir / "Stored" / "shared.olean"
    olean_path.write_bytes(b"SYNTHETIC-DEEP-CHAIN-OLEAN")
    olean_sha = file_sha256(olean_path)

    chain_len = 1250
    blocks: dict[str, vbm_store.StoredBlock] = {}
    active: dict[tuple[str, str], str] = {}
    prev_id: str | None = None
    for idx in range(chain_len):
        cname = f"Demo.chain_{idx:04d}"
        stmt = f"theorem {cname} : True"
        deps = () if prev_id is None else (prev_id,)
        bid = vbm_store.make_block_id(vbm_store.compute_content_hash(stmt, f"p{idx}", deps))
        blk = vbm_store.StoredBlock(
            block_id=bid,
            const_name=cname,
            mod_name=vbm_store.mod_name_for_block_id(bid),
            family_id="pilot",
            slot=idx,
            statement=stmt,
            statement_sha256=vbm_store.compute_statement_sha256(stmt),
            olean_path=str(olean_path),
            olean_sha256=olean_sha,
            verdict={"ok": True, "axioms": []},
            recipe={"proof": "trivial"},
            direct_dep_ids=deps,
            axioms=(),
            lean_commit=LEAN_COMMIT,
            status=vbm_store.ACTIVE_STATUS,
            created_at_ns=idx + 1,
            mac=b"0" * 32,
            verdict_json='{"axioms":[],"ok":true}',
            recipe_json='{"proof":"trivial"}',
            direct_deps_json="[]",
            axioms_json="[]",
        )
        blocks[bid] = blk
        active[("pilot", cname)] = bid
        prev_id = bid

    leaf_name = f"Demo.chain_{chain_len - 1:04d}"

    class _StaticView:
        def __init__(self, bmap: dict[str, vbm_store.StoredBlock], amap: dict[tuple[str, str], str]):
            self.bmap = bmap
            self.amap = amap

        def read_snapshot(
            self,
            *,
            authorized_families: frozenset[str],
            primary_family_id: str,
            max_slot: int,
            candidate_const_name: str | None = None,
            block_ids: Sequence[str] = (),
        ) -> StoreSnapshot:
            rows = tuple(
                b for b in self.bmap.values() if candidate_const_name and b.const_name == candidate_const_name
            )
            return StoreSnapshot(
                scope_sha256="c" * 64,
                data_version=1,
                sql_changes_delta=0,
                stored_dir=stored_dir,
                store_lean_commit=LEAN_COMMIT,
                blocks_by_id=self.bmap,
                active_by_family_const=self.amap,
                candidate_rows=rows,
            )

    policy = ScopePolicy(family_id="pilot", max_slot=chain_len + 1)
    adapter = ReadOnlyPreviewAdapter(_StaticView(blocks, active))
    verdict, payload = adapter.serve(
        leaf_name, policy=policy, build=default_build, context=default_context
    )
    assert verdict.authorized is True
    assert len(verdict.closure) == chain_len
    assert verdict.closure[0].const_name == "Demo.chain_0000"
    assert verdict.closure[-1].const_name == leaf_name
    assert payload is not None
    assert payload["statement"] == f"theorem {leaf_name} : True"

    b0 = blocks[active[("pilot", "Demo.chain_0000")]]
    b1 = blocks[active[("pilot", "Demo.chain_0001")]]
    cycled_b0 = replace(b0, direct_dep_ids=(b1.block_id,))
    cycled_blocks = {b0.block_id: cycled_b0, b1.block_id: b1}
    cycled_active = {("pilot", b0.const_name): b0.block_id, ("pilot", b1.const_name): b1.block_id}
    v_cyc, p_cyc = ReadOnlyPreviewAdapter(_StaticView(cycled_blocks, cycled_active)).serve(
        b1.const_name, policy=policy, build=default_build, context=default_context
    )
    assert not v_cyc.authorized and p_cyc is None
    assert RejectionCode.DEPENDENCY_CYCLE in v_cyc.reasons
