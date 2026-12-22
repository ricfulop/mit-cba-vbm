"""Focused offline tests for pre-probe transitive .olean disk verification in trial flows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest

ROOT_PY = Path(__file__).resolve().parents[2]
if str(ROOT_PY) not in sys.path:
    sys.path.insert(0, str(ROOT_PY))

import vbm_v9.store as store_mod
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
    StoredBlock,
    StoredRef,
    TelemetryWriter,
    TieredPublicCatalog,
    UnauthorizedBlockError,
    VbmLeanVerifierPool,
    VbmV9Controller,
    execute_trial_local_path,
    file_sha256,
    make_block_id,
    validate_telemetry,
)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_admission(
    store: IncrementalVbmStore,
    *,
    const_name: str,
    family_id: str,
    slot: int,
    dep_ids: tuple[str, ...] = (),
) -> tuple[BlockAdmission, Path, bytes]:
    bid = make_block_id(_sha_bytes(f"{family_id}:{slot}:{const_name}:{dep_ids}".encode()))
    path = store.olean_path_for(bid)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"synthetic-olean:{bid}:{const_name}".encode("utf-8")
    path.write_bytes(payload)
    admission = BlockAdmission(
        const_name=const_name,
        family_id=family_id,
        slot=slot,
        statement=f"theorem {const_name} : True",
        verdict={"ok": True, "key": const_name, "deps": [], "transitive": [], "axioms": []},
        recipe={"script": "(exact True.intro)"},
        olean_path=path,
        olean_sha256=_sha_bytes(payload),
        direct_dep_ids=dep_ids,
        block_id=bid,
    )
    return admission, path, payload


def _build_three_hop_chain(
    store: IncrementalVbmStore, *, family_id: str = "chain"
) -> tuple[list[StoredBlock], dict[str, bytes]]:
    blocks: list[StoredBlock] = []
    orig_bytes: dict[str, bytes] = {}
    prev_id: str | None = None
    for slot in range(4):
        adm, _path, payload = _make_admission(
            store,
            const_name=f"Stored.g{slot}",
            family_id=family_id,
            slot=slot,
            dep_ids=(prev_id,) if prev_id is not None else (),
        )
        blk = store.admit(adm, verify_olean_on_disk=True)
        blocks.append(blk)
        orig_bytes[blk.block_id] = payload
        prev_id = blk.block_id
    return blocks, orig_bytes


def _spy_file_sha256(monkeypatch: pytest.MonkeyPatch) -> Counter[Path]:
    counts: Counter[Path] = Counter()
    real_file_sha256 = store_mod.file_sha256

    def counting_file_sha256(path: str | Path) -> str:
        resolved = Path(path).resolve()
        counts[resolved] += 1
        return real_file_sha256(path)

    monkeypatch.setattr(store_mod, "file_sha256", counting_file_sha256)
    return counts


def _stored_olean_files(stored_dir: Path) -> set[Path]:
    stored_subdir = stored_dir / "Stored"
    if not stored_subdir.exists():
        return set()
    return {p.resolve() for p in stored_subdir.iterdir() if p.is_file()}


class _StubDaemonState(LeanDaemonProcess):
    def __init__(self, *, is_running: bool = True) -> None:
        self._running = is_running

    @property
    def is_running(self) -> bool:
        return self._running

    def close(self) -> None:
        self._running = False


class _SpyVerifierPool(VbmLeanVerifierPool):
    """In-memory spy double implementing the public VbmLeanVerifierPool trial surface."""

    def __init__(
        self,
        *,
        probe_ok: bool = True,
        probe_deps: tuple[str, ...] = (),
        hash_counter: Counter[Path] | None = None,
    ) -> None:
        self.lean_commit = LEAN_COMMIT
        self.probe_daemon = _StubDaemonState(is_running=True)
        self.audit_daemon = _StubDaemonState(is_running=True)
        self.probe_ok = probe_ok
        self.probe_deps = probe_deps
        self._hash_counter = hash_counter
        self.calls: list[str] = []
        self.probe_authorized_refs: list[tuple[StoredRef, ...]] = []
        self.probe_retired: list[tuple[str, ...]] = []
        self.audit_requests: list[AuditRequest] = []
        self.recheck_refs: list[tuple[StoredRef, ...]] = []
        self.preprobe_hash_snapshot: dict[Path, int] | None = None

    def discard_stale_workers(
        self,
        *,
        eligible_blocks: Iterable[tuple[str, str]] | None = None,
        retired_block_ids: Iterable[str] | None = None,
    ) -> tuple[bool, bool]:
        return (False, False)

    def reset_calls(self) -> None:
        self.calls.clear()
        self.probe_authorized_refs.clear()
        self.probe_retired.clear()
        self.audit_requests.clear()
        self.recheck_refs.clear()
        self.preprobe_hash_snapshot = None

    def probe_batch(
        self,
        items: Sequence[ProbeItem],
        authorized_stored: Sequence[StoredRef] = (),
        *,
        stop_on_first_ok: bool = True,
        deadline: float | None = None,
    ) -> tuple[list[ProbeResult], int]:
        self.calls.append("probe_batch")
        self.probe_authorized_refs.append(tuple(authorized_stored))
        if items:
            self.probe_retired.append(tuple(items[0].retired))
        if self._hash_counter is not None:
            self.preprobe_hash_snapshot = dict(self._hash_counter)
        if not self.probe_ok:
            return (
                [
                    ProbeResult(ok=False, feedback="synthetic tactic failure", elapsed_ns=1000)
                    for _ in items
                ],
                1000,
            )
        results: list[ProbeResult] = []
        for _item in items:
            results.append(
                ProbeResult(
                    ok=True,
                    deps=self.probe_deps,
                    direct=self.probe_deps,
                    transitive=self.probe_deps,
                    axioms=(),
                    closure=len(self.probe_deps) + 1,
                    type_hash="11111",
                    body_hash="22222",
                    elapsed_ns=1000,
                )
            )
            if stop_on_first_ok:
                break
        return results, 1000

    def audit_and_emit(
        self,
        request: AuditRequest,
        *,
        deadline: float | None = None,
    ) -> AuditResult:
        self.calls.append("audit_and_emit")
        self.audit_requests.append(request)
        out_path = Path(request.out_olean)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = f"emitted:{request.ident}:{request.script}".encode("utf-8")
        out_path.write_bytes(payload)
        osha = _sha_bytes(payload)
        deps_sorted = sorted(request.expected_deps or ())
        verdict: dict[str, Any] = {
            "ok": True,
            "key": request.ident,
            "direct": deps_sorted,
            "deps": deps_sorted,
            "transitive": deps_sorted,
            "axioms": [],
            "closure": len(deps_sorted) + 1,
            "type_hash": request.expected_type_hash or "11111",
            "body_hash": request.expected_body_hash or "22222",
        }
        return AuditResult(
            ok=True,
            verdict=verdict,
            olean_sha256=osha,
            overlay_size=len(request.authorized_stored),
            elab_ns=500,
            kernel_ns=500,
            emit_ns=500,
            elapsed_ns=1500,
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
        self.recheck_refs.append(tuple(authorized_stored))
        last_req = self.audit_requests[-1]
        deps_sorted = sorted(last_req.expected_deps or ())
        verdict: dict[str, Any] = {
            "ok": True,
            "key": last_req.ident,
            "direct": deps_sorted,
            "deps": deps_sorted,
            "transitive": deps_sorted,
            "axioms": [],
            "closure": len(deps_sorted) + 1,
            "type_hash": last_req.expected_type_hash or "11111",
            "body_hash": last_req.expected_body_hash or "22222",
        }
        items = tuple(
            RecheckItemResult(
                ok=True,
                key=k,
                verdict=verdict,
                overlay_size=len(authorized_stored),
                kernel_ns=500,
            )
            for k in keys
        )
        return RecheckResult(
            ok=True,
            results=items,
            absent=tuple(sorted(retired)),
            elapsed_ns=500,
            lean_commit=self.lean_commit,
        )


def _assert_trial_blocked_preprobe(
    store: IncrementalVbmStore,
    stored_dir: Path,
    *,
    family_id: str,
    visible_names: Sequence[str],
    slot_start: int,
) -> None:
    hmacs_before = store.hmac_verify_count
    files_before = _stored_olean_files(stored_dir)
    active_before = [b.block_id for b in store.list_active(family_id=family_id)]

    slot = slot_start
    for verify_disk_readback in (False, True):
        for probe_deps in ((), tuple(visible_names[:1])):
            pool = _SpyVerifierPool(probe_ok=True, probe_deps=probe_deps)
            ident = f"Stored.blocked_{slot}"
            with pytest.raises(OleanIntegrityError):
                execute_trial_local_path(
                    pool,
                    store,
                    raw=f"Demo.goal_{slot}",
                    ident=ident,
                    family_id=family_id,
                    slot=slot,
                    statement=f"theorem {ident} : True",
                    base_import="Init",
                    visible_names=visible_names,
                    held=[f"Demo.goal_{slot}"],
                    candidate_scripts=["(exact True.intro)"],
                    include_quick_tactics=False,
                    verify_disk_readback=verify_disk_readback,
                )
            assert pool.calls == [], (
                f"expected zero pool calls before pre-probe failure "
                f"(verify_disk_readback={verify_disk_readback}, probe_deps={probe_deps}), "
                f"got {pool.calls}"
            )
            assert _stored_olean_files(stored_dir) == files_before
            assert store.get_active_by_name(ident, family_id=family_id) is None
            slot += 1

    assert [b.block_id for b in store.list_active(family_id=family_id)] == active_before
    assert store.hmac_verify_count == hmacs_before


def test_preprobe_stops_on_corrupt_or_missing_warm_ancestor_with_readback_disabled_and_enabled(
    tmp_path: Path,
):
    db_path = tmp_path / "warm_trial.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        blocks, orig_bytes = _build_three_hop_chain(writer)
        g0, g3 = blocks[0], blocks[3]

        Path(g0.olean_path).write_bytes(b"CORRUPT-AFTER-ADMIT")
        _assert_trial_blocked_preprobe(
            writer, stored_dir, family_id="chain", visible_names=[g3.const_name], slot_start=10
        )

        Path(g0.olean_path).unlink()
        _assert_trial_blocked_preprobe(
            writer, stored_dir, family_id="chain", visible_names=[g3.const_name], slot_start=20
        )
        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as reader:
        assert reader.get_active_by_name(g3.const_name, family_id="chain") is not None
        assert reader.is_authorized([g3.block_id], verify_olean_on_disk=False) is True
        assert reader.hmac_verify_count == 4

        Path(g0.olean_path).write_bytes(b"CORRUPT-AFTER-WARM-NODISK")
        _assert_trial_blocked_preprobe(
            reader, stored_dir, family_id="chain", visible_names=[g3.const_name], slot_start=30
        )

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        warm_pool = _SpyVerifierPool(probe_ok=True, probe_deps=(g3.const_name,))
        warm_out = execute_trial_local_path(
            warm_pool,
            reader,
            raw="Demo.warm_clean",
            ident="Stored.g4",
            family_id="chain",
            slot=4,
            statement="theorem Stored.g4 : True",
            base_import="Init",
            visible_names=[g3.const_name],
            held=["Demo.warm_clean"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=True,
        )
        assert warm_out.ok is True
        assert warm_pool.calls == ["probe_batch", "audit_and_emit", "recheck_batch"]

        Path(g0.olean_path).write_bytes(b"CORRUPT-AFTER-CLEAN-TRIAL")
        _assert_trial_blocked_preprobe(
            reader, stored_dir, family_id="chain", visible_names=["Stored.g4"], slot_start=40
        )

        Path(g0.olean_path).unlink()
        _assert_trial_blocked_preprobe(
            reader, stored_dir, family_id="chain", visible_names=["Stored.g4"], slot_start=50
        )

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        recover_pool = _SpyVerifierPool(probe_ok=True, probe_deps=("Stored.g4",))
        recover_out = execute_trial_local_path(
            recover_pool,
            reader,
            raw="Demo.recovered",
            ident="Stored.g5",
            family_id="chain",
            slot=5,
            statement="theorem Stored.g5 : True",
            base_import="Init",
            visible_names=["Stored.g4"],
            held=["Demo.recovered"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=False,
        )
        assert recover_out.ok is True
        assert recover_out.recheck_result is None
        assert recover_pool.calls == ["probe_batch", "audit_and_emit"]
        assert recover_out.telemetry.audit_conservation() == []


def test_controller_prove_and_admit_blocks_corrupt_warm_ancestor_before_probe_and_telemetry(
    tmp_path: Path,
):
    db_path = tmp_path / "ctrl.db"
    stored_dir = tmp_path / "stored"
    telem_path = tmp_path / "telemetry.jsonl"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        blocks, orig_bytes = _build_three_hop_chain(store, family_id="ctrl")
        g0, g3 = blocks[0], blocks[3]
        assert store.is_authorized([g3.block_id], verify_olean_on_disk=False) is True

        pool = _SpyVerifierPool(probe_ok=True, probe_deps=(g3.const_name,))
        ctrl = VbmV9Controller(
            pool=pool,
            store=store,
            catalog=catalog,
            telemetry_writer=TelemetryWriter(telem_path),
        )

        for mutate in (
            lambda p: p.write_bytes(b"CORRUPT-CTRL-ANCESTOR"),
            lambda p: p.unlink(),
        ):
            mutate(Path(g0.olean_path))
            files_before = _stored_olean_files(stored_dir)
            for verify_disk_readback in (False, True):
                pool.reset_calls()
                with pytest.raises(OleanIntegrityError):
                    ctrl.prove_and_admit(
                        raw="Demo.ctrl_blocked",
                        ident="Stored.ctrl_blocked",
                        family_id="ctrl",
                        slot=10,
                        statement="theorem Stored.ctrl_blocked : True",
                        base_import="Init",
                        visible_names=[g3.const_name],
                        held=["Demo.ctrl_blocked"],
                        candidate_scripts=["(exact True.intro)"],
                        include_quick_tactics=False,
                        verify_disk_readback=verify_disk_readback,
                    )
                assert pool.calls == []
                assert _stored_olean_files(stored_dir) == files_before
                assert not telem_path.exists()

        Path(g0.olean_path).write_bytes(orig_bytes[g0.block_id])
        pool.reset_calls()
        clean = ctrl.prove_and_admit(
            raw="Demo.ctrl_ok",
            ident="Stored.ctrl_ok",
            family_id="ctrl",
            slot=11,
            statement="theorem Stored.ctrl_ok : True",
            base_import="Init",
            visible_names=[g3.const_name],
            held=["Demo.ctrl_ok"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=False,
        )
        assert clean.ok is True
        assert clean.recheck_result is None
        assert pool.calls == ["probe_batch", "audit_and_emit"]
        assert validate_telemetry(clean.telemetry) == []
        rows = [json.loads(line) for line in telem_path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and rows[0]["ok"] is True


def test_clean_trial_flow_readback_toggle_empty_visible_and_diamond_once_per_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_path = tmp_path / "diamond_trial.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as writer:
        a_adm, _, _ = _make_admission(writer, const_name="Stored.a", family_id="diamond", slot=0)
        a = writer.admit(a_adm, verify_olean_on_disk=True)
        b_adm, _, _ = _make_admission(
            writer, const_name="Stored.b", family_id="diamond", slot=1, dep_ids=(a.block_id,)
        )
        b = writer.admit(b_adm, verify_olean_on_disk=True)
        c_adm, _, _ = _make_admission(
            writer, const_name="Stored.c", family_id="diamond", slot=2, dep_ids=(a.block_id,)
        )
        c = writer.admit(c_adm, verify_olean_on_disk=True)
        d_adm, _, _ = _make_admission(
            writer,
            const_name="Stored.d",
            family_id="diamond",
            slot=3,
            dep_ids=(b.block_id, c.block_id),
        )
        d = writer.admit(d_adm, verify_olean_on_disk=True)

    diamond_paths = {Path(blk.olean_path).resolve() for blk in (a, b, c, d)}

    with IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as store:
        counts = _spy_file_sha256(monkeypatch)

        empty_pool = _SpyVerifierPool(probe_ok=True, probe_deps=(), hash_counter=counts)
        empty_out = execute_trial_local_path(
            empty_pool,
            store,
            raw="Demo.empty_vis",
            ident="Stored.root_extra",
            family_id="diamond",
            slot=4,
            statement="theorem Stored.root_extra : True",
            base_import="Init",
            visible_names=[],
            held=["Demo.empty_vis"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=False,
        )
        assert empty_out.ok is True
        assert empty_out.recheck_result is None
        assert empty_pool.calls == ["probe_batch", "audit_and_emit"]
        assert empty_pool.preprobe_hash_snapshot == {}
        assert empty_out.telemetry.audit_conservation() == []

        counts.clear()
        reject_pool = _SpyVerifierPool(probe_ok=False, hash_counter=counts)
        reject_out = execute_trial_local_path(
            reject_pool,
            store,
            raw="Demo.reject",
            ident="Stored.unused",
            family_id="diamond",
            slot=5,
            statement="theorem Stored.unused : True",
            base_import="Init",
            visible_names=["Stored.d", "Stored.c"],
            held=["Demo.reject"],
            candidate_scripts=["(exact False.elim)"],
            include_quick_tactics=False,
            verify_disk_readback=False,
        )
        assert reject_out.ok is False
        assert reject_out.telemetry.stop_reason == "lean_rejected"
        assert reject_pool.calls == ["probe_batch"]
        assert reject_pool.preprobe_hash_snapshot is not None
        assert set(reject_pool.preprobe_hash_snapshot) == diamond_paths
        assert all(reject_pool.preprobe_hash_snapshot[p] == 1 for p in diamond_paths)
        assert [r.const_name for r in reject_pool.probe_authorized_refs[0]] == [
            "Stored.a",
            "Stored.b",
            "Stored.c",
            "Stored.d",
        ]
        assert reject_out.telemetry.audit_conservation() == []

        counts.clear()
        readback_on_pool = _SpyVerifierPool(
            probe_ok=True, probe_deps=("Stored.d",), hash_counter=counts
        )
        on_out = execute_trial_local_path(
            readback_on_pool,
            store,
            raw="Demo.on",
            ident="Stored.e",
            family_id="diamond",
            slot=6,
            statement="theorem Stored.e : True",
            base_import="Init",
            visible_names=["Stored.d", "Stored.c"],
            held=["Demo.on"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=True,
        )
        assert on_out.ok is True
        assert on_out.recheck_result is not None and on_out.recheck_result.ok
        assert readback_on_pool.calls == ["probe_batch", "audit_and_emit", "recheck_batch"]
        assert readback_on_pool.preprobe_hash_snapshot is not None
        assert set(readback_on_pool.preprobe_hash_snapshot) == diamond_paths
        assert all(readback_on_pool.preprobe_hash_snapshot[p] == 1 for p in diamond_paths)
        assert on_out.telemetry.cache_and_serving.bank_open_cache_hit is True
        assert on_out.telemetry.audit_conservation() == []

        counts.clear()
        readback_off_pool = _SpyVerifierPool(
            probe_ok=True, probe_deps=("Stored.d",), hash_counter=counts
        )
        off_out = execute_trial_local_path(
            readback_off_pool,
            store,
            raw="Demo.off",
            ident="Stored.f",
            family_id="diamond",
            slot=7,
            statement="theorem Stored.f : True",
            base_import="Init",
            visible_names=["Stored.d"],
            held=["Demo.off"],
            candidate_scripts=["(exact True.intro)"],
            include_quick_tactics=False,
            verify_disk_readback=False,
        )
        assert off_out.ok is True
        assert off_out.recheck_result is None
        assert readback_off_pool.calls == ["probe_batch", "audit_and_emit"]
        assert readback_off_pool.preprobe_hash_snapshot is not None
        assert set(readback_off_pool.preprobe_hash_snapshot) == diamond_paths
        assert all(readback_off_pool.preprobe_hash_snapshot[p] == 1 for p in diamond_paths)
        assert off_out.telemetry.audit_conservation() == []

        Path(a.olean_path).write_bytes(b"CORRUPT-DIAMOND-ROOT")
        corrupt_pool = _SpyVerifierPool(probe_ok=True, probe_deps=())
        with pytest.raises(OleanIntegrityError):
            execute_trial_local_path(
                corrupt_pool,
                store,
                raw="Demo.corrupt_root",
                ident="Stored.g",
                family_id="diamond",
                slot=8,
                statement="theorem Stored.g : True",
                base_import="Init",
                visible_names=["Stored.d"],
                held=["Demo.corrupt_root"],
                candidate_scripts=["(exact True.intro)"],
                include_quick_tactics=False,
                verify_disk_readback=False,
            )
        assert corrupt_pool.calls == []


def test_withdrawal_and_cross_connection_invalidation_preserved_on_trial_flow(tmp_path: Path):
    db_path = tmp_path / "withdraw_trial.db"
    stored_dir = tmp_path / "stored"
    key = os.urandom(32)

    with (
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as primary,
        IncrementalVbmStore(db_path, stored_dir, receipt_key=key) as reader,
        TieredPublicCatalog([], mode="sealed_offline") as catalog,
    ):
        blocks, _orig_bytes = _build_three_hop_chain(primary, family_id="fam")
        g0, g3 = blocks[0], blocks[3]
        u_adm, _, _ = _make_admission(primary, const_name="Stored.u0", family_id="fam", slot=10)
        u0 = primary.admit(u_adm, verify_olean_on_disk=True)

        u0_path = Path(u0.olean_path)
        u0_before = (u0_path.stat().st_mtime_ns, u0_path.stat().st_ino, file_sha256(u0_path))

        for conn_idx, store in enumerate((primary, reader)):
            warm_pool = _SpyVerifierPool(probe_ok=False)
            out = execute_trial_local_path(
                warm_pool,
                store,
                raw=f"Demo.warm_{conn_idx}",
                ident=f"Stored.warm_{conn_idx}",
                family_id="fam",
                slot=11 + conn_idx,
                statement="theorem Stored.warm : True",
                base_import="Init",
                visible_names=[g3.const_name, u0.const_name],
                held=[f"Demo.warm_{conn_idx}"],
                candidate_scripts=["(exact False.elim)"],
                include_quick_tactics=False,
                verify_disk_readback=False,
            )
            assert out.ok is False and warm_pool.calls == ["probe_batch"]

        ctrl = VbmV9Controller(
            pool=_SpyVerifierPool(),
            store=primary,
            catalog=catalog,
        )
        report = ctrl.withdraw(g0.const_name, family_id="fam")
        assert set(report.retired_const_names) == {
            "Stored.g0",
            "Stored.g1",
            "Stored.g2",
            "Stored.g3",
        }
        assert report.surviving_active_count == 1

        Path(g0.olean_path).unlink()

        slot = 20
        for store in (primary, reader):
            blocked_pool = _SpyVerifierPool(probe_ok=True, probe_deps=(g3.const_name,))
            files_before = _stored_olean_files(stored_dir)
            with pytest.raises(UnauthorizedBlockError):
                execute_trial_local_path(
                    blocked_pool,
                    store,
                    raw=f"Demo.retired_{slot}",
                    ident=f"Stored.retired_{slot}",
                    family_id="fam",
                    slot=slot,
                    statement="theorem Stored.retired : True",
                    base_import="Init",
                    visible_names=[g3.const_name],
                    held=[f"Demo.retired_{slot}"],
                    candidate_scripts=["(exact True.intro)"],
                    include_quick_tactics=False,
                    verify_disk_readback=False,
                )
            assert blocked_pool.calls == []
            assert _stored_olean_files(stored_dir) == files_before
            slot += 1

            for verify_disk_readback in (False, True):
                surv_pool = _SpyVerifierPool(probe_ok=True, probe_deps=(u0.const_name,))
                ident = f"Stored.surv_{slot}"
                out = execute_trial_local_path(
                    surv_pool,
                    store,
                    raw=f"Demo.surv_{slot}",
                    ident=ident,
                    family_id="fam",
                    slot=slot,
                    statement=f"theorem {ident} : True",
                    base_import="Init",
                    visible_names=[u0.const_name],
                    held=[f"Demo.surv_{slot}"],
                    candidate_scripts=["(exact True.intro)"],
                    include_quick_tactics=False,
                    verify_disk_readback=verify_disk_readback,
                )
                assert out.ok is True and out.block is not None
                expected_calls = (
                    ["probe_batch", "audit_and_emit", "recheck_batch"]
                    if verify_disk_readback
                    else ["probe_batch", "audit_and_emit"]
                )
                assert surv_pool.calls == expected_calls
                assert surv_pool.probe_retired == [
                    ("Stored.g0", "Stored.g1", "Stored.g2", "Stored.g3")
                ]
                assert surv_pool.audit_requests[0].retired == (
                    "Stored.g0",
                    "Stored.g1",
                    "Stored.g2",
                    "Stored.g3",
                )
                slot += 1

        u0_after = (u0_path.stat().st_mtime_ns, u0_path.stat().st_ino, file_sha256(u0_path))
        assert u0_after == u0_before
